"""Failure-to-skill proposal loop for controlled HEL self-improvement.

The planner records compact task/critic metadata and detects repeated
capability gaps. It proposes training specifications only; it does not train,
publish agents, modify model weights or persist raw task payloads.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from rfs2.learning_pipeline import (
    EvaluationSource,
    LearningPipeline,
    SkillTrainingSpec,
    TrainingSource,
)
from rfs2.agent_registry import AgentVersion


class ImprovementPlannerError(RuntimeError):
    """Raised when a failure signal or skill proposal is invalid."""


def _text(value: Any, name: str, limit: int = 1024) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ImprovementPlannerError(
            f"{name} must be a non-empty string of at most {limit} characters"
        )
    return value


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ImprovementPlannerError("Improvement metadata must be canonical JSON") from exc


@dataclass(frozen=True)
class FailureSignal:
    signal_id: str
    task_id: str
    owner_scope: str
    objective_summary: str
    requested_capabilities: tuple[str, ...]
    pinned_agent_versions: Mapping[str, str]
    critic_feedback: str
    quality_score: float | None
    source_refs: tuple[Mapping[str, Any], ...]
    execution_trace: tuple[Mapping[str, Any], ...]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "task_id": self.task_id,
            "owner_scope": self.owner_scope,
            "objective_summary": self.objective_summary,
            "requested_capabilities": list(self.requested_capabilities),
            "pinned_agent_versions": dict(self.pinned_agent_versions),
            "critic_feedback": self.critic_feedback,
            "quality_score": self.quality_score,
            "source_refs": [dict(item) for item in self.source_refs],
            "execution_trace": [dict(item) for item in self.execution_trace],
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class SkillProposal:
    proposal_id: str
    owner_scope: str
    capability: str
    support_count: int
    supporting_signal_ids: tuple[str, ...]
    pinned_agent_versions: Mapping[str, str]
    source_refs: tuple[Mapping[str, Any], ...]
    average_quality_score: float | None
    rationale: str
    created_at: str

    def to_training_spec(
        self,
        *,
        version: str,
        trainer_id: str,
        evaluator_id: str,
        executor_id: str,
        min_quality_score: float = 0.0,
        training_config: Mapping[str, Any] | None = None,
        resource_estimates: Mapping[str, Any] | None = None,
    ) -> SkillTrainingSpec:
        proposal_metadata = {
            "proposal_id": self.proposal_id,
            "capability": self.capability,
            "owner_scope": self.owner_scope,
            "support_count": self.support_count,
            "supporting_signal_ids": list(self.supporting_signal_ids),
            "pinned_agent_versions": dict(self.pinned_agent_versions),
            "source_refs": [dict(item) for item in self.source_refs],
            "average_failure_quality": self.average_quality_score,
            "rationale": self.rationale,
        }
        merged_training_config = {
            **dict(training_config or {}),
            "improvement_proposal": proposal_metadata,
        }
        parent_agent_id = None
        parent_agent_version = None
        if len(self.pinned_agent_versions) == 1:
            parent_agent_id, parent_agent_version = next(
                iter(self.pinned_agent_versions.items())
            )
        return SkillTrainingSpec(
            skill_id="skill." + hashlib.sha256(self.capability.encode("utf-8")).hexdigest()[:16],
            version=version,
            goal=(
                f"Improve HEL capability '{self.capability}' based on "
                f"{self.support_count} independently observed failed tasks"
            ),
            capabilities=(self.capability,),
            trainer_id=trainer_id,
            evaluator_id=evaluator_id,
            executor_id=executor_id,
            training_config=merged_training_config,
            resource_estimates=dict(resource_estimates or {}),
            min_quality_score=min_quality_score,
            parent_agent_id=parent_agent_id,
            parent_agent_version=parent_agent_version,
        )


class ImprovementPlanner:
    """Owner-scoped failure ledger and deterministic skill-gap proposal engine."""

    def __init__(self, *, max_signals: int = 100_000) -> None:
        if isinstance(max_signals, bool) or not isinstance(max_signals, int) or max_signals <= 0:
            raise ValueError("max_signals must be a positive integer")
        self.max_signals = max_signals
        self._lock = threading.RLock()
        self._signals: dict[str, FailureSignal] = {}

    @staticmethod
    def _normalize_source_refs(
        refs: Iterable[Mapping[str, Any]],
    ) -> tuple[dict[str, Any], ...]:
        result: list[dict[str, Any]] = []
        for index, raw in enumerate(refs):
            if not isinstance(raw, Mapping):
                raise ImprovementPlannerError(f"source_refs[{index}] must be a mapping")
            item = dict(raw)
            for key in ("provider", "uri", "key", "version", "data_kind"):
                _text(item.get(key), f"source_refs[{index}].{key}", 4096)
            _canonical(item)
            result.append(item)
        return tuple(result)

    def record_failure(
        self,
        *,
        task_id: str,
        owner_scope: str,
        objective_summary: str,
        requested_capabilities: Iterable[str],
        pinned_agent_versions: Mapping[str, str],
        critic_feedback: str,
        quality_score: float | None,
        source_refs: Iterable[Mapping[str, Any]] = (),
        execution_trace: Iterable[Mapping[str, Any]] = (),
    ) -> FailureSignal:
        task_id = _text(task_id, "task_id", 256)
        owner_scope = _text(owner_scope, "owner_scope", 256)
        objective_summary = _text(objective_summary, "objective_summary", 2048)
        critic_feedback = _text(critic_feedback or "No critic feedback was provided", "critic_feedback", 8192)
        capabilities = tuple(sorted(set(
            _text(item, "requested capability", 128)
            for item in requested_capabilities
        )))
        if not capabilities:
            raise ImprovementPlannerError(
                "A failure signal needs at least one requested capability to propose a skill gap"
            )
        if quality_score is not None:
            if (
                isinstance(quality_score, bool)
                or not isinstance(quality_score, (int, float))
                or not 0.0 <= float(quality_score) <= 1.0
            ):
                raise ImprovementPlannerError("quality_score must be between 0 and 1")
            quality_score = float(quality_score)
        agents = {
            _text(agent_id, "agent_id", 128): _text(version, "agent_version", 128)
            for agent_id, version in pinned_agent_versions.items()
        }
        refs = self._normalize_source_refs(source_refs)
        trace_items: list[dict[str, Any]] = []
        for index, raw_event in enumerate(execution_trace):
            if index >= 128:
                break
            if not isinstance(raw_event, Mapping):
                raise ImprovementPlannerError("execution_trace entries must be mappings")
            event = dict(raw_event)
            # Keep only trace metadata; event payloads are never accepted.
            clean_event = {
                key: event[key]
                for key in (
                    "phase", "sequence", "event_type", "timestamp", "node_id",
                    "depth", "elapsed_ms", "details",
                )
                if key in event
            }
            details = clean_event.get("details", {})
            if not isinstance(details, Mapping):
                raise ImprovementPlannerError("execution_trace.details must be a mapping")
            clean_event["details"] = dict(details)
            _canonical(clean_event)
            trace_items.append(clean_event)
        signal_id = hashlib.sha256(
            f"{owner_scope}:{task_id}".encode("utf-8")
        ).hexdigest()
        signal = FailureSignal(
            signal_id=signal_id,
            task_id=task_id,
            owner_scope=owner_scope,
            objective_summary=objective_summary,
            requested_capabilities=capabilities,
            pinned_agent_versions=agents,
            critic_feedback=critic_feedback,
            quality_score=quality_score,
            source_refs=refs,
            execution_trace=tuple(trace_items),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            existing = self._signals.get(signal_id)
            if existing is not None:
                return existing
            if len(self._signals) >= self.max_signals:
                raise ImprovementPlannerError("Failure signal ledger reached its configured capacity")
            self._signals[signal_id] = signal
        return signal

    def propose_skill(
        self,
        capability: str,
        *,
        owner_scope: str,
        min_support: int = 3,
        max_signals: int = 100,
    ) -> SkillProposal | None:
        capability = _text(capability, "capability", 128)
        owner_scope = _text(owner_scope, "owner_scope", 256)
        if isinstance(min_support, bool) or not isinstance(min_support, int) or min_support <= 0:
            raise ValueError("min_support must be a positive integer")
        if isinstance(max_signals, bool) or not isinstance(max_signals, int) or max_signals <= 0:
            raise ValueError("max_signals must be a positive integer")
        with self._lock:
            matched = [
                signal for signal in self._signals.values()
                if signal.owner_scope == owner_scope
                and capability in signal.requested_capabilities
            ]
        matched.sort(key=lambda item: (item.created_at, item.signal_id), reverse=True)
        matched = matched[:max_signals]
        if len(matched) < min_support:
            return None

        quality_values = [
            item.quality_score for item in matched
            if item.quality_score is not None
        ]
        average_quality = (
            sum(quality_values) / len(quality_values)
            if quality_values else None
        )
        pinned_versions: dict[str, str] = {}
        for signal in matched:
            for agent_id, version in signal.pinned_agent_versions.items():
                pinned_versions.setdefault(agent_id, version)
        source_refs: list[Mapping[str, Any]] = []
        seen_refs: set[tuple[str, str, str, str]] = set()
        for signal in matched:
            for ref in signal.source_refs:
                key = (
                    str(ref["provider"]),
                    str(ref["uri"]),
                    str(ref["key"]),
                    str(ref["version"]),
                )
                if key not in seen_refs:
                    seen_refs.add(key)
                    source_refs.append(dict(ref))

        feedback_samples = []
        for item in matched[:5]:
            feedback_samples.append(item.critic_feedback[:320])
        rationale = (
            f"Capability '{capability}' was associated with {len(matched)} rejected tasks. "
            f"Recent critic feedback: " + " | ".join(feedback_samples)
        )
        proposal_seed = {
            "owner_scope": owner_scope,
            "capability": capability,
            "signals": sorted(item.signal_id for item in matched),
        }
        proposal_id = hashlib.sha256(_canonical(proposal_seed)).hexdigest()[:32]
        return SkillProposal(
            proposal_id=proposal_id,
            owner_scope=owner_scope,
            capability=capability,
            support_count=len(matched),
            supporting_signal_ids=tuple(item.signal_id for item in matched),
            pinned_agent_versions=pinned_versions,
            source_refs=tuple(source_refs),
            average_quality_score=average_quality,
            rationale=rationale,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    def create_candidate(
        self,
        pipeline: LearningPipeline,
        proposal: SkillProposal,
        *,
        version: str,
        trainer_id: str,
        evaluator_id: str,
        executor_id: str,
        training_sources: Iterable[TrainingSource],
        evaluation_sources: Iterable[EvaluationSource],
        min_quality_score: float = 0.0,
        training_config: Mapping[str, Any] | None = None,
        resource_estimates: Mapping[str, Any] | None = None,
    ) -> AgentVersion:
        """Run registered callbacks to create a validated/candidate agent version.

        The caller supplies legally usable training and independent held-out
        sources. This method never publishes the candidate.
        """
        spec = proposal.to_training_spec(
            version=version,
            trainer_id=trainer_id,
            evaluator_id=evaluator_id,
            executor_id=executor_id,
            min_quality_score=min_quality_score,
            training_config=training_config,
            resource_estimates=resource_estimates,
        )
        return pipeline.create_candidate(
            spec,
            training_sources,
            evaluation_sources=evaluation_sources,
        )

    def list_signals(
        self,
        *,
        owner_scope: str | None = None,
        limit: int = 1000,
    ) -> list[FailureSignal]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        with self._lock:
            items = list(self._signals.values())
        if owner_scope is not None:
            items = [item for item in items if item.owner_scope == owner_scope]
        return sorted(
            items,
            key=lambda item: (item.created_at, item.signal_id),
            reverse=True,
        )[:limit]

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            body = {
                "format": "HEL-IMPROVEMENT-LEDGER",
                "schema_version": 1,
                "signals": [
                    item.to_dict()
                    for item in sorted(self._signals.values(), key=lambda item: item.signal_id)
                ],
            }
        return {
            "ledger": body,
            "sha256": hashlib.sha256(_canonical(body)).hexdigest(),
        }

    @classmethod
    def from_dict(cls, envelope: Mapping[str, Any]) -> "ImprovementPlanner":
        if not isinstance(envelope, Mapping):
            raise ImprovementPlannerError("Invalid improvement ledger envelope")
        body = envelope.get("ledger")
        digest = envelope.get("sha256")
        if not isinstance(body, Mapping) or not isinstance(digest, str):
            raise ImprovementPlannerError("Invalid improvement ledger envelope")
        if hashlib.sha256(_canonical(dict(body))).hexdigest() != digest:
            raise ImprovementPlannerError("Improvement ledger SHA-256 mismatch")
        schema_version = body.get("schema_version")
        if (
            body.get("format") != "HEL-IMPROVEMENT-LEDGER"
            or isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != 1
        ):
            raise ImprovementPlannerError("Unsupported improvement ledger schema")
        raw_signals = body.get("signals")
        if not isinstance(raw_signals, list):
            raise ImprovementPlannerError("Improvement ledger signals must be an array")
        if len(raw_signals) > 100_000:
            raise ImprovementPlannerError("Improvement ledger exceeds signal count limit")
        planner = cls(max_signals=max(1, len(raw_signals)))
        for raw in raw_signals:
            if not isinstance(raw, Mapping):
                raise ImprovementPlannerError("Improvement ledger entries must be objects")
            raw_capabilities = raw.get("requested_capabilities", [])
            raw_agents = raw.get("pinned_agent_versions", {})
            raw_refs = raw.get("source_refs", [])
            if not isinstance(raw_capabilities, list):
                raise ImprovementPlannerError("requested_capabilities must be an array")
            if not isinstance(raw_agents, Mapping):
                raise ImprovementPlannerError("pinned_agent_versions must be an object")
            if not isinstance(raw_refs, list) or any(not isinstance(item, Mapping) for item in raw_refs):
                raise ImprovementPlannerError("source_refs must be an array of objects")
            task_id = _text(raw.get("task_id"), "task_id", 256)
            owner_scope = _text(raw.get("owner_scope"), "owner_scope", 256)
            signal_id = _text(raw.get("signal_id"), "signal_id", 128)
            expected_signal_id = hashlib.sha256(
                f"{owner_scope}:{task_id}".encode("utf-8")
            ).hexdigest()
            if signal_id != expected_signal_id:
                raise ImprovementPlannerError("Failure signal identity hash mismatch")
            created_at = _text(raw.get("created_at"), "created_at", 128)
            try:
                parsed_time = datetime.fromisoformat(created_at)
                if parsed_time.tzinfo is None:
                    raise ValueError("naive timestamp")
            except ValueError:
                raise ImprovementPlannerError("Failure signal timestamp is invalid")
            capabilities = tuple(sorted(set(
                _text(item, "requested capability", 128)
                for item in raw_capabilities
            )))
            if not capabilities:
                raise ImprovementPlannerError("Failure signal has no capability labels")
            clean_agents = {
                _text(agent_id, "agent_id", 128): _text(version, "agent_version", 128)
                for agent_id, version in raw_agents.items()
            }
            refs = cls._normalize_source_refs(tuple(raw_refs))
            quality = raw.get("quality_score")
            if quality is not None and (
                isinstance(quality, bool)
                or not isinstance(quality, (int, float))
                or not 0.0 <= float(quality) <= 1.0
            ):
                raise ImprovementPlannerError("Failure signal quality_score is invalid")
            raw_trace = raw.get("execution_trace", [])
            if not isinstance(raw_trace, list) or len(raw_trace) > 128:
                raise ImprovementPlannerError("Failure signal execution_trace must be a bounded array")
            clean_trace: list[dict[str, Any]] = []
            allowed_trace_keys = {
                "phase", "sequence", "event_type", "timestamp", "node_id",
                "depth", "elapsed_ms", "details",
            }
            for event_index, raw_event in enumerate(raw_trace):
                if not isinstance(raw_event, Mapping):
                    raise ImprovementPlannerError("Failure trace entries must be objects")
                if not set(raw_event).issubset(allowed_trace_keys):
                    raise ImprovementPlannerError("Failure trace contains unsupported fields")
                sequence = raw_event.get("sequence")
                if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
                    raise ImprovementPlannerError("Failure trace sequence must be a positive integer")
                event_type = _text(raw_event.get("event_type"), "trace event_type", 64)
                event_timestamp = _text(raw_event.get("timestamp"), "trace timestamp", 128)
                try:
                    parsed_event_time = datetime.fromisoformat(event_timestamp)
                    if parsed_event_time.tzinfo is None:
                        raise ValueError("naive timestamp")
                except ValueError:
                    raise ImprovementPlannerError("Failure trace timestamp is invalid")
                details = raw_event.get("details", {})
                if not isinstance(details, Mapping):
                    raise ImprovementPlannerError("Failure trace details must be an object")
                clean_event = {
                    "sequence": sequence,
                    "event_type": event_type,
                    "timestamp": parsed_event_time.isoformat(),
                    "details": dict(details),
                }
                if "phase" in raw_event:
                    clean_event["phase"] = _text(raw_event["phase"], "trace phase", 32)
                for optional_key in ("node_id", "depth", "elapsed_ms"):
                    if optional_key in raw_event:
                        clean_event[optional_key] = raw_event[optional_key]
                _canonical(clean_event)
                clean_trace.append(clean_event)
            signal = FailureSignal(
                signal_id=signal_id,
                task_id=task_id,
                owner_scope=owner_scope,
                objective_summary=_text(raw.get("objective_summary"), "objective_summary", 2048),
                requested_capabilities=capabilities,
                pinned_agent_versions=clean_agents,
                critic_feedback=_text(raw.get("critic_feedback"), "critic_feedback", 8192),
                quality_score=float(quality) if quality is not None else None,
                source_refs=refs,
                execution_trace=tuple(clean_trace),
                created_at=parsed_time.isoformat(),
            )
            if signal.signal_id in planner._signals:
                raise ImprovementPlannerError(f"Duplicate failure signal: {signal.signal_id}")
            planner._signals[signal.signal_id] = signal
        return planner

    def save(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = _canonical(self.to_dict())
        descriptor, temporary = tempfile.mkstemp(
            prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
        )
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        except Exception:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return {
            "ok": True,
            "path": str(destination),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "ImprovementPlanner":
        source = Path(path)
        if source.stat().st_size > 64 * 1024 * 1024:
            raise ImprovementPlannerError("Improvement ledger exceeds 64 MiB")
        try:
            return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ImprovementPlannerError("Improvement ledger is not valid UTF-8 JSON") from exc


__all__ = [
    "FailureSignal",
    "ImprovementPlanner",
    "ImprovementPlannerError",
    "SkillProposal",
]
