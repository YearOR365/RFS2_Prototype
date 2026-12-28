"""RFS2-native, evidence-gated HEL self-improvement lifecycle.

Trainer and evaluator callbacks are trusted application code. Candidate metadata,
provenance, independent validation evidence, active pointers and lifecycle
events are committed as immutable HEL graph delta revisions. Model artifacts
must be separate immutable RFS2 archives referenced by URI and SHA-256.

No candidate is published by training or evaluation. Publication and rollback
are explicit operations after all independent gates pass.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping

from hel.legacy_view import RFS2GraphView
from hel.rfs2_graph import RFS2GraphRepository


_REQUIRED_GATES = (
    "provenance",
    "schema",
    "held_out_quality",
    "regression",
    "safety",
    "resource_budget",
)
_ALLOWED_PURPOSES = frozenset({"training", "fine_tuning", "evaluation", "validation"})
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class HELLearningError(RuntimeError):
    """Raised when an RFS2-native HEL candidate cannot safely transition."""


def _text(value: Any, name: str, limit: int = 1024) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise HELLearningError(
            f"{name} must be a non-empty string of at most {limit} characters"
        )
    return value


def _identifier(value: Any, name: str) -> str:
    value = _text(value, name, 128)
    if not _ID_RE.fullmatch(value):
        raise HELLearningError(f"{name} contains unsupported identifier characters")
    return value


def _sha256(value: Any, name: str) -> str:
    value = str(value).lower()
    if not _SHA256_RE.fullmatch(value):
        raise HELLearningError(f"{name} must be a 64-character hexadecimal SHA-256")
    return value


def _jsonable(value: Any, path: str = "value", depth: int = 0) -> None:
    if depth > 48:
        raise HELLearningError(f"{path} exceeds maximum JSON nesting depth")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HELLearningError(f"{path} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _jsonable(item, f"{path}[{index}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise HELLearningError(f"{path} contains a non-string key")
            _jsonable(item, f"{path}.{key}", depth + 1)
        return
    raise HELLearningError(f"{path} contains a non-JSON value: {type(value).__name__}")


def _canonical(value: Any) -> str:
    _jsonable(value)
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _score(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HELLearningError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise HELLearningError(f"{name} must be finite and between 0 and 1")
    return result


def _validate_resource_map(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise HELLearningError(f"{name} must be a mapping")
    result = dict(value)
    _jsonable(result, name)
    for key in ("estimated_memory_bytes", "resident_memory_bytes"):
        if key in result:
            item = result[key]
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise HELLearningError(f"{name}.{key} must be a non-negative integer")
    for key in ("estimated_latency_ms", "cost_units"):
        if key in result:
            item = result[key]
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise HELLearningError(f"{name}.{key} must be numeric")
            if not math.isfinite(float(item)) or float(item) < 0:
                raise HELLearningError(f"{name}.{key} must be finite and non-negative")
    if "reliability_score" in result:
        result["reliability_score"] = _score(result["reliability_score"], f"{name}.reliability_score")
    return result


def _validate_provenance_sources(provenance: Mapping[str, Any]) -> None:
    training = provenance.get("training_sources")
    held_out = provenance.get("held_out_evaluation_sources")
    if not isinstance(training, list) or not training:
        raise HELLearningError("Candidate provenance requires training_sources")
    if not isinstance(held_out, list) or not held_out:
        raise HELLearningError("Candidate provenance requires held_out_evaluation_sources")

    def collect(items: list[Any], label: str, required_purposes: set[str]):
        ids: set[str] = set()
        hashes: set[str] = set()
        for index, raw in enumerate(items):
            if not isinstance(raw, Mapping):
                raise HELLearningError(f"{label}[{index}] must be an object")
            source_id = _text(raw.get("source_id"), f"{label}[{index}].source_id", 256)
            _text(raw.get("uri"), f"{label}[{index}].uri", 4096)
            _text(raw.get("license_id"), f"{label}[{index}].license_id", 256)
            _text(raw.get("attribution"), f"{label}[{index}].attribution", 2048)
            digest = _sha256(raw.get("sha256"), f"{label}[{index}].sha256")
            purposes = raw.get("permitted_purposes")
            if (
                not isinstance(purposes, list)
                or any(not isinstance(item, str) for item in purposes)
                or len(set(purposes)) != len(purposes)
                or not set(purposes).issubset(_ALLOWED_PURPOSES)
                or not required_purposes.intersection(purposes)
            ):
                raise HELLearningError(
                    f"{label}[{index}] has invalid or insufficient permitted purposes"
                )
            source_provenance = raw.get("provenance")
            if not isinstance(source_provenance, Mapping) or not source_provenance:
                raise HELLearningError(f"{label}[{index}] lacks source provenance")
            _jsonable(dict(source_provenance), f"{label}[{index}].provenance")
            if source_id in ids or digest in hashes:
                raise HELLearningError(f"{label} contains duplicate source IDs or content hashes")
            ids.add(source_id)
            hashes.add(digest)
        return ids, hashes

    training_ids, training_hashes = collect(
        training, "training_sources", {"training", "fine_tuning"}
    )
    evaluation_ids, evaluation_hashes = collect(
        held_out, "held_out_evaluation_sources", {"evaluation", "validation"}
    )
    if training_ids.intersection(evaluation_ids) or training_hashes.intersection(evaluation_hashes):
        raise HELLearningError("Training and held-out evaluation sources must be disjoint")
    _text(provenance.get("trainer_id"), "provenance.trainer_id", 256)
    _text(provenance.get("evaluator_id"), "provenance.evaluator_id", 256)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TrainingSource:
    source_id: str
    uri: str
    sha256: str
    license_id: str
    permitted_purposes: frozenset[str]
    attribution: str
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def validate_for_training(self) -> None:
        _text(self.source_id, "training source_id", 256)
        _text(self.uri, "training source uri", 4096)
        _text(self.license_id, "training source license_id", 256)
        _text(self.attribution, "training source attribution", 2048)
        _sha256(self.sha256, "training source SHA-256")
        purposes = set(self.permitted_purposes)
        if not purposes or not purposes.issubset(_ALLOWED_PURPOSES):
            raise HELLearningError(f"Training source {self.source_id} has invalid purposes")
        if not ({"training", "fine_tuning"} & purposes):
            raise HELLearningError(
                f"Training source {self.source_id} is not permitted for training"
            )
        if not isinstance(self.provenance, Mapping) or not self.provenance:
            raise HELLearningError(f"Training source {self.source_id} lacks provenance")
        _jsonable(dict(self.provenance), f"training_source[{self.source_id}].provenance")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "uri": self.uri,
            "sha256": self.sha256.lower(),
            "license_id": self.license_id,
            "permitted_purposes": sorted(self.permitted_purposes),
            "attribution": self.attribution,
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class EvaluationSource:
    source_id: str
    uri: str
    sha256: str
    license_id: str
    permitted_purposes: frozenset[str]
    attribution: str
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def validate_for_evaluation(self) -> None:
        _text(self.source_id, "evaluation source_id", 256)
        _text(self.uri, "evaluation source uri", 4096)
        _text(self.license_id, "evaluation source license_id", 256)
        _text(self.attribution, "evaluation source attribution", 2048)
        _sha256(self.sha256, "evaluation source SHA-256")
        purposes = set(self.permitted_purposes)
        if not purposes or not purposes.issubset(_ALLOWED_PURPOSES):
            raise HELLearningError(f"Evaluation source {self.source_id} has invalid purposes")
        if not ({"evaluation", "validation"} & purposes):
            raise HELLearningError(
                f"Evaluation source {self.source_id} is not permitted for evaluation"
            )
        if not isinstance(self.provenance, Mapping) or not self.provenance:
            raise HELLearningError(f"Evaluation source {self.source_id} lacks provenance")
        _jsonable(dict(self.provenance), f"evaluation_source[{self.source_id}].provenance")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "uri": self.uri,
            "sha256": self.sha256.lower(),
            "license_id": self.license_id,
            "permitted_purposes": sorted(self.permitted_purposes),
            "attribution": self.attribution,
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class SkillTrainingSpec:
    skill_id: str
    version: str
    goal: str
    capabilities: tuple[str, ...]
    trainer_id: str
    evaluator_id: str
    executor_id: str
    training_config: Mapping[str, Any] = field(default_factory=dict)
    resource_estimates: Mapping[str, Any] = field(default_factory=dict)
    min_quality_score: float = 0.0
    parent_agent_id: str | None = None
    parent_agent_version: str | None = None

    def validate(self) -> None:
        for name in (
            "skill_id", "version", "goal", "trainer_id",
            "evaluator_id", "executor_id",
        ):
            _text(getattr(self, name), name)
        _identifier(self.skill_id, "skill_id")
        _identifier(self.version, "version")
        if (
            not isinstance(self.capabilities, (tuple, list))
            or not self.capabilities
            or any(
                not isinstance(item, str) or not item.strip()
                for item in self.capabilities
            )
        ):
            raise HELLearningError("At least one non-empty capability is required")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise HELLearningError("Capability labels must be unique")
        _score(self.min_quality_score, "min_quality_score")
        if not isinstance(self.training_config, Mapping):
            raise HELLearningError("training_config must be a mapping")
        if not isinstance(self.resource_estimates, Mapping):
            raise HELLearningError("resource_estimates must be a mapping")
        _jsonable(dict(self.training_config), "training_config")
        _validate_resource_map(self.resource_estimates, "resource_estimates")
        if self.parent_agent_id is not None:
            _identifier(self.parent_agent_id, "parent_agent_id")
            if self.parent_agent_version is None:
                raise HELLearningError("parent_agent_version is required with parent_agent_id")
            _identifier(self.parent_agent_version, "parent_agent_version")


@dataclass(frozen=True)
class TrainingArtifact:
    artifact_uri: str
    artifact_sha256: str
    training_report: Mapping[str, Any]
    resources: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        uri = _text(self.artifact_uri, "artifact_uri", 4096)
        if not uri.startswith("rfs2://") or not uri[7:].strip():
            raise HELLearningError(
                "Candidate artifacts must be immutable RFS2 archives referenced with rfs2://"
            )
        _sha256(self.artifact_sha256, "artifact SHA-256")
        _jsonable(dict(self.training_report), "training_report")
        _validate_resource_map(self.resources, "artifact.resources")


@dataclass(frozen=True)
class AgentVersion:
    agent_id: str
    version: str
    executor_id: str
    artifact_uri: str
    artifact_sha256: str
    capabilities: tuple[str, ...]
    status: str
    quality_score: float
    resources: dict[str, Any]
    provenance: dict[str, Any]
    validation_evidence: dict[str, Any] | None
    created_at: str
    updated_at: str

    @property
    def key(self) -> str:
        return f"{self.agent_id}@{self.version}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "version": self.version,
            "executor_id": self.executor_id,
            "artifact_uri": self.artifact_uri,
            "artifact_sha256": self.artifact_sha256,
            "capabilities": list(self.capabilities),
            "status": self.status,
            "quality_score": self.quality_score,
            "resources": dict(self.resources),
            "provenance": dict(self.provenance),
            "validation_evidence": self.validation_evidence,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


TrainerCallable = Callable[
    [SkillTrainingSpec, tuple[TrainingSource, ...]],
    TrainingArtifact,
]
EvaluatorCallable = Callable[
    [SkillTrainingSpec, TrainingArtifact, tuple[EvaluationSource, ...]],
    Mapping[str, Any],
]


class RFS2AgentCatalog:
    """Agent-version catalog whose only durable state is typed RFS2 revisions."""

    def __init__(
        self,
        repository: RFS2GraphRepository,
        *,
        actor_id: str = "hel.self-improvement",
    ) -> None:
        self.repository = repository
        self.actor_id = _identifier(actor_id, "actor_id")
        self._lock = threading.RLock()

    @staticmethod
    def _row_to_agent(row: Mapping[str, Any]) -> AgentVersion:
        try:
            capabilities = json.loads(str(row["capabilities_json"]))
            resources = json.loads(str(row["resources_json"]))
            provenance = json.loads(str(row["provenance_json"]))
            raw_evidence = str(row.get("validation_evidence_json") or "")
            evidence = json.loads(raw_evidence) if raw_evidence else None
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise HELLearningError("Stored RFS2 agent version metadata is invalid") from exc
        if (
            not isinstance(capabilities, list)
            or not capabilities
            or any(not isinstance(item, str) or not item.strip() for item in capabilities)
            or len(set(capabilities)) != len(capabilities)
            or not isinstance(resources, dict)
            or not isinstance(provenance, dict)
            or (evidence is not None and not isinstance(evidence, dict))
        ):
            raise HELLearningError("Stored RFS2 agent version has invalid typed metadata")

        agent_id = _identifier(row["agent_id"], "stored agent_id")
        version = _identifier(row["version"], "stored agent version")
        executor_id = _text(row["executor_id"], "stored executor_id", 256)
        artifact_uri = _text(row["artifact_uri"], "stored artifact_uri", 4096)
        if not artifact_uri.startswith("rfs2://") or not artifact_uri[7:].strip():
            raise HELLearningError("Stored candidate artifact URI is not an immutable RFS2 URI")
        artifact_sha256 = _sha256(row["artifact_sha256"], "stored artifact SHA-256")
        status = str(row["status"])
        if status not in {"candidate", "validated", "published", "deprecated", "rejected"}:
            raise HELLearningError(f"Unknown stored agent status: {status!r}")
        quality_score = _score(row["quality_score"], "stored quality_score")
        _validate_resource_map(resources, "stored candidate resources")
        _jsonable(provenance, "stored candidate provenance")
        _validate_provenance_sources(provenance)
        if status == "candidate" and evidence is not None:
            raise HELLearningError("An unvalidated candidate cannot carry validation evidence")
        if status == "rejected" and evidence is None:
            raise HELLearningError("A rejected candidate must retain a rejection audit record")
        if evidence is not None:
            if "evaluated_at" in evidence:
                evaluated_at = _text(
                    evidence["evaluated_at"],
                    "stored evidence evaluated_at",
                    128,
                )
                try:
                    if datetime.fromisoformat(evaluated_at).tzinfo is None:
                        raise ValueError("naive evaluated_at")
                except ValueError as exc:
                    raise HELLearningError(
                        "Stored validation timestamp must be timezone-aware ISO-8601"
                    ) from exc
            elif "gates" in evidence or status in {"validated", "published", "deprecated"}:
                raise HELLearningError("Validation evidence is missing evaluated_at")
            gates = evidence.get("gates")
            if gates is not None:
                if not isinstance(gates, dict) or any(
                    not isinstance(value, bool) for value in gates.values()
                ):
                    raise HELLearningError("Stored validation gate values must be boolean")
            elif status in {"validated", "published", "deprecated"}:
                raise HELLearningError("Stored validated version has no validation gates")
            if status in {"validated", "published", "deprecated"} and (
                not isinstance(gates, dict)
                or any(
                    gate not in gates or gates[gate] is not True
                    for gate in _REQUIRED_GATES
                )
                or not all(gates.values())
            ):
                raise HELLearningError("Stored published/validated version has incomplete or failing gates")
            if "metrics" in evidence and not isinstance(evidence["metrics"], dict):
                raise HELLearningError("Stored validation metrics must be an object")
            if "quality_score" in evidence:
                _score(evidence["quality_score"], "stored validation quality_score")
        elif status in {"validated", "published", "deprecated"}:
            raise HELLearningError("Stored validated version has no validation evidence")

        created_at = _text(row["created_at"], "stored created_at", 128)
        updated_at = _text(row["updated_at"], "stored updated_at", 128)
        try:
            if datetime.fromisoformat(created_at).tzinfo is None:
                raise ValueError("naive created_at")
            if datetime.fromisoformat(updated_at).tzinfo is None:
                raise ValueError("naive updated_at")
        except ValueError as exc:
            raise HELLearningError("Stored agent timestamps must be timezone-aware ISO-8601") from exc

        return AgentVersion(
            agent_id=agent_id,
            version=version,
            executor_id=executor_id,
            artifact_uri=artifact_uri,
            artifact_sha256=artifact_sha256,
            capabilities=tuple(capabilities),
            status=status,
            quality_score=quality_score,
            resources=resources,
            provenance=provenance,
            validation_evidence=evidence,
            created_at=created_at,
            updated_at=updated_at,
        )

    @staticmethod
    def _agent_row(agent: AgentVersion) -> dict[str, Any]:
        return {
            "agent_id": agent.agent_id,
            "version": agent.version,
            "executor_id": agent.executor_id,
            "artifact_uri": agent.artifact_uri,
            "artifact_sha256": agent.artifact_sha256,
            "capabilities_json": _canonical(list(agent.capabilities)),
            "status": agent.status,
            "quality_score": float(agent.quality_score),
            "resources_json": _canonical(agent.resources),
            "provenance_json": _canonical(agent.provenance),
            "validation_evidence_json": (
                "" if agent.validation_evidence is None
                else _canonical(agent.validation_evidence)
            ),
            "created_at": agent.created_at,
            "updated_at": agent.updated_at,
        }

    def _open_view(self) -> tuple[RFS2GraphView, str]:
        revision = self.repository.store.latest_revision()
        return RFS2GraphView(self.repository, revision), revision

    def _commit(
        self,
        *,
        action: str,
        agent: AgentVersion,
        from_status: str,
        to_status: str,
        details: Mapping[str, Any],
        agent_rows: Iterable[Mapping[str, Any]],
        active_rows: Iterable[Mapping[str, Any]] = (),
    ) -> str:
        now = _utc_now()
        details_dict = dict(details)
        _jsonable(details_dict, "lifecycle event details")
        evidence_sha = hashlib.sha256(_canonical(details_dict).encode("utf-8")).hexdigest()
        event_seed = {
            "agent_id": agent.agent_id,
            "version": agent.version,
            "action": action,
            "occurred_at": now,
            "evidence_sha256": evidence_sha,
        }
        event_digest = hashlib.sha256(_canonical(event_seed).encode("utf-8")).hexdigest()
        action_token = re.sub(r"[^A-Za-z0-9.-]+", "-", action).strip("-")
        revision = (
            f"f2.{action_token}."
            f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}."
            f"{event_digest[:12]}"
        )
        event_row = {
            "event_id": revision,
            "agent_id": agent.agent_id,
            "version": agent.version,
            "action": action,
            "from_status": from_status,
            "to_status": to_status,
            "actor_id": self.actor_id,
            "occurred_at": now,
            "evidence_sha256": evidence_sha,
            "details_json": _canonical(details_dict),
        }

        view, parent_revision = self._open_view()
        try:
            progress = dict(view.progress)
            config = dict(view.config)
        finally:
            view.close()

        tables: dict[str, list[dict[str, Any]]] = {
            "agent_versions": [dict(row) for row in agent_rows],
            "agent_active": [dict(row) for row in active_rows],
            "agent_lifecycle_events": [event_row],
        }
        self.repository.commit_delta(
            revision,
            tables,
            parent_revision=parent_revision,
            progress=progress,
            config=config,
        )
        return revision

    def get(self, agent_id: str, version: str) -> AgentVersion:
        agent_id = _identifier(agent_id, "agent_id")
        version = _identifier(version, "version")
        view, _ = self._open_view()
        try:
            row = view.agent_version_row(agent_id, version)
            if row is None:
                raise HELLearningError(f"Unknown RFS2 agent version: {agent_id}@{version}")
            return self._row_to_agent(row)
        finally:
            view.close()

    def versions(self, agent_id: str) -> list[AgentVersion]:
        agent_id = _identifier(agent_id, "agent_id")
        view, _ = self._open_view()
        try:
            return [
                self._row_to_agent(row)
                for row in view.agent_versions_for(agent_id)
            ]
        finally:
            view.close()

    def active_version(self, agent_id: str) -> AgentVersion | None:
        agent_id = _identifier(agent_id, "agent_id")
        view, _ = self._open_view()
        try:
            pointer = view.active_agent_version_row(agent_id)
            if pointer is None:
                return None
            row = view.agent_version_row(agent_id, str(pointer["version"]))
            return None if row is None else self._row_to_agent(row)
        finally:
            view.close()

    def events(
        self,
        agent_id: str,
        *,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        agent_id = _identifier(agent_id, "agent_id")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise HELLearningError("event history limit must be a positive integer")
        view, _ = self._open_view()
        try:
            return view.agent_lifecycle_events(agent_id, limit=limit)
        finally:
            view.close()

    def is_published(self, agent_id: str, version: str) -> bool:
        active = self.active_version(agent_id)
        return bool(active and active.version == version and active.status == "published")

    def is_runnable(self, agent_id: str, version: str, *, pinned: bool = False) -> bool:
        item = self.get(agent_id, version)
        if item.status == "published":
            active = self.active_version(agent_id)
            return active is not None and active.version == version
        if not pinned or item.status != "deprecated" or not item.validation_evidence:
            return False
        gates = item.validation_evidence.get("gates", {})
        return (
            isinstance(gates, dict)
            and all(gates.get(gate) is True for gate in _REQUIRED_GATES)
            and all(gates.values())
        )

    def add_candidate(
        self,
        agent_id: str,
        version: str,
        *,
        executor_id: str,
        artifact_uri: str,
        artifact_sha256: str,
        capabilities: Iterable[str],
        provenance: Mapping[str, Any],
        resources: Mapping[str, Any] | None = None,
        quality_score: float = 0.0,
    ) -> AgentVersion:
        agent_id = _identifier(agent_id, "agent_id")
        version = _identifier(version, "version")
        executor_id = _text(executor_id, "executor_id", 256)
        artifact_uri = _text(artifact_uri, "artifact_uri", 4096)
        if not artifact_uri.startswith("rfs2://") or not artifact_uri[7:].strip():
            raise HELLearningError("Agent artifact_uri must reference an immutable RFS2 artifact")
        artifact_sha256 = _sha256(artifact_sha256, "artifact_sha256")
        if isinstance(capabilities, (str, bytes)):
            raise HELLearningError("capabilities must be a sequence of labels, not a string")
        clean_capabilities = tuple(sorted({
            _text(item, "capability", 128) for item in capabilities
        }))
        if not clean_capabilities:
            raise HELLearningError("At least one capability is required")
        clean_provenance = dict(provenance)
        clean_resources = _validate_resource_map(resources or {}, "candidate resources")
        if not clean_provenance:
            raise HELLearningError("Candidate provenance must not be empty")
        _jsonable(clean_provenance, "candidate provenance")
        _validate_provenance_sources(clean_provenance)
        quality_score = _score(quality_score, "quality_score")

        with self._lock:
            view, _ = self._open_view()
            try:
                if view.agent_version_row(agent_id, version) is not None:
                    raise HELLearningError(
                        f"RFS2 agent version is immutable and already exists: {agent_id}@{version}"
                    )
            finally:
                view.close()

            now = _utc_now()
            candidate = AgentVersion(
                agent_id=agent_id,
                version=version,
                executor_id=executor_id,
                artifact_uri=artifact_uri,
                artifact_sha256=artifact_sha256,
                capabilities=clean_capabilities,
                status="candidate",
                quality_score=quality_score,
                resources=clean_resources,
                provenance=clean_provenance,
                validation_evidence=None,
                created_at=now,
                updated_at=now,
            )
            details = {
                "artifact_uri": artifact_uri,
                "artifact_sha256": artifact_sha256,
                "capabilities": list(clean_capabilities),
                "provenance_sha256": hashlib.sha256(
                    _canonical(clean_provenance).encode("utf-8")
                ).hexdigest(),
            }
            self._commit(
                action="candidate_created",
                agent=candidate,
                from_status="absent",
                to_status="candidate",
                details=details,
                agent_rows=[self._agent_row(candidate)],
            )
            return candidate

    def record_validation(
        self,
        agent_id: str,
        version: str,
        evidence: Mapping[str, Any],
    ) -> AgentVersion:
        agent_id = _identifier(agent_id, "agent_id")
        version = _identifier(version, "version")
        clean = dict(evidence)
        evaluator = _text(clean.get("evaluator"), "evaluator", 256)
        evidence_id = _text(clean.get("evidence_id"), "evidence_id", 256)
        gates = clean.get("gates")
        if not isinstance(gates, Mapping):
            raise HELLearningError("Validation evidence must contain a gates mapping")
        missing = [gate for gate in _REQUIRED_GATES if gate not in gates]
        if missing:
            raise HELLearningError("Validation omitted gates: " + ", ".join(missing))
        if any(not isinstance(value, bool) for value in gates.values()):
            raise HELLearningError("Every validation gate must be boolean")
        metrics = clean.get("metrics", {})
        if not isinstance(metrics, Mapping):
            raise HELLearningError("Validation metrics must be a mapping")
        quality_score = _score(clean.get("quality_score"), "quality_score")
        evaluated_at = _text(
            clean.get("evaluated_at") or _utc_now(),
            "evaluated_at",
            128,
        )
        try:
            if datetime.fromisoformat(evaluated_at).tzinfo is None:
                raise ValueError("naive evaluated_at")
        except ValueError as exc:
            raise HELLearningError(
                "evaluated_at must be a timezone-aware ISO-8601 timestamp"
            ) from exc
        now = _utc_now()

        with self._lock:
            candidate = self.get(agent_id, version)
            if candidate.status != "candidate":
                raise HELLearningError(
                    f"Validation applies only to candidates; current status={candidate.status}"
                )
            _validate_provenance_sources(candidate.provenance)
            if evaluator != str(candidate.provenance.get("evaluator_id")):
                raise HELLearningError("Validation evaluator does not match candidate provenance")
            minimum = candidate.provenance.get("min_quality_score", 0.0)
            minimum = _score(minimum, "provenance.min_quality_score")
            final_gates = dict(gates)
            notes = str(clean.get("notes", ""))
            if quality_score < minimum:
                final_gates["held_out_quality"] = False
                notes += (
                    f" Quality score {quality_score} is below required {minimum}."
                )
            validation = {
                "evidence_id": evidence_id,
                "evaluator": evaluator,
                "evaluated_at": evaluated_at,
                "gates": final_gates,
                "metrics": dict(metrics),
                "quality_score": quality_score,
                "notes": notes,
            }
            _jsonable(validation, "validation evidence")
            passed = (
                all(final_gates.get(gate) is True for gate in _REQUIRED_GATES)
                and all(final_gates.values())
            )
            updated = replace(
                candidate,
                status="validated" if passed else "rejected",
                quality_score=quality_score,
                validation_evidence=validation,
                updated_at=now,
            )
            evidence_sha = hashlib.sha256(
                _canonical(validation).encode("utf-8")
            ).hexdigest()
            self._commit(
                action="candidate_validated" if passed else "candidate_rejected",
                agent=updated,
                from_status="candidate",
                to_status=updated.status,
                details={
                    "evidence_id": evidence_id,
                    "evidence_sha256": evidence_sha,
                    "gates": final_gates,
                    "quality_score": quality_score,
                },
                agent_rows=[self._agent_row(updated)],
            )
            return updated

    def publish(self, agent_id: str, version: str) -> dict[str, Any]:
        agent_id = _identifier(agent_id, "agent_id")
        version = _identifier(version, "version")
        with self._lock:
            candidate = self.get(agent_id, version)
            if candidate.status != "validated" or not candidate.validation_evidence:
                raise HELLearningError("Only validated candidates can be published")
            gates = candidate.validation_evidence.get("gates", {})
            if (
                not all(gates.get(gate) is True for gate in _REQUIRED_GATES)
                or not all(gates.values())
            ):
                raise HELLearningError("Publication gates are incomplete or not passing")
            current = self.active_version(agent_id)
            if current is not None and current.version == version:
                return {
                    "ok": True,
                    "agent_id": agent_id,
                    "published_version": version,
                    "previous_version": version,
                    "changed": False,
                }
            now = _utc_now()
            rows = []
            if current is not None:
                deprecated = replace(
                    current,
                    status="deprecated",
                    updated_at=now,
                )
                rows.append(self._agent_row(deprecated))
            published = replace(
                candidate,
                status="published",
                updated_at=now,
            )
            rows.append(self._agent_row(published))
            self._commit(
                action="candidate_published",
                agent=published,
                from_status=candidate.status,
                to_status="published",
                details={
                    "previous_active_version": (
                        None if current is None else current.version
                    ),
                    "artifact_sha256": published.artifact_sha256,
                },
                agent_rows=rows,
                active_rows=[{
                    "agent_id": agent_id,
                    "version": version,
                    "previous_version": "" if current is None else current.version,
                }],
            )
            return {
                "ok": True,
                "agent_id": agent_id,
                "published_version": version,
                "previous_version": None if current is None else current.version,
                "changed": True,
            }

    def rollback(self, agent_id: str, version: str) -> dict[str, Any]:
        agent_id = _identifier(agent_id, "agent_id")
        version = _identifier(version, "version")
        with self._lock:
            target = self.get(agent_id, version)
            if target.status not in {"deprecated", "published"} or not target.validation_evidence:
                raise HELLearningError("Rollback target must be a previously validated version")
            gates = target.validation_evidence.get("gates", {})
            if (
                not all(gates.get(gate) is True for gate in _REQUIRED_GATES)
                or not all(gates.values())
            ):
                raise HELLearningError("Rollback target no longer satisfies publication gates")
            current = self.active_version(agent_id)
            if current is not None and current.version == version:
                return {
                    "ok": True,
                    "agent_id": agent_id,
                    "active_version": version,
                    "previous_version": version,
                    "changed": False,
                }
            now = _utc_now()
            rows = []
            if current is not None:
                rows.append(self._agent_row(replace(
                    current,
                    status="deprecated",
                    updated_at=now,
                )))
            restored = replace(
                target,
                status="published",
                updated_at=now,
            )
            rows.append(self._agent_row(restored))
            self._commit(
                action="version_rollback",
                agent=restored,
                from_status=target.status,
                to_status="published",
                details={
                    "previous_active_version": None if current is None else current.version,
                    "restored_artifact_sha256": restored.artifact_sha256,
                },
                agent_rows=rows,
                active_rows=[{
                    "agent_id": agent_id,
                    "version": version,
                    "previous_version": "" if current is None else current.version,
                }],
            )
            return {
                "ok": True,
                "agent_id": agent_id,
                "active_version": version,
                "previous_version": None if current is None else current.version,
                "changed": True,
            }

    def reject(self, agent_id: str, version: str, reason: str) -> AgentVersion:
        agent_id = _identifier(agent_id, "agent_id")
        version = _identifier(version, "version")
        reason = _text(reason, "rejection reason", 4096)
        with self._lock:
            candidate = self.get(agent_id, version)
            if candidate.status not in {"candidate", "validated"}:
                raise HELLearningError(f"Cannot reject a version in state {candidate.status}")
            evidence = dict(candidate.validation_evidence or {})
            evidence["rejection_reason"] = reason
            updated = replace(
                candidate,
                status="rejected",
                validation_evidence=evidence,
                updated_at=_utc_now(),
            )
            self._commit(
                action="candidate_rejected",
                agent=updated,
                from_status=candidate.status,
                to_status="rejected",
                details={"reason": reason},
                agent_rows=[self._agent_row(updated)],
            )
            return updated


class RFS2LearningPipeline:
    """Trusted callback orchestration over the RFS2-native agent catalog."""

    def __init__(self, catalog: RFS2AgentCatalog) -> None:
        self.catalog = catalog
        self._lock = threading.RLock()
        self._trainers: dict[str, TrainerCallable] = {}
        self._evaluators: dict[str, EvaluatorCallable] = {}

    def register_trainer(
        self,
        trainer_id: str,
        trainer: TrainerCallable,
        *,
        replace: bool = False,
    ) -> None:
        trainer_id = _text(trainer_id, "trainer_id", 256)
        if not callable(trainer):
            raise TypeError("trainer must be callable")
        with self._lock:
            if trainer_id in self._trainers and not replace:
                raise HELLearningError(f"Trainer already registered: {trainer_id}")
            self._trainers[trainer_id] = trainer

    def register_evaluator(
        self,
        evaluator_id: str,
        evaluator: EvaluatorCallable,
        *,
        replace: bool = False,
    ) -> None:
        evaluator_id = _text(evaluator_id, "evaluator_id", 256)
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")
        with self._lock:
            if evaluator_id in self._evaluators and not replace:
                raise HELLearningError(f"Evaluator already registered: {evaluator_id}")
            self._evaluators[evaluator_id] = evaluator

    def create_candidate(
        self,
        spec: SkillTrainingSpec,
        training_sources: Iterable[TrainingSource],
        *,
        evaluation_sources: Iterable[EvaluationSource],
    ) -> AgentVersion:
        spec.validate()
        train = tuple(training_sources)
        evaluation = tuple(evaluation_sources)
        if not train:
            raise HELLearningError("At least one training source is required")
        if not evaluation:
            raise HELLearningError("At least one independent held-out source is required")
        for source in train:
            source.validate_for_training()
        for source in evaluation:
            source.validate_for_evaluation()
        if spec.trainer_id == spec.evaluator_id:
            raise HELLearningError(
                "Trainer and evaluator must have distinct registered identities"
            )
        if spec.parent_agent_id is not None:
            parent = self.catalog.get(
                spec.parent_agent_id,
                str(spec.parent_agent_version),
            )
            if parent.status != "published" or not self.catalog.is_published(
                parent.agent_id, parent.version
            ):
                raise HELLearningError(
                    "A mutation candidate must reference the parent's active published version"
                )
        train_ids = [source.source_id for source in train]
        evaluation_ids = [source.source_id for source in evaluation]
        if len(set(train_ids)) != len(train_ids):
            raise HELLearningError("Training source IDs must be unique")
        if len(set(evaluation_ids)) != len(evaluation_ids):
            raise HELLearningError("Evaluation source IDs must be unique")
        overlap_ids = set(train_ids).intersection(evaluation_ids)
        overlap_hashes = {
            source.sha256.lower() for source in train
        }.intersection(source.sha256.lower() for source in evaluation)
        if overlap_ids or overlap_hashes:
            raise HELLearningError(
                "Training and held-out evaluation sources/content must be disjoint"
            )

        with self._lock:
            trainer = self._trainers.get(spec.trainer_id)
            evaluator = self._evaluators.get(spec.evaluator_id)
        if trainer is None:
            raise HELLearningError(f"No trusted trainer registered: {spec.trainer_id}")
        if evaluator is None:
            raise HELLearningError(f"No trusted evaluator registered: {spec.evaluator_id}")

        artifact = trainer(spec, train)
        if not isinstance(artifact, TrainingArtifact):
            raise HELLearningError("Trainer must return a TrainingArtifact")
        artifact.validate()
        evaluation_result = dict(evaluator(spec, artifact, evaluation))
        gates = evaluation_result.get("gates")
        if not isinstance(gates, Mapping):
            raise HELLearningError("Evaluator must return a gates mapping")
        missing = [gate for gate in _REQUIRED_GATES if gate not in gates]
        if missing:
            raise HELLearningError("Evaluator omitted gates: " + ", ".join(missing))
        if any(not isinstance(value, bool) for value in gates.values()):
            raise HELLearningError("All evaluator gate values must be boolean")
        quality = _score(evaluation_result.get("quality_score"), "quality_score")
        metrics = evaluation_result.get("metrics", {})
        if not isinstance(metrics, Mapping):
            raise HELLearningError("Evaluator metrics must be a mapping")
        notes = str(evaluation_result.get("notes", ""))
        final_gates = dict(gates)
        if quality < spec.min_quality_score:
            final_gates["held_out_quality"] = False
            notes += (
                f" Quality score {quality} is below required {spec.min_quality_score}."
            )

        provenance = {
            "skill_goal": spec.goal,
            "trainer_id": spec.trainer_id,
            "evaluator_id": spec.evaluator_id,
            "training_sources": [item.to_dict() for item in train],
            "held_out_evaluation_sources": [item.to_dict() for item in evaluation],
            "training_config": dict(spec.training_config),
            "resource_estimates": dict(spec.resource_estimates),
            "min_quality_score": float(spec.min_quality_score),
            "parent_agent": (
                None if spec.parent_agent_id is None else {
                    "agent_id": spec.parent_agent_id,
                    "version": spec.parent_agent_version,
                }
            ),
            "training_report": dict(artifact.training_report),
            "created_by": "RFS2LearningPipeline",
        }
        validation_evidence = {
            "evidence_id": str(evaluation_result.get("evidence_id") or hashlib.sha256(
                _canonical({
                    "skill_id": spec.skill_id,
                    "version": spec.version,
                    "artifact_sha256": artifact.artifact_sha256,
                    "training_sources": train_ids,
                    "evaluation_sources": evaluation_ids,
                }).encode("utf-8")
            ).hexdigest()),
            "evaluator": spec.evaluator_id,
            "evaluated_at": str(evaluation_result.get("evaluated_at") or _utc_now()),
            "gates": final_gates,
            "metrics": dict(metrics),
            "quality_score": quality,
            "notes": notes,
        }
        _jsonable(provenance, "candidate provenance")
        _jsonable(validation_evidence, "validation evidence")

        self.catalog.add_candidate(
            spec.skill_id,
            spec.version,
            executor_id=spec.executor_id,
            artifact_uri=artifact.artifact_uri,
            artifact_sha256=artifact.artifact_sha256,
            capabilities=spec.capabilities,
            provenance=provenance,
            resources={
                **dict(spec.resource_estimates),
                **dict(artifact.resources),
            },
            quality_score=quality,
        )
        return self.catalog.record_validation(
            spec.skill_id,
            spec.version,
            validation_evidence,
        )

    def publish_candidate(self, agent_id: str, version: str) -> dict[str, Any]:
        candidate = self.catalog.get(agent_id, version)
        if candidate.status != "validated":
            raise HELLearningError(
                f"Candidate is not publishable (status={candidate.status})"
            )
        return self.catalog.publish(agent_id, version)


__all__ = [
    "AgentVersion",
    "EvaluationSource",
    "HELLearningError",
    "RFS2AgentCatalog",
    "RFS2LearningPipeline",
    "SkillTrainingSpec",
    "TrainingArtifact",
    "TrainingSource",
]
