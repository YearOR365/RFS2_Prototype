"""Controlled self-improvement pipeline for creating HEL agent candidates.

Training/evaluation code is supplied by trusted application callbacks. Graph
metadata and candidate artifacts are never imported or executed automatically.
The pipeline records candidates and validation evidence but never publishes
one automatically.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from .agent_registry import AgentCatalog, AgentLifecycleError, AgentVersion


_REQUIRED_GATES = (
    "provenance",
    "schema",
    "held_out_quality",
    "regression",
    "safety",
    "resource_budget",
)
_ALLOWED_PURPOSES = frozenset({"training", "fine_tuning", "evaluation", "validation"})


class LearningPipelineError(RuntimeError):
    """Raised when a skill candidate cannot be safely prepared or evaluated."""


def _text(value: Any, name: str, limit: int = 1024) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise LearningPipelineError(f"{name} must be a non-empty string of at most {limit} characters")
    return value


def _jsonable(value: Any, path: str = "value", depth: int = 0) -> None:
    if depth > 48:
        raise LearningPipelineError(f"{path} exceeds maximum JSON nesting depth")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LearningPipelineError(f"{path} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _jsonable(item, f"{path}[{index}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise LearningPipelineError(f"{path} contains a non-string key")
            _jsonable(item, f"{path}.{key}", depth + 1)
        return
    raise LearningPipelineError(f"{path} contains a non-JSON value")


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
        _text(self.source_id, "source_id", 256)
        _text(self.uri, "source uri", 4096)
        _text(self.license_id, "license_id", 256)
        _text(self.attribution, "attribution", 2048)
        if not self.permitted_purposes or not set(self.permitted_purposes).issubset(_ALLOWED_PURPOSES):
            raise LearningPipelineError(f"Training source {self.source_id} has invalid permitted_purposes")
        if len(self.sha256) != 64 or any(ch not in "0123456789abcdef" for ch in self.sha256.lower()):
            raise LearningPipelineError(f"Training source {self.source_id} has invalid SHA-256")
        if "training" not in self.permitted_purposes and "fine_tuning" not in self.permitted_purposes:
            raise LearningPipelineError(
                f"Training source {self.source_id} is not explicitly permitted for training/fine-tuning"
            )
        if not self.provenance:
            raise LearningPipelineError(f"Training source {self.source_id} is missing provenance")
        _jsonable(dict(self.provenance), f"source[{self.source_id}].provenance")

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
        _text(self.license_id, "evaluation license_id", 256)
        _text(self.attribution, "evaluation attribution", 2048)
        if not self.permitted_purposes or not set(self.permitted_purposes).issubset(_ALLOWED_PURPOSES):
            raise LearningPipelineError(f"Evaluation source {self.source_id} has invalid permitted_purposes")
        if len(self.sha256) != 64 or any(ch not in "0123456789abcdef" for ch in self.sha256.lower()):
            raise LearningPipelineError(f"Evaluation source {self.source_id} has invalid SHA-256")
        if not ({"evaluation", "validation"} & set(self.permitted_purposes)):
            raise LearningPipelineError(
                f"Evaluation source {self.source_id} is not explicitly permitted for evaluation/validation"
            )
        if not self.provenance:
            raise LearningPipelineError(f"Evaluation source {self.source_id} is missing provenance")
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
        for name in ("skill_id", "version", "goal", "trainer_id", "evaluator_id", "executor_id"):
            _text(getattr(self, name), name)
        if not self.capabilities or any(not isinstance(item, str) or not item for item in self.capabilities):
            raise LearningPipelineError("Skill spec must include non-empty capability labels")
        if (
            isinstance(self.min_quality_score, bool)
            or not isinstance(self.min_quality_score, (int, float))
            or not math.isfinite(float(self.min_quality_score))
            or not 0 <= self.min_quality_score <= 1
        ):
            raise LearningPipelineError("min_quality_score must be a finite number between 0 and 1")
        _jsonable(dict(self.training_config), "training_config")
        _jsonable(dict(self.resource_estimates), "resource_estimates")


@dataclass(frozen=True)
class TrainingArtifact:
    artifact_uri: str
    artifact_sha256: str
    training_report: Mapping[str, Any]
    resources: Mapping[str, Any] = field(default_factory=dict)


TrainerCallable = Callable[[SkillTrainingSpec, tuple[TrainingSource, ...]], TrainingArtifact]
EvaluatorCallable = Callable[
    [SkillTrainingSpec, TrainingArtifact, tuple[EvaluationSource, ...]],
    Mapping[str, Any],
]


class LearningPipeline:
    """Trusted callback registry plus a candidate-only agent improvement path."""

    def __init__(self, catalog: AgentCatalog) -> None:
        self.catalog = catalog
        self._lock = threading.RLock()
        self._trainers: dict[str, TrainerCallable] = {}
        self._evaluators: dict[str, EvaluatorCallable] = {}

    def register_trainer(self, trainer_id: str, trainer: TrainerCallable, *, replace: bool = False) -> None:
        trainer_id = _text(trainer_id, "trainer_id", 256)
        if not callable(trainer):
            raise TypeError("trainer must be callable")
        with self._lock:
            if trainer_id in self._trainers and not replace:
                raise LearningPipelineError(f"Trainer already registered: {trainer_id}")
            self._trainers[trainer_id] = trainer

    def register_evaluator(self, evaluator_id: str, evaluator: EvaluatorCallable, *, replace: bool = False) -> None:
        evaluator_id = _text(evaluator_id, "evaluator_id", 256)
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")
        with self._lock:
            if evaluator_id in self._evaluators and not replace:
                raise LearningPipelineError(f"Evaluator already registered: {evaluator_id}")
            self._evaluators[evaluator_id] = evaluator

    def create_candidate(
        self,
        spec: SkillTrainingSpec,
        sources: Iterable[TrainingSource],
        *,
        evaluation_sources: Iterable[EvaluationSource],
        quality_score_hint: float = 0.0,
    ) -> AgentVersion:
        spec.validate()
        clean_sources = tuple(sources)
        if not clean_sources:
            raise LearningPipelineError("At least one training source is required")
        for source in clean_sources:
            source.validate_for_training()
        source_ids = [source.source_id for source in clean_sources]
        if len(set(source_ids)) != len(source_ids):
            raise LearningPipelineError("Training source IDs must be unique")
        clean_evaluation_sources = tuple(evaluation_sources)
        if not clean_evaluation_sources:
            raise LearningPipelineError("At least one independent held-out evaluation source is required")
        for source in clean_evaluation_sources:
            source.validate_for_evaluation()
        evaluation_ids = [source.source_id for source in clean_evaluation_sources]
        if len(set(evaluation_ids)) != len(evaluation_ids):
            raise LearningPipelineError("Evaluation source IDs must be unique")
        overlap = set(source_ids).intersection(evaluation_ids)
        if overlap:
            raise LearningPipelineError(
                "Training and held-out evaluation sources must be disjoint: " + ", ".join(sorted(overlap))
            )
        training_hashes = {source.sha256.lower() for source in clean_sources}
        evaluation_hashes = {source.sha256.lower() for source in clean_evaluation_sources}
        content_overlap = training_hashes.intersection(evaluation_hashes)
        if content_overlap:
            raise LearningPipelineError(
                "Training and held-out evaluation content hashes must be disjoint"
            )
        with self._lock:
            trainer = self._trainers.get(spec.trainer_id)
            evaluator = self._evaluators.get(spec.evaluator_id)
        if trainer is None:
            raise LearningPipelineError(f"No trusted trainer registered: {spec.trainer_id}")
        if evaluator is None:
            raise LearningPipelineError(f"No trusted evaluator registered: {spec.evaluator_id}")

        artifact = trainer(spec, clean_sources)
        if not isinstance(artifact, TrainingArtifact):
            raise LearningPipelineError("Trainer must return a TrainingArtifact")
        _text(artifact.artifact_uri, "artifact_uri", 4096)
        if len(artifact.artifact_sha256) != 64 or any(
            ch not in "0123456789abcdef" for ch in artifact.artifact_sha256.lower()
        ):
            raise LearningPipelineError("Trainer returned an invalid artifact SHA-256")
        _jsonable(dict(artifact.training_report), "training_report")
        _jsonable(dict(artifact.resources), "artifact.resources")

        evaluation = dict(evaluator(spec, artifact, clean_evaluation_sources))
        gates = evaluation.get("gates")
        if not isinstance(gates, Mapping):
            raise LearningPipelineError("Evaluator must return a gates mapping")
        missing = [gate for gate in _REQUIRED_GATES if gate not in gates]
        if missing:
            raise LearningPipelineError("Evaluator omitted gates: " + ", ".join(missing))
        if any(not isinstance(gates[gate], bool) for gate in _REQUIRED_GATES):
            raise LearningPipelineError("Evaluator gate values must be boolean")
        quality_score = evaluation.get("quality_score", quality_score_hint)
        if (
            isinstance(quality_score, bool)
            or not isinstance(quality_score, (int, float))
            or not math.isfinite(float(quality_score))
            or not 0 <= float(quality_score) <= 1
        ):
            raise LearningPipelineError("Evaluator quality_score must be between 0 and 1")
        if float(quality_score) < spec.min_quality_score:
            evaluation["gates"] = {**dict(gates), "held_out_quality": False}
            evaluation["notes"] = (
                str(evaluation.get("notes", "")) +
                f" Quality score {quality_score} is below required {spec.min_quality_score}."
            )

        provenance = {
            "skill_goal": spec.goal,
            "trainer_id": spec.trainer_id,
            "evaluator_id": spec.evaluator_id,
            "training_sources": [source.to_dict() for source in clean_sources],
            "held_out_evaluation_sources": [
                source.to_dict() for source in clean_evaluation_sources
            ],
            "training_config": dict(spec.training_config),
            "resource_estimates": dict(spec.resource_estimates),
            "min_quality_score": float(spec.min_quality_score),
            "parent_agent": (
                {"agent_id": spec.parent_agent_id, "version": spec.parent_agent_version}
                if spec.parent_agent_id else None
            ),
            "training_report": dict(artifact.training_report),
            "created_by_pipeline": "RFS2-LearningPipeline-v1",
        }
        raw_metrics = evaluation.get("metrics", {})
        if not isinstance(raw_metrics, Mapping):
            raise LearningPipelineError("Evaluator metrics must be a mapping")
        if any(not isinstance(value, bool) for value in gates.values()):
            raise LearningPipelineError("Every evaluator gate value must be boolean")
        evidence = {
            "evidence_id": str(evaluation.get("evidence_id") or hashlib.sha256(
                json.dumps({
                    "skill_id": spec.skill_id,
                    "version": spec.version,
                    "artifact_sha256": artifact.artifact_sha256,
                    "training_sources": source_ids,
                    "evaluation_sources": evaluation_ids,
                }, sort_keys=True).encode("utf-8")
            ).hexdigest()),
            "evaluator": spec.evaluator_id,
            "gates": dict(gates),
            "metrics": dict(raw_metrics),
            "notes": str(evaluation.get("notes", "")),
        }
        _jsonable(evidence, "validation evidence")

        # Complete every caller-controlled validation step before inserting
        # the candidate, so malformed evaluator output cannot leave a partial
        # catalog mutation behind.
        candidate = self.catalog.add_candidate(
            spec.skill_id,
            spec.version,
            executor_id=spec.executor_id,
            artifact_uri=artifact.artifact_uri,
            artifact_sha256=artifact.artifact_sha256.lower(),
            capabilities=spec.capabilities,
            provenance=provenance,
            resources={**dict(spec.resource_estimates), **dict(artifact.resources)},
            quality_score=float(quality_score),
        )
        return self.catalog.record_validation(candidate.agent_id, candidate.version, evidence)

    def publish_candidate(self, agent_id: str, version: str) -> dict[str, Any]:
        """Explicit promotion step; never called automatically by create_candidate."""
        candidate = self.catalog.get(agent_id, version)
        if candidate.status != "validated":
            raise LearningPipelineError(
                f"Candidate is not publishable (status={candidate.status}): {agent_id}@{version}"
            )
        return self.catalog.publish(agent_id, version)


__all__ = [
    "LearningPipeline", "LearningPipelineError", "SkillTrainingSpec",
    "EvaluationSource", "TrainingArtifact", "TrainingSource",
]
