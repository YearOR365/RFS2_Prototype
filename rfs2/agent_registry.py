"""Versioned agent catalog and publication lifecycle for RFS2/HEL.

Candidate artifacts are immutable by (agent_id, version). A candidate can
become active only after external validation evidence satisfies every
publication gate. This module does not train agents or execute their code.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_GATES = (
    "provenance",
    "schema",
    "held_out_quality",
    "regression",
    "safety",
    "resource_budget",
)
_STATES = frozenset({"candidate", "validated", "published", "deprecated", "rejected"})


class AgentLifecycleError(ValueError):
    """Raised when an agent version cannot make the requested state transition."""


def _text(value: Any, name: str, limit: int = 1024) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise AgentLifecycleError(f"{name} must be a non-empty string of at most {limit} characters")
    return value


def _score(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise AgentLifecycleError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise AgentLifecycleError(f"{name} must be between 0 and 1")
    return result


def _nonnegative_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise AgentLifecycleError(f"{name} must be non-negative")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise AgentLifecycleError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result < 0:
        raise AgentLifecycleError(f"{name} must be non-negative and finite")
    return result


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _atomic_json_write(path: str | os.PathLike[str], value: Any) -> dict[str, Any]:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical(value)
    descriptor, temporary = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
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
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


@dataclass(frozen=True)
class AgentVersion:
    agent_id: str
    version: str
    executor_id: str
    artifact_uri: str
    artifact_sha256: str
    capabilities: tuple[str, ...]
    status: str = "candidate"
    quality_score: float = 0.0
    resources: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    validation_evidence: dict[str, Any] | None = None
    created_at: str = ""
    updated_at: str = ""

    @property
    def key(self) -> str:
        return f"{self.agent_id}@{self.version}"

    def to_graph_spec(self) -> dict[str, Any]:
        """Return the immutable fields needed to create an agent/expert graph node."""
        return {
            "agent_id": self.agent_id,
            "agent_version": self.version,
            "executor_id": self.executor_id,
            "artifact_sha256": self.artifact_sha256,
            "capabilities": list(self.capabilities),
            "status": self.status,
            "quality_score": self.quality_score,
            "resources": dict(self.resources),
            "artifact_uri": self.artifact_uri,
        }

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
            "resources": self.resources,
            "provenance": self.provenance,
            "validation_evidence": self.validation_evidence,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AgentVersion":
        return cls(
            agent_id=str(value["agent_id"]),
            version=str(value["version"]),
            executor_id=str(value["executor_id"]),
            artifact_uri=str(value["artifact_uri"]),
            artifact_sha256=str(value["artifact_sha256"]),
            capabilities=tuple(str(item) for item in value.get("capabilities", [])),
            status=str(value.get("status", "candidate")),
            quality_score=float(value.get("quality_score", 0.0)),
            resources=dict(value.get("resources", {})),
            provenance=dict(value.get("provenance", {})),
            validation_evidence=(
                dict(value["validation_evidence"])
                if value.get("validation_evidence") is not None else None
            ),
            created_at=str(value.get("created_at", "")),
            updated_at=str(value.get("updated_at", "")),
        )


class AgentCatalog:
    """Thread-safe, in-memory lifecycle catalog with atomic JSON persistence."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._agents: dict[tuple[str, str], AgentVersion] = {}
        self._active: dict[str, str] = {}

    @staticmethod
    def _validate_agent_id(agent_id: str, name: str) -> str:
        agent_id = _text(agent_id, name, 128)
        if not _AGENT_ID_RE.fullmatch(agent_id):
            raise AgentLifecycleError(f"{name} contains unsupported characters")
        return agent_id

    @staticmethod
    def _normalize_resources(resources: Mapping[str, Any] | None) -> dict[str, Any]:
        result = dict(resources or {})
        for key in (
            "estimated_latency_ms",
            "estimated_memory_bytes",
            "resident_memory_bytes",
            "cost_units",
        ):
            if key in result:
                number = _nonnegative_number(result[key], key)
                if key in {"estimated_memory_bytes", "resident_memory_bytes"} and not number.is_integer():
                    raise AgentLifecycleError(f"{key} must be an integer")
                result[key] = (
                    int(number)
                    if key in {"estimated_memory_bytes", "resident_memory_bytes"}
                    else number
                )
        if "reliability_score" in result:
            result["reliability_score"] = _score(result["reliability_score"], "reliability_score")
        if "available" in result and not isinstance(result["available"], bool):
            raise AgentLifecycleError("resources.available must be boolean")
        return result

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
        agent_id = self._validate_agent_id(agent_id, "agent_id")
        version = self._validate_agent_id(version, "version")
        executor_id = _text(executor_id, "executor_id", 256)
        artifact_uri = _text(artifact_uri, "artifact_uri", 4096)
        artifact_sha256 = str(artifact_sha256).lower()
        if not _SHA256_RE.fullmatch(artifact_sha256):
            raise AgentLifecycleError("artifact_sha256 must be a 64-character hexadecimal SHA-256")
        clean_capabilities = tuple(sorted(set(_text(item, "capability", 128) for item in capabilities)))
        clean_provenance = dict(provenance)
        if not clean_provenance:
            raise AgentLifecycleError("Candidate provenance must not be empty")
        clean_resources = self._normalize_resources(resources)
        try:
            _canonical(clean_provenance)
            _canonical(clean_resources)
        except (TypeError, ValueError) as exc:
            raise AgentLifecycleError("Candidate provenance/resources must be JSON serializable") from exc
        now = datetime.now(timezone.utc).isoformat()
        candidate = AgentVersion(
            agent_id=agent_id,
            version=version,
            executor_id=executor_id,
            artifact_uri=artifact_uri,
            artifact_sha256=artifact_sha256,
            capabilities=clean_capabilities,
            status="candidate",
            quality_score=_score(quality_score, "quality_score"),
            resources=clean_resources,
            provenance=clean_provenance,
            validation_evidence=None,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            key = (agent_id, version)
            if key in self._agents:
                raise AgentLifecycleError(f"Agent version is immutable and already exists: {agent_id}@{version}")
            self._agents[key] = candidate
        return candidate

    def record_validation(
        self,
        agent_id: str,
        version: str,
        evidence: Mapping[str, Any],
    ) -> AgentVersion:
        key = (self._validate_agent_id(agent_id, "agent_id"), self._validate_agent_id(version, "version"))
        clean = dict(evidence)
        evaluator = _text(clean.get("evaluator"), "validation evaluator", 256)
        evidence_id = _text(clean.get("evidence_id"), "validation evidence_id", 256)
        gates = clean.get("gates")
        if not isinstance(gates, dict):
            raise AgentLifecycleError("Validation evidence must contain a gates object")
        missing = [gate for gate in _REQUIRED_GATES if gate not in gates]
        if missing:
            raise AgentLifecycleError("Validation evidence is missing gates: " + ", ".join(missing))
        if any(not isinstance(value, bool) for value in gates.values()):
            raise AgentLifecycleError("Every validation gate must have a boolean result")
        metrics = clean.get("metrics", {})
        if not isinstance(metrics, dict):
            raise AgentLifecycleError("Validation metrics must be an object")
        clean_evidence = {
            "evidence_id": evidence_id,
            "evaluator": evaluator,
            "evaluated_at": str(clean.get("evaluated_at") or datetime.now(timezone.utc).isoformat()),
            "gates": {key: bool(value) for key, value in gates.items()},
            "metrics": metrics,
            "notes": str(clean.get("notes", "")),
        }
        try:
            _canonical(clean_evidence)
        except (TypeError, ValueError) as exc:
            raise AgentLifecycleError("Validation evidence must be JSON serializable") from exc
        passed = all(clean_evidence["gates"][gate] for gate in _REQUIRED_GATES)
        with self._lock:
            current = self._agents.get(key)
            if current is None:
                raise AgentLifecycleError(f"Unknown agent version: {agent_id}@{version}")
            if current.status != "candidate":
                raise AgentLifecycleError(f"Validation can only be recorded for candidates, current state={current.status}")
            updated = AgentVersion(
                **{
                    **current.to_dict(),
                    "capabilities": current.capabilities,
                    "validation_evidence": clean_evidence,
                    "status": "validated" if passed else "rejected",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            self._agents[key] = updated
            return updated

    def publish(self, agent_id: str, version: str) -> dict[str, Any]:
        key = (self._validate_agent_id(agent_id, "agent_id"), self._validate_agent_id(version, "version"))
        with self._lock:
            candidate = self._agents.get(key)
            if candidate is None:
                raise AgentLifecycleError(f"Unknown agent version: {agent_id}@{version}")
            if candidate.status != "validated" or not candidate.validation_evidence:
                raise AgentLifecycleError("Only validated agent versions with evidence can be published")
            gates = candidate.validation_evidence.get("gates", {})
            if not all(gates.get(gate) is True for gate in _REQUIRED_GATES):
                raise AgentLifecycleError("Publication gates are incomplete or not passing")
            previous_version = self._active.get(agent_id)
            if previous_version is not None:
                previous_key = (agent_id, previous_version)
                previous = self._agents[previous_key]
                self._agents[previous_key] = AgentVersion(
                    **{
                        **previous.to_dict(),
                        "capabilities": previous.capabilities,
                        "status": "deprecated",
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
            published = AgentVersion(
                **{
                    **candidate.to_dict(),
                    "capabilities": candidate.capabilities,
                    "status": "published",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            self._agents[key] = published
            self._active[agent_id] = version
            return {
                "ok": True,
                "agent_id": agent_id,
                "published_version": version,
                "previous_version": previous_version,
            }

    def rollback(self, agent_id: str, version: str) -> dict[str, Any]:
        """Reactivate a previously validated/deprecated version of an agent."""
        key = (self._validate_agent_id(agent_id, "agent_id"), self._validate_agent_id(version, "version"))
        with self._lock:
            target = self._agents.get(key)
            if target is None:
                raise AgentLifecycleError(f"Unknown agent version: {agent_id}@{version}")
            if target.status not in {"deprecated", "published"} or not target.validation_evidence:
                raise AgentLifecycleError("Rollback target must be a previously validated version")
            gates = target.validation_evidence.get("gates", {})
            if not all(gates.get(gate) is True for gate in _REQUIRED_GATES):
                raise AgentLifecycleError("Rollback target no longer satisfies publication gates")
            old = self._active.get(agent_id)
            if old == version:
                return {"ok": True, "agent_id": agent_id, "active_version": version, "changed": False}
            if old is not None:
                old_key = (agent_id, old)
                current = self._agents[old_key]
                self._agents[old_key] = AgentVersion(
                    **{
                        **current.to_dict(),
                        "capabilities": current.capabilities,
                        "status": "deprecated",
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
            self._agents[key] = AgentVersion(
                **{
                    **target.to_dict(),
                    "capabilities": target.capabilities,
                    "status": "published",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            self._active[agent_id] = version
            return {
                "ok": True,
                "agent_id": agent_id,
                "active_version": version,
                "previous_version": old,
                "changed": True,
            }

    def reject(self, agent_id: str, version: str, reason: str) -> AgentVersion:
        key = (self._validate_agent_id(agent_id, "agent_id"), self._validate_agent_id(version, "version"))
        reason = _text(reason, "reason", 4096)
        with self._lock:
            current = self._agents.get(key)
            if current is None:
                raise AgentLifecycleError(f"Unknown agent version: {agent_id}@{version}")
            if current.status not in {"candidate", "validated"}:
                raise AgentLifecycleError(f"Cannot reject an agent in state {current.status}")
            evidence = dict(current.validation_evidence or {})
            evidence["rejection_reason"] = reason
            rejected = AgentVersion(
                **{
                    **current.to_dict(),
                    "capabilities": current.capabilities,
                    "status": "rejected",
                    "validation_evidence": evidence,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            self._agents[key] = rejected
            return rejected

    def deprecate(self, agent_id: str, version: str) -> AgentVersion:
        key = (self._validate_agent_id(agent_id, "agent_id"), self._validate_agent_id(version, "version"))
        with self._lock:
            current = self._agents.get(key)
            if current is None:
                raise AgentLifecycleError(f"Unknown agent version: {agent_id}@{version}")
            if current.status != "published":
                raise AgentLifecycleError("Only a published version can be deprecated explicitly")
            deprecated = AgentVersion(
                **{
                    **current.to_dict(),
                    "capabilities": current.capabilities,
                    "status": "deprecated",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            self._agents[key] = deprecated
            if self._active.get(agent_id) == version:
                self._active.pop(agent_id, None)
            return deprecated

    def get(self, agent_id: str, version: str) -> AgentVersion:
        key = (self._validate_agent_id(agent_id, "agent_id"), self._validate_agent_id(version, "version"))
        with self._lock:
            try:
                return self._agents[key]
            except KeyError as exc:
                raise AgentLifecycleError(f"Unknown agent version: {agent_id}@{version}") from exc

    def active_version(self, agent_id: str) -> AgentVersion | None:
        with self._lock:
            version = self._active.get(agent_id)
            return self._agents.get((agent_id, version)) if version is not None else None

    def is_published(self, agent_id: str, version: str) -> bool:
        with self._lock:
            item = self._agents.get((agent_id, version))
            return bool(
                item is not None and item.status == "published"
                and self._active.get(agent_id) == version
            )

    def is_runnable(self, agent_id: str, version: str, *, pinned: bool = False) -> bool:
        """Check active publication, or a retained validated version pinned by a serving generation."""
        with self._lock:
            item = self._agents.get((agent_id, version))
            if item is None:
                return False
            if item.status == "published" and self._active.get(agent_id) == version:
                return True
            if not pinned or item.status != "deprecated" or not item.validation_evidence:
                return False
            gates = item.validation_evidence.get("gates", {})
            return all(gates.get(gate) is True for gate in _REQUIRED_GATES)

    def list_agents(self, *, status: str | None = None) -> list[AgentVersion]:
        with self._lock:
            items = list(self._agents.values())
        if status is not None:
            if status not in _STATES:
                raise AgentLifecycleError(f"Unknown agent state: {status}")
            items = [item for item in items if item.status == status]
        return sorted(items, key=lambda item: (item.agent_id, item.version))

    def list_published(self) -> list[AgentVersion]:
        with self._lock:
            return [
                self._agents[(agent_id, version)]
                for agent_id, version in sorted(self._active.items())
                if (agent_id, version) in self._agents
                and self._agents[(agent_id, version)].status == "published"
            ]

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            body = {
                "format": "RFS2-AGENT-CATALOG",
                "schema_version": 1,
                "agents": [
                    item.to_dict()
                    for item in sorted(self._agents.values(), key=lambda item: (item.agent_id, item.version))
                ],
                "active": dict(sorted(self._active.items())),
            }
        return {
            "catalog": body,
            "sha256": hashlib.sha256(_canonical(body)).hexdigest(),
        }

    @classmethod
    def from_dict(cls, envelope: Mapping[str, Any]) -> "AgentCatalog":
        if not isinstance(envelope, Mapping):
            raise AgentLifecycleError("Invalid agent catalog envelope")
        body = envelope.get("catalog")
        digest = envelope.get("sha256")
        if not isinstance(body, Mapping) or not isinstance(digest, str):
            raise AgentLifecycleError("Invalid agent catalog envelope")
        actual = hashlib.sha256(_canonical(dict(body))).hexdigest()
        if actual != digest:
            raise AgentLifecycleError("Agent catalog SHA-256 mismatch")
        schema_version = body.get("schema_version")
        if (
            body.get("format") != "RFS2-AGENT-CATALOG"
            or isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != 1
        ):
            raise AgentLifecycleError("Unsupported agent catalog schema")
        catalog = cls()
        raw_agents = body.get("agents", [])
        if not isinstance(raw_agents, list):
            raise AgentLifecycleError("Agent catalog agents must be an array")
        for raw in raw_agents:
            if not isinstance(raw, Mapping):
                raise AgentLifecycleError("Agent catalog entries must be objects")
            item = AgentVersion.from_dict(raw)
            catalog._validate_loaded_agent(item)
            key = (item.agent_id, item.version)
            if key in catalog._agents:
                raise AgentLifecycleError(f"Duplicate agent entry: {item.key}")
            catalog._agents[key] = item
        active = body.get("active", {})
        if not isinstance(active, dict):
            raise AgentLifecycleError("Agent catalog active map must be an object")
        for agent_id, version in active.items():
            item = catalog._agents.get((agent_id, version))
            if item is None or item.status != "published":
                raise AgentLifecycleError(f"Active pointer is invalid: {agent_id}@{version}")
            catalog._active[agent_id] = version
        for item in catalog._agents.values():
            if item.status == "published" and catalog._active.get(item.agent_id) != item.version:
                raise AgentLifecycleError(f"Published agent is not the active version: {item.key}")
        return catalog

    @staticmethod
    def _validate_loaded_agent(item: AgentVersion) -> None:
        if not _AGENT_ID_RE.fullmatch(item.agent_id) or not _AGENT_ID_RE.fullmatch(item.version):
            raise AgentLifecycleError("Invalid agent identity in catalog")
        _text(item.executor_id, "executor_id")
        _text(item.artifact_uri, "artifact_uri")
        if not _SHA256_RE.fullmatch(item.artifact_sha256):
            raise AgentLifecycleError(f"Invalid artifact hash for {item.key}")
        if item.status not in _STATES:
            raise AgentLifecycleError(f"Invalid lifecycle state for {item.key}")
        _score(item.quality_score, "quality_score")
        for capability in item.capabilities:
            _text(capability, "capability", 128)
        try:
            _canonical(item.resources)
            _canonical(item.provenance)
        except (TypeError, ValueError) as exc:
            raise AgentLifecycleError(f"Non-JSON metadata for {item.key}") from exc
        if item.validation_evidence is not None:
            if not isinstance(item.validation_evidence, dict):
                raise AgentLifecycleError(f"Invalid validation evidence object for {item.key}")
            gates = item.validation_evidence.get("gates", {})
            if not isinstance(gates, dict) or any(not isinstance(value, bool) for value in gates.values()):
                raise AgentLifecycleError(f"Invalid validation gates for {item.key}")
            missing = [gate for gate in _REQUIRED_GATES if gate not in gates]
            if item.status in {"validated", "published", "deprecated"} and missing:
                raise AgentLifecycleError(f"Missing publication gates for {item.key}")
            try:
                _canonical(item.validation_evidence)
            except (TypeError, ValueError) as exc:
                raise AgentLifecycleError(f"Invalid validation metadata for {item.key}") from exc
        if item.status in {"validated", "published", "deprecated"}:
            if not isinstance(item.validation_evidence, dict):
                raise AgentLifecycleError(f"Missing validation evidence for {item.key}")
            gates = item.validation_evidence.get("gates", {})
            if not all(gates.get(gate) is True for gate in _REQUIRED_GATES):
                raise AgentLifecycleError(f"Agent lifecycle state has failing publication gates: {item.key}")

    def save(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        return _atomic_json_write(path, self.to_dict())

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "AgentCatalog":
        source = Path(path)
        if source.stat().st_size > 32 * 1024 * 1024:
            raise AgentLifecycleError("Agent catalog exceeds 32 MiB")
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AgentLifecycleError("Agent catalog is not valid UTF-8 JSON") from exc
        return cls.from_dict(payload)


__all__ = ["AgentCatalog", "AgentLifecycleError", "AgentVersion"]
