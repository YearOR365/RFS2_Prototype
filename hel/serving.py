"""HEL serving generations, request pinning, draining and rollback.

This is a process-local coordination primitive. It provides atomic in-process
activation and leases; durable distributed fencing/CAS is a later deployment
layer and is deliberately not simulated here.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping


_REQUIRED_GATES = (
    "graph_schema",
    "model_contract",
    "agent_versions",
    "held_out_quality",
    "regression",
    "safety",
    "resource_budget",
)
_GENERATION_STATES = frozenset({
    "candidate", "validated", "active", "draining", "retired", "rejected",
})


class ServingError(RuntimeError):
    """Raised when a model generation cannot be safely served or switched."""


def _text(value: Any, name: str, limit: int = 1024) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ServingError(f"{name} must be a non-empty string of at most {limit} characters")
    return value


def _hash(value: Any, name: str) -> str:
    result = str(value).lower()
    if len(result) != 64 or any(ch not in "0123456789abcdef" for ch in result):
        raise ServingError(f"{name} must be a 64-character hexadecimal SHA-256")
    return result


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class ServingGeneration:
    generation_id: str
    family_id: str
    graph_revision: str
    graph_sha256: str
    graph_uri: str
    model_id: str
    model_version: str
    model_contract_sha256: str
    agent_versions: Mapping[str, str]
    route_policy_id: str
    route_policy_sha256: str
    input_modalities: tuple[str, ...]
    output_modalities: tuple[str, ...]
    status: str
    gates: Mapping[str, bool]
    provenance: Mapping[str, Any]
    created_at: str
    activated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "family_id": self.family_id,
            "graph_revision": self.graph_revision,
            "graph_sha256": self.graph_sha256,
            "graph_uri": self.graph_uri,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "model_contract_sha256": self.model_contract_sha256,
            "agent_versions": dict(self.agent_versions),
            "route_policy_id": self.route_policy_id,
            "route_policy_sha256": self.route_policy_sha256,
            "input_modalities": list(self.input_modalities),
            "output_modalities": list(self.output_modalities),
            "status": self.status,
            "gates": dict(self.gates),
            "provenance": dict(self.provenance),
            "created_at": self.created_at,
            "activated_at": self.activated_at,
        }


@dataclass(frozen=True)
class ServingLease:
    lease_token: str
    request_id: str
    owner_scope: str
    generation: ServingGeneration
    expires_at: str


@dataclass
class _Lease:
    token: str
    request_id: str
    owner_scope: str
    generation_id: str
    expires_at: datetime


class HELServingRegistry:
    """Atomic in-process serving generation registry with request leases."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._generations: dict[str, ServingGeneration] = {}
        self._active_generation_id: str | None = None
        self._leases: dict[str, _Lease] = {}

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def register_candidate(
        self,
        *,
        generation_id: str,
        family_id: str,
        graph_revision: str,
        graph_sha256: str,
        graph_uri: str,
        model_id: str,
        model_version: str,
        model_contract_sha256: str,
        agent_versions: Mapping[str, str],
        route_policy_id: str,
        route_policy_sha256: str,
        input_modalities: tuple[str, ...],
        output_modalities: tuple[str, ...],
        provenance: Mapping[str, Any],
    ) -> ServingGeneration:
        generation_id = _text(generation_id, "generation_id", 128)
        family_id = _text(family_id, "family_id", 128)
        graph_revision = _text(graph_revision, "graph_revision", 128)
        graph_uri = _text(graph_uri, "graph_uri", 4096)
        model_id = _text(model_id, "model_id", 256)
        model_version = _text(model_version, "model_version", 128)
        route_policy_id = _text(route_policy_id, "route_policy_id", 256)
        route_policy_sha256 = _hash(route_policy_sha256, "route_policy_sha256")
        graph_sha256 = _hash(graph_sha256, "graph_sha256")
        model_contract_sha256 = _hash(model_contract_sha256, "model_contract_sha256")
        if not input_modalities or not output_modalities:
            raise ServingError("A serving generation must declare input and output modalities")
        if any(not isinstance(item, str) or not item for item in input_modalities + output_modalities):
            raise ServingError("Serving modality names must be non-empty strings")
        clean_agents: dict[str, str] = {}
        for agent_id, version in agent_versions.items():
            clean_agents[_text(agent_id, "agent_id", 128)] = _text(version, "agent_version", 128)
        if not clean_agents:
            raise ServingError("A serving generation must pin at least one active agent version")
        if not provenance:
            raise ServingError("Serving generation provenance must not be empty")
        _canonical(dict(provenance))
        now = self._now().isoformat()
        candidate = ServingGeneration(
            generation_id=generation_id,
            family_id=family_id,
            graph_revision=graph_revision,
            graph_sha256=graph_sha256,
            graph_uri=graph_uri,
            model_id=model_id,
            model_version=model_version,
            model_contract_sha256=model_contract_sha256,
            agent_versions=clean_agents,
            route_policy_id=route_policy_id,
            route_policy_sha256=route_policy_sha256,
            input_modalities=tuple(sorted(set(input_modalities))),
            output_modalities=tuple(sorted(set(output_modalities))),
            status="candidate",
            gates={},
            provenance=dict(provenance),
            created_at=now,
        )
        with self._lock:
            if generation_id in self._generations:
                raise ServingError(f"Generation ID is immutable and already exists: {generation_id}")
            self._generations[generation_id] = candidate
        return candidate

    def record_validation(
        self,
        generation_id: str,
        *,
        evidence_id: str,
        evaluator: str,
        gates: Mapping[str, bool],
        metrics: Mapping[str, Any] | None = None,
    ) -> ServingGeneration:
        evidence_id = _text(evidence_id, "evidence_id", 256)
        evaluator = _text(evaluator, "evaluator", 256)
        if not isinstance(gates, Mapping):
            raise ServingError("gates must be a mapping")
        missing = [gate for gate in _REQUIRED_GATES if gate not in gates]
        if missing:
            raise ServingError("Validation evidence is missing gates: " + ", ".join(missing))
        if any(not isinstance(value, bool) for value in gates.values()):
            raise ServingError("All validation gates must be boolean")
        _canonical(dict(metrics or {}))
        clean_gates = {key: bool(value) for key, value in gates.items()}
        passed = all(clean_gates[gate] for gate in _REQUIRED_GATES)
        with self._lock:
            current = self._generations.get(generation_id)
            if current is None or current.status != "candidate":
                raise ServingError(f"Generation is not an unvalidated candidate: {generation_id}")
            provenance = {
                **dict(current.provenance),
                "serving_validation": {
                    "evidence_id": evidence_id,
                    "evaluator": evaluator,
                    "evaluated_at": self._now().isoformat(),
                    "gates": clean_gates,
                    "metrics": dict(metrics or {}),
                },
            }
            updated = ServingGeneration(
                **{
                    **current.to_dict(),
                    "status": "validated" if passed else "rejected",
                    "gates": clean_gates,
                    "provenance": provenance,
                }
            )
            self._generations[generation_id] = updated
            return updated

    def activate(self, generation_id: str) -> dict[str, Any]:
        with self._lock:
            candidate = self._generations.get(generation_id)
            if candidate is None:
                raise ServingError(f"Unknown generation: {generation_id}")
            if candidate.status != "validated":
                raise ServingError(f"Only validated generations can be activated, got {candidate.status}")
            if not all(candidate.gates.get(gate) is True for gate in _REQUIRED_GATES):
                raise ServingError("Serving generation has incomplete or failing validation gates")
            previous_id = self._active_generation_id
            now = self._now().isoformat()
            if previous_id is not None:
                previous = self._generations[previous_id]
                self._generations[previous_id] = ServingGeneration(
                    **{
                        **previous.to_dict(),
                        "status": "draining",
                    }
                )
            active = ServingGeneration(
                **{
                    **candidate.to_dict(),
                    "status": "active",
                    "activated_at": now,
                }
            )
            self._generations[generation_id] = active
            self._active_generation_id = generation_id
            if previous_id is not None:
                self._retire_drained_locked(previous_id)
            return {
                "ok": True,
                "active_generation_id": generation_id,
                "previous_generation_id": previous_id,
            }

    def acquire(
        self,
        request_id: str,
        owner_scope: str,
        *,
        lease_seconds: int = 300,
    ) -> ServingLease:
        request_id = _text(request_id, "request_id", 256)
        owner_scope = _text(owner_scope, "owner_scope", 256)
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or lease_seconds <= 0:
            raise ServingError("lease_seconds must be a positive integer")
        now = self._now()
        with self._lock:
            generation_id = self._active_generation_id
            if generation_id is None:
                raise ServingError("No active serving generation")
            generation = self._generations[generation_id]
            if generation.status != "active":
                raise ServingError("Active generation registry is inconsistent")
            token = secrets.token_urlsafe(32)
            expiry = now + timedelta(seconds=lease_seconds)
            self._leases[token] = _Lease(
                token=token,
                request_id=request_id,
                owner_scope=owner_scope,
                generation_id=generation_id,
                expires_at=expiry,
            )
            return ServingLease(
                lease_token=token,
                request_id=request_id,
                owner_scope=owner_scope,
                generation=generation,
                expires_at=expiry.isoformat(),
            )

    def renew(
        self,
        lease_token: str,
        *,
        owner_scope: str,
        lease_seconds: int = 300,
    ) -> ServingLease:
        owner_scope = _text(owner_scope, "owner_scope", 256)
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or lease_seconds <= 0:
            raise ServingError("lease_seconds must be a positive integer")
        now = self._now()
        with self._lock:
            lease = self._leases.get(lease_token)
            if lease is None or lease.expires_at <= now:
                self._leases.pop(lease_token, None)
                raise ServingError("Serving lease is missing or expired")
            if lease.owner_scope != owner_scope:
                raise ServingError("Serving lease belongs to another owner scope")
            generation = self._generations.get(lease.generation_id)
            if generation is None or generation.status not in {"active", "draining"}:
                raise ServingError("Pinned serving generation is no longer available")
            expiry = now + timedelta(seconds=lease_seconds)
            lease.expires_at = expiry
            return ServingLease(
                lease_token=lease_token,
                request_id=lease.request_id,
                owner_scope=lease.owner_scope,
                generation=generation,
                expires_at=expiry.isoformat(),
            )

    def resolve_lease(self, lease_token: str, *, owner_scope: str) -> ServingGeneration:
        with self._lock:
            lease = self._leases.get(lease_token)
            if lease is None or lease.expires_at <= self._now():
                self._leases.pop(lease_token, None)
                raise ServingError("Serving lease is missing or expired")
            if lease.owner_scope != owner_scope:
                raise ServingError("Serving lease belongs to another owner scope")
            generation = self._generations.get(lease.generation_id)
            if generation is None or generation.status not in {"active", "draining"}:
                raise ServingError("Pinned serving generation is no longer available")
            return generation

    def release(self, lease_token: str, *, owner_scope: str) -> bool:
        with self._lock:
            lease = self._leases.get(lease_token)
            if lease is None:
                return False
            if lease.owner_scope != owner_scope:
                raise ServingError("Serving lease belongs to another owner scope")
            self._leases.pop(lease_token, None)
            self._retire_drained_locked(lease.generation_id)
            return True

    def rollback(self, generation_id: str) -> dict[str, Any]:
        with self._lock:
            target = self._generations.get(generation_id)
            if target is None:
                raise ServingError(f"Unknown generation: {generation_id}")
            if target.status not in {"draining", "retired"}:
                raise ServingError(
                    "Rollback target must be a previously active generation; "
                    f"got state {target.status}. Use activate() for a validated candidate."
                )
            if not all(target.gates.get(gate) is True for gate in _REQUIRED_GATES):
                raise ServingError("Rollback generation no longer satisfies validation gates")
            current_id = self._active_generation_id
            if current_id == generation_id:
                return {"ok": True, "active_generation_id": generation_id, "changed": False}
            if current_id is not None:
                current = self._generations[current_id]
                self._generations[current_id] = ServingGeneration(
                    **{**current.to_dict(), "status": "draining"}
                )
            restored = ServingGeneration(
                **{
                    **target.to_dict(),
                    "status": "active",
                    "activated_at": self._now().isoformat(),
                }
            )
            self._generations[generation_id] = restored
            self._active_generation_id = generation_id
            if current_id is not None:
                self._retire_drained_locked(current_id)
            return {
                "ok": True,
                "active_generation_id": generation_id,
                "previous_generation_id": current_id,
                "changed": True,
            }

    def _retire_drained_locked(self, generation_id: str) -> None:
        if generation_id == self._active_generation_id:
            return
        if any(lease.generation_id == generation_id and lease.expires_at > self._now() for lease in self._leases.values()):
            return
        generation = self._generations.get(generation_id)
        if generation is not None and generation.status == "draining":
            self._generations[generation_id] = ServingGeneration(
                **{**generation.to_dict(), "status": "retired"}
            )

    def purge_expired_leases(self) -> int:
        now = self._now()
        with self._lock:
            expired = [
                token for token, lease in self._leases.items()
                if lease.expires_at <= now
            ]
            generation_ids = [self._leases[token].generation_id for token in expired]
            for token in expired:
                self._leases.pop(token, None)
            for generation_id in set(generation_ids):
                self._retire_drained_locked(generation_id)
            return len(expired)

    def active_generation(self) -> ServingGeneration | None:
        with self._lock:
            if self._active_generation_id is None:
                return None
            return self._generations[self._active_generation_id]

    def get_generation(self, generation_id: str) -> ServingGeneration:
        with self._lock:
            try:
                return self._generations[generation_id]
            except KeyError as exc:
                raise ServingError(f"Unknown generation: {generation_id}") from exc

    def list_generations(self, *, status: str | None = None) -> list[ServingGeneration]:
        with self._lock:
            items = list(self._generations.values())
        if status is not None:
            if status not in _GENERATION_STATES:
                raise ServingError(f"Unknown generation state: {status}")
            items = [item for item in items if item.status == status]
        return sorted(items, key=lambda item: (item.created_at, item.generation_id))


__all__ = [
    "HELServingRegistry", "ServingError", "ServingGeneration", "ServingLease",
]
