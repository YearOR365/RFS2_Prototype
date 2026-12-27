"""HEL serving generations, request pinning, draining and rollback.

Generation metadata can be persisted atomically in a local catalog. Activation
and request leases are coordinated within one process; distributed fencing/CAS
and multi-host lease recovery remain deployment-layer responsibilities.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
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


def _atomic_json_write(path: Path, value: Any) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical(value)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return {
        "ok": True,
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


_SERVING_CATALOG_FORMAT = "HEL-SERVING-GENERATION-CATALOG"
_SERVING_CATALOG_SCHEMA_VERSION = 1
_SERVING_CATALOG_MAX_BYTES = 64 * 1024 * 1024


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
    """Durable generation metadata with process-local atomic request leases."""

    def __init__(self, *, catalog_path: str | os.PathLike[str] | None = None) -> None:
        self.catalog_path = (
            Path(catalog_path).expanduser().resolve() if catalog_path is not None else None
        )
        self._lock = threading.RLock()
        self._generations: dict[str, ServingGeneration] = {}
        self._active_generation_id: str | None = None
        # Leases are deliberately process-local and are never restored after restart.
        self._leases: dict[str, _Lease] = {}
        if self.catalog_path is not None and self.catalog_path.is_file():
            self._load_state()

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            body = {
                "format": _SERVING_CATALOG_FORMAT,
                "schema_version": _SERVING_CATALOG_SCHEMA_VERSION,
                "active_generation_id": self._active_generation_id,
                "generations": [
                    item.to_dict()
                    for item in sorted(
                        self._generations.values(),
                        key=lambda item: (item.created_at, item.generation_id),
                    )
                ],
            }
        return {
            "catalog": body,
            "sha256": hashlib.sha256(_canonical(body)).hexdigest(),
        }

    def _persist_locked(self) -> None:
        if self.catalog_path is not None:
            _atomic_json_write(self.catalog_path, self.to_dict())

    def save(self, path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
        destination = (
            Path(path).expanduser().resolve()
            if path is not None
            else self.catalog_path
        )
        if destination is None:
            raise ServingError("HELServingRegistry has no catalog_path")
        with self._lock:
            return _atomic_json_write(destination, self.to_dict())

    @staticmethod
    def _validate_timestamp(value: Any, name: str, *, optional: bool = False) -> str | None:
        if value is None and optional:
            return None
        timestamp = _text(value, name, 128)
        try:
            parsed = datetime.fromisoformat(timestamp)
            if parsed.tzinfo is None:
                raise ValueError("naive timestamp")
        except (TypeError, ValueError) as exc:
            raise ServingError(f"{name} must be a timezone-aware ISO-8601 timestamp") from exc
        return timestamp

    def _load_state(self) -> None:
        assert self.catalog_path is not None
        if self.catalog_path.stat().st_size > _SERVING_CATALOG_MAX_BYTES:
            raise ServingError("Serving generation catalog exceeds 64 MiB")
        try:
            envelope = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ServingError("Serving generation catalog is not valid UTF-8 JSON") from exc
        if not isinstance(envelope, Mapping):
            raise ServingError("Invalid serving generation catalog envelope")
        body = envelope.get("catalog")
        digest = envelope.get("sha256")
        if not isinstance(body, Mapping) or not isinstance(digest, str):
            raise ServingError("Invalid serving generation catalog envelope")
        if hashlib.sha256(_canonical(dict(body))).hexdigest() != digest:
            raise ServingError("Serving generation catalog SHA-256 mismatch")
        schema_version = body.get("schema_version")
        if (
            body.get("format") != _SERVING_CATALOG_FORMAT
            or isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != _SERVING_CATALOG_SCHEMA_VERSION
        ):
            raise ServingError("Unsupported serving generation catalog schema")
        raw_generations = body.get("generations")
        active_id = body.get("active_generation_id")
        if not isinstance(raw_generations, list):
            raise ServingError("Serving generation catalog generations must be a list")
        if active_id is not None:
            active_id = _text(active_id, "active_generation_id", 128)

        restored: dict[str, ServingGeneration] = {}
        normalized_draining = False
        for raw in raw_generations:
            if not isinstance(raw, Mapping):
                raise ServingError("Serving generation records must be objects")
            generation_id = _text(raw.get("generation_id"), "generation_id", 128)
            if generation_id in restored:
                raise ServingError(f"Duplicate serving generation ID: {generation_id}")
            status = _text(raw.get("status"), "status", 32)
            if status not in _GENERATION_STATES:
                raise ServingError(f"Invalid serving generation state: {status}")
            if status == "draining":
                # No in-flight request leases survive a process restart.
                status = "retired"
                normalized_draining = True

            raw_agents = raw.get("agent_versions")
            raw_gates = raw.get("gates", {})
            raw_provenance = raw.get("provenance")
            raw_inputs = raw.get("input_modalities")
            raw_outputs = raw.get("output_modalities")
            if not isinstance(raw_agents, Mapping) or not raw_agents:
                raise ServingError("Serving generation agent_versions must be a non-empty object")
            if not isinstance(raw_gates, Mapping) or not isinstance(raw_provenance, Mapping):
                raise ServingError("Serving generation gates/provenance must be objects")
            if not isinstance(raw_inputs, list) or not isinstance(raw_outputs, list):
                raise ServingError("Serving generation modalities must be lists")
            if not raw_inputs or not raw_outputs:
                raise ServingError("Serving generation must declare input and output modalities")
            if any(not isinstance(value, bool) for value in raw_gates.values()):
                raise ServingError("Serving validation gates must be boolean")
            clean_agents = {
                _text(agent_id, "agent_id", 128): _text(version, "agent_version", 128)
                for agent_id, version in raw_agents.items()
            }
            inputs = tuple(sorted({
                _text(item, "input_modality", 128) for item in raw_inputs
            }))
            outputs = tuple(sorted({
                _text(item, "output_modality", 128) for item in raw_outputs
            }))
            gates = dict(raw_gates)
            if status in {"validated", "active"} and not all(
                gates.get(gate) is True for gate in _REQUIRED_GATES
            ):
                raise ServingError("Validated/active serving generation has incomplete or failing gates")
            provenance = dict(raw_provenance)
            if not provenance:
                raise ServingError("Serving generation provenance must not be empty")
            _canonical(provenance)
            activated_at = self._validate_timestamp(
                raw.get("activated_at"), "activated_at", optional=True
            )
            if status in {"active", "draining", "retired"} and activated_at is None:
                raise ServingError("Previously activated serving generations must have activated_at")
            generation = ServingGeneration(
                generation_id=generation_id,
                family_id=_text(raw.get("family_id"), "family_id", 128),
                graph_revision=_text(raw.get("graph_revision"), "graph_revision", 128),
                graph_sha256=_hash(raw.get("graph_sha256"), "graph_sha256"),
                graph_uri=_text(raw.get("graph_uri"), "graph_uri", 4096),
                model_id=_text(raw.get("model_id"), "model_id", 256),
                model_version=_text(raw.get("model_version"), "model_version", 128),
                model_contract_sha256=_hash(
                    raw.get("model_contract_sha256"), "model_contract_sha256"
                ),
                agent_versions=clean_agents,
                route_policy_id=_text(raw.get("route_policy_id"), "route_policy_id", 256),
                route_policy_sha256=_hash(
                    raw.get("route_policy_sha256"), "route_policy_sha256"
                ),
                input_modalities=inputs,
                output_modalities=outputs,
                status=status,
                gates=gates,
                provenance=provenance,
                created_at=self._validate_timestamp(raw.get("created_at"), "created_at"),
                activated_at=activated_at,
            )
            restored[generation_id] = generation

        active_generations = [
            item.generation_id for item in restored.values() if item.status == "active"
        ]
        if active_id is None:
            if active_generations:
                raise ServingError("Serving catalog has an active generation without an active pointer")
        elif active_id not in restored or active_generations != [active_id]:
            raise ServingError("Serving active pointer and generation states are inconsistent")

        with self._lock:
            self._generations = restored
            self._active_generation_id = active_id
            self._leases.clear()
            # Do not rewrite the source checkpoint while restoring it. The
            # normalized draining->retired state is committed by HELRuntime's
            # next full checkpoint.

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
            self._persist_locked()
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
            self._persist_locked()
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
            self._persist_locked()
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
            if lease is None:
                raise ServingError("Serving lease is missing or expired")
            if lease.expires_at <= now:
                self._leases.pop(lease_token, None)
                previous = self._generations.get(lease.generation_id)
                self._retire_drained_locked(lease.generation_id)
                current = self._generations.get(lease.generation_id)
                if previous is not None and current is not None and previous.status != current.status:
                    self._persist_locked()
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
            if lease is None:
                raise ServingError("Serving lease is missing or expired")
            if lease.expires_at <= self._now():
                self._leases.pop(lease_token, None)
                previous = self._generations.get(lease.generation_id)
                self._retire_drained_locked(lease.generation_id)
                current = self._generations.get(lease.generation_id)
                if previous is not None and current is not None and previous.status != current.status:
                    self._persist_locked()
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
            previous = self._generations.get(lease.generation_id)
            self._retire_drained_locked(lease.generation_id)
            current = self._generations.get(lease.generation_id)
            if previous is not None and current is not None and previous.status != current.status:
                self._persist_locked()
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
            self._persist_locked()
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
            previous_statuses = {
                generation_id: (
                    self._generations[generation_id].status
                    if generation_id in self._generations else None
                )
                for generation_id in set(generation_ids)
            }
            for token in expired:
                self._leases.pop(token, None)
            for generation_id in set(generation_ids):
                self._retire_drained_locked(generation_id)
            if any(
                generation_id in self._generations
                and self._generations[generation_id].status != previous_statuses[generation_id]
                for generation_id in previous_statuses
            ):
                self._persist_locked()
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
