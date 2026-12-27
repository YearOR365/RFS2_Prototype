"""Immutable Family Graph revision catalog with validation and publication lifecycle.

The catalog stores each graph revision as a separate sidecar file. Revisions
are immutable; new revisions must reference an existing parent revision in
the same family. Activation is an explicit validated state transition.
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

from .family_graph import FamilyGraph


_REQUIRED_GATES = (
    "graph_schema",
    "data_refs",
    "compute_dag",
    "agent_versions",
    "resource_budget",
    "security",
)
_STATES = frozenset({"candidate", "validated", "published", "deprecated", "rejected"})


class FamilyGraphCatalogError(RuntimeError):
    """Raised when a graph revision cannot be registered or published safely."""


def _text(value: Any, name: str, limit: int = 1024) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise FamilyGraphCatalogError(
            f"{name} must be a non-empty string of at most {limit} characters"
        )
    return value


def _sha256(value: Any, name: str) -> str:
    result = str(value).lower()
    if len(result) != 64 or any(ch not in "0123456789abcdef" for ch in result):
        raise FamilyGraphCatalogError(f"{name} must be a 64-character hexadecimal SHA-256")
    return result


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
        raise FamilyGraphCatalogError("Graph catalog metadata must be canonical JSON") from exc


def _atomic_write(path: Path, payload: bytes) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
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
        "path": str(path),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


@dataclass(frozen=True)
class FamilyGraphRevision:
    family_id: str
    revision: str
    parent_revision: str | None
    uri: str
    sha256: str
    status: str
    gates: Mapping[str, bool]
    provenance: Mapping[str, Any]
    created_at: str
    published_at: str | None = None

    @property
    def key(self) -> str:
        return f"{self.family_id}@{self.revision}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "revision": self.revision,
            "parent_revision": self.parent_revision,
            "uri": self.uri,
            "sha256": self.sha256,
            "status": self.status,
            "gates": dict(self.gates),
            "provenance": dict(self.provenance),
            "created_at": self.created_at,
            "published_at": self.published_at,
        }


class FamilyGraphCatalog:
    """Process-local immutable revision catalog with atomic JSON persistence."""

    def __init__(
        self,
        graph_roots: Iterable[str | os.PathLike[str]],
        *,
        catalog_path: str | os.PathLike[str] | None = None,
    ) -> None:
        roots = tuple(Path(root).expanduser().resolve() for root in graph_roots)
        if not roots:
            raise ValueError("FamilyGraphCatalog requires at least one allowlisted graph root")
        self.graph_roots = roots
        self.catalog_path = (
            Path(catalog_path).expanduser().resolve() if catalog_path is not None else None
        )
        self._lock = threading.RLock()
        self._revisions: dict[tuple[str, str], FamilyGraphRevision] = {}
        self._active: dict[str, str] = {}
        if self.catalog_path is not None and self.catalog_path.is_file():
            self._load_state()

    def _resolve_uri(self, uri: str, *, must_exist: bool = False) -> tuple[Path, str]:
        uri = _text(uri, "graph uri", 4096)
        candidate = Path(uri).expanduser()
        if not candidate.is_absolute():
            candidate = self.graph_roots[0] / candidate
        try:
            resolved = candidate.resolve(strict=must_exist)
        except OSError as exc:
            raise FamilyGraphCatalogError("Graph URI cannot be resolved") from exc
        for root in self.graph_roots:
            try:
                resolved.relative_to(root)
                # The catalog is machine-local state; an absolute canonical
                # path avoids ambiguity when multiple graph_roots are configured.
                return resolved, resolved.as_posix()
            except ValueError:
                continue
        raise FamilyGraphCatalogError("Graph URI resolves outside configured graph_roots")

    def register_revision(
        self,
        graph: FamilyGraph,
        uri: str,
        *,
        provenance: Mapping[str, Any] | None = None,
    ) -> FamilyGraphRevision:
        report = graph.validate()
        if report.get("ok") is not True:
            raise FamilyGraphCatalogError("Family Graph validation did not return ok=True")
        resolved_path, canonical_uri = self._resolve_uri(uri)
        manifest_payload = _canonical(graph.to_dict())
        digest = hashlib.sha256(manifest_payload).hexdigest()
        key = (graph.family_id, graph.revision)
        clean_provenance = dict(provenance or {})
        _canonical(clean_provenance)

        with self._lock:
            existing = self._revisions.get(key)
            if existing is not None:
                if existing.sha256 == digest and existing.uri == canonical_uri:
                    return existing
                raise FamilyGraphCatalogError(
                    f"Family Graph revision is immutable and already registered: {graph.family_id}@{graph.revision}"
                )

            parent_revision = graph.parent_revision
            if parent_revision is not None:
                parent = self._revisions.get((graph.family_id, parent_revision))
                if parent is None:
                    raise FamilyGraphCatalogError(
                        f"Parent graph revision must be registered first: {graph.family_id}@{parent_revision}"
                    )
                self._assert_parent_lineage_acyclic(graph.family_id, parent_revision)

            if resolved_path.exists():
                existing_bytes = resolved_path.read_bytes()
                if hashlib.sha256(existing_bytes).hexdigest() != digest:
                    raise FamilyGraphCatalogError(
                        f"Graph path already contains different immutable content: {canonical_uri}"
                    )
            else:
                resolved_path.parent.mkdir(parents=True, exist_ok=True)
                graph.save(resolved_path)
                saved_digest = hashlib.sha256(resolved_path.read_bytes()).hexdigest()
                if saved_digest != digest:
                    raise FamilyGraphCatalogError("Saved graph bytes do not match canonical graph digest")

            record = FamilyGraphRevision(
                family_id=graph.family_id,
                revision=graph.revision,
                parent_revision=parent_revision,
                uri=canonical_uri,
                sha256=digest,
                status="candidate",
                gates={},
                provenance=clean_provenance,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            self._revisions[key] = record
            self._persist_locked()
            return record

    def _assert_parent_lineage_acyclic(self, family_id: str, parent_revision: str) -> None:
        visited: set[str] = set()
        current: str | None = parent_revision
        while current is not None:
            if current in visited:
                raise FamilyGraphCatalogError("Cycle detected in Family Graph revision lineage")
            visited.add(current)
            parent = self._revisions.get((family_id, current))
            if parent is None:
                raise FamilyGraphCatalogError(
                    f"Missing ancestor graph revision: {family_id}@{current}"
                )
            current = parent.parent_revision

    def record_validation(
        self,
        family_id: str,
        revision: str,
        *,
        evidence_id: str,
        evaluator: str,
        gates: Mapping[str, bool],
        metrics: Mapping[str, Any] | None = None,
        notes: str = "",
    ) -> FamilyGraphRevision:
        family_id = _text(family_id, "family_id", 128)
        revision = _text(revision, "revision", 128)
        evidence_id = _text(evidence_id, "evidence_id", 256)
        evaluator = _text(evaluator, "evaluator", 256)
        if not isinstance(gates, Mapping):
            raise FamilyGraphCatalogError("Validation gates must be a mapping")
        missing = [gate for gate in _REQUIRED_GATES if gate not in gates]
        if missing:
            raise FamilyGraphCatalogError("Missing validation gates: " + ", ".join(missing))
        if any(not isinstance(value, bool) for value in gates.values()):
            raise FamilyGraphCatalogError("Validation gate values must be boolean")
        clean_metrics = dict(metrics or {})
        _canonical(clean_metrics)
        # Re-read the immutable graph file before accepting external evidence.
        self.load_revision(family_id, revision)
        clean_gates = {key: bool(value) for key, value in gates.items()}
        passed = all(clean_gates[gate] for gate in _REQUIRED_GATES)

        with self._lock:
            current = self._revisions.get((family_id, revision))
            if current is None or current.status != "candidate":
                raise FamilyGraphCatalogError(
                    f"Only an unvalidated candidate can receive validation: {family_id}@{revision}"
                )
            provenance = {
                **dict(current.provenance),
                "validation": {
                    "evidence_id": evidence_id,
                    "evaluator": evaluator,
                    "evaluated_at": datetime.now(timezone.utc).isoformat(),
                    "gates": clean_gates,
                    "metrics": clean_metrics,
                    "notes": str(notes),
                },
            }
            updated = FamilyGraphRevision(
                **{
                    **current.to_dict(),
                    "status": "validated" if passed else "rejected",
                    "gates": clean_gates,
                    "provenance": provenance,
                }
            )
            self._revisions[(family_id, revision)] = updated
            self._persist_locked()
            return updated

    def publish(self, family_id: str, revision: str) -> dict[str, Any]:
        family_id = _text(family_id, "family_id", 128)
        revision = _text(revision, "revision", 128)
        key = (family_id, revision)
        self.load_revision(family_id, revision)
        with self._lock:
            candidate = self._revisions.get(key)
            if candidate is None:
                raise FamilyGraphCatalogError(f"Unknown graph revision: {family_id}@{revision}")
            if candidate.status != "validated":
                raise FamilyGraphCatalogError("Only validated graph revisions can be published")
            if not all(candidate.gates.get(gate) is True for gate in _REQUIRED_GATES):
                raise FamilyGraphCatalogError("Graph revision has failing or missing validation gates")
            previous = self._active.get(family_id)
            if previous is not None:
                old_key = (family_id, previous)
                old = self._revisions[old_key]
                self._revisions[old_key] = FamilyGraphRevision(
                    **{**old.to_dict(), "status": "deprecated"}
                )
            published = FamilyGraphRevision(
                **{
                    **candidate.to_dict(),
                    "status": "published",
                    "published_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            self._revisions[key] = published
            self._active[family_id] = revision
            self._persist_locked()
            return {
                "ok": True,
                "family_id": family_id,
                "published_revision": revision,
                "previous_revision": previous,
            }

    def rollback(self, family_id: str, revision: str) -> dict[str, Any]:
        key = (_text(family_id, "family_id", 128), _text(revision, "revision", 128))
        self.load_revision(key[0], key[1])
        with self._lock:
            target = self._revisions.get(key)
            if target is None:
                raise FamilyGraphCatalogError(f"Unknown graph revision: {key[0]}@{key[1]}")
            if target.status not in {"deprecated", "published"}:
                raise FamilyGraphCatalogError("Rollback target must be a previously published graph revision")
            if not all(target.gates.get(gate) is True for gate in _REQUIRED_GATES):
                raise FamilyGraphCatalogError("Rollback target no longer satisfies publication gates")
            previous = self._active.get(key[0])
            if previous == key[1]:
                return {
                    "ok": True,
                    "family_id": key[0],
                    "active_revision": key[1],
                    "changed": False,
                }
            if previous is not None:
                old_key = (key[0], previous)
                old = self._revisions[old_key]
                self._revisions[old_key] = FamilyGraphRevision(
                    **{**old.to_dict(), "status": "deprecated"}
                )
            restored = FamilyGraphRevision(
                **{
                    **target.to_dict(),
                    "status": "published",
                    "published_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            self._revisions[key] = restored
            self._active[key[0]] = key[1]
            self._persist_locked()
            return {
                "ok": True,
                "family_id": key[0],
                "active_revision": key[1],
                "previous_revision": previous,
                "changed": True,
            }

    def load_revision(self, family_id: str, revision: str) -> FamilyGraph:
        key = (_text(family_id, "family_id", 128), _text(revision, "revision", 128))
        with self._lock:
            record = self._revisions.get(key)
            if record is None:
                raise FamilyGraphCatalogError(f"Unknown graph revision: {key[0]}@{key[1]}")
        path, _ = self._resolve_uri(record.uri, must_exist=True)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record.sha256:
            raise FamilyGraphCatalogError("Stored Family Graph revision SHA-256 mismatch")
        try:
            graph = FamilyGraph.load(path)
        except Exception as exc:
            raise FamilyGraphCatalogError(f"Stored Family Graph cannot be loaded: {exc}") from exc
        if graph.family_id != record.family_id or graph.revision != record.revision:
            raise FamilyGraphCatalogError("Stored graph identity differs from catalog record")
        if graph.parent_revision != record.parent_revision:
            raise FamilyGraphCatalogError("Stored graph parent revision differs from catalog record")
        return graph

    def get(self, family_id: str, revision: str) -> FamilyGraphRevision:
        with self._lock:
            try:
                return self._revisions[(family_id, revision)]
            except KeyError as exc:
                raise FamilyGraphCatalogError(f"Unknown graph revision: {family_id}@{revision}") from exc

    def active_revision(self, family_id: str) -> FamilyGraphRevision | None:
        with self._lock:
            revision = self._active.get(family_id)
            return self._revisions.get((family_id, revision)) if revision is not None else None

    def is_runnable(
        self,
        family_id: str,
        revision: str,
        *,
        pinned: bool = False,
    ) -> bool:
        with self._lock:
            record = self._revisions.get((family_id, revision))
            if record is None:
                return False
            if record.status == "published" and self._active.get(family_id) == revision:
                return True
            if not pinned or record.status != "deprecated":
                return False
            return all(record.gates.get(gate) is True for gate in _REQUIRED_GATES)

    def list_revisions(
        self,
        family_id: str | None = None,
        *,
        status: str | None = None,
    ) -> list[FamilyGraphRevision]:
        with self._lock:
            items = list(self._revisions.values())
        if family_id is not None:
            items = [item for item in items if item.family_id == family_id]
        if status is not None:
            if status not in _STATES:
                raise FamilyGraphCatalogError(f"Unknown graph revision state: {status}")
            items = [item for item in items if item.status == status]
        return sorted(items, key=lambda item: (item.family_id, item.created_at, item.revision))

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            body = {
                "format": "RFS2-FAMILY-REVISION-CATALOG",
                "schema_version": 1,
                "revisions": [
                    item.to_dict()
                    for item in sorted(
                        self._revisions.values(),
                        key=lambda item: (item.family_id, item.revision),
                    )
                ],
                "active": dict(sorted(self._active.items())),
            }
        return {
            "catalog": body,
            "sha256": hashlib.sha256(_canonical(body)).hexdigest(),
        }

    def save(self, path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
        destination = (
            Path(path).expanduser().resolve()
            if path is not None
            else self.catalog_path
        )
        if destination is None:
            raise FamilyGraphCatalogError("FamilyGraphCatalog has no catalog path")
        return _atomic_write(destination, _canonical(self.to_dict()))

    def _persist_locked(self) -> None:
        if self.catalog_path is None:
            return
        _atomic_write(self.catalog_path, _canonical(self.to_dict()))

    def _load_state(self) -> None:
        assert self.catalog_path is not None
        if self.catalog_path.stat().st_size > 64 * 1024 * 1024:
            raise FamilyGraphCatalogError("Family Graph catalog exceeds 64 MiB")
        try:
            envelope = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FamilyGraphCatalogError("Family Graph catalog is not valid UTF-8 JSON") from exc
        if not isinstance(envelope, Mapping):
            raise FamilyGraphCatalogError("Invalid Family Graph catalog envelope")
        body = envelope.get("catalog")
        digest = envelope.get("sha256")
        if not isinstance(body, Mapping) or not isinstance(digest, str):
            raise FamilyGraphCatalogError("Invalid Family Graph catalog envelope")
        if hashlib.sha256(_canonical(dict(body))).hexdigest() != digest:
            raise FamilyGraphCatalogError("Family Graph catalog SHA-256 mismatch")
        schema_version = body.get("schema_version")
        if (
            body.get("format") != "RFS2-FAMILY-REVISION-CATALOG"
            or isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != 1
        ):
            raise FamilyGraphCatalogError("Unsupported Family Graph catalog schema")
        raw_revisions = body.get("revisions")
        active = body.get("active")
        if not isinstance(raw_revisions, list) or not isinstance(active, dict):
            raise FamilyGraphCatalogError("Invalid Family Graph catalog revisions/active fields")
        records: dict[tuple[str, str], FamilyGraphRevision] = {}
        for raw in raw_revisions:
            if not isinstance(raw, Mapping):
                raise FamilyGraphCatalogError("Family Graph catalog records must be objects")
            parent_revision = raw.get("parent_revision")
            if parent_revision is not None:
                parent_revision = _text(parent_revision, "parent_revision", 128)
            raw_gates = raw.get("gates", {})
            raw_provenance = raw.get("provenance", {})
            if not isinstance(raw_gates, Mapping) or not isinstance(raw_provenance, Mapping):
                raise FamilyGraphCatalogError("Revision gates/provenance must be objects")
            published_at = raw.get("published_at")
            if published_at is not None:
                published_at = _text(published_at, "published_at", 128)
            record = FamilyGraphRevision(
                family_id=_text(raw.get("family_id"), "family_id", 128),
                revision=_text(raw.get("revision"), "revision", 128),
                parent_revision=parent_revision,
                uri=_text(raw.get("uri"), "uri", 4096),
                sha256=_sha256(raw.get("sha256"), "sha256"),
                status=_text(raw.get("status"), "status", 32),
                gates=dict(raw_gates),
                provenance=dict(raw_provenance),
                created_at=_text(raw.get("created_at"), "created_at", 128),
                published_at=published_at,
            )
            if record.status not in _STATES:
                raise FamilyGraphCatalogError(f"Invalid revision status: {record.status}")
            self._resolve_uri(record.uri)
            try:
                created_at = datetime.fromisoformat(record.created_at)
                if created_at.tzinfo is None:
                    raise ValueError("naive timestamp")
                if record.published_at is not None:
                    published_timestamp = datetime.fromisoformat(record.published_at)
                    if published_timestamp.tzinfo is None:
                        raise ValueError("naive timestamp")
            except ValueError:
                raise FamilyGraphCatalogError(f"Invalid timestamps for {record.key}")
            if any(not isinstance(value, bool) for value in record.gates.values()):
                raise FamilyGraphCatalogError(f"Invalid revision gates: {record.key}")
            _canonical(dict(record.provenance))
            key = (record.family_id, record.revision)
            if key in records:
                raise FamilyGraphCatalogError(f"Duplicate revision catalog entry: {record.key}")
            records[key] = record
        for key, record in records.items():
            if record.parent_revision is not None:
                parent = records.get((record.family_id, record.parent_revision))
                if parent is None:
                    raise FamilyGraphCatalogError(f"Missing parent revision for {record.key}")
            if record.status in {"validated", "published", "deprecated"}:
                if not all(record.gates.get(gate) is True for gate in _REQUIRED_GATES):
                    raise FamilyGraphCatalogError(f"Published lineage record has failing gates: {record.key}")
        clean_active: dict[str, str] = {}
        for family_id, revision in active.items():
            family_id = _text(family_id, "active family_id", 128)
            revision = _text(revision, "active revision", 128)
            record = records.get((family_id, revision))
            if record is None or record.status != "published":
                raise FamilyGraphCatalogError(f"Active revision pointer is invalid: {family_id}@{revision}")
            clean_active[str(family_id)] = str(revision)
        published_by_family: dict[str, list[str]] = {}
        for record in records.values():
            if record.status == "published":
                published_by_family.setdefault(record.family_id, []).append(record.revision)
        for family_id, published_revisions in published_by_family.items():
            if len(published_revisions) != 1:
                raise FamilyGraphCatalogError(
                    f"Family {family_id} must have exactly one published revision"
                )
            if clean_active.get(family_id) != published_revisions[0]:
                raise FamilyGraphCatalogError(
                    f"Published revision has no matching active pointer for family {family_id}"
                )
        for family_id, revision in clean_active.items():
            if published_by_family.get(family_id) != [revision]:
                raise FamilyGraphCatalogError(
                    f"Active pointer is inconsistent with published revisions for family {family_id}"
                )
        self._revisions = records
        self._active = clean_active
        for record in records.values():
            if record.parent_revision is not None:
                self._assert_parent_lineage_acyclic(
                    record.family_id,
                    record.parent_revision,
                )


__all__ = [
    "FamilyGraphCatalog",
    "FamilyGraphCatalogError",
    "FamilyGraphRevision",
]
