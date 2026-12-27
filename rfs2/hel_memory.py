"""Reference-only HEL memory catalog.

The catalog stores provenance-bearing references, not model weights or raw
conversation payloads. Working, episodic, semantic and skill memories remain
separate. Promotion between classes is explicit; nothing updates weights.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


_MEMORY_KINDS = frozenset({"working", "episodic", "semantic", "skill"})
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class MemoryCatalogError(ValueError):
    """Raised when a HEL memory reference violates its metadata contract."""


def _text(value: Any, name: str, limit: int = 1024) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise MemoryCatalogError(f"{name} must be a non-empty string of at most {limit} characters")
    return value


def _jsonable(value: Any, path: str = "value", depth: int = 0) -> None:
    if depth > 48:
        raise MemoryCatalogError(f"{path} exceeds maximum JSON nesting depth")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise MemoryCatalogError(f"{path} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _jsonable(item, f"{path}[{index}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise MemoryCatalogError(f"{path} has a non-string key")
            _jsonable(item, f"{path}.{key}", depth + 1)
        return
    raise MemoryCatalogError(f"{path} contains a non-JSON value")


def _canonical(value: Any) -> bytes:
    _jsonable(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class MemoryRecord:
    record_id: str
    kind: str
    owner_scope: str
    data_ref: dict[str, Any]
    summary: str
    tags: tuple[str, ...]
    source_refs: tuple[dict[str, Any], ...]
    provenance: dict[str, Any]
    confidence: float = 1.0
    created_at: str = ""
    expires_at: str | None = None
    promoted_from: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "kind": self.kind,
            "owner_scope": self.owner_scope,
            "data_ref": self.data_ref,
            "summary": self.summary,
            "tags": list(self.tags),
            "source_refs": list(self.source_refs),
            "provenance": self.provenance,
            "confidence": self.confidence,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "promoted_from": self.promoted_from,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MemoryRecord":
        return cls(
            record_id=str(value["record_id"]),
            kind=str(value["kind"]),
            owner_scope=str(value["owner_scope"]),
            data_ref=dict(value["data_ref"]),
            summary=str(value.get("summary", "")),
            tags=tuple(str(tag) for tag in value.get("tags", [])),
            source_refs=tuple(dict(ref) for ref in value.get("source_refs", [])),
            provenance=dict(value.get("provenance", {})),
            confidence=float(value.get("confidence", 1.0)),
            created_at=str(value.get("created_at", "")),
            expires_at=value.get("expires_at"),
            promoted_from=value.get("promoted_from"),
        )


class HELMemoryCatalog:
    """Thread-safe index of data references with explicit promotion semantics."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[str, MemoryRecord] = {}

    @staticmethod
    def _validate_ref(ref: Mapping[str, Any], name: str) -> dict[str, Any]:
        result = dict(ref)
        for key in ("provider", "uri", "key", "version", "data_kind"):
            _text(result.get(key), f"{name}.{key}")
        if result["data_kind"] not in {"tensor", "artifact", "token", "context", "kv_cache", "state"}:
            raise MemoryCatalogError(f"{name}.data_kind is unsupported")
        if "sha256" in result and not _SHA256_RE.fullmatch(str(result["sha256"])):
            raise MemoryCatalogError(f"{name}.sha256 is invalid")
        _jsonable(result, name)
        return result

    def add(
        self,
        record_id: str,
        *,
        kind: str,
        owner_scope: str,
        data_ref: Mapping[str, Any],
        summary: str,
        tags: Iterable[str],
        source_refs: Iterable[Mapping[str, Any]],
        provenance: Mapping[str, Any],
        confidence: float = 1.0,
        ttl_seconds: int | None = None,
    ) -> MemoryRecord:
        record_id = _text(record_id, "record_id", 128)
        if not _ID_RE.fullmatch(record_id):
            raise MemoryCatalogError("record_id contains unsupported characters")
        if kind not in _MEMORY_KINDS:
            raise MemoryCatalogError(f"Unknown memory kind: {kind}")
        owner_scope = _text(owner_scope, "owner_scope", 256)
        summary = _text(summary, "summary", 8192)
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= float(confidence) <= 1:
            raise MemoryCatalogError("confidence must be between 0 and 1")
        clean_ref = self._validate_ref(data_ref, "data_ref")
        clean_sources = tuple(self._validate_ref(item, "source_ref") for item in source_refs)
        if kind in {"episodic", "semantic", "skill"} and not clean_sources:
            raise MemoryCatalogError(f"{kind} memory requires at least one source reference")
        clean_provenance = dict(provenance)
        if not clean_provenance:
            raise MemoryCatalogError("Memory provenance must not be empty")
        _jsonable(clean_provenance, "provenance")
        clean_tags = tuple(sorted(set(_text(tag, "tag", 128) for tag in tags)))
        if kind == "working" and ttl_seconds is None:
            raise MemoryCatalogError("Working memory requires an explicit TTL")
        if ttl_seconds is not None:
            if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds <= 0:
                raise MemoryCatalogError("ttl_seconds must be a positive integer")
            if kind != "working":
                raise MemoryCatalogError("TTL is currently supported only for working memory")
        now = datetime.now(timezone.utc)
        expires = (now + timedelta(seconds=ttl_seconds)).isoformat() if ttl_seconds is not None else None
        record = MemoryRecord(
            record_id=record_id,
            kind=kind,
            owner_scope=owner_scope,
            data_ref=clean_ref,
            summary=summary,
            tags=clean_tags,
            source_refs=clean_sources,
            provenance=clean_provenance,
            confidence=float(confidence),
            created_at=now.isoformat(),
            expires_at=expires,
        )
        with self._lock:
            if record_id in self._records:
                raise MemoryCatalogError(f"Memory record already exists: {record_id}")
            self._records[record_id] = record
        return record

    @staticmethod
    def _is_expired(record: MemoryRecord, now: datetime | None = None) -> bool:
        if record.expires_at is None:
            return False
        current = now or datetime.now(timezone.utc)
        try:
            expiry = datetime.fromisoformat(record.expires_at)
            if expiry.tzinfo is None:
                return True
        except (TypeError, ValueError):
            return True
        return expiry <= current

    def promote(
        self,
        source_record_id: str,
        target_record_id: str,
        *,
        target_kind: str,
        summary: str | None = None,
        additional_provenance: Mapping[str, Any] | None = None,
    ) -> MemoryRecord:
        if target_kind not in {"episodic", "semantic", "skill"}:
            raise MemoryCatalogError("Working memory can be promoted only to episodic, semantic or skill")
        target_record_id = _text(target_record_id, "target_record_id", 128)
        if not _ID_RE.fullmatch(target_record_id):
            raise MemoryCatalogError("target_record_id contains unsupported characters")
        if summary is not None:
            summary = _text(summary, "summary", 8192)
        clean_additional_provenance = dict(additional_provenance or {})
        _jsonable(clean_additional_provenance, "additional_provenance")
        with self._lock:
            source = self._records.get(source_record_id)
            if source is None or self._is_expired(source):
                raise MemoryCatalogError(f"Working/source memory is missing or expired: {source_record_id}")
            if target_record_id in self._records:
                raise MemoryCatalogError(f"Memory record already exists: {target_record_id}")
            provenance = {
                **clean_additional_provenance,
                **source.provenance,
                "promotion": {
                    "source_record_id": source.record_id,
                    "source_kind": source.kind,
                    "promoted_at": datetime.now(timezone.utc).isoformat(),
                },
            }
            _jsonable(provenance, "promotion_provenance")
            record = MemoryRecord(
                record_id=target_record_id,
                kind=target_kind,
                owner_scope=source.owner_scope,
                data_ref=dict(source.data_ref),
                summary=summary or source.summary,
                tags=source.tags,
                source_refs=source.source_refs or (dict(source.data_ref),),
                provenance=provenance,
                confidence=source.confidence,
                created_at=datetime.now(timezone.utc).isoformat(),
                expires_at=None,
                promoted_from=source.record_id,
            )
            self._records[target_record_id] = record
            return record

    def get(self, record_id: str, *, owner_scope: str | None = None) -> MemoryRecord:
        with self._lock:
            record = self._records.get(record_id)
            if record is None or self._is_expired(record):
                raise MemoryCatalogError(f"Memory record is missing or expired: {record_id}")
            if owner_scope is not None and record.owner_scope != owner_scope:
                raise MemoryCatalogError("Memory record belongs to a different owner scope")
            return record

    def search(
        self,
        *,
        kinds: Iterable[str] | None = None,
        owner_scope: str | None = None,
        tags_all: Iterable[str] = (),
        tags_any: Iterable[str] = (),
        limit: int = 100,
    ) -> list[MemoryRecord]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise MemoryCatalogError("limit must be a positive integer")
        allowed_kinds = set(kinds) if kinds is not None else None
        if allowed_kinds is not None and not allowed_kinds.issubset(_MEMORY_KINDS):
            raise MemoryCatalogError("Unknown memory kind in search")
        required = set(tags_all)
        any_tags = set(tags_any)
        now = datetime.now(timezone.utc)
        with self._lock:
            items = [
                record for record in self._records.values()
                if not self._is_expired(record, now)
                and (allowed_kinds is None or record.kind in allowed_kinds)
                and (owner_scope is None or record.owner_scope == owner_scope)
                and required.issubset(record.tags)
                and (not any_tags or bool(any_tags.intersection(record.tags)))
            ]
        return sorted(items, key=lambda item: (item.kind, -item.confidence, item.created_at), reverse=False)[:limit]

    def delete(self, record_id: str, *, owner_scope: str | None = None) -> bool:
        with self._lock:
            record = self._records.get(record_id)
            if record is None:
                return False
            if owner_scope is not None and record.owner_scope != owner_scope:
                raise MemoryCatalogError("Memory record belongs to a different owner scope")
            self._records.pop(record_id, None)
            return True

    def purge_expired_working(self) -> int:
        now = datetime.now(timezone.utc)
        with self._lock:
            expired = [
                record_id for record_id, record in self._records.items()
                if record.kind == "working" and self._is_expired(record, now)
            ]
            for record_id in expired:
                self._records.pop(record_id, None)
            return len(expired)

    def to_dict(self, *, include_working: bool = False) -> dict[str, Any]:
        with self._lock:
            records = [
                record.to_dict()
                for record in sorted(self._records.values(), key=lambda item: item.record_id)
                if include_working or record.kind != "working"
            ]
        body = {"format": "HEL-MEMORY-CATALOG", "schema_version": 1, "records": records}
        return {
            "catalog": body,
            "sha256": hashlib.sha256(_canonical(body)).hexdigest(),
        }

    @classmethod
    def from_dict(cls, envelope: Mapping[str, Any]) -> "HELMemoryCatalog":
        if not isinstance(envelope, Mapping):
            raise MemoryCatalogError("Invalid memory catalog envelope")
        body = envelope.get("catalog")
        digest = envelope.get("sha256")
        if not isinstance(body, Mapping) or not isinstance(digest, str):
            raise MemoryCatalogError("Invalid memory catalog envelope")
        if hashlib.sha256(_canonical(dict(body))).hexdigest() != digest:
            raise MemoryCatalogError("Memory catalog SHA-256 mismatch")
        schema_version = body.get("schema_version")
        if (
            body.get("format") != "HEL-MEMORY-CATALOG"
            or isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != 1
        ):
            raise MemoryCatalogError("Unsupported memory catalog schema")
        catalog = cls()
        raw_records = body.get("records", [])
        if not isinstance(raw_records, list):
            raise MemoryCatalogError("Memory catalog records must be an array")
        for raw in raw_records:
            if not isinstance(raw, Mapping):
                raise MemoryCatalogError("Memory catalog entries must be objects")
            record = MemoryRecord.from_dict(raw)
            if record.kind not in _MEMORY_KINDS or record.record_id in catalog._records:
                raise MemoryCatalogError("Invalid or duplicate memory record")
            if not _ID_RE.fullmatch(record.record_id):
                raise MemoryCatalogError("Invalid memory record id")
            _text(record.owner_scope, "owner_scope")
            _text(record.summary, "summary")
            catalog._validate_ref(record.data_ref, "data_ref")
            for ref in record.source_refs:
                catalog._validate_ref(ref, "source_ref")
            _jsonable(record.provenance, "provenance")
            if not math_isfinite_score(record.confidence):
                raise MemoryCatalogError("Invalid memory confidence")
            try:
                created = datetime.fromisoformat(record.created_at)
                if created.tzinfo is None:
                    raise ValueError("naive timestamp")
                if record.expires_at is not None:
                    expiry = datetime.fromisoformat(record.expires_at)
                    if expiry.tzinfo is None:
                        raise ValueError("naive expiry")
            except (TypeError, ValueError):
                raise MemoryCatalogError("Invalid memory record timestamp")
            if record.kind == "working" and record.expires_at is None:
                raise MemoryCatalogError("Persisted working memory must have an expiry")
            catalog._records[record.record_id] = record
        return catalog

    def save(self, path: str | os.PathLike[str], *, include_working: bool = False) -> dict[str, Any]:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = _canonical(self.to_dict(include_working=include_working))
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
    def load(cls, path: str | os.PathLike[str]) -> "HELMemoryCatalog":
        source = Path(path)
        if source.stat().st_size > 64 * 1024 * 1024:
            raise MemoryCatalogError("Memory catalog exceeds 64 MiB")
        try:
            return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MemoryCatalogError("Memory catalog is not valid UTF-8 JSON") from exc


def math_isfinite_score(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and value == value
        and value not in (float("inf"), float("-inf"))
        and 0 <= value <= 1
    )


__all__ = ["HELMemoryCatalog", "MemoryCatalogError", "MemoryRecord"]
