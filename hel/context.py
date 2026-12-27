"""Token-aware context segment catalog and bounded context packing for HEL."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


class ContextError(ValueError):
    """Raised when a context segment or context pack violates its contract."""


def _text(value: Any, name: str, limit: int = 1024) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ContextError(f"{name} must be a non-empty string of at most {limit} characters")
    return value


def _hash(value: Any, name: str) -> str:
    result = str(value).lower()
    if len(result) != 64 or any(ch not in "0123456789abcdef" for ch in result):
        raise ContextError(f"{name} must be a 64-character hexadecimal SHA-256")
    return result


def _jsonable(value: Any, path: str = "value", depth: int = 0) -> None:
    if depth > 32:
        raise ContextError(f"{path} exceeds maximum JSON nesting depth")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContextError(f"{path} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _jsonable(item, f"{path}[{index}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContextError(f"{path} contains a non-string key")
            _jsonable(item, f"{path}.{key}", depth + 1)
        return
    raise ContextError(f"{path} contains a non-JSON value")


@dataclass(frozen=True)
class ContextSegment:
    segment_id: str
    owner_scope: str
    source_id: str
    segment_kind: str
    data_ref: Mapping[str, Any]
    tokenizer_id: str
    tokenizer_version: str
    token_start: int
    token_count: int
    content_sha256: str
    summary: str
    tags: tuple[str, ...]
    priority: float
    created_at: str
    provenance: Mapping[str, Any]
    derived_from: tuple[str, ...] = ()

    @property
    def token_stop(self) -> int:
        return self.token_start + self.token_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "owner_scope": self.owner_scope,
            "source_id": self.source_id,
            "segment_kind": self.segment_kind,
            "data_ref": dict(self.data_ref),
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_version": self.tokenizer_version,
            "token_start": self.token_start,
            "token_count": self.token_count,
            "token_stop": self.token_stop,
            "content_sha256": self.content_sha256,
            "summary": self.summary,
            "tags": list(self.tags),
            "priority": self.priority,
            "created_at": self.created_at,
            "provenance": dict(self.provenance),
            "derived_from": list(self.derived_from),
        }


@dataclass(frozen=True)
class ContextPack:
    owner_scope: str
    tokenizer_id: str
    tokenizer_version: str
    token_budget: int
    token_count: int
    segments: tuple[ContextSegment, ...]
    omitted_segment_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner_scope": self.owner_scope,
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_version": self.tokenizer_version,
            "token_budget": self.token_budget,
            "token_count": self.token_count,
            "segments": [item.to_dict() for item in self.segments],
            "omitted_segment_ids": list(self.omitted_segment_ids),
        }


class ContextCatalog:
    """Owner-scoped index of immutable context segments and derived summaries."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._segments: dict[str, ContextSegment] = {}

    @staticmethod
    def _validate_data_ref(ref: Mapping[str, Any]) -> dict[str, Any]:
        clean = dict(ref)
        for key in ("provider", "uri", "key", "version", "data_kind"):
            _text(clean.get(key), f"data_ref.{key}", 4096)
        if clean["data_kind"] not in {"token", "context", "artifact", "state"}:
            raise ContextError("Context data_ref must point to token/context/artifact/state data")
        if "sha256" in clean:
            _hash(clean["sha256"], "data_ref.sha256")
        _jsonable(clean, "data_ref")
        return clean

    def add(
        self,
        segment_id: str,
        *,
        owner_scope: str,
        source_id: str,
        segment_kind: str,
        data_ref: Mapping[str, Any],
        tokenizer_id: str,
        tokenizer_version: str,
        token_start: int,
        token_count: int,
        content_sha256: str,
        summary: str,
        tags: Iterable[str],
        priority: float = 0.5,
        provenance: Mapping[str, Any],
        derived_from: Iterable[str] = (),
        created_at: str | None = None,
    ) -> ContextSegment:
        segment_id = _text(segment_id, "segment_id", 128)
        owner_scope = _text(owner_scope, "owner_scope", 256)
        source_id = _text(source_id, "source_id", 512)
        segment_kind = _text(segment_kind, "segment_kind", 64)
        tokenizer_id = _text(tokenizer_id, "tokenizer_id", 256)
        tokenizer_version = _text(tokenizer_version, "tokenizer_version", 128)
        summary = _text(summary, "summary", 8192)
        content_sha256 = _hash(content_sha256, "content_sha256")
        for value, name in ((token_start, "token_start"), (token_count, "token_count")):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ContextError(f"{name} must be a non-negative integer")
        if isinstance(priority, bool) or not isinstance(priority, (int, float)) or not math.isfinite(float(priority)) or not 0 <= priority <= 1:
            raise ContextError("priority must be between 0 and 1")
        clean_ref = self._validate_data_ref(data_ref)
        clean_provenance = dict(provenance)
        if not clean_provenance:
            raise ContextError("Context provenance must not be empty")
        _jsonable(clean_provenance, "provenance")
        clean_tags = tuple(sorted(set(_text(tag, "tag", 128) for tag in tags)))
        parents = tuple(sorted(set(_text(item, "derived_from id", 128) for item in derived_from)))
        timestamp = created_at or datetime.now(timezone.utc).isoformat()
        try:
            parsed_timestamp = datetime.fromisoformat(timestamp)
            if parsed_timestamp.tzinfo is None:
                raise ValueError("naive timestamp")
        except (TypeError, ValueError):
            raise ContextError("created_at must be an offset-aware ISO-8601 timestamp")
        segment = ContextSegment(
            segment_id=segment_id,
            owner_scope=owner_scope,
            source_id=source_id,
            segment_kind=segment_kind,
            data_ref=clean_ref,
            tokenizer_id=tokenizer_id,
            tokenizer_version=tokenizer_version,
            token_start=token_start,
            token_count=token_count,
            content_sha256=content_sha256,
            summary=summary,
            tags=clean_tags,
            priority=float(priority),
            created_at=parsed_timestamp.isoformat(),
            provenance=clean_provenance,
            derived_from=parents,
        )
        with self._lock:
            if segment_id in self._segments:
                raise ContextError(f"Context segment ID already exists: {segment_id}")
            missing = [
                parent for parent in parents
                if parent not in self._segments
                or self._segments[parent].owner_scope != owner_scope
            ]
            if missing:
                raise ContextError("Context derivation references missing/foreign segments: " + ", ".join(missing))
            for parent_id in parents:
                parent = self._segments[parent_id]
                if (
                    parent.source_id != source_id
                    or parent.tokenizer_id != tokenizer_id
                    or parent.tokenizer_version != tokenizer_version
                ):
                    raise ContextError(
                        "Derived context segments must preserve source and tokenizer identity"
                    )
            self._segments[segment_id] = segment
        return segment

    def get(self, segment_id: str, *, owner_scope: str) -> ContextSegment:
        with self._lock:
            segment = self._segments.get(segment_id)
            if segment is None or segment.owner_scope != owner_scope:
                raise ContextError(f"Context segment is missing or belongs to another scope: {segment_id}")
            return segment

    def pack(
        self,
        *,
        owner_scope: str,
        tokenizer_id: str,
        tokenizer_version: str,
        token_budget: int,
        required_segment_ids: Iterable[str] = (),
        tags_all: Iterable[str] = (),
        tags_any: Iterable[str] = (),
        limit: int = 256,
    ) -> ContextPack:
        owner_scope = _text(owner_scope, "owner_scope", 256)
        tokenizer_id = _text(tokenizer_id, "tokenizer_id", 256)
        tokenizer_version = _text(tokenizer_version, "tokenizer_version", 128)
        for value, name in ((token_budget, "token_budget"), (limit, "limit")):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ContextError(f"{name} must be a positive integer")
        required = tuple(dict.fromkeys(_text(item, "required segment id", 128) for item in required_segment_ids))
        all_tags = {_text(item, "tags_all value", 128) for item in tags_all}
        any_tags = {_text(item, "tags_any value", 128) for item in tags_any}
        with self._lock:
            scoped = [
                item for item in self._segments.values()
                if item.owner_scope == owner_scope
                and item.tokenizer_id == tokenizer_id
                and item.tokenizer_version == tokenizer_version
            ]
            by_id = {item.segment_id: item for item in scoped}
            missing = [item for item in required if item not in by_id]
            if missing:
                raise ContextError("Required context segments are unavailable: " + ", ".join(missing))
            required_segments = [by_id[item] for item in required]
            for index, left in enumerate(required_segments):
                for right in required_segments[index + 1:]:
                    if (
                        left.source_id == right.source_id
                        and max(left.token_start, right.token_start) < min(left.token_stop, right.token_stop)
                    ):
                        raise ContextError(
                            "Required context segments overlap in source token offsets: "
                            f"{left.segment_id} / {right.segment_id}"
                        )
            optional_scoped = [
                item for item in scoped
                if all_tags.issubset(item.tags)
                and (not any_tags or bool(any_tags.intersection(item.tags)))
            ]
            required_tokens = sum(item.token_count for item in required_segments)
            if required_tokens > token_budget:
                raise ContextError("Required context segments exceed the token budget")
            if len(required_segments) > limit:
                raise ContextError("Required context segments exceed the segment-count limit")
            required_ids = set(required)
            optional = [item for item in optional_scoped if item.segment_id not in required_ids]
            optional.sort(key=lambda item: (item.created_at, item.segment_id), reverse=True)
            optional.sort(key=lambda item: item.priority, reverse=True)
            selected = list(required_segments)
            selected_ids = {item.segment_id for item in selected}
            blocked_parent_ids: set[str] = set()

            def ancestors(segment: ContextSegment) -> set[str]:
                found: set[str] = set()
                pending = list(segment.derived_from)
                while pending:
                    parent_id = pending.pop()
                    if parent_id in found:
                        continue
                    found.add(parent_id)
                    parent = self._segments.get(parent_id)
                    if parent is not None:
                        pending.extend(parent.derived_from)
                return found

            for chosen in selected:
                blocked_parent_ids.update(ancestors(chosen))
            remaining = token_budget - required_tokens
            for item in optional:
                if len(selected) >= limit:
                    break
                if item.segment_id in blocked_parent_ids:
                    continue
                if item.derived_from and selected_ids.intersection(ancestors(item)):
                    continue
                overlaps_selected = any(
                    selected_item.source_id == item.source_id
                    and max(selected_item.token_start, item.token_start)
                    < min(selected_item.token_stop, item.token_stop)
                    for selected_item in selected
                )
                if overlaps_selected:
                    continue
                if item.token_count <= remaining:
                    selected.append(item)
                    selected_ids.add(item.segment_id)
                    blocked_parent_ids.update(ancestors(item))
                    remaining -= item.token_count
            selected.sort(key=lambda item: (item.source_id, item.token_start, item.created_at, item.segment_id))
            selected_ids = {item.segment_id for item in selected}
            omitted = tuple(sorted(item.segment_id for item in scoped if item.segment_id not in selected_ids))
            return ContextPack(
                owner_scope=owner_scope,
                tokenizer_id=tokenizer_id,
                tokenizer_version=tokenizer_version,
                token_budget=token_budget,
                token_count=sum(item.token_count for item in selected),
                segments=tuple(selected),
                omitted_segment_ids=omitted,
            )

    def compact(
        self,
        source_segment_ids: Iterable[str],
        *,
        new_segment_id: str,
        source_id: str,
        data_ref: Mapping[str, Any],
        content_sha256: str,
        summary: str,
        token_start: int,
        token_count: int,
        priority: float = 0.8,
        provenance: Mapping[str, Any],
    ) -> ContextSegment:
        source_ids = tuple(dict.fromkeys(_text(item, "source segment id", 128) for item in source_segment_ids))
        if not source_ids:
            raise ContextError("Context compaction requires at least one source segment")
        with self._lock:
            first_stored = self._segments.get(source_ids[0])
            if first_stored is None:
                raise ContextError(f"Unknown context segment: {source_ids[0]}")
            first_owner_scope = first_stored.owner_scope
        first = self.get(source_ids[0], owner_scope=first_owner_scope)
        source_id = _text(source_id, "source_id", 512)
        if source_id != first.source_id:
            raise ContextError("Compacted context must retain the original source_id")
        for parent_id in source_ids[1:]:
            item = self.get(parent_id, owner_scope=first.owner_scope)
            if (
                item.tokenizer_id != first.tokenizer_id
                or item.tokenizer_version != first.tokenizer_version
            ):
                raise ContextError("Context compaction sources must use one tokenizer version")
            if item.source_id != first.source_id:
                raise ContextError("Context compaction sources must belong to one source_id")
        clean_provenance = dict(provenance)
        _jsonable(clean_provenance, "compaction_provenance")
        derived_provenance = {
            **clean_provenance,
            "context_compaction": {
                "source_segment_ids": list(source_ids),
                "source_token_count": sum(self.get(parent_id, owner_scope=first.owner_scope).token_count for parent_id in source_ids),
            },
        }
        return self.add(
            new_segment_id,
            owner_scope=first.owner_scope,
            source_id=source_id,
            segment_kind="summary",
            data_ref=data_ref,
            tokenizer_id=first.tokenizer_id,
            tokenizer_version=first.tokenizer_version,
            token_start=token_start,
            token_count=token_count,
            content_sha256=content_sha256,
            summary=summary,
            tags=tuple(sorted({tag for parent_id in source_ids for tag in self.get(parent_id, owner_scope=first.owner_scope).tags})),
            priority=priority,
            provenance=derived_provenance,
            derived_from=source_ids,
        )

    def list_scope(self, owner_scope: str) -> list[ContextSegment]:
        with self._lock:
            return sorted(
                (item for item in self._segments.values() if item.owner_scope == owner_scope),
                key=lambda item: (item.source_id, item.token_start, item.created_at, item.segment_id),
            )

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            segments = [
                item.to_dict()
                for item in sorted(
                    self._segments.values(),
                    key=lambda item: (item.created_at, item.segment_id),
                )
            ]
        body = {
            "format": "HEL-CONTEXT-CATALOG",
            "schema_version": 1,
            "segments": segments,
        }
        digest = hashlib.sha256(
            json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        return {"catalog": body, "sha256": digest}

    @classmethod
    def from_dict(cls, envelope: Mapping[str, Any]) -> "ContextCatalog":
        if not isinstance(envelope, Mapping):
            raise ContextError("Invalid context catalog envelope")
        body = envelope.get("catalog")
        digest = envelope.get("sha256")
        if not isinstance(body, Mapping) or not isinstance(digest, str):
            raise ContextError("Invalid context catalog envelope")
        canonical = json.dumps(
            dict(body), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        if hashlib.sha256(canonical).hexdigest() != digest:
            raise ContextError("Context catalog SHA-256 mismatch")
        schema_version = body.get("schema_version")
        if (
            body.get("format") != "HEL-CONTEXT-CATALOG"
            or isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != 1
        ):
            raise ContextError("Unsupported context catalog schema")
        raw_segments = body.get("segments")
        if not isinstance(raw_segments, list):
            raise ContextError("Context catalog segments must be an array")
        if len(raw_segments) > 1_000_000:
            raise ContextError("Context catalog exceeds segment count limit")
        pending = list(raw_segments)
        catalog = cls()
        while pending:
            made_progress = False
            for raw in list(pending):
                if not isinstance(raw, Mapping):
                    raise ContextError("Context catalog entries must be objects")
                parents = raw.get("derived_from", [])
                if not isinstance(parents, list):
                    raise ContextError("Context derived_from must be an array")
                if not all(parent in catalog._segments for parent in parents):
                    continue
                if not isinstance(raw.get("data_ref"), Mapping) or not isinstance(raw.get("provenance"), Mapping):
                    raise ContextError("Context data_ref and provenance must be objects")
                tags = raw.get("tags", [])
                if not isinstance(tags, list):
                    raise ContextError("Context tags must be an array")
                catalog.add(
                    raw["segment_id"],
                    owner_scope=raw["owner_scope"],
                    source_id=raw["source_id"],
                    segment_kind=raw["segment_kind"],
                    data_ref=raw["data_ref"],
                    tokenizer_id=raw["tokenizer_id"],
                    tokenizer_version=raw["tokenizer_version"],
                    token_start=raw["token_start"],
                    token_count=raw["token_count"],
                    content_sha256=raw["content_sha256"],
                    summary=raw["summary"],
                    tags=tags,
                    priority=raw.get("priority", 0.5),
                    provenance=raw["provenance"],
                    derived_from=parents,
                    created_at=raw["created_at"],
                )
                pending.remove(raw)
                made_progress = True
            if not made_progress:
                raise ContextError("Context catalog has missing, foreign or cyclic derived_from references")
        return catalog

    def save(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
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
    def load(cls, path: str | os.PathLike[str]) -> "ContextCatalog":
        source = Path(path)
        if source.stat().st_size > 64 * 1024 * 1024:
            raise ContextError("Context catalog exceeds 64 MiB")
        try:
            return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ContextError("Context catalog is not valid UTF-8 JSON") from exc


__all__ = ["ContextCatalog", "ContextError", "ContextPack", "ContextSegment"]
