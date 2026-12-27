"""Compatibility-checked KV-cache snapshots with durable metadata and local leases."""
from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping


_SHA256_RE = __import__("re").compile(r"^[0-9a-f]{64}$")


class KVCacheError(RuntimeError):
    """Raised when a KV-cache snapshot is incompatible or its lease is invalid."""


def _required_text(value: Any, name: str, limit: int = 256) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise KVCacheError(f"{name} must be a non-empty string of at most {limit} characters")
    return value


def _hash_or_empty(value: str, name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value.lower()):
        raise KVCacheError(f"{name} must be a 64-character hexadecimal SHA-256")
    return value.lower()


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


_KV_CATALOG_FORMAT = "HEL-KV-CACHE-CATALOG"
_KV_CATALOG_SCHEMA_VERSION = 1
_KV_CATALOG_MAX_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class KVCacheCompatibility:
    model_id: str
    model_version: str
    architecture: str
    tokenizer_id: str
    tokenizer_version: str
    tokenizer_artifact_sha256: str
    tokenizer_vocab_size: int
    layer_count: int
    num_kv_heads: int
    head_dim: int
    dtype: str
    rope_scheme: str
    rope_config_sha256: str
    attention_layout: str
    adapter_set_sha256: str
    cache_format: str = "HEL-KV-CACHE-v1"

    def __post_init__(self) -> None:
        for name in (
            "model_id", "model_version", "architecture", "tokenizer_id",
            "tokenizer_version", "tokenizer_artifact_sha256", "dtype",
            "rope_scheme", "attention_layout", "cache_format",
        ):
            _required_text(getattr(self, name), name)
        if (
            isinstance(self.tokenizer_vocab_size, bool)
            or not isinstance(self.tokenizer_vocab_size, int)
            or self.tokenizer_vocab_size <= 0
        ):
            raise KVCacheError("tokenizer_vocab_size must be a positive integer")
        for name in ("layer_count", "num_kv_heads", "head_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise KVCacheError(f"{name} must be a positive integer")
        _hash_or_empty(self.tokenizer_artifact_sha256, "tokenizer_artifact_sha256")
        _hash_or_empty(self.rope_config_sha256, "rope_config_sha256")
        _hash_or_empty(self.adapter_set_sha256, "adapter_set_sha256")

    def compatibility_key(self) -> str:
        value = {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "architecture": self.architecture,
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_version": self.tokenizer_version,
            "tokenizer_artifact_sha256": self.tokenizer_artifact_sha256,
            "tokenizer_vocab_size": self.tokenizer_vocab_size,
            "layer_count": self.layer_count,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "dtype": self.dtype,
            "rope_scheme": self.rope_scheme,
            "rope_config_sha256": self.rope_config_sha256,
            "attention_layout": self.attention_layout,
            "adapter_set_sha256": self.adapter_set_sha256,
            "cache_format": self.cache_format,
        }
        return hashlib.sha256(_canonical(value)).hexdigest()


@dataclass(frozen=True)
class KVCacheSnapshot:
    cache_id: str
    version: int
    owner_scope: str
    request_id: str
    compatibility: KVCacheCompatibility
    prefix_sha256: str
    sequence_length: int
    data_ref: Mapping[str, Any]
    created_at: str
    expires_at: str
    parent_cache_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_id": self.cache_id,
            "version": self.version,
            "owner_scope": self.owner_scope,
            "request_id": self.request_id,
            "compatibility": {
                **self.compatibility.__dict__,
                "compatibility_key": self.compatibility.compatibility_key(),
            },
            "prefix_sha256": self.prefix_sha256,
            "sequence_length": self.sequence_length,
            "data_ref": dict(self.data_ref),
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "parent_cache_id": self.parent_cache_id,
        }


@dataclass(frozen=True)
class KVCacheLease:
    lease_token: str
    cache: KVCacheSnapshot
    lease_expires_at: str


@dataclass
class _LeaseState:
    lease_token: str
    request_id: str
    expires_at: datetime


class KVCacheCatalog:
    """Immutable KV-cache snapshot metadata with process-local exclusive leases."""

    def __init__(self, *, catalog_path: str | os.PathLike[str] | None = None) -> None:
        self.catalog_path = (
            Path(catalog_path).expanduser().resolve() if catalog_path is not None else None
        )
        self._lock = threading.RLock()
        self._snapshots: dict[str, KVCacheSnapshot] = {}
        # Leases are deliberately process-local and are never restored after restart.
        self._leases: dict[str, _LeaseState] = {}
        if self.catalog_path is not None and self.catalog_path.is_file():
            self._load_state()

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            body = {
                "format": _KV_CATALOG_FORMAT,
                "schema_version": _KV_CATALOG_SCHEMA_VERSION,
                "snapshots": [
                    item.to_dict()
                    for item in sorted(
                        self._snapshots.values(),
                        key=lambda item: (item.created_at, item.cache_id),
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
            raise KVCacheError("KVCacheCatalog has no catalog_path")
        with self._lock:
            return _atomic_json_write(destination, self.to_dict())

    def _load_state(self) -> None:
        assert self.catalog_path is not None
        if self.catalog_path.stat().st_size > _KV_CATALOG_MAX_BYTES:
            raise KVCacheError("KV-cache catalog exceeds 64 MiB")
        try:
            envelope = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise KVCacheError("KV-cache catalog is not valid UTF-8 JSON") from exc
        if not isinstance(envelope, Mapping):
            raise KVCacheError("Invalid KV-cache catalog envelope")
        body = envelope.get("catalog")
        digest = envelope.get("sha256")
        if not isinstance(body, Mapping) or not isinstance(digest, str):
            raise KVCacheError("Invalid KV-cache catalog envelope")
        if hashlib.sha256(_canonical(dict(body))).hexdigest() != digest:
            raise KVCacheError("KV-cache catalog SHA-256 mismatch")
        schema_version = body.get("schema_version")
        if (
            body.get("format") != _KV_CATALOG_FORMAT
            or isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != _KV_CATALOG_SCHEMA_VERSION
        ):
            raise KVCacheError("Unsupported KV-cache catalog schema")
        raw_snapshots = body.get("snapshots")
        if not isinstance(raw_snapshots, list):
            raise KVCacheError("KV-cache catalog snapshots must be a list")

        restored: dict[str, KVCacheSnapshot] = {}
        for raw in raw_snapshots:
            if not isinstance(raw, Mapping):
                raise KVCacheError("KV-cache snapshot records must be objects")
            cache_id = _required_text(raw.get("cache_id"), "cache_id", 128)
            if cache_id in restored:
                raise KVCacheError(f"Duplicate KV-cache snapshot ID: {cache_id}")
            version = raw.get("version")
            sequence_length = raw.get("sequence_length")
            if isinstance(version, bool) or not isinstance(version, int) or version < 1:
                raise KVCacheError("KV-cache snapshot version must be a positive integer")
            if (
                isinstance(sequence_length, bool)
                or not isinstance(sequence_length, int)
                or sequence_length < 0
            ):
                raise KVCacheError("KV-cache sequence_length must be a non-negative integer")
            raw_compatibility = raw.get("compatibility")
            if not isinstance(raw_compatibility, Mapping):
                raise KVCacheError("KV-cache compatibility must be an object")
            compatibility_data = dict(raw_compatibility)
            declared_key = compatibility_data.pop("compatibility_key", None)
            try:
                compatibility = KVCacheCompatibility(**compatibility_data)
            except (TypeError, ValueError) as exc:
                raise KVCacheError("Invalid KV-cache compatibility contract") from exc
            if declared_key != compatibility.compatibility_key():
                raise KVCacheError("KV-cache compatibility fingerprint mismatch")
            data_ref = raw.get("data_ref")
            if not isinstance(data_ref, Mapping):
                raise KVCacheError("KV-cache data_ref must be an object")
            created_at = _required_text(raw.get("created_at"), "created_at", 128)
            expires_at = _required_text(raw.get("expires_at"), "expires_at", 128)
            try:
                created = datetime.fromisoformat(created_at)
                expires = datetime.fromisoformat(expires_at)
                if created.tzinfo is None or expires.tzinfo is None or expires <= created:
                    raise ValueError("invalid timestamp interval")
            except (TypeError, ValueError) as exc:
                raise KVCacheError("KV-cache snapshot timestamps must be valid timezone-aware ISO-8601 values") from exc
            parent_cache_id = raw.get("parent_cache_id")
            if parent_cache_id is not None:
                parent_cache_id = _required_text(parent_cache_id, "parent_cache_id", 128)
            snapshot = KVCacheSnapshot(
                cache_id=cache_id,
                version=version,
                owner_scope=_required_text(raw.get("owner_scope"), "owner_scope", 256),
                request_id=_required_text(raw.get("request_id"), "request_id", 256),
                compatibility=compatibility,
                prefix_sha256=_hash_or_empty(raw.get("prefix_sha256"), "prefix_sha256"),
                sequence_length=sequence_length,
                data_ref=self._validate_data_ref(data_ref),
                created_at=created_at,
                expires_at=expires_at,
                parent_cache_id=parent_cache_id,
            )
            restored[cache_id] = snapshot

        # Validate all lineage links that are still retained. An expired parent
        # may already have been purged while a longer-lived child remains valid.
        for snapshot in restored.values():
            if snapshot.parent_cache_id is None:
                if snapshot.version != 1:
                    raise KVCacheError("Root KV-cache snapshots must have version 1")
                continue
            if snapshot.version < 2:
                raise KVCacheError("Child KV-cache snapshots must have version 2 or greater")
            parent = restored.get(snapshot.parent_cache_id)
            if parent is None:
                continue
            if (
                parent.owner_scope != snapshot.owner_scope
                or parent.compatibility.compatibility_key()
                != snapshot.compatibility.compatibility_key()
                or snapshot.version != parent.version + 1
                or snapshot.sequence_length < parent.sequence_length
            ):
                raise KVCacheError("KV-cache snapshot lineage is inconsistent")

        with self._lock:
            self._snapshots = restored
            self._leases.clear()

    @staticmethod
    def _validate_data_ref(data_ref: Mapping[str, Any]) -> dict[str, Any]:
        ref = dict(data_ref)
        for key in ("provider", "uri", "key", "version"):
            _required_text(ref.get(key), f"data_ref.{key}", 4096)
        if ref.get("data_kind") != "kv_cache":
            raise KVCacheError("KV-cache data_ref must declare data_kind='kv_cache'")
        if "sha256" in ref:
            _hash_or_empty(str(ref["sha256"]), "data_ref.sha256")
        _canonical(ref)
        return ref

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def create_snapshot(
        self,
        *,
        cache_id: str,
        owner_scope: str,
        request_id: str,
        compatibility: KVCacheCompatibility,
        prefix_sha256: str,
        sequence_length: int,
        data_ref: Mapping[str, Any],
        ttl_seconds: int = 3600,
        parent_cache_id: str | None = None,
    ) -> KVCacheSnapshot:
        cache_id = _required_text(cache_id, "cache_id", 128)
        owner_scope = _required_text(owner_scope, "owner_scope", 256)
        request_id = _required_text(request_id, "request_id", 256)
        prefix_sha256 = _hash_or_empty(prefix_sha256, "prefix_sha256")
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 0:
            raise KVCacheError("sequence_length must be a non-negative integer")
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds <= 0:
            raise KVCacheError("ttl_seconds must be a positive integer")
        if parent_cache_id is not None:
            parent_cache_id = _required_text(parent_cache_id, "parent_cache_id", 128)
        clean_ref = self._validate_data_ref(data_ref)
        now = self._now()

        # Parent validation, version assignment and insertion are one atomic
        # operation so concurrent purge/advance requests cannot fork stale ids.
        with self._lock:
            if cache_id in self._snapshots:
                raise KVCacheError(f"KV-cache snapshot already exists: {cache_id}")
            parent_version = 0
            if parent_cache_id is not None:
                parent = self._snapshots.get(parent_cache_id)
                if parent is None or self._expired(parent, now):
                    raise KVCacheError("Parent KV-cache snapshot is missing or expired")
                if parent.owner_scope != owner_scope:
                    raise KVCacheError("Parent KV-cache belongs to another owner scope")
                if parent.compatibility.compatibility_key() != compatibility.compatibility_key():
                    raise KVCacheError("Parent KV-cache compatibility contract does not match")
                if sequence_length < parent.sequence_length:
                    raise KVCacheError("Child KV-cache sequence length cannot move backwards")
                parent_version = parent.version

            snapshot = KVCacheSnapshot(
                cache_id=cache_id,
                version=parent_version + 1,
                owner_scope=owner_scope,
                request_id=request_id,
                compatibility=compatibility,
                prefix_sha256=prefix_sha256,
                sequence_length=sequence_length,
                data_ref=clean_ref,
                created_at=now.isoformat(),
                expires_at=(now + timedelta(seconds=ttl_seconds)).isoformat(),
                parent_cache_id=parent_cache_id,
            )
            self._snapshots[cache_id] = snapshot
            self._persist_locked()
            return snapshot

    @staticmethod
    def _expired(snapshot: KVCacheSnapshot, now: datetime | None = None) -> bool:
        try:
            expiry = datetime.fromisoformat(snapshot.expires_at)
            if expiry.tzinfo is None:
                return True
        except (TypeError, ValueError):
            return True
        return expiry <= (now or datetime.now(timezone.utc))

    def acquire(
        self,
        cache_id: str,
        *,
        owner_scope: str,
        request_id: str,
        compatibility: KVCacheCompatibility,
        prefix_sha256: str,
        expected_sequence_length: int,
        lease_seconds: int = 60,
    ) -> KVCacheLease:
        _required_text(owner_scope, "owner_scope", 256)
        _required_text(request_id, "request_id", 256)
        prefix_sha256 = _hash_or_empty(prefix_sha256, "prefix_sha256")
        if isinstance(expected_sequence_length, bool) or not isinstance(expected_sequence_length, int) or expected_sequence_length < 0:
            raise KVCacheError("expected_sequence_length must be a non-negative integer")
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or lease_seconds <= 0:
            raise KVCacheError("lease_seconds must be a positive integer")
        now = self._now()
        with self._lock:
            snapshot = self._snapshots.get(cache_id)
            if snapshot is None or self._expired(snapshot, now):
                raise KVCacheError(f"KV-cache snapshot is missing or expired: {cache_id}")
            if snapshot.owner_scope != owner_scope:
                raise KVCacheError("KV-cache snapshot belongs to another owner scope")
            if snapshot.compatibility.compatibility_key() != compatibility.compatibility_key():
                raise KVCacheError("KV-cache snapshot is incompatible with the requested model state")
            if snapshot.prefix_sha256 != prefix_sha256:
                raise KVCacheError("KV-cache prefix hash mismatch")
            if snapshot.sequence_length != expected_sequence_length:
                raise KVCacheError(
                    f"KV-cache sequence position mismatch: {snapshot.sequence_length} != {expected_sequence_length}"
                )
            active = self._leases.get(cache_id)
            if active is not None and active.expires_at > now:
                raise KVCacheError("KV-cache snapshot is already leased by another active request")
            token = secrets.token_urlsafe(32)
            lease_expiry = now + timedelta(seconds=lease_seconds)
            self._leases[cache_id] = _LeaseState(token, request_id, lease_expiry)
            return KVCacheLease(token, snapshot, lease_expiry.isoformat())

    def renew(
        self,
        cache_id: str,
        lease_token: str,
        *,
        lease_seconds: int = 60,
    ) -> KVCacheLease:
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or lease_seconds <= 0:
            raise KVCacheError("lease_seconds must be a positive integer")
        now = self._now()
        with self._lock:
            active = self._leases.get(cache_id)
            snapshot = self._snapshots.get(cache_id)
            if active is None or active.expires_at <= now:
                self._leases.pop(cache_id, None)
                raise KVCacheError("KV-cache lease is missing or expired")
            if snapshot is None or self._expired(snapshot, now):
                self._leases.pop(cache_id, None)
                raise KVCacheError("KV-cache snapshot is missing or expired")
            if not secrets.compare_digest(active.lease_token, str(lease_token)):
                raise KVCacheError("KV-cache lease token is invalid")
            expiry = now + timedelta(seconds=lease_seconds)
            active.expires_at = expiry
            return KVCacheLease(
                lease_token=active.lease_token,
                cache=snapshot,
                lease_expires_at=expiry.isoformat(),
            )

    def release(self, cache_id: str, lease_token: str) -> bool:
        with self._lock:
            active = self._leases.get(cache_id)
            if active is None:
                return False
            if not secrets.compare_digest(active.lease_token, str(lease_token)):
                raise KVCacheError("KV-cache lease token is invalid")
            self._leases.pop(cache_id, None)
            return True

    def advance_snapshot(
        self,
        cache_id: str,
        lease_token: str,
        *,
        new_cache_id: str,
        new_prefix_sha256: str,
        new_sequence_length: int,
        new_data_ref: Mapping[str, Any],
        ttl_seconds: int = 3600,
    ) -> KVCacheSnapshot:
        with self._lock:
            active = self._leases.get(cache_id)
            parent = self._snapshots.get(cache_id)
            now = self._now()
            if active is None or active.expires_at <= now:
                raise KVCacheError("KV-cache lease is missing or expired")
            if not secrets.compare_digest(active.lease_token, str(lease_token)):
                raise KVCacheError("KV-cache lease token is invalid")
            if parent is None or self._expired(parent, now):
                raise KVCacheError("Parent KV-cache snapshot is missing or expired")
            if isinstance(new_sequence_length, bool) or not isinstance(new_sequence_length, int) or new_sequence_length < 0:
                raise KVCacheError("new_sequence_length must be a non-negative integer")
            if new_sequence_length < parent.sequence_length:
                raise KVCacheError("KV-cache sequence length cannot move backwards")
            child_version = parent.version + 1
            _required_text(new_cache_id, "new_cache_id", 128)
            if new_cache_id in self._snapshots:
                raise KVCacheError(f"KV-cache snapshot already exists: {new_cache_id}")
            if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds <= 0:
                raise KVCacheError("ttl_seconds must be a positive integer")
            snapshot = KVCacheSnapshot(
                cache_id=new_cache_id,
                version=child_version,
                owner_scope=parent.owner_scope,
                request_id=active.request_id,
                compatibility=parent.compatibility,
                prefix_sha256=_hash_or_empty(new_prefix_sha256, "new_prefix_sha256"),
                sequence_length=new_sequence_length,
                data_ref=self._validate_data_ref(new_data_ref),
                created_at=now.isoformat(),
                expires_at=(now + timedelta(seconds=ttl_seconds)).isoformat(),
                parent_cache_id=parent.cache_id,
            )
            self._snapshots[new_cache_id] = snapshot
            self._leases.pop(cache_id, None)
            self._persist_locked()
            return snapshot

    def get(self, cache_id: str, *, owner_scope: str) -> KVCacheSnapshot:
        with self._lock:
            snapshot = self._snapshots.get(cache_id)
            if snapshot is None or self._expired(snapshot):
                raise KVCacheError(f"KV-cache snapshot is missing or expired: {cache_id}")
            if snapshot.owner_scope != owner_scope:
                raise KVCacheError("KV-cache snapshot belongs to another owner scope")
            return snapshot

    def purge_expired(self) -> dict[str, int]:
        now = self._now()
        with self._lock:
            expired_snapshots = [
                cache_id for cache_id, snapshot in self._snapshots.items()
                if self._expired(snapshot, now)
            ]
            expired_leases = [
                cache_id for cache_id, lease in self._leases.items()
                if lease.expires_at <= now
            ]
            for cache_id in expired_snapshots:
                self._snapshots.pop(cache_id, None)
                self._leases.pop(cache_id, None)
            for cache_id in expired_leases:
                self._leases.pop(cache_id, None)
            if expired_snapshots:
                self._persist_locked()
            return {
                "snapshots_removed": len(expired_snapshots),
                "leases_removed": len(expired_leases),
            }

    def list_scope(self, owner_scope: str) -> list[KVCacheSnapshot]:
        with self._lock:
            items = [
                snapshot for snapshot in self._snapshots.values()
                if snapshot.owner_scope == owner_scope and not self._expired(snapshot)
            ]
        return sorted(items, key=lambda item: (item.created_at, item.cache_id))


__all__ = [
    "KVCacheCatalog", "KVCacheCompatibility", "KVCacheError",
    "KVCacheLease", "KVCacheSnapshot",
]
