"""Request-scoped, compatibility-checked KV-cache snapshot catalog."""
from __future__ import annotations

import hashlib
import json
import math
import secrets
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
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
    """Process-local immutable snapshot catalog with exclusive request leases."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshots: dict[str, KVCacheSnapshot] = {}
        self._leases: dict[str, _LeaseState] = {}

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
