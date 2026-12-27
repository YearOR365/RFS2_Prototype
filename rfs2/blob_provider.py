"""Allowlisted blob storage provider for artifacts, tokens, context and KV state.

The provider never resolves arbitrary filesystem paths. Every read/write is
confined to an explicitly configured root directory.
"""
from __future__ import annotations

import errno
import hashlib
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .family_graph import GraphNode


class BlobProviderError(RuntimeError):
    """Raised when a blob resource cannot be safely resolved or verified."""


def _fsync_parent_directory(path: Path) -> None:
    if os.name == "nt" or not hasattr(os, "O_DIRECTORY"):
        return
    try:
        directory_fd = os.open(str(path.parent), os.O_DIRECTORY | os.O_RDONLY)
    except OSError as exc:
        if exc.errno in {errno.EINVAL, errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", errno.ENOTSUP)}:
            return
        raise
    try:
        os.fsync(directory_fd)
    except OSError as exc:
        if exc.errno not in {
            errno.EINVAL,
            errno.ENOTSUP,
            getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
        }:
            raise
    finally:
        os.close(directory_fd)


@dataclass(frozen=True)
class BlobView:
    path: Path
    offset: int
    length: int
    expected_sha256: str | None
    block_bytes: int
    context: Any = None

    def iter_blocks(self, *, max_block_bytes: int | None = None) -> Iterator[bytes]:
        if max_block_bytes is not None and (
            isinstance(max_block_bytes, bool)
            or not isinstance(max_block_bytes, int)
            or max_block_bytes <= 0
        ):
            raise ValueError("max_block_bytes must be a positive integer")
        block_size = (
            min(self.block_bytes, max_block_bytes)
            if max_block_bytes is not None else self.block_bytes
        )
        digest = hashlib.sha256()
        total = 0
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            remaining = self.length
            while remaining:
                requested = min(block_size, remaining)
                if self.context is not None:
                    self.context.reserve_external_memory(requested)
                try:
                    if self.context is not None:
                        self.context.before_data_block_read()
                    block = stream.read(requested)
                except Exception:
                    if self.context is not None:
                        self.context.release_external_memory(requested)
                    raise
                if not block:
                    if self.context is not None:
                        self.context.release_external_memory(requested)
                    raise BlobProviderError(f"Unexpected EOF while reading blob: {self.path.name}")
                actual_size = len(block)
                if self.context is not None and actual_size < requested:
                    self.context.release_external_memory(requested - actual_size)
                try:
                    digest.update(block)
                    total += actual_size
                    remaining -= actual_size
                    yield block
                finally:
                    if self.context is not None:
                        self.context.release_external_memory(actual_size)
        if total != self.length:
            raise BlobProviderError("Blob byte count mismatch")
        if self.expected_sha256 and digest.hexdigest() != self.expected_sha256:
            raise BlobProviderError(f"Blob SHA-256 mismatch: {self.path.name}")

    def read_bytes(self) -> bytes:
        reservation = self.length * 2
        reserved = self.context is not None
        if reserved:
            self.context.reserve_external_memory(reservation)
        try:
            return b"".join(self.iter_blocks())
        except Exception:
            if reserved:
                self.context.release_external_memory(reservation)
            raise


class AllowlistedBlobProvider:
    """Read/write binary references beneath a fixed set of roots only."""

    def __init__(
        self,
        roots: list[str | os.PathLike[str]],
        *,
        max_blob_bytes: int = 1024 * 1024 * 1024,
        block_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        if not roots:
            raise ValueError("At least one allowlisted blob root is required")
        for value, name in (
            (max_blob_bytes, "max_blob_bytes"),
            (block_bytes, "block_bytes"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.roots = tuple(Path(root).expanduser().resolve() for root in roots)
        self.max_blob_bytes = int(max_blob_bytes)
        self.block_bytes = int(block_bytes)
        self._lock = threading.RLock()

    def _resolve(self, uri: str, *, create_parent: bool = False) -> Path:
        if not isinstance(uri, str) or not uri.strip():
            raise BlobProviderError("Blob URI must be a non-empty local path")
        candidate = Path(uri).expanduser()
        if not candidate.is_absolute():
            # Relative paths are rooted under the first configured root.
            candidate = self.roots[0] / candidate
        resolved = candidate.resolve(strict=False)
        allowed = False
        for root in self.roots:
            try:
                resolved.relative_to(root)
                allowed = True
                break
            except ValueError:
                continue
        if not allowed:
            raise BlobProviderError("Blob URI resolves outside configured allowlisted roots")
        if create_parent:
            resolved.parent.mkdir(parents=True, exist_ok=True)
        return resolved

    @staticmethod
    def _expected_slice(metadata: dict[str, Any], size: int) -> tuple[int, int]:
        offset = metadata.get("offset", 0)
        length = metadata.get("length")
        for value, name in ((offset, "offset"), (length, "length")):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise BlobProviderError(f"Blob {name} must be a non-negative integer")
        if length is None:
            length = size - offset
        if offset > size or length > size - offset:
            raise BlobProviderError("Blob slice is outside the stored object")
        return offset, length

    def read(self, node: GraphNode, context: Any = None) -> BlobView:
        path = self._resolve(str(node.spec["uri"]))
        if not path.is_file():
            raise FileNotFoundError(f"Blob does not exist: {path}")
        size = path.stat().st_size
        if size > self.max_blob_bytes:
            raise BlobProviderError(f"Blob exceeds configured size limit: {size}")
        offset, length = self._expected_slice(dict(node.spec.get("metadata", {})), size)
        expected = node.spec.get("sha256")
        metadata = dict(node.spec.get("metadata", {}))
        # A hash on a sliced reference is the hash of the slice, not the entire
        # backing blob. BlobView verifies exactly the exposed range.
        return BlobView(path, offset, length, expected, self.block_bytes, context)

    def write(self, node: GraphNode, value: Any, context: Any = None) -> dict[str, Any]:
        if not node.spec.get("writable", False):
            raise BlobProviderError(f"Blob reference is not writable: {node.node_id}")
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError("Blob writes require bytes-like values")
        raw = bytes(value)
        if len(raw) > self.max_blob_bytes:
            raise BlobProviderError(f"Blob exceeds configured size limit: {len(raw)}")
        path = self._resolve(str(node.spec["uri"]), create_parent=True)
        expected = node.spec.get("sha256")
        digest = hashlib.sha256(raw).hexdigest()
        if expected is not None and expected != digest:
            raise BlobProviderError("Written blob does not match the data reference SHA-256")
        with self._lock:
            descriptor, temporary = tempfile.mkstemp(
                prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
            )
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
                _fsync_parent_directory(path)
            except Exception:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
                raise
        return {
            "ok": True,
            "uri": str(path),
            "bytes": len(raw),
            "sha256": digest,
        }


__all__ = ["AllowlistedBlobProvider", "BlobProviderError", "BlobView"]
