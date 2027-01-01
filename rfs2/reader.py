"""Parallel random-access RFS2 reader and integrity verification."""
from __future__ import annotations

import hashlib
import os
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

from .codecs import get_codec
from .parallel import ordered_parallel_map, resolve_max_pending, resolve_parallel_workers
from .paged_index import PagedChunkIndex
from .format import (
    DEFAULT_MAX_CHUNK_RAW_BYTES,
    DTYPE_SIZES,
    FOOTER_MAGIC,
    FOOTER_SIZE,
    FOOTER_STRUCT,
    HEADER_SIZE,
    HEADER_STRUCT,
    MAX_CHUNKS,
    MAX_INDEX_SIZE,
    MAX_PAGED_INDEX_SIZE,
    MAX_MANIFEST_SIZE,
    MAX_TENSORS,
    parse_header,
    strict_json_loads,
)


class RFS2Reader:
    """Random-access reader with bounded parallel chunk decode and verification.

    Independent chunks are read and validated concurrently; tensor iteration
    still yields bytes in archive order. Call ``close()`` only after active
    read operations/iterators have finished.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        max_chunk_raw_bytes: int = DEFAULT_MAX_CHUNK_RAW_BYTES,
        parallel_workers: int | None = None,
        max_pending_chunks: int | None = None,
    ) -> None:
        self.path = Path(path)
        self.max_chunk_raw_bytes = max_chunk_raw_bytes
        self.parallel_workers = resolve_parallel_workers(parallel_workers)
        self.max_pending_chunks = resolve_max_pending(
            max_pending_chunks, self.parallel_workers
        )
        self._file = self.path.open("rb")
        self._io_lock = threading.RLock()
        self._closed = False
        self._executor: ThreadPoolExecutor | None = None
        self._submission_gate = None
        if self.parallel_workers > 1:
            self._executor = ThreadPoolExecutor(
                max_workers=self.parallel_workers, thread_name_prefix="rfs2-reader"
            )
            self._submission_gate = threading.BoundedSemaphore(self.max_pending_chunks)
        try:
            self._load_metadata()
        except Exception:
            self.close()
            raise

    def _read_at(self, offset: int, size: int) -> bytes:
        # Positional reads avoid a shared seek cursor on platforms that provide
        # os.pread. Windows and other platforms use the serialized fallback.
        if hasattr(os, "pread"):
            with self._io_lock:
                self._ensure_open()
                file_descriptor = self._file.fileno()
            data = os.pread(file_descriptor, size, offset)
        else:
            with self._io_lock:
                self._ensure_open()
                self._file.seek(offset)
                data = self._file.read(size)
        if len(data) != size:
            raise ValueError("Truncated RFS2 section read")
        return data

    def _load_metadata(self) -> None:
        self._file.seek(0, os.SEEK_END)
        actual_size = self._file.tell()
        if actual_size < HEADER_SIZE + FOOTER_SIZE:
            raise ValueError("File is too small to be a valid RFS2 container")
        self._file.seek(0)
        raw_header = self._file.read(HEADER_SIZE)
        self.header = parse_header(raw_header)

        h = self.header
        if h["file_size"] != actual_size:
            raise ValueError(
                f"File size mismatch: header says {h['file_size']}, actual {actual_size}"
            )
        if h["manifest_offset"] != HEADER_SIZE:
            raise ValueError("Unsupported manifest offset")
        if h["manifest_size"] > MAX_MANIFEST_SIZE:
            raise ValueError("Manifest exceeds configured format limit")
        if h["minor"] == 0 and h["index_size"] > MAX_INDEX_SIZE:
            raise ValueError("Chunk index exceeds configured format limit")
        if h["minor"] == 1 and h["index_size"] > MAX_PAGED_INDEX_SIZE:
            raise ValueError("Paged chunk index exceeds configured format limit")
        if h["minor"] not in (0, 1):
            raise ValueError(f"Unsupported RFS2 minor version: {h['minor']}")
        if h["manifest_offset"] + h["manifest_size"] != h["data_offset"]:
            raise ValueError("Manifest/data offsets are inconsistent")
        if h["data_offset"] + h["data_size"] != h["index_offset"]:
            raise ValueError("Data/index offsets are inconsistent")
        if h["index_offset"] + h["index_size"] != h["footer_offset"]:
            raise ValueError("Index/footer offsets are inconsistent")
        if h["footer_offset"] + FOOTER_SIZE != h["file_size"]:
            raise ValueError("Footer/file size offsets are inconsistent")
        if h["flags"] != 0:
            raise ValueError(f"Unsupported header flags: {h['flags']:#x}")

        manifest_raw = self._read_at(h["manifest_offset"], h["manifest_size"])
        self.manifest = strict_json_loads(manifest_raw, section="manifest")
        index_obj = None
        if h["minor"] == 0:
            index_raw = self._read_at(h["index_offset"], h["index_size"])
            index_obj = strict_json_loads(index_raw, section="chunk index")

        if not isinstance(self.manifest, dict) or self.manifest.get("format") != "RFS2":
            raise ValueError("Manifest format marker is missing or invalid")
        expected_format_version = "2.0" if h["minor"] == 0 else "2.1"
        if self.manifest.get("format_version") != expected_format_version:
            raise ValueError("Manifest version does not match RFS2 header minor version")
        if h["minor"] == 1 and self.manifest.get("index_format") != "paged-json-v1":
            raise ValueError("RFS2 2.1 requires index_format='paged-json-v1'")
        model_metadata = self.manifest.get("model", {})
        if not isinstance(model_metadata, dict):
            raise ValueError("Manifest model metadata must be an object")
        tensors = self.manifest.get("tensors")
        if not isinstance(tensors, list) or len(tensors) > MAX_TENSORS:
            raise ValueError("Manifest tensor list is missing or exceeds limit")

        # Tensor descriptors are common to v2.0 and v2.1; keep their original
        # validation independent from the selected chunk-index backend.
        self.tensors: dict[str, dict[str, Any]] = {}
        for tensor in tensors:
            if not isinstance(tensor, dict):
                raise ValueError("Tensor descriptor must be an object")
            name = tensor.get("name")
            dtype = tensor.get("dtype")
            shape = tensor.get("shape")
            chunk_ids = tensor.get("chunks")
            nbytes = tensor.get("nbytes")
            if not isinstance(name, str) or not name or name in self.tensors:
                raise ValueError("Tensor names must be non-empty and unique")
            if dtype not in DTYPE_SIZES:
                raise ValueError(f"Unsupported tensor dtype in manifest: {dtype!r}")
            if not isinstance(shape, list):
                raise ValueError(f"Tensor {name}: shape must be a list")
            numel = 1
            for dim in shape:
                if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                    raise ValueError(f"Tensor {name}: invalid shape dimension")
                numel *= dim
            expected = numel * DTYPE_SIZES[dtype]
            if nbytes != expected:
                raise ValueError(f"Tensor {name}: nbytes does not match shape/dtype")
            tensor_sha = tensor.get("raw_sha256")
            if tensor_sha is not None and (
                not isinstance(tensor_sha, str)
                or len(tensor_sha) != 64
                or any(c not in "0123456789abcdef" for c in tensor_sha)
            ):
                raise ValueError(f"Tensor {name}: invalid raw SHA-256 field")
            if not isinstance(chunk_ids, list) or any(
                not isinstance(x, str) for x in chunk_ids
            ):
                raise ValueError(f"Tensor {name}: invalid chunk reference list")
            self.tensors[name] = tensor

        if h["minor"] == 0:
            chunks = index_obj.get("chunks") if isinstance(index_obj, dict) else None
            if not isinstance(chunks, list) or len(chunks) > MAX_CHUNKS:
                raise ValueError("Chunk index is missing or exceeds limit")

            self.chunks: dict[str, dict[str, Any]] = {}
            data_start = h["data_offset"]
            data_end = data_start + h["data_size"]
            ranges: list[tuple[int, int, str]] = []
            for chunk in chunks:
                if not isinstance(chunk, dict):
                    raise ValueError("Chunk index entry must be an object")
                chunk_id = chunk.get("id")
                if not isinstance(chunk_id, str) or not chunk_id or chunk_id in self.chunks:
                    raise ValueError("Chunk IDs must be non-empty and unique")
                offset = chunk.get("offset")
                stored_size = chunk.get("stored_size")
                raw_size = chunk.get("raw_size")
                codec = chunk.get("codec")
                if any(isinstance(v, bool) or not isinstance(v, int) or v < 0
                       for v in (offset, stored_size, raw_size)):
                    raise ValueError(f"Chunk {chunk_id}: invalid offsets or sizes")
                if raw_size > self.max_chunk_raw_bytes:
                    raise ValueError(f"Chunk {chunk_id}: raw size exceeds reader limit")
                if offset < data_start or offset + stored_size > data_end:
                    raise ValueError(f"Chunk {chunk_id}: outside data section")
                if not isinstance(chunk.get("raw_sha256"), str) or len(chunk["raw_sha256"]) != 64:
                    raise ValueError(f"Chunk {chunk_id}: invalid SHA-256 field")
                crc = chunk.get("raw_crc32")
                if isinstance(crc, bool) or not isinstance(crc, int) or not 0 <= crc <= 0xFFFFFFFF:
                    raise ValueError(f"Chunk {chunk_id}: invalid CRC32 field")
                get_codec(codec)
                self.chunks[chunk_id] = chunk
                ranges.append((offset, offset + stored_size, chunk_id))

            ranges.sort()
            previous_end = data_start
            for start, end, chunk_id in ranges:
                if start != previous_end:
                    raise ValueError(f"Chunk storage has a gap or overlap near {chunk_id}")
                if end <= start:
                    raise ValueError(f"Chunk {chunk_id}: empty stored chunk is not permitted")
                previous_end = end
            if previous_end != data_end:
                if not (not ranges and data_start == data_end):
                    raise ValueError("Chunk index does not cover the complete data section")
        else:
            self.chunks = PagedChunkIndex(
                self._read_at,
                h["index_offset"],
                h["index_size"],
                data_start=h["data_offset"],
                data_size=h["data_size"],
                max_chunk_raw_bytes=self.max_chunk_raw_bytes,
            )
            self.chunks.validate_all_pages(
                executor=self._executor, max_pending=self.max_pending_chunks,
                submission_gate=self._submission_gate,
            )

        for name, tensor in self.tensors.items():
            total = 0
            for chunk_id in tensor["chunks"]:
                if chunk_id not in self.chunks:
                    raise ValueError(f"Tensor {name}: references missing chunk {chunk_id}")
                total += self.chunks[chunk_id]["raw_size"]
            if total != tensor["nbytes"]:
                raise ValueError(f"Tensor {name}: chunk byte count does not match tensor size")

        self._file.seek(h["footer_offset"])
        footer_raw = self._file.read(FOOTER_SIZE)
        footer_magic, self._expected_body_sha256 = FOOTER_STRUCT.unpack(footer_raw)
        if footer_magic != FOOTER_MAGIC:
            raise ValueError("RFS2 footer marker is invalid")

    def list_tensors(self) -> list[dict[str, Any]]:
        return [
            {"name": t["name"], "dtype": t["dtype"], "shape": t["shape"], "nbytes": t["nbytes"]}
            for t in self.manifest["tensors"]
        ]

    def read_chunk(self, chunk_id: str) -> bytes:
        try:
            entry = self.chunks[chunk_id]
        except KeyError as exc:
            raise KeyError(f"Unknown chunk ID: {chunk_id}") from exc
        # Independent chunks can be fetched/decompressed/verified by the
        # Reader worker pool. os.pread removes seek-cursor contention on POSIX.
        try:
            encoded = self._read_at(entry["offset"], entry["stored_size"])
        except ValueError as exc:
            if "Truncated" in str(exc):
                raise ValueError(f"Chunk {chunk_id}: truncated stored data") from exc
            raise
        try:
            decoded = get_codec(entry["codec"]).decode(
                encoded, entry["raw_size"], self.max_chunk_raw_bytes
            )
        except Exception as exc:
            raise ValueError(f"Chunk {chunk_id}: codec decode failed") from exc
        if hashlib.sha256(decoded).hexdigest() != entry["raw_sha256"]:
            raise ValueError(f"Chunk {chunk_id}: SHA-256 mismatch")
        if (zlib.crc32(decoded) & 0xFFFFFFFF) != entry["raw_crc32"]:
            raise ValueError(f"Chunk {chunk_id}: CRC32 mismatch")
        return decoded

    def iter_tensor_chunks(self, name: str) -> Iterator[bytes]:
        try:
            tensor = self.tensors[name]
        except KeyError as exc:
            raise KeyError(f"Unknown tensor: {name}") from exc
        chunk_ids = tensor["chunks"]
        if self._executor is None or len(chunk_ids) < 2:
            for chunk_id in chunk_ids:
                yield self.read_chunk(chunk_id)
            return
        yield from ordered_parallel_map(
            self._executor,
            self.read_chunk,
            chunk_ids,
            max_pending=self.max_pending_chunks,
            submission_gate=self._submission_gate,
        )

    def read_tensor(self, name: str) -> bytes:
        try:
            tensor = self.tensors[name]
        except KeyError as exc:
            raise KeyError(f"Unknown tensor: {name}") from exc
        raw = b"".join(self.iter_tensor_chunks(name))
        expected_hash = tensor.get("raw_sha256")
        if expected_hash is not None and hashlib.sha256(raw).hexdigest() != expected_hash:
            raise ValueError(f"Tensor {name}: reconstructed SHA-256 mismatch")
        return raw

    def verify_integrity(self) -> bool:
        """Verify SHA-256 over manifest + data + index, excluding header/footer."""
        h = self.header
        remaining = h["footer_offset"] - h["manifest_offset"]
        position = h["manifest_offset"]
        digest = hashlib.sha256()
        while remaining:
            requested = min(1024 * 1024, remaining)
            # Re-seek for each block so random reads may proceed between body
            # hash blocks without corrupting this sequential integrity scan.
            with self._io_lock:
                self._ensure_open()
                self._file.seek(position)
                block = self._file.read(requested)
            if not block:
                raise ValueError("Unexpected EOF while verifying container digest")
            digest.update(block)
            position += len(block)
            remaining -= len(block)
        if digest.digest() != self._expected_body_sha256:
            raise ValueError("Container body SHA-256 mismatch")
        return True

    def verify_all(self) -> dict[str, Any]:
        self.verify_integrity()
        total_tensor_bytes = 0
        for name, tensor in self.tensors.items():
            observed = 0
            tensor_digest = hashlib.sha256()
            for chunk in self.iter_tensor_chunks(name):
                observed += len(chunk)
                tensor_digest.update(chunk)
            if observed != tensor["nbytes"]:
                raise ValueError(f"Tensor {name}: decoded size mismatch")
            expected_hash = tensor.get("raw_sha256")
            if expected_hash is not None and tensor_digest.hexdigest() != expected_hash:
                raise ValueError(f"Tensor {name}: reconstructed SHA-256 mismatch")
            total_tensor_bytes += observed
        return {
            "ok": True,
            "tensor_count": len(self.tensors),
            "chunk_count": len(self.chunks),
            "tensor_raw_bytes_including_references": total_tensor_bytes,
            "container_bytes": self.path.stat().st_size,
        }

    def close(self) -> None:
        # Wait for worker reads to finish before releasing the file handle.
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        with self._io_lock:
            if not self._closed:
                self._file.close()
                self._closed = True

    def _ensure_open(self) -> None:
        if self._closed or self._file.closed:
            raise RuntimeError("RFS2Reader is closed")

    def __enter__(self) -> "RFS2Reader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
