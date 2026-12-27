"""Random-access RFS2 reader and integrity verification."""
from __future__ import annotations

import hashlib
import json
import os
import zlib
from pathlib import Path
from typing import Any, Iterator

from .codecs import get_codec
from .format import (
    DTYPE_SIZES,
    FOOTER_MAGIC,
    FOOTER_SIZE,
    FOOTER_STRUCT,
    HEADER_SIZE,
    HEADER_STRUCT,
    MAX_CHUNKS,
    MAX_INDEX_SIZE,
    MAX_MANIFEST_SIZE,
    MAX_TENSORS,
    parse_header,
)


class RFS2Reader:
    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        max_chunk_raw_bytes: int = 64 * 1024 * 1024,
        context: Any = None,
    ) -> None:
        self.path = Path(path)
        self.max_chunk_raw_bytes = max_chunk_raw_bytes
        self._context = context
        self._metadata_reservation = 0
        self._file = self.path.open("rb")
        self._closed = False
        try:
            self._load_metadata()
        except Exception:
            self.close()
            raise
        finally:
            # The cache-backed reader must not retain the first request context.
            self._context = None

    def _load_metadata(self) -> None:
        try:
            self._load_metadata_inner()
        finally:
            if self._context is not None and self._metadata_reservation:
                self._context.release_external_memory(self._metadata_reservation)
                self._metadata_reservation = 0

    def _load_metadata_inner(self) -> None:
        if self._context is not None:
            self._context.check_deadline()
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
        if h["index_size"] > MAX_INDEX_SIZE:
            raise ValueError("Chunk index exceeds configured format limit")
        if h["manifest_offset"] + h["manifest_size"] != h["data_offset"]:
            raise ValueError("Manifest/data offsets are inconsistent")
        if h["data_offset"] + h["data_size"] != h["index_offset"]:
            raise ValueError("Data/index offsets are inconsistent")
        if h["index_offset"] + h["index_size"] != h["footer_offset"]:
            raise ValueError("Index/footer offsets are inconsistent")
        if h["footer_offset"] + FOOTER_SIZE != h["file_size"]:
            raise ValueError("Footer/file size offsets are inconsistent")
        if h["minor"] > 0:
            # Forward minor versions are accepted only while the fixed layout
            # remains compatible; unknown flags are rejected below.
            pass
        if h["flags"] != 0:
            raise ValueError(f"Unsupported header flags: {h['flags']:#x}")

        metadata_bytes = h["manifest_size"] + h["index_size"]
        if self._context is not None:
            # Raw JSON plus parsed Python objects coexist during metadata load.
            reservation = metadata_bytes * 2
            self._context.reserve_external_memory(reservation)
            self._metadata_reservation = reservation
            self._context.before_data_read()
        self._file.seek(h["manifest_offset"])
        manifest_raw = self._file.read(h["manifest_size"])
        if self._context is not None:
            self._context.check_deadline()
            self._context.before_data_read()
        self._file.seek(h["index_offset"])
        index_raw = self._file.read(h["index_size"])
        if len(manifest_raw) != h["manifest_size"] or len(index_raw) != h["index_size"]:
            raise ValueError("Truncated metadata section")
        try:
            self.manifest = json.loads(manifest_raw.decode("utf-8"))
            index_obj = json.loads(index_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON metadata: {exc}") from exc
        if self._context is not None:
            self._context.check_deadline()

        if not isinstance(self.manifest, dict) or self.manifest.get("format") != "RFS2":
            raise ValueError("Manifest format marker is missing or invalid")
        if self.manifest.get("format_version") != "2.0":
            raise ValueError("Unsupported manifest format version")
        model_metadata = self.manifest.get("model", {})
        if not isinstance(model_metadata, dict):
            raise ValueError("Manifest model metadata must be an object")
        tensors = self.manifest.get("tensors")
        if not isinstance(tensors, list) or len(tensors) > MAX_TENSORS:
            raise ValueError("Manifest tensor list is missing or exceeds limit")
        chunks = index_obj.get("chunks") if isinstance(index_obj, dict) else None
        if not isinstance(chunks, list) or len(chunks) > MAX_CHUNKS:
            raise ValueError("Chunk index is missing or exceeds limit")

        self.tensors: dict[str, dict[str, Any]] = {}
        for tensor_index, tensor in enumerate(tensors):
            if self._context is not None and tensor_index % 128 == 0:
                self._context.check_deadline()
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
            if not isinstance(chunk_ids, list) or any(not isinstance(x, str) for x in chunk_ids):
                raise ValueError(f"Tensor {name}: invalid chunk reference list")
            self.tensors[name] = tensor

        self.chunks: dict[str, dict[str, Any]] = {}
        data_start = h["data_offset"]
        data_end = data_start + h["data_size"]
        ranges: list[tuple[int, int, str]] = []
        for chunk_index, chunk in enumerate(chunks):
            if self._context is not None and chunk_index % 128 == 0:
                self._context.check_deadline()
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

        for tensor_index, (name, tensor) in enumerate(self.tensors.items()):
            if self._context is not None and tensor_index % 128 == 0:
                self._context.check_deadline()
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
        self._file.seek(entry["offset"])
        encoded = self._file.read(entry["stored_size"])
        if len(encoded) != entry["stored_size"]:
            raise ValueError(f"Chunk {chunk_id}: truncated stored data")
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
        for chunk_id in tensor["chunks"]:
            yield self.read_chunk(chunk_id)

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

    def verify_integrity(
        self,
        *,
        context: Any = None,
        block_bytes: int = 4 * 1024 * 1024,
    ) -> bool:
        """Verify the container body hash in bounded, cancellable blocks."""
        if isinstance(block_bytes, bool) or not isinstance(block_bytes, int) or block_bytes <= 0:
            raise ValueError("block_bytes must be a positive integer")
        h = self.header
        self._file.seek(h["manifest_offset"])
        remaining = h["footer_offset"] - h["manifest_offset"]
        digest = hashlib.sha256()
        while remaining:
            requested = min(block_bytes, remaining)
            if context is not None:
                context.reserve_external_memory(requested)
            try:
                if context is not None:
                    context.before_data_block_read()
                block = self._file.read(requested)
            except Exception:
                if context is not None:
                    context.release_external_memory(requested)
                raise
            if context is not None and len(block) < requested:
                context.release_external_memory(requested - len(block))
            try:
                if not block:
                    raise ValueError("Unexpected EOF while verifying container digest")
                digest.update(block)
                remaining -= len(block)
                if context is not None:
                    context.check_deadline()
            finally:
                if context is not None:
                    context.release_external_memory(len(block))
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
        if not self._closed:
            self._file.close()
            self._closed = True

    def __enter__(self) -> "RFS2Reader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
