"""Physical RFSRF3 controlled-loss archive with explicit F4 numerics."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import tempfile
import threading
import zlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .format import canonical_json_bytes, strict_json_loads
from .fractal_approx import (
    decode_approximate_block,
    validate_approximate_descriptor,
)

RFSRF3_MAGIC = b"RFSRF3\r\n"
RFSRF3_FOOTER_MAGIC = b"RFS3END!"
RFSRF3_MAJOR = 3
RFSRF3_MINOR = 0
RFSRF3_HEADER = struct.Struct("<8sHHIQQQQQQI12s")
RFSRF3_HEADER_SIZE = RFSRF3_HEADER.size
RFSRF3_HEADER_CRC_OFFSET = 64
RFSRF3_FOOTER = struct.Struct("<8s32s")
RFSRF3_FOOTER_SIZE = RFSRF3_FOOTER.size
RFSRF3_MAX_MANIFEST_BYTES = 64 * 1024 * 1024
RFSRF3_MAX_BLOCKS = 2_000_000
RFSRF3_MAX_PAYLOADS = 16_000_000
RFSRF3_EXECUTION_CONTRACT = "rfsrf3-f4-materialized-v1"
RFSRF3_OPERATOR_CONTRACT = "f4-direct-factorized-v1-non-equivalent"
_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _sha256(raw: bytes | memoryview) -> str:
    return hashlib.sha256(raw).hexdigest()


def _validate_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX_SHA256.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def _canonical_array(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.hasobject or array.dtype.kind not in "fiub":
        raise TypeError(f"Unsupported RFSRF3 payload dtype: {array.dtype}")
    dtype = array.dtype
    if dtype.itemsize > 1:
        dtype = dtype.newbyteorder("<")
    return np.ascontiguousarray(array.astype(dtype, copy=False))


def _expected_payload_keys(descriptor: Mapping[str, Any]) -> set[str]:
    affine = descriptor.get("affine")
    residual = descriptor.get("residual")
    if not isinstance(affine, Mapping) or not isinstance(residual, Mapping):
        raise ValueError("Approximate descriptor has no affine/residual object")
    keys: set[str] = set()
    if affine.get("bias_mode") == "output_channel":
        keys.add(str(affine.get("bias_key")))
    kind = residual.get("kind")
    if kind == "low_rank":
        keys.update((str(residual.get("u_key")), str(residual.get("v_key"))))
    elif kind == "sparse_coo":
        keys.update((
            str(residual.get("rows_key")),
            str(residual.get("cols_key")),
            str(residual.get("values_key")),
        ))
    elif kind == "quantized_dense":
        keys.update((
            str(residual.get("values_key")),
            str(residual.get("scales_key")),
        ))
    elif kind != "none":
        raise ValueError(f"Unsupported RFSRF3 residual kind: {kind!r}")
    if any(not key or key == "None" for key in keys):
        raise ValueError("Approximate descriptor references an empty payload key")
    return keys


class RFSRF3Writer:
    """Atomic writer for a distinct, controlled-loss RFSRF3 physical archive.

    Payload arrays are streamed to a temporary spool one at a time. Descriptor
    metadata is retained in memory and canonicalized at finalize.
    """

    def __init__(
        self,
        output_path: str | os.PathLike[str],
        *,
        max_payload_bytes_per_block: int = 128 * 1024 * 1024,
        max_total_payload_bytes: int = 4 * 1024 * 1024 * 1024,
    ) -> None:
        for name, value in (
            ("max_payload_bytes_per_block", max_payload_bytes_per_block),
            ("max_total_payload_bytes", max_total_payload_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if max_payload_bytes_per_block > max_total_payload_bytes:
            raise ValueError("Per-block payload limit cannot exceed total payload limit")
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_payload_bytes_per_block = max_payload_bytes_per_block
        self.max_total_payload_bytes = max_total_payload_bytes
        fd, spool_name = tempfile.mkstemp(
            prefix=f".{self.output_path.name}.rfsrf3-data-",
            suffix=".tmp",
            dir=str(self.output_path.parent),
        )
        self._spool_path = Path(spool_name)
        self._spool = os.fdopen(fd, "w+b")
        self._blocks: list[dict[str, Any]] = []
        self._block_ids: set[str] = set()
        self._payload_count = 0
        self._total_payload_bytes = 0
        self._closed = False
        self._finalized = False

    def _ensure_open(self) -> None:
        if self._closed or self._finalized:
            raise RuntimeError("RFSRF3Writer is closed or finalized")

    def add_block(
        self,
        block_id: str,
        descriptor: Mapping[str, Any],
        payloads: Mapping[str, np.ndarray],
        *,
        source_archive_sha256: str,
        source_node_id: str,
        max_payload_bytes: int | None = None,
    ) -> None:
        self._ensure_open()
        if not isinstance(block_id, str) or not block_id or len(block_id) > 1024:
            raise ValueError("block_id must be a non-empty string of at most 1024 characters")
        if block_id in self._block_ids:
            raise ValueError(f"Duplicate RFSRF3 block_id: {block_id}")
        source_archive_sha256 = _validate_sha256(
            source_archive_sha256, "source_archive_sha256"
        )
        if (
            not isinstance(source_node_id, str) or not source_node_id
            or len(source_node_id) > 1024
        ):
            raise ValueError("source_node_id must be a non-empty string of at most 1024 characters")
        if not isinstance(descriptor, Mapping):
            raise TypeError("descriptor must be a mapping")
        if not isinstance(payloads, Mapping):
            raise TypeError("payloads must be a mapping")
        per_block_limit = (
            self.max_payload_bytes_per_block if max_payload_bytes is None
            else max_payload_bytes
        )
        if isinstance(per_block_limit, bool) or not isinstance(per_block_limit, int) or per_block_limit <= 0:
            raise ValueError("max_payload_bytes must be a positive integer")
        if per_block_limit > self.max_payload_bytes_per_block:
            raise ValueError("Per-block payload limit exceeds the Writer configured maximum")

        payload_total = sum(
            int(np.asarray(value).nbytes) for value in payloads.values()
            if isinstance(value, np.ndarray)
        )
        if payload_total > per_block_limit:
            raise MemoryError(
                f"Block payload arrays require {payload_total} bytes; "
                f"max_payload_bytes={per_block_limit}"
            )
        if self._total_payload_bytes + payload_total > self.max_total_payload_bytes:
            raise MemoryError(
                "RFSRF3 archive payloads exceed max_total_payload_bytes"
            )

        validate_approximate_descriptor(
            descriptor, payloads, max_payload_bytes=per_block_limit
        )
        expected_keys = _expected_payload_keys(descriptor)
        if set(payloads) != expected_keys:
            raise ValueError("RFSRF3 payload names do not match descriptor references")
        descriptor_copy = json.loads(canonical_json_bytes(dict(descriptor)).decode("utf-8"))

        payload_entries: list[dict[str, Any]] = []
        block_payload_bytes = 0
        spool_checkpoint = int(self._spool.tell())
        payload_count_checkpoint = self._payload_count
        total_payload_checkpoint = self._total_payload_bytes
        try:
            for key in sorted(expected_keys):
                array = _canonical_array(payloads[key])
                raw_view = memoryview(array).cast("B")
                raw_size = len(raw_view)
                if raw_size <= 0:
                    raise ValueError(f"RFSRF3 payload {key!r} is empty")
                block_payload_bytes += raw_size
                if block_payload_bytes > per_block_limit:
                    raise MemoryError(
                        f"Block payload arrays exceed max_payload_bytes={per_block_limit}"
                    )
                if self._total_payload_bytes + raw_size > self.max_total_payload_bytes:
                    raise MemoryError("RFSRF3 archive payloads exceed max_total_payload_bytes")
                offset = int(self._spool.tell())
                digest = hashlib.sha256(raw_view).hexdigest()
                crc = zlib.crc32(raw_view) & 0xFFFFFFFF
                self._spool.write(raw_view)
                payload_entries.append({
                    "key": key,
                    "codec": "raw",
                    "offset": offset,
                    "stored_size": raw_size,
                    "raw_size": raw_size,
                    "dtype": array.dtype.str,
                    "shape": [int(dim) for dim in array.shape],
                    "sha256": digest,
                    "crc32": crc,
                })
                self._payload_count += 1
                self._total_payload_bytes += raw_size
        except Exception:
            self._spool.seek(spool_checkpoint)
            self._spool.truncate(spool_checkpoint)
            self._payload_count = payload_count_checkpoint
            self._total_payload_bytes = total_payload_checkpoint
            raise

        self._blocks.append({
            "block_id": block_id,
            "source": {
                "format": "RFSRF2",
                "archive_sha256": source_archive_sha256,
                "node_id": source_node_id,
                "source_tensor_sha256": descriptor_copy["source"]["sha256"],
                "transform": descriptor_copy["source"]["transform"],
            },
            "descriptor": descriptor_copy,
            "payloads": payload_entries,
        })
        self._block_ids.add(block_id)

    def finalize(self) -> Path:
        self._ensure_open()
        if len(self._blocks) > RFSRF3_MAX_BLOCKS:
            raise ValueError("RFSRF3 block count exceeds format limit")
        if self._payload_count > RFSRF3_MAX_PAYLOADS:
            raise ValueError("RFSRF3 payload count exceeds format limit")
        manifest = {
            "format": "RFSRF3",
            "format_version": "3.0",
            "execution_contract": RFSRF3_EXECUTION_CONTRACT,
            "operator_contract": RFSRF3_OPERATOR_CONTRACT,
            "lossless": False,
            "blocks": self._blocks,
            "summary": {
                "block_count": len(self._blocks),
                "payload_count": self._payload_count,
                "payload_bytes": self._total_payload_bytes,
            },
        }
        manifest_bytes = canonical_json_bytes(manifest)
        if len(manifest_bytes) > RFSRF3_MAX_MANIFEST_BYTES:
            raise ValueError("RFSRF3 manifest exceeds 64 MiB format limit")
        manifest_offset = RFSRF3_HEADER_SIZE
        manifest_size = len(manifest_bytes)
        payload_offset = manifest_offset + manifest_size
        payload_size = self._total_payload_bytes
        footer_offset = payload_offset + payload_size
        file_size = footer_offset + RFSRF3_FOOTER_SIZE

        raw_header = bytearray(RFSRF3_HEADER.pack(
            RFSRF3_MAGIC, RFSRF3_MAJOR, RFSRF3_MINOR, RFSRF3_HEADER_SIZE,
            manifest_offset, manifest_size, payload_offset, payload_size,
            footer_offset, file_size, 0, b"\x00" * 12,
        ))
        crc = zlib.crc32(raw_header) & 0xFFFFFFFF
        struct.pack_into("<I", raw_header, RFSRF3_HEADER_CRC_OFFSET, crc)

        fd, temp_name = tempfile.mkstemp(
            prefix=f".{self.output_path.name}.rfsrf3-build-",
            suffix=".tmp",
            dir=str(self.output_path.parent),
        )
        temp_path = Path(temp_name)
        digest = hashlib.sha256()
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(raw_header)
                out.write(manifest_bytes)
                digest.update(manifest_bytes)
                self._spool.flush()
                self._spool.seek(0)
                while True:
                    block = self._spool.read(1024 * 1024)
                    if not block:
                        break
                    out.write(block)
                    digest.update(block)
                out.write(RFSRF3_FOOTER_MAGIC)
                out.write(digest.digest())
                out.flush()
                os.fsync(out.fileno())
            os.replace(temp_path, self.output_path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
        finally:
            self.close()
        self._finalized = True
        return self.output_path

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._spool.close()
            finally:
                self._spool_path.unlink(missing_ok=True)

    def __enter__(self) -> "RFSRF3Writer":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class RFSRF3Reader:
    """Bounded reader for physical RFSRF3 controlled-loss archives."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        verify_footer: bool = True,
        max_manifest_bytes: int = RFSRF3_MAX_MANIFEST_BYTES,
        max_payload_bytes: int = 128 * 1024 * 1024,
    ) -> None:
        for name, value in (
            ("max_manifest_bytes", max_manifest_bytes),
            ("max_payload_bytes", max_payload_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.path = Path(path)
        self.max_payload_bytes = max_payload_bytes
        self._file = self.path.open("rb")
        self._lock = threading.RLock()
        self._closed = False
        try:
            self._load_manifest(max_manifest_bytes=max_manifest_bytes)
            if verify_footer:
                self.verify_footer()
        except Exception:
            self.close()
            raise

    def _ensure_open(self) -> None:
        if self._closed or self._file.closed:
            raise RuntimeError("RFSRF3Reader is closed")

    def _read_at(self, offset: int, size: int) -> bytes:
        with self._lock:
            self._ensure_open()
            self._file.seek(offset)
            raw = self._file.read(size)
        if len(raw) != size:
            raise ValueError("Truncated RFSRF3 archive section")
        return raw

    def _load_manifest(self, *, max_manifest_bytes: int) -> None:
        with self._lock:
            self._file.seek(0, os.SEEK_END)
            actual_size = self._file.tell()
        if actual_size < RFSRF3_HEADER_SIZE + RFSRF3_FOOTER_SIZE:
            raise ValueError("RFSRF3 archive is too small")
        raw_header = self._read_at(0, RFSRF3_HEADER_SIZE)
        fields = RFSRF3_HEADER.unpack(raw_header)
        (
            magic, major, minor, header_size, manifest_offset, manifest_size,
            payload_offset, payload_size, footer_offset, file_size, stored_crc,
            reserved,
        ) = fields
        if magic != RFSRF3_MAGIC:
            raise ValueError("RFSRF3 magic mismatch")
        if major != RFSRF3_MAJOR or minor != RFSRF3_MINOR:
            raise ValueError(f"Unsupported RFSRF3 version: {major}.{minor}")
        if header_size != RFSRF3_HEADER_SIZE or reserved != b"\x00" * 12:
            raise ValueError("Unsupported RFSRF3 header layout")
        crc_check = bytearray(raw_header)
        struct.pack_into("<I", crc_check, RFSRF3_HEADER_CRC_OFFSET, 0)
        if zlib.crc32(crc_check) & 0xFFFFFFFF != stored_crc:
            raise ValueError("RFSRF3 header CRC32 mismatch")
        if file_size != actual_size:
            raise ValueError("RFSRF3 file size does not match header")
        if manifest_offset != RFSRF3_HEADER_SIZE or manifest_size > max_manifest_bytes:
            raise ValueError("RFSRF3 manifest offset/size is invalid")
        if manifest_offset + manifest_size != payload_offset:
            raise ValueError("RFSRF3 manifest/payload offsets are inconsistent")
        if payload_offset + payload_size != footer_offset:
            raise ValueError("RFSRF3 payload/footer offsets are inconsistent")
        if footer_offset + RFSRF3_FOOTER_SIZE != file_size:
            raise ValueError("RFSRF3 footer/file-size offsets are inconsistent")

        manifest_bytes = self._read_at(manifest_offset, manifest_size)
        self.manifest = strict_json_loads(manifest_bytes, section="RFSRF3 manifest")
        if not isinstance(self.manifest, dict) or self.manifest.get("format") != "RFSRF3":
            raise ValueError("RFSRF3 manifest format marker is missing")
        if self.manifest.get("format_version") != "3.0":
            raise ValueError("Unsupported RFSRF3 manifest version")
        if self.manifest.get("execution_contract") != RFSRF3_EXECUTION_CONTRACT:
            raise ValueError("Unsupported RFSRF3 materialized execution contract")
        if self.manifest.get("operator_contract") != RFSRF3_OPERATOR_CONTRACT:
            raise ValueError("Unsupported RFSRF3 direct operator contract")
        if self.manifest.get("lossless") is not False:
            raise ValueError("RFSRF3 must explicitly declare lossless=false")
        blocks = self.manifest.get("blocks")
        if not isinstance(blocks, list) or len(blocks) > RFSRF3_MAX_BLOCKS:
            raise ValueError("RFSRF3 block list is missing or exceeds limit")
        self.manifest_offset = manifest_offset
        self.payload_offset = payload_offset
        self.payload_size = payload_size
        self.footer_offset = footer_offset
        self.blocks: dict[str, dict[str, Any]] = {}
        next_payload_offset = 0
        payload_count = 0
        for block in blocks:
            if not isinstance(block, dict):
                raise ValueError("RFSRF3 block entry must be an object")
            block_id = block.get("block_id")
            if not isinstance(block_id, str) or not block_id or block_id in self.blocks:
                raise ValueError("RFSRF3 block IDs must be non-empty and unique")
            source = block.get("source")
            if not isinstance(source, dict) or source.get("format") != "RFSRF2":
                raise ValueError(f"RFSRF3 block {block_id}: source must locate an RFSRF2 node")
            _validate_sha256(source.get("archive_sha256"), "source.archive_sha256")
            _validate_sha256(source.get("source_tensor_sha256"), "source.source_tensor_sha256")
            if not isinstance(source.get("node_id"), str) or not source["node_id"]:
                raise ValueError(f"RFSRF3 block {block_id}: source.node_id is invalid")
            descriptor = block.get("descriptor")
            if not isinstance(descriptor, dict):
                raise ValueError(f"RFSRF3 block {block_id}: descriptor is missing")
            validate_approximate_descriptor(descriptor, None)
            if source["source_tensor_sha256"] != descriptor["source"]["sha256"]:
                raise ValueError(f"RFSRF3 block {block_id}: source locator digest disagrees with descriptor")
            if source.get("transform") != descriptor["source"]["transform"]:
                raise ValueError(f"RFSRF3 block {block_id}: source locator transform disagrees with descriptor")
            payloads = block.get("payloads")
            if not isinstance(payloads, list):
                raise ValueError(f"RFSRF3 block {block_id}: payload list is missing")
            entries_by_key: dict[str, dict[str, Any]] = {}
            block_payload_bytes = 0
            for entry in payloads:
                payload_count += 1
                if payload_count > RFSRF3_MAX_PAYLOADS:
                    raise ValueError("RFSRF3 payload count exceeds format limit")
                if not isinstance(entry, dict):
                    raise ValueError(f"RFSRF3 block {block_id}: payload entry must be an object")
                key = entry.get("key")
                if not isinstance(key, str) or not key or key in entries_by_key:
                    raise ValueError(f"RFSRF3 block {block_id}: payload keys must be unique")
                if entry.get("codec") != "raw":
                    raise ValueError(f"RFSRF3 payload {key}: unsupported codec")
                offset = entry.get("offset")
                stored = entry.get("stored_size")
                raw_size = entry.get("raw_size")
                if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (offset, stored, raw_size)):
                    raise ValueError(f"RFSRF3 payload {key}: invalid offsets or sizes")
                if offset != next_payload_offset or stored != raw_size or raw_size <= 0:
                    raise ValueError(f"RFSRF3 payload {key}: payload bytes have a gap, overlap or empty data")
                if raw_size > self.max_payload_bytes:
                    raise ValueError(f"RFSRF3 payload {key}: raw bytes exceed Reader limit")
                dtype_value = entry.get("dtype")
                try:
                    dtype = np.dtype(dtype_value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"RFSRF3 payload {key}: invalid dtype") from exc
                if (
                    dtype.hasobject or dtype.kind not in "fiub" or dtype.itemsize <= 0
                    or (dtype.itemsize > 1 and dtype.byteorder == ">")
                ):
                    raise ValueError(f"RFSRF3 payload {key}: unsupported/non-canonical dtype")
                shape = entry.get("shape")
                if (
                    not isinstance(shape, list)
                    or any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape)
                ):
                    raise ValueError(f"RFSRF3 payload {key}: invalid shape")
                if math.prod(shape) * dtype.itemsize != raw_size:
                    raise ValueError(f"RFSRF3 payload {key}: shape/dtype size mismatch")
                _validate_sha256(entry.get("sha256"), f"payload {key}.sha256")
                crc = entry.get("crc32")
                if isinstance(crc, bool) or not isinstance(crc, int) or not 0 <= crc <= 0xFFFFFFFF:
                    raise ValueError(f"RFSRF3 payload {key}: invalid CRC32")
                entries_by_key[key] = entry
                block_payload_bytes += raw_size
                next_payload_offset += raw_size
            if set(entries_by_key) != _expected_payload_keys(descriptor):
                raise ValueError(f"RFSRF3 block {block_id}: payload keys do not match descriptor")
            if block_payload_bytes > self.max_payload_bytes:
                raise ValueError(f"RFSRF3 block {block_id}: payload total exceeds Reader limit")
            self.blocks[block_id] = block
        if next_payload_offset != payload_size:
            raise ValueError("RFSRF3 payload descriptors do not cover the complete payload section")
        summary = self.manifest.get("summary")
        if (
            not isinstance(summary, dict)
            or summary.get("block_count") != len(blocks)
            or summary.get("payload_count") != payload_count
            or summary.get("payload_bytes") != payload_size
        ):
            raise ValueError("RFSRF3 manifest summary does not match block/payload inventory")

    def verify_footer(self) -> None:
        digest = hashlib.sha256()
        position = self.manifest_offset
        remaining = self.footer_offset - self.manifest_offset
        while remaining:
            size = min(4 * 1024 * 1024, remaining)
            block = self._read_at(position, size)
            digest.update(block)
            position += size
            remaining -= size
        footer = self._read_at(self.footer_offset, RFSRF3_FOOTER_SIZE)
        marker, expected = RFSRF3_FOOTER.unpack(footer)
        if marker != RFSRF3_FOOTER_MAGIC:
            raise ValueError("RFSRF3 footer marker is invalid")
        if digest.digest() != expected:
            raise ValueError("RFSRF3 footer SHA-256 mismatch")

    def list_blocks(self) -> list[dict[str, Any]]:
        return [
            {
                "block_id": block_id,
                "source": dict(block["source"]),
                "shape": list(block["descriptor"]["shape"]),
                "dtype": block["descriptor"]["dtype"],
                "profile": block["descriptor"]["profile"],
                "error": dict(block["descriptor"]["error"]),
            }
            for block_id, block in self.blocks.items()
        ]

    def get_descriptor(self, block_id: str) -> dict[str, Any]:
        try:
            return json.loads(canonical_json_bytes(self.blocks[block_id]["descriptor"]))
        except KeyError as exc:
            raise KeyError(f"Unknown RFSRF3 block: {block_id}") from exc

    def read_payload(self, block_id: str, key: str) -> np.ndarray:
        try:
            block = self.blocks[block_id]
        except KeyError as exc:
            raise KeyError(f"Unknown RFSRF3 block: {block_id}") from exc
        entries = {item["key"]: item for item in block["payloads"]}
        try:
            entry = entries[key]
        except KeyError as exc:
            raise KeyError(f"Unknown RFSRF3 payload {key!r} for {block_id}") from exc
        raw = self._read_at(
            self.payload_offset + entry["offset"], entry["stored_size"]
        )
        if _sha256(raw) != entry["sha256"]:
            raise ValueError(f"RFSRF3 payload SHA-256 mismatch: {block_id}/{key}")
        if zlib.crc32(raw) & 0xFFFFFFFF != entry["crc32"]:
            raise ValueError(f"RFSRF3 payload CRC32 mismatch: {block_id}/{key}")
        dtype = np.dtype(entry["dtype"])
        return np.frombuffer(raw, dtype=dtype).reshape(tuple(entry["shape"])).copy()

    def decode_block(
        self,
        block_id: str,
        source_values: np.ndarray,
        *,
        source_archive_sha256: str,
        source_node_id: str,
        max_output_bytes: int = 64 * 1024 * 1024,
    ) -> np.ndarray:
        try:
            block = self.blocks[block_id]
        except KeyError as exc:
            raise KeyError(f"Unknown RFSRF3 block: {block_id}") from exc
        source = block["source"]
        if _validate_sha256(source_archive_sha256, "source_archive_sha256") != source["archive_sha256"]:
            raise ValueError("Resolved source archive SHA-256 does not match RFSRF3 locator")
        if source_node_id != source["node_id"]:
            raise ValueError("Resolved RFSRF2 node ID does not match RFSRF3 locator")
        payload_arrays = {
            entry["key"]: self.read_payload(block_id, entry["key"])
            for entry in block["payloads"]
        }
        return decode_approximate_block(
            source_values,
            block["descriptor"],
            payload_arrays,
            max_output_bytes=max_output_bytes,
            max_payload_bytes=self.max_payload_bytes,
        )

    def verify_all(self) -> dict[str, Any]:
        payload_bytes = 0
        payload_count = 0
        for block_id, block in self.blocks.items():
            for entry in block["payloads"]:
                array = self.read_payload(block_id, entry["key"])
                payload_bytes += int(array.nbytes)
                payload_count += 1
        self.verify_footer()
        return {
            "ok": True,
            "format": "RFSRF3",
            "version": "3.0",
            "block_count": len(self.blocks),
            "payload_count": payload_count,
            "payload_bytes": payload_bytes,
            "execution_contract": RFSRF3_EXECUTION_CONTRACT,
            "operator_contract": RFSRF3_OPERATOR_CONTRACT,
        }

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._file.close()

    def __enter__(self) -> "RFSRF3Reader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = [
    "RFSRF3Writer",
    "RFSRF3Reader",
    "RFSRF3_MAGIC",
    "RFSRF3_EXECUTION_CONTRACT",
    "RFSRF3_OPERATOR_CONTRACT",
]
