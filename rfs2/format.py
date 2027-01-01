"""RFS2 container format constants and low-level helpers."""
from __future__ import annotations

import hashlib
import json
import struct
import zlib
from typing import Any

MAGIC = b"RFS2\r\n\x1a\n"
FOOTER_MAGIC = b"RFS2END!"
MAJOR_VERSION = 2
MINOR_VERSION = 0

# 96-byte fixed header. CRC32 is at byte offset 84 and is calculated with
# that field zeroed. All integers are little-endian.
HEADER_STRUCT = struct.Struct("<8sHHIIQQQQQQQQI8s")
HEADER_SIZE = HEADER_STRUCT.size
HEADER_CRC_OFFSET = 84
FOOTER_STRUCT = struct.Struct("<8s32s")
FOOTER_SIZE = FOOTER_STRUCT.size

MAX_MANIFEST_SIZE = 64 * 1024 * 1024
MAX_INDEX_SIZE = 64 * 1024 * 1024
# Version 2.1 uses independently hashed JSON pages and a small page directory.
MAX_PAGED_INDEX_SIZE = 8 * 1024 * 1024 * 1024
PAGED_INDEX_MINOR_VERSION = 1
# Keep the writer's largest emitted chunk compatible with the default reader.
DEFAULT_MAX_CHUNK_RAW_BYTES = 64 * 1024 * 1024
MAX_TENSORS = 2_000_000
MAX_CHUNKS = 8_000_000

DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F16": 2,
    "BF16": 2,
    "U16": 2,
    "I16": 2,
    "F32": 4,
    "U32": 4,
    "I32": 4,
    "F64": 8,
    "U64": 8,
    "I64": 8,
}


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize stable UTF-8 JSON, rejecting NaN and Infinity."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting duplicate keys at every depth."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def strict_json_loads(raw: bytes, *, section: str) -> Any:
    """Decode UTF-8 JSON, rejecting duplicate keys and NaN/Infinity values.

    Python's default ``json.loads`` accepts duplicate object keys (keeping the
    last value) and non-standard numeric constants. Neither is valid in the
    canonical RFS2 metadata contract, so archive readers fail closed instead.
    """
    try:
        text = raw.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid {section} JSON: {exc}") from exc


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_header(
    *,
    manifest_offset: int,
    manifest_size: int,
    data_offset: int,
    data_size: int,
    index_offset: int,
    index_size: int,
    footer_offset: int,
    file_size: int,
    flags: int = 0,
    minor: int = MINOR_VERSION,
) -> bytes:
    if isinstance(minor, bool) or not isinstance(minor, int) or not 0 <= minor <= PAGED_INDEX_MINOR_VERSION:
        raise ValueError("Unsupported RFS2 minor version")
    values = (
        MAGIC,
        MAJOR_VERSION,
        minor,
        HEADER_SIZE,
        flags,
        manifest_offset,
        manifest_size,
        data_offset,
        data_size,
        index_offset,
        index_size,
        footer_offset,
        file_size,
        0,
        b"\x00" * 8,
    )
    raw = bytearray(HEADER_STRUCT.pack(*values))
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    struct.pack_into("<I", raw, HEADER_CRC_OFFSET, crc)
    return bytes(raw)


def parse_header(raw: bytes) -> dict[str, int]:
    if len(raw) != HEADER_SIZE:
        raise ValueError(f"Invalid header length: expected {HEADER_SIZE}, got {len(raw)}")
    fields = HEADER_STRUCT.unpack(raw)
    (
        magic,
        major,
        minor,
        header_size,
        flags,
        manifest_offset,
        manifest_size,
        data_offset,
        data_size,
        index_offset,
        index_size,
        footer_offset,
        file_size,
        stored_crc,
        reserved,
    ) = fields

    if magic != MAGIC:
        raise ValueError("Not an RFS2 file: magic mismatch")
    if major != MAJOR_VERSION:
        raise ValueError(f"Unsupported RFS2 major version: {major}")
    if header_size != HEADER_SIZE:
        raise ValueError(f"Unsupported header size: {header_size}")
    if reserved != b"\x00" * 8:
        raise ValueError("Reserved header bytes are not zero")

    check = bytearray(raw)
    struct.pack_into("<I", check, HEADER_CRC_OFFSET, 0)
    actual_crc = zlib.crc32(check) & 0xFFFFFFFF
    if actual_crc != stored_crc:
        raise ValueError("Header CRC32 mismatch")

    return {
        "major": major,
        "minor": minor,
        "flags": flags,
        "manifest_offset": manifest_offset,
        "manifest_size": manifest_size,
        "data_offset": data_offset,
        "data_size": data_size,
        "index_offset": index_offset,
        "index_size": index_size,
        "footer_offset": footer_offset,
        "file_size": file_size,
    }
