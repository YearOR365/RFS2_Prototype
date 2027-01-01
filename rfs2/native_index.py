"""Native RFS2 disk index and blob spool primitives.

These are scratch/on-disk structures owned by RFS2. They do not delegate
indexing, transactions or recovery to an external database engine.
"""
from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import threading
import zlib
from pathlib import Path
from typing import Iterator

_INDEX_MAGIC = b"RFSIDX02"
_INDEX_VERSION = 2
_HEADER = struct.Struct("<8sIIQQQII16s")
_SLOT = struct.Struct("<16sQ")
_LOG_MAGIC = b"RFSLOG02"
_LOG_HEADER = struct.Struct("<8sII16s")
_RECORD_MAGIC = b"RIDX"
_RECORD = struct.Struct("<4s16sQIII")
_BLOB_MAGIC = b"RFSBLB01"
_BLOB_VERSION = 1
_BLOB_HEADER = struct.Struct("<8sII16s")
_BLOB_RECORD_MAGIC = b"RBLO"
_BLOB_RECORD = struct.Struct("<4sQ I 32s")
_MAX_KEY_BYTES = 1024 * 1024
_MAX_VALUE_BYTES = 256 * 1024 * 1024


def _record_crc(
    digest: bytes,
    previous: int,
    key_size: int,
    value_size: int,
    key: bytes,
    value: bytes,
) -> int:
    """Protect identity, duplicate-chain pointer, lengths and both payloads."""
    metadata = struct.pack("<16sQII", digest, previous, key_size, value_size)
    return zlib.crc32(metadata + key + value) & 0xFFFFFFFF


def _next_power_of_two(value: int) -> int:
    result = 16
    while result < value:
        result <<= 1
    return result


class NativeDiskIndex:
    """RFS2-owned append-only multimap with a disk-resident hash table.

    The hash table uses open addressing. Each occupied slot stores a truncated
    SHA-256 key fingerprint and the newest record offset. Duplicate values are
    linked through previous-record offsets in the append-only journal.

    The journal is authoritative. On reopen the hash table is rebuilt by
    scanning and validating the journal. An incomplete final record is
    truncated to the last complete record; a checksum failure in a complete
    record is treated as corruption and fails closed.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        initial_capacity: int = 1024,
        create: bool = True,
        max_key_bytes: int = _MAX_KEY_BYTES,
        max_value_bytes: int = _MAX_VALUE_BYTES,
    ) -> None:
        for name, value in (
            ("initial_capacity", initial_capacity),
            ("max_key_bytes", max_key_bytes),
            ("max_value_bytes", max_value_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if max_key_bytes > _MAX_KEY_BYTES or max_value_bytes > _MAX_VALUE_BYTES:
            raise ValueError("NativeDiskIndex key/value limits exceed implementation hard limits")
        self.path = Path(path)
        self.log_path = Path(str(self.path) + ".log")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_key_bytes = max_key_bytes
        self.max_value_bytes = max_value_bytes
        self._lock = threading.RLock()
        self._closed = False
        self._table = None
        self._log = None
        self.capacity = _next_power_of_two(initial_capacity)
        self.record_count = 0
        self.key_count = 0

        if create:
            if self.path.exists() or self.log_path.exists():
                raise FileExistsError(f"Native RFS2 index already exists: {self.path}")
            try:
                self._table = self.path.open("x+b")
                self._log = self.log_path.open("x+b")
                self._write_log_header()
                self._reset_table(self.capacity)
                self._write_header()
            except Exception:
                self.close(remove=True)
                raise
        else:
            self._table = self.path.open("r+b")
            self._log = self.log_path.open("r+b")
            self._open_existing()

    def _ensure_open(self) -> None:
        if self._closed or self._table is None or self._log is None:
            raise RuntimeError("NativeDiskIndex is closed")

    def _write_log_header(self) -> None:
        assert self._log is not None
        self._log.seek(0)
        self._log.write(_LOG_HEADER.pack(_LOG_MAGIC, _INDEX_VERSION, _LOG_HEADER.size, b"\0" * 16))
        self._log.flush()

    def _write_header(self) -> None:
        assert self._table is not None
        raw = _HEADER.pack(
            _INDEX_MAGIC, _INDEX_VERSION, 0, self.capacity,
            self.record_count, self.key_count, 0, 0, b"\0" * 16,
        )
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        raw = _HEADER.pack(
            _INDEX_MAGIC, _INDEX_VERSION, 0, self.capacity,
            self.record_count, self.key_count, crc, 0, b"\0" * 16,
        )
        self._table.seek(0)
        self._table.write(raw)

    def _read_header(self) -> tuple[int, int, int]:
        assert self._table is not None
        self._table.seek(0)
        raw = self._table.read(_HEADER.size)
        if len(raw) != _HEADER.size:
            raise ValueError("Native RFS2 index header is truncated")
        magic, version, flags, capacity, records, keys, stored_crc, reserved32, reserved16 = _HEADER.unpack(raw)
        if magic != _INDEX_MAGIC or version != _INDEX_VERSION:
            raise ValueError("Native RFS2 index magic/version mismatch")
        if flags != 0 or reserved32 != 0 or reserved16 != b"\0" * 16:
            raise ValueError("Native RFS2 index header has unsupported flags/reserved bytes")
        check = _HEADER.pack(
            magic, version, flags, capacity, records, keys, 0, reserved32, reserved16
        )
        if zlib.crc32(check) & 0xFFFFFFFF != stored_crc:
            raise ValueError("Native RFS2 index header CRC32 mismatch")
        if capacity < 16 or capacity & (capacity - 1):
            raise ValueError("Native RFS2 index capacity is not a power of two")
        expected_size = _HEADER.size + capacity * _SLOT.size
        if self._table.seek(0, os.SEEK_END) != expected_size:
            raise ValueError("Native RFS2 hash table size does not match header")
        return capacity, records, keys

    def _validate_log_header(self) -> None:
        assert self._log is not None
        self._log.seek(0)
        raw = self._log.read(_LOG_HEADER.size)
        if len(raw) != _LOG_HEADER.size:
            raise ValueError("Native RFS2 index journal header is truncated")
        magic, version, header_size, reserved = _LOG_HEADER.unpack(raw)
        if (
            magic != _LOG_MAGIC or version != _INDEX_VERSION
            or header_size != _LOG_HEADER.size or reserved != b"\0" * 16
        ):
            raise ValueError("Native RFS2 index journal magic/version mismatch")

    def _reset_table(self, capacity: int) -> None:
        assert self._table is not None
        self.capacity = capacity
        self._table.seek(0)
        self._table.truncate(0)
        self._table.truncate(_HEADER.size + capacity * _SLOT.size)
        self.record_count = 0
        self.key_count = 0
        self._write_header()

    def _read_record(self, offset: int) -> tuple[bytes, bytes, int, bytes]:
        assert self._log is not None
        if offset < _LOG_HEADER.size:
            raise ValueError("Native RFS2 index record offset is outside journal")
        self._log.seek(offset)
        raw_header = self._log.read(_RECORD.size)
        if len(raw_header) != _RECORD.size:
            raise ValueError("Native RFS2 index record header is truncated")
        magic, digest, previous, key_size, value_size, checksum = _RECORD.unpack(raw_header)
        if magic != _RECORD_MAGIC:
            raise ValueError("Native RFS2 index record magic mismatch")
        if key_size > self.max_key_bytes or value_size > self.max_value_bytes:
            raise ValueError("Native RFS2 index record exceeds configured key/value limit")
        if previous and previous >= offset:
            raise ValueError("Native RFS2 index duplicate chain points forward")
        key = self._log.read(key_size)
        value = self._log.read(value_size)
        if len(key) != key_size or len(value) != value_size:
            raise ValueError("Native RFS2 index record payload is truncated")
        if hashlib.sha256(key).digest()[:16] != digest:
            raise ValueError("Native RFS2 index key digest mismatch")
        if _record_crc(digest, previous, key_size, value_size, key, value) != checksum:
            raise ValueError("Native RFS2 index record CRC32 mismatch")
        return key, value, previous, digest

    def _find_slot(
        self, digest: bytes, key: bytes
    ) -> tuple[int, int, bool]:
        assert self._table is not None
        start = int.from_bytes(digest[:8], "little") & (self.capacity - 1)
        for probe in range(self.capacity):
            slot_index = (start + probe) & (self.capacity - 1)
            position = _HEADER.size + slot_index * _SLOT.size
            self._table.seek(position)
            raw = self._table.read(_SLOT.size)
            if len(raw) != _SLOT.size:
                raise ValueError("Native RFS2 hash slot is truncated")
            slot_hash, head_offset = _SLOT.unpack(raw)
            if head_offset == 0:
                return slot_index, 0, False
            if slot_hash == digest:
                stored_key, _value, _previous, _digest = self._read_record(head_offset)
                if stored_key == key:
                    return slot_index, head_offset, True
        raise RuntimeError("Native RFS2 hash table is full")

    def _write_slot(self, slot_index: int, digest: bytes, record_offset: int) -> None:
        assert self._table is not None
        self._table.seek(_HEADER.size + slot_index * _SLOT.size)
        self._table.write(_SLOT.pack(digest, record_offset))

    def _recover_into_table(self) -> None:
        assert self._log is not None
        self._validate_log_header()
        self._reset_table(self.capacity)
        self._log.seek(_LOG_HEADER.size)
        log_end = self._log.seek(0, os.SEEK_END)
        position = _LOG_HEADER.size
        last_good = position
        while position < log_end:
            remaining = log_end - position
            if remaining < _RECORD.size:
                self._log.truncate(last_good)
                break
            self._log.seek(position)
            raw_header = self._log.read(_RECORD.size)
            magic, digest, previous, key_size, value_size, checksum = _RECORD.unpack(raw_header)
            if magic != _RECORD_MAGIC:
                raise ValueError(f"Native RFS2 index journal corruption at offset {position}")
            if key_size > self.max_key_bytes or value_size > self.max_value_bytes:
                raise ValueError("Native RFS2 index journal record exceeds configured size limit")
            record_end = position + _RECORD.size + key_size + value_size
            if record_end > log_end:
                self._log.truncate(last_good)
                break
            key = self._log.read(key_size)
            value = self._log.read(value_size)
            if hashlib.sha256(key).digest()[:16] != digest:
                raise ValueError(f"Native RFS2 index key digest mismatch at offset {position}")
            if _record_crc(digest, previous, key_size, value_size, key, value) != checksum:
                raise ValueError(f"Native RFS2 index record CRC32 mismatch at offset {position}")
            if previous:
                if previous >= position:
                    raise ValueError("Native RFS2 index duplicate chain points forward")
                previous_key, _previous_value, _previous_link, _previous_digest = (
                    self._read_record(previous)
                )
                if previous_key != key:
                    raise ValueError("Native RFS2 index duplicate chain points to a different key")
            slot_index, old_head, existed = self._find_slot(digest, key)
            if not existed:
                self.key_count += 1
            self._write_slot(slot_index, digest, position)
            self.record_count += 1
            position = record_end
            last_good = position
        self._write_header()
        self._table.flush()
        self._log.flush()

    def _open_existing(self) -> None:
        self._ensure_open()
        self._validate_log_header()
        try:
            table_capacity, _old_records, _old_keys = self._read_header()
            self.capacity = table_capacity
        except ValueError:
            # The append journal is authoritative. If the disposable hash
            # table header/slots were torn, rebuild a safely oversized sparse
            # table from the validated record log.
            assert self._log is not None
            log_size = self._log.seek(0, os.SEEK_END)
            approximate_records = max(
                1, (log_size - _LOG_HEADER.size) // (_RECORD.size + 1)
            )
            self.capacity = _next_power_of_two(
                max(1024, approximate_records * 2)
            )
            assert self._table is not None
            self._table.seek(0)
            self._table.truncate(0)
        self._recover_into_table()

    def _resize(self) -> None:
        assert self._table is not None
        old_table = self._table
        temporary = Path(str(self.path) + ".grow")
        try:
            with temporary.open("w+b") as new_table:
                old_capacity = self.capacity
                self.capacity *= 2
                new_table.truncate(_HEADER.size + self.capacity * _SLOT.size)
                self._table = new_table
                # Rebuild slot heads from the authoritative journal. Record
                # offsets and duplicate chains remain stable in the log file.
                self.record_count = 0
                self.key_count = 0
                assert self._log is not None
                self._log.seek(_LOG_HEADER.size)
                end = self._log.seek(0, os.SEEK_END)
                position = _LOG_HEADER.size
                while position < end:
                    key, _value, _previous, digest = self._read_record(position)
                    slot_index, _head, existed = self._find_slot(digest, key)
                    if not existed:
                        self.key_count += 1
                    self._write_slot(slot_index, digest, position)
                    self.record_count += 1
                    self._log.seek(position)
                    raw = self._log.read(_RECORD.size)
                    _magic, _digest, _previous, key_len, value_len, _crc = _RECORD.unpack(raw)
                    position += _RECORD.size + key_len + value_len
                self._write_header()
                self._table.flush()
            old_table.close()
            os.replace(temporary, self.path)
            self._table = self.path.open("r+b")
            # record_count is also recovered from the journal; keep it consistent.
        except Exception:
            self.capacity = int(self.capacity)
            if self._table is not old_table:
                try:
                    self._table.close()
                except Exception:
                    pass
            if old_table.closed:
                self._table = self.path.open("r+b")
            temporary.unlink(missing_ok=True)
            raise

    def checkpoint(self) -> int:
        with self._lock:
            self._ensure_open()
            assert self._log is not None
            return self._log.seek(0, os.SEEK_END)

    def rollback(self, checkpoint: int) -> None:
        with self._lock:
            self._ensure_open()
            if isinstance(checkpoint, bool) or not isinstance(checkpoint, int) or checkpoint < _LOG_HEADER.size:
                raise ValueError("Native index checkpoint is invalid")
            assert self._log is not None
            end = self._log.seek(0, os.SEEK_END)
            if checkpoint > end:
                raise ValueError("Native index checkpoint is beyond journal end")
            self._log.truncate(checkpoint)
            self._log.flush()
            self._recover_into_table()

    def put(self, key: bytes, value: bytes, *, allow_multiple: bool = True) -> bool:
        if not isinstance(key, bytes) or not key or len(key) > self.max_key_bytes:
            raise ValueError("Native index key must be non-empty bytes within configured limit")
        if not isinstance(value, bytes) or len(value) > self.max_value_bytes:
            raise ValueError("Native index value must be bytes within configured limit")
        digest = hashlib.sha256(key).digest()[:16]
        with self._lock:
            self._ensure_open()
            if self.key_count + 1 > int(self.capacity * 0.70):
                self._resize()
            slot_index, previous, exists = self._find_slot(digest, key)
            if exists and not allow_multiple:
                return False
            assert self._log is not None
            checksum = _record_crc(
                digest, previous, len(key), len(value), key, value
            )
            offset = self._log.seek(0, os.SEEK_END)
            self._log.write(_RECORD.pack(
                _RECORD_MAGIC, digest, previous, len(key), len(value), checksum
            ))
            self._log.write(key)
            self._log.write(value)
            self._write_slot(slot_index, digest, offset)
            self.record_count += 1
            if not exists:
                self.key_count += 1
            self._write_header()
            return not exists

    def get(self, key: bytes) -> bytes | None:
        if not isinstance(key, bytes) or not key:
            raise ValueError("Native index key must be non-empty bytes")
        digest = hashlib.sha256(key).digest()[:16]
        with self._lock:
            self._ensure_open()
            _slot, head, exists = self._find_slot(digest, key)
            if not exists:
                return None
            stored_key, value, _previous, _hash = self._read_record(head)
            if stored_key != key:
                raise ValueError("Native index slot points to a different key")
            return value

    def get_all(self, key: bytes, *, limit: int | None = None) -> list[bytes]:
        if not isinstance(key, bytes) or not key:
            raise ValueError("Native index key must be non-empty bytes")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError("limit must be a non-negative integer or None")
        if limit == 0:
            return []
        digest = hashlib.sha256(key).digest()[:16]
        with self._lock:
            self._ensure_open()
            _slot, offset, exists = self._find_slot(digest, key)
            if not exists:
                return []
            result: list[bytes] = []
            while offset:
                stored_key, value, previous, stored_digest = self._read_record(offset)
                if stored_digest != digest or stored_key != key:
                    raise ValueError("Native index duplicate chain does not match requested key")
                result.append(value)
                if limit is not None and len(result) >= limit:
                    break
                offset = previous
            result.reverse()
            return result

    def iter_records(self) -> Iterator[tuple[bytes, bytes]]:
        """Iterate journal records in insertion order using sequential disk I/O."""
        with self._lock:
            self._ensure_open()
            assert self._log is not None
            end = self._log.seek(0, os.SEEK_END)
            position = _LOG_HEADER.size
            while position < end:
                key, value, _previous, _digest = self._read_record(position)
                self._log.seek(position)
                raw = self._log.read(_RECORD.size)
                _magic, _hash, _previous, key_size, value_size, _crc = _RECORD.unpack(raw)
                position += _RECORD.size + key_size + value_size
                yield key, value

    def sync(self) -> None:
        """Flush the journal and hash table at an explicit transaction boundary."""
        with self._lock:
            self._ensure_open()
            assert self._table is not None and self._log is not None
            self._log.flush()
            self._table.flush()

    def verify(self) -> dict[str, int | str]:
        with self._lock:
            self._ensure_open()
            self.sync()
            self._recover_into_table()
            return {
                "format": "RFS2-NATIVE-DISK-INDEX",
                "version": _INDEX_VERSION,
                "records": self.record_count,
                "keys": self.key_count,
                "capacity": self.capacity,
                "table_bytes": self.path.stat().st_size,
                "journal_bytes": self.log_path.stat().st_size,
            }

    def close(self, *, remove: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            for handle in (self._table, self._log):
                if handle is not None:
                    try:
                        handle.close()
                    except Exception:
                        pass
            self._table = None
            self._log = None
            self._closed = True
            if remove:
                self.path.unlink(missing_ok=True)
                self.log_path.unlink(missing_ok=True)
                Path(str(self.path) + ".grow").unlink(missing_ok=True)

    def __enter__(self) -> "NativeDiskIndex":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class NativeBlobStore:
    """RFS2-owned append-only blob spool with per-record SHA-256 and CRC32."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        create: bool = True,
        max_blob_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        if isinstance(max_blob_bytes, bool) or not isinstance(max_blob_bytes, int) or max_blob_bytes <= 0:
            raise ValueError("max_blob_bytes must be a positive integer")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_blob_bytes = max_blob_bytes
        self._lock = threading.RLock()
        self._closed = False
        if create:
            self._file = self.path.open("x+b")
            self._file.write(_BLOB_HEADER.pack(
                _BLOB_MAGIC, _BLOB_VERSION, _BLOB_HEADER.size, b"\0" * 16
            ))
            self._file.flush()
        else:
            self._file = self.path.open("r+b")
            raw = self._file.read(_BLOB_HEADER.size)
            if len(raw) != _BLOB_HEADER.size:
                self._file.close()
                raise ValueError("Native RFS blob store header is truncated")
            magic, version, header_size, reserved = _BLOB_HEADER.unpack(raw)
            if (
                magic != _BLOB_MAGIC or version != _BLOB_VERSION
                or header_size != _BLOB_HEADER.size or reserved != b"\0" * 16
            ):
                self._file.close()
                raise ValueError("Native RFS blob store magic/version mismatch")

    def append(self, raw: bytes | bytearray | memoryview) -> tuple[int, int, str]:
        data = bytes(raw)
        if not data or len(data) > self.max_blob_bytes:
            raise ValueError("Native RFS blob is empty or exceeds configured limit")
        digest = hashlib.sha256(data).digest()
        crc = zlib.crc32(data) & 0xFFFFFFFF
        with self._lock:
            if self._closed:
                raise RuntimeError("NativeBlobStore is closed")
            offset = self._file.seek(0, os.SEEK_END)
            self._file.write(_BLOB_RECORD.pack(_BLOB_RECORD_MAGIC, len(data), crc, digest))
            self._file.write(data)
        return offset, len(data), digest.hex()

    def read(
        self,
        offset: int,
        *,
        expected_size: int | None = None,
        expected_sha256: str | None = None,
    ) -> bytes:
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < _BLOB_HEADER.size:
            raise ValueError("Native RFS blob offset is invalid")
        with self._lock:
            if self._closed:
                raise RuntimeError("NativeBlobStore is closed")
            self._file.seek(offset)
            raw_header = self._file.read(_BLOB_RECORD.size)
            if len(raw_header) != _BLOB_RECORD.size:
                raise ValueError("Native RFS blob record header is truncated")
            magic, size, crc, digest = _BLOB_RECORD.unpack(raw_header)
            if magic != _BLOB_RECORD_MAGIC or size <= 0 or size > self.max_blob_bytes:
                raise ValueError("Native RFS blob record header is invalid")
            if expected_size is not None and size != expected_size:
                raise ValueError("Native RFS blob size does not match index record")
            raw = self._file.read(size)
            if len(raw) != size:
                raise ValueError("Native RFS blob record payload is truncated")
            if hashlib.sha256(raw).digest() != digest:
                raise ValueError("Native RFS blob SHA-256 mismatch")
            if zlib.crc32(raw) & 0xFFFFFFFF != crc:
                raise ValueError("Native RFS blob CRC32 mismatch")
            if expected_sha256 is not None and digest.hex() != expected_sha256:
                raise ValueError("Native RFS blob digest does not match index record")
            return raw

    def checkpoint(self) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("NativeBlobStore is closed")
            return self._file.seek(0, os.SEEK_END)

    def rollback(self, checkpoint: int) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("NativeBlobStore is closed")
            if isinstance(checkpoint, bool) or not isinstance(checkpoint, int) or checkpoint < _BLOB_HEADER.size:
                raise ValueError("Native blob checkpoint is invalid")
            end = self._file.seek(0, os.SEEK_END)
            if checkpoint > end:
                raise ValueError("Native blob checkpoint is beyond file end")
            self._file.truncate(checkpoint)
            self._file.flush()

    def sync(self) -> None:
        """Flush appended blob records at an explicit transaction boundary."""
        with self._lock:
            if self._closed:
                raise RuntimeError("NativeBlobStore is closed")
            self._file.flush()

    def verify(self) -> dict[str, int | str]:
        with self._lock:
            if self._closed:
                raise RuntimeError("NativeBlobStore is closed")
            self.sync()
            end = self._file.seek(0, os.SEEK_END)
            position = _BLOB_HEADER.size
            record_count = 0
            raw_bytes = 0
            while position < end:
                self._file.seek(position)
                raw_header = self._file.read(_BLOB_RECORD.size)
                if len(raw_header) != _BLOB_RECORD.size:
                    raise ValueError("Native RFS blob store has a truncated record header")
                magic, size, crc, digest = _BLOB_RECORD.unpack(raw_header)
                if magic != _BLOB_RECORD_MAGIC or size <= 0 or size > self.max_blob_bytes:
                    raise ValueError("Native RFS blob store record header is invalid")
                record_end = position + _BLOB_RECORD.size + size
                if record_end > end:
                    raise ValueError("Native RFS blob store has a truncated record payload")
                raw = self._file.read(size)
                if len(raw) != size:
                    raise ValueError("Native RFS blob store has a truncated record payload")
                if hashlib.sha256(raw).digest() != digest:
                    raise ValueError("Native RFS blob SHA-256 mismatch during verification")
                if zlib.crc32(raw) & 0xFFFFFFFF != crc:
                    raise ValueError("Native RFS blob CRC32 mismatch during verification")
                raw_bytes += size
                record_count += 1
                position = record_end
            return {
                "format": "RFS2-NATIVE-BLOB-STORE",
                "version": _BLOB_VERSION,
                "records": record_count,
                "raw_bytes": raw_bytes,
                "file_bytes": end,
            }

    def close(self, *, remove: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            self._file.close()
            self._closed = True
            if remove:
                self.path.unlink(missing_ok=True)

    def __enter__(self) -> "NativeBlobStore":
        if self._closed:
            raise RuntimeError("NativeBlobStore is closed")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = ["NativeDiskIndex", "NativeBlobStore"]
