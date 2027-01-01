"""RFS2 native append-only index and blob-store regressions."""
from __future__ import annotations

import hashlib

import pytest

from rfs2.native_index import NativeBlobStore, NativeDiskIndex


def test_native_index_multimap_unique_keys_and_reopen_recovery(tmp_path) -> None:
    path = tmp_path / "records.rfsidx"
    index = NativeDiskIndex(path, initial_capacity=16)
    assert index.put(b"same", b"v1", allow_multiple=True) is True
    assert index.put(b"same", b"v2", allow_multiple=True) is False
    assert index.put(b"same", b"ignored", allow_multiple=False) is False
    assert index.put(b"other", b"x", allow_multiple=False) is True
    assert index.get(b"same") == b"v2"
    assert index.get_all(b"same") == [b"v1", b"v2"]
    report = index.verify()
    assert report["records"] == 3
    assert report["keys"] == 2
    index.close()

    reopened = NativeDiskIndex(path, create=False)
    assert reopened.get(b"same") == b"v2"
    assert reopened.get_all(b"same") == [b"v1", b"v2"]
    assert reopened.verify()["records"] == 3
    reopened.close()


def test_native_index_grows_hash_table_and_resolves_collisions(tmp_path) -> None:
    path = tmp_path / "growth.rfsidx"
    index = NativeDiskIndex(path, initial_capacity=16)
    for number in range(500):
        key = f"key-{number:05d}".encode()
        assert index.put(key, str(number).encode(), allow_multiple=False)
    assert index.capacity > 16
    for number in range(500):
        key = f"key-{number:05d}".encode()
        assert index.get(key) == str(number).encode()
    report = index.verify()
    assert report["keys"] == 500
    index.close()

    reopened = NativeDiskIndex(path, create=False)
    assert reopened.get(b"key-00499") == b"499"
    reopened.close()


def test_native_index_rolls_back_to_journal_checkpoint(tmp_path) -> None:
    path = tmp_path / "rollback.rfsidx"
    index = NativeDiskIndex(path, initial_capacity=16)
    index.put(b"base", b"kept", allow_multiple=False)
    checkpoint = index.checkpoint()
    index.put(b"new", b"discard", allow_multiple=False)
    index.put(b"base", b"second", allow_multiple=True)
    index.rollback(checkpoint)
    assert index.get(b"base") == b"kept"
    assert index.get(b"new") is None
    assert index.verify()["records"] == 1
    index.close()


def test_native_index_truncated_tail_recovers_to_last_complete_record(tmp_path) -> None:
    path = tmp_path / "tail-recovery.rfsidx"
    index = NativeDiskIndex(path)
    index.put(b"stable", b"value", allow_multiple=False)
    log_path = index.log_path
    good_end = index.checkpoint()
    index.close()

    with log_path.open("ab") as handle:
        handle.write(b"RIDX" + b"\0" * 7)

    recovered = NativeDiskIndex(path, create=False)
    assert recovered.get(b"stable") == b"value"
    assert recovered.checkpoint() == good_end
    recovered.close()


def test_native_index_complete_record_checksum_corruption_fails_closed(tmp_path) -> None:
    path = tmp_path / "corrupt.rfsidx"
    index = NativeDiskIndex(path)
    index.put(b"key", b"value", allow_multiple=False)
    log_path = index.log_path
    index.close()

    data = bytearray(log_path.read_bytes())
    data[-1] ^= 0x01
    log_path.write_bytes(data)
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        NativeDiskIndex(path, create=False)


def test_native_blob_store_checks_sha256_crc_and_reopen(tmp_path) -> None:
    path = tmp_path / "blocks.rfsblob"
    raw = bytes(range(128))
    store = NativeBlobStore(path)
    offset, size, digest = store.append(raw)
    assert store.read(offset, expected_size=size, expected_sha256=digest) == raw
    store.close()

    reopened = NativeBlobStore(path, create=False)
    assert reopened.read(offset, expected_sha256=hashlib.sha256(raw).hexdigest()) == raw
    reopened.close()

    corrupt = bytearray(path.read_bytes())
    corrupt[-1] ^= 0x01
    path.write_bytes(corrupt)
    reader = NativeBlobStore(path, create=False)
    with pytest.raises(ValueError, match="SHA-256 mismatch|CRC32 mismatch"):
        reader.read(offset)
    reader.close()


def test_native_index_rebuilds_corrupt_hash_table_from_journal(tmp_path) -> None:
    path = tmp_path / "table-recovery.rfsidx"
    index = NativeDiskIndex(path, initial_capacity=16)
    for number in range(25):
        index.put(
            f"key-{number}".encode(), f"value-{number}".encode(),
            allow_multiple=False,
        )
    log_path = index.log_path
    index.close()

    data = bytearray(path.read_bytes())
    # Corrupt the on-disk table header; append journal is still intact.
    data[16] ^= 0x7F
    path.write_bytes(data)

    recovered = NativeDiskIndex(path, create=False)
    for number in range(25):
        assert recovered.get(f"key-{number}".encode()) == f"value-{number}".encode()
    report = recovered.verify()
    assert report["keys"] == 25
    recovered.close()


def test_native_index_binary_layout_is_versioned_and_fixed(tmp_path) -> None:
    from rfs2 import native_index

    assert native_index._INDEX_VERSION == 2
    assert native_index._INDEX_MAGIC == b"RFSIDX02"
    assert native_index._LOG_MAGIC == b"RFSLOG02"
    assert native_index._BLOB_VERSION == 1
    assert native_index._HEADER.size == 64
    assert native_index._SLOT.size == 24
    assert native_index._LOG_HEADER.size == 32
    assert native_index._RECORD.size == 40
    assert native_index._BLOB_HEADER.size == 32
    assert native_index._BLOB_RECORD.size == 48



def test_native_index_crc_protects_duplicate_chain_pointer(tmp_path) -> None:
    path = tmp_path / "duplicate-link-corrupt.rfsidx"
    index = NativeDiskIndex(path, initial_capacity=16)
    key = b"same-key"
    first_value = b"first"
    second_value = b"second"
    index.put(key, first_value, allow_multiple=True)
    index.put(key, second_value, allow_multiple=True)
    log_path = index.log_path
    second_offset = 32 + 40 + len(key) + len(first_value)
    index.close()

    data = bytearray(log_path.read_bytes())
    # previous_same_key_offset begins after record magic and fingerprint.
    data[second_offset + 20] ^= 0x01
    log_path.write_bytes(data)
    with pytest.raises(ValueError, match="record CRC32 mismatch"):
        NativeDiskIndex(path, create=False)



def test_native_index_get_all_zero_limit_is_empty(tmp_path) -> None:
    path = tmp_path / "zero-limit.rfsidx"
    index = NativeDiskIndex(path)
    index.put(b"key", b"value", allow_multiple=True)
    assert index.get_all(b"key", limit=0) == []
    index.close()
