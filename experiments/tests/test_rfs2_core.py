from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rfs2.format import DEFAULT_MAX_CHUNK_RAW_BYTES
from rfs2.reader import RFS2Reader
from rfs2.recursive_family import RFSRecursiveFamilyReader, RFSRecursiveFamilyWriter
from rfs2.writer import RFS2Writer


def _payload(size: int, salt: int) -> bytes:
    return bytes(((index * 31 + index // 7 + salt) & 0xFF) for index in range(size))


def test_writer_rejects_chunks_larger_than_default_reader_limit(tmp_path) -> None:
    with pytest.raises(ValueError, match="default Reader limit"):
        RFS2Writer(
            tmp_path / "oversized-chunk.rfs2",
            max_chunk_bytes=DEFAULT_MAX_CHUNK_RAW_BYTES + 1,
        )


def test_maximum_configured_writer_chunk_remains_default_reader_compatible(tmp_path) -> None:
    archive = tmp_path / "reader-compatible.rfs2"
    payload = b"RFS2 chunk boundary"

    with RFS2Writer(
        archive,
        max_chunk_bytes=DEFAULT_MAX_CHUNK_RAW_BYTES,
    ) as writer:
        writer.add_tensor(
            "payload",
            payload,
            dtype="U8",
            shape=(len(payload),),
            codec="raw",
        )
        writer.finalize()

    with RFS2Reader(archive) as reader:
        assert reader.read_tensor("payload") == payload
        assert reader.verify_all()["ok"] is True


def test_rfs2_reader_supports_concurrent_reads_and_integrity_checks(tmp_path) -> None:
    archive = tmp_path / "concurrent-reader.rfs2"
    expected = {
        f"tensor_{index}": _payload(96 * 1024, index * 13)
        for index in range(6)
    }

    with RFS2Writer(archive, max_chunk_bytes=1024) as writer:
        for name, payload in expected.items():
            writer.add_tensor(
                name,
                payload,
                dtype="U8",
                shape=(len(payload),),
                codec="raw",
            )
        writer.finalize()

    with RFS2Reader(archive) as reader:
        def read_task(index: int) -> bool:
            if index % 9 == 0:
                assert reader.verify_integrity()
            name = f"tensor_{index % len(expected)}"
            return reader.read_tensor(name) == expected[name]

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(read_task, range(72)))

        assert all(results)


def test_recursive_family_reader_supports_concurrent_cached_region_reads(tmp_path) -> None:
    archive = tmp_path / "concurrent-family.rfsrf"
    base = np.arange(128 * 128, dtype=np.float32).reshape(128, 128)
    target = base.copy()
    target[::3, 1::4] += np.float32(0.25)

    with RFSRecursiveFamilyWriter(
        archive,
        leaf_bytes=4096,
        sample_bytes=4096,
        codec_search="sampled",
    ) as writer:
        writer.add_tensor_pair("weights", base, target)
        writer.finalize()

    base_region = (slice(7, 101), slice(5, 113))
    target_region = base_region

    with RFSRecursiveFamilyReader(archive, cache_bytes=16 * 1024) as reader:
        def read_task(index: int) -> bool:
            if index % 7 == 0:
                reader.verify_footer()
            version = "base" if index % 2 else "target"
            observed = reader.read_region(version, "weights", base_region)
            expected = base[base_region] if version == "base" else target[target_region]
            return np.array_equal(observed, expected)

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(read_task, range(40)))

        assert all(results)
