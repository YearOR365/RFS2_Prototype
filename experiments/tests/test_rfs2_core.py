from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from random import Random

import numpy as np
import pytest

from rfs2.format import DEFAULT_MAX_CHUNK_RAW_BYTES, strict_json_loads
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


def test_streamed_raw_and_deflate_roundtrip(tmp_path) -> None:
    archive = tmp_path / "streamed-roundtrip.rfs2"
    payload = _payload(37 * 1024, 17)
    blocks = [payload[:333], payload[333:8192], payload[8192:]]
    
    with RFS2Writer(archive, max_chunk_bytes=4096) as writer:
        writer.add_tensor_stream(
            "raw_stream",
            blocks,
            dtype="U8",
            shape=(len(payload),),
            codec="raw",
        )
        writer.add_tensor_stream(
            "deflate_stream",
            blocks,
            dtype="U8",
            shape=(len(payload),),
            codec="deflate",
        )
        writer.finalize()

    with RFS2Reader(archive) as reader:
        assert reader.read_tensor("raw_stream") == payload
        assert reader.read_tensor("deflate_stream") == payload
        assert b"".join(reader.iter_tensor_chunks("raw_stream")) == payload
        assert reader.verify_all()["tensor_count"] == 2


def test_identical_raw_chunks_are_deduplicated(tmp_path) -> None:
    archive = tmp_path / "dedup.rfs2"
    payload = b"ABCD" * 4

    with RFS2Writer(archive, max_chunk_bytes=4) as writer:
        writer.add_tensor(
            "repeated",
            payload,
            dtype="U8",
            shape=(len(payload),),
            codec="raw",
        )
        writer.finalize()

    with RFS2Reader(archive) as reader:
        descriptor = reader.tensors["repeated"]
        assert len(descriptor["chunks"]) == 4
        assert len(reader.chunks) == 1
        assert len(set(descriptor["chunks"])) == 1
        assert reader.read_tensor("repeated") == payload


def test_failed_stream_rolls_back_only_the_failed_tensor(tmp_path) -> None:
    archive = tmp_path / "stream-rollback.rfs2"

    with RFS2Writer(archive, max_chunk_bytes=4) as writer:
        with pytest.raises(ValueError, match="exceeds expected"):
            writer.add_tensor_stream(
                "invalid",
                [b"abcd", b"e"],
                dtype="U8",
                shape=(4,),
                codec="raw",
            )
        writer.add_tensor(
            "valid",
            b"wxyz",
            dtype="U8",
            shape=(4,),
            codec="raw",
        )
        writer.finalize()

    with RFS2Reader(archive) as reader:
        assert set(reader.tensors) == {"valid"}
        assert len(reader.chunks) == 1
        assert reader.read_tensor("valid") == b"wxyz"
        assert reader.verify_all()["ok"] is True


def test_corrupt_chunk_is_rejected_on_read(tmp_path) -> None:
    archive = tmp_path / "corrupt-chunk.rfs2"
    payload = b"integrity-check"

    with RFS2Writer(archive, max_chunk_bytes=4) as writer:
        writer.add_tensor(
            "payload",
            payload,
            dtype="U8",
            shape=(len(payload),),
            codec="raw",
        )
        writer.finalize()

    with RFS2Reader(archive) as reader:
        chunk_offset = next(iter(reader.chunks.values()))["offset"]

    corrupted = bytearray(archive.read_bytes())
    corrupted[chunk_offset] ^= 0x01
    archive.write_bytes(corrupted)

    with RFS2Reader(archive) as reader:
        with pytest.raises(ValueError, match="SHA-256 mismatch|CRC32 mismatch"):
            reader.read_tensor("payload")


def test_corrupt_header_crc_is_rejected_on_open(tmp_path) -> None:
    archive = tmp_path / "corrupt-header.rfs2"

    with RFS2Writer(archive) as writer:
        writer.add_tensor(
            "payload",
            b"header",
            dtype="U8",
            shape=(6,),
            codec="raw",
        )
        writer.finalize()

    corrupted = bytearray(archive.read_bytes())
    corrupted[84] ^= 0x01
    archive.write_bytes(corrupted)

    with pytest.raises(ValueError, match="Header CRC32 mismatch"):
        RFS2Reader(archive)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b'{"outer":{"key":1,"key":2}}', "duplicate JSON object key"),
        (b'{"value":NaN}', "non-standard JSON constant"),
        (b'{"value":Infinity}', "non-standard JSON constant"),
        (b'{"value":-Infinity}', "non-standard JSON constant"),
    ],
)
def test_strict_metadata_json_rejects_ambiguous_or_nonstandard_values(raw, message) -> None:
    with pytest.raises(ValueError, match=message):
        strict_json_loads(raw, section="test metadata")


def test_strict_metadata_json_accepts_canonical_utf8_and_nested_objects() -> None:
    parsed = strict_json_loads(
        '{"label":"веса","nested":{"count":3}}'.encode("utf-8"),
        section="test metadata",
    )
    assert parsed == {"label": "веса", "nested": {"count": 3}}


def test_auto_codec_selects_raw_or_deflate_per_chunk_and_roundtrips(tmp_path) -> None:
    archive = tmp_path / "auto-codec.rfs2"
    repetitive = b"RFS2" * 2048
    random_source = Random(20270101)
    incompressible = bytes(random_source.randrange(256) for _ in range(8192))

    with RFS2Writer(archive, max_chunk_bytes=8192) as writer:
        writer.add_tensor(
            "repetitive",
            repetitive,
            dtype="U8",
            shape=(len(repetitive),),
            codec="auto",
        )
        writer.add_tensor(
            "incompressible",
            incompressible,
            dtype="U8",
            shape=(len(incompressible),),
            codec="auto",
        )
        writer.finalize()

    with RFS2Reader(archive) as reader:
        repetitive_codecs = {
            reader.chunks[chunk_id]["codec"]
            for chunk_id in reader.tensors["repetitive"]["chunks"]
        }
        incompressible_codecs = {
            reader.chunks[chunk_id]["codec"]
            for chunk_id in reader.tensors["incompressible"]["chunks"]
        }
        assert repetitive_codecs == {"deflate"}
        assert incompressible_codecs == {"raw"}
        assert reader.read_tensor("repetitive") == repetitive
        assert reader.read_tensor("incompressible") == incompressible
        assert reader.verify_all()["ok"] is True
