from __future__ import annotations

import os
import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from rfs2.codecs import get_codec
from rfs2.reader import RFS2Reader
from rfs2.writer import RFS2Writer


def _random_bytes(size: int, seed: int = 41) -> bytes:
    return random.Random(seed).randbytes(size)


@pytest.mark.parametrize("kind", ["noise", "repeated", "mixed", "empty"])
@pytest.mark.parametrize("level", [0, 1, 3, 6, 9])
def test_raw_and_deflate_codec_roundtrip(kind: str, level: int):
    samples = {
        "noise": _random_bytes(128 * 1024),
        "repeated": (b"RFS2-HEL-LOSSLESS-" * 12_000)[:128 * 1024],
        "mixed": _random_bytes(32 * 1024) + (b"tensor-weight-" * 7_000)[:96 * 1024],
        "empty": b"",
    }
    raw = samples[kind]

    raw_codec = get_codec("raw")
    assert raw_codec.decode(raw_codec.encode(raw, level), len(raw), len(raw)) == raw

    deflate = get_codec("deflate")
    encoded = deflate.encode(raw, level)
    assert deflate.decode(encoded, len(raw), len(raw)) == raw


def test_codec_decoders_reject_bad_lengths_truncation_and_trailing_data():
    raw = b"decoder-safety-" * 10_000
    encoded = get_codec("deflate").encode(raw, 6)
    decode = get_codec("deflate").decode

    with pytest.raises(ValueError):
        decode(encoded, len(raw) - 1, len(raw))
    with pytest.raises(ValueError):
        decode(encoded, len(raw) + 1, len(raw) + 1)
    with pytest.raises(ValueError):
        decode(encoded[:-1], len(raw), len(raw))
    with pytest.raises(ValueError):
        decode(encoded + b"\x00", len(raw), len(raw))
    with pytest.raises(ValueError, match="output limit"):
        decode(encoded, len(raw), len(raw) - 1)

    raw_decode = get_codec("raw").decode
    with pytest.raises(ValueError, match="stored size"):
        raw_decode(b"abc", 4, 4)
    with pytest.raises(ValueError, match="output limit"):
        raw_decode(b"abcd", 4, 3)


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("codec", ["raw", "deflate", "auto"])
def test_streamed_write_and_parallel_read_roundtrip_with_dtype_alignment(
    tmp_path, workers: int, codec: str
):
    # The source blocks intentionally split at non-element boundaries. The
    # writer must re-chunk the concatenated stream on 32-bit element boundaries.
    raw = _random_bytes(20_004, seed=workers * 100 + len(codec))
    blocks = [raw[:13], raw[13:4099], raw[4099:12_345], raw[12_345:]]
    archive = tmp_path / f"stream-{workers}-{codec}.rfs2"

    with RFS2Writer(
        archive,
        max_chunk_bytes=4097,
        parallel_workers=workers,
        max_pending_chunks=2,
    ) as writer:
        writer.add_tensor_stream(
            "weights",
            blocks,
            dtype="F32",
            shape=[5001],
            codec=codec,
        )
        writer.finalize()

    with RFS2Reader(archive, parallel_workers=4, max_pending_chunks=2) as reader:
        assert reader.verify_all()["ok"] is True
        assert reader.read_tensor("weights") == raw
        assert all(
            chunk["raw_size"] % 4 == 0 and chunk["raw_size"] <= 4096
            for chunk in reader.chunks.values()
        )


def test_empty_and_scalar_tensors_roundtrip(tmp_path):
    archive = tmp_path / "empty-scalar.rfs2"
    scalar = b"\x00\x00\x80?"
    with RFS2Writer(archive, parallel_workers=3) as writer:
        writer.add_tensor("empty", b"", dtype="F32", shape=[0], codec="auto")
        writer.add_tensor("scalar", scalar, dtype="F32", shape=[], codec="raw")
        writer.finalize()

    with RFS2Reader(archive, parallel_workers=3) as reader:
        assert reader.read_tensor("empty") == b""
        assert reader.read_tensor("scalar") == scalar
        assert reader.verify_all()["ok"] is True


def test_chunk_deduplication_across_tensors_preserves_exact_restore(tmp_path):
    archive = tmp_path / "dedup.rfs2"
    payload = (b"same tensor block " * 900) + bytes(range(251))
    with RFS2Writer(archive, max_chunk_bytes=4096, parallel_workers=4) as writer:
        writer.add_tensor("first", payload, dtype="U8", shape=[len(payload)], codec="deflate")
        writer.add_tensor("second", payload, dtype="U8", shape=[len(payload)], codec="deflate")
        writer.finalize()

    with RFS2Reader(archive, parallel_workers=4) as reader:
        assert reader.tensors["first"]["chunks"] == reader.tensors["second"]["chunks"]
        assert reader.read_tensor("first") == payload
        assert reader.read_tensor("second") == payload
        assert reader.verify_all()["ok"] is True


def test_failed_source_iterator_rolls_back_committed_chunks_and_writer_continues(tmp_path):
    archive = tmp_path / "source-error-rollback.rfs2"
    good = b"valid-data-after-a-source-error" * 200

    def broken_source():
        yield b"A" * 1024
        yield b"B" * 1024
        yield b"C" * 1024
        raise RuntimeError("source stream failed")

    with RFS2Writer(
        archive,
        max_chunk_bytes=1024,
        parallel_workers=4,
        max_pending_chunks=2,
    ) as writer:
        with pytest.raises(RuntimeError, match="source stream failed"):
            writer.add_tensor_stream(
                "broken",
                broken_source(),
                dtype="U8",
                shape=[8192],
                codec="deflate",
            )
        writer.add_tensor("good", good, dtype="U8", shape=[len(good)], codec="auto")
        writer.finalize()

    with RFS2Reader(archive, parallel_workers=4) as reader:
        assert list(reader.tensors) == ["good"]
        assert reader.read_tensor("good") == good
        assert reader.verify_all()["ok"] is True


def test_payload_corruption_is_detected_by_chunk_verification(tmp_path):
    archive = tmp_path / "payload-corrupt.rfs2"
    payload = b"integrity-check-payload-" * 1000
    with RFS2Writer(archive, max_chunk_bytes=4096) as writer:
        writer.add_tensor("weights", payload, dtype="U8", shape=[len(payload)], codec="raw")
        writer.finalize()

    with RFS2Reader(archive) as reader:
        first_chunk = next(iter(reader.chunks.values()))
        offset = first_chunk["offset"]

    with archive.open("r+b") as stream:
        stream.seek(offset)
        original = stream.read(1)
        stream.seek(offset)
        stream.write(bytes([original[0] ^ 0x01]))
        stream.flush()
        os.fsync(stream.fileno())

    with RFS2Reader(archive) as reader:
        with pytest.raises(ValueError, match="SHA-256 mismatch|CRC32 mismatch"):
            reader.read_tensor("weights")
        with pytest.raises(ValueError, match="body SHA-256 mismatch"):
            reader.verify_integrity()


def test_footer_digest_corruption_is_detected_by_container_integrity(tmp_path):
    archive = tmp_path / "footer-corrupt.rfs2"
    payload = b"footer-digest-check" * 1000
    with RFS2Writer(archive) as writer:
        writer.add_tensor("weights", payload, dtype="U8", shape=[len(payload)], codec="deflate")
        writer.finalize()

    with archive.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        original = stream.read(1)
        stream.seek(-1, os.SEEK_END)
        stream.write(bytes([original[0] ^ 0x80]))
        stream.flush()
        os.fsync(stream.fileno())

    with RFS2Reader(archive) as reader:
        # Chunk-level hashes are valid; the outer container digest is not.
        assert reader.read_tensor("weights") == payload
        with pytest.raises(ValueError, match="body SHA-256 mismatch"):
            reader.verify_integrity()


def test_header_corruption_and_truncated_file_are_rejected(tmp_path):
    archive = tmp_path / "header-corrupt.rfs2"
    payload = b"header-check" * 100
    with RFS2Writer(archive) as writer:
        writer.add_tensor("weights", payload, dtype="U8", shape=[len(payload)], codec="raw")
        writer.finalize()

    with archive.open("r+b") as stream:
        stream.seek(24)
        original = stream.read(1)
        stream.seek(24)
        stream.write(bytes([original[0] ^ 0x01]))
        stream.flush()
        os.fsync(stream.fileno())
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        RFS2Reader(archive)

    truncated = tmp_path / "truncated.rfs2"
    truncated.write_bytes(b"RFS2")
    with pytest.raises(ValueError, match="too small"):
        RFS2Reader(truncated)


def test_seek_read_fallback_is_thread_safe_without_pread(tmp_path, monkeypatch):
    archive = tmp_path / "seek-fallback.rfs2"
    payloads = {
        f"tensor_{index}": _random_bytes(12 * 4096, seed=index + 5)
        for index in range(4)
    }
    with RFS2Writer(archive, max_chunk_bytes=4096, parallel_workers=4) as writer:
        for name, payload in payloads.items():
            writer.add_tensor(name, payload, dtype="U8", shape=[len(payload)], codec="deflate")
        writer.finalize()

    # Simulate Windows, where os.pread is not available, even on Linux CI.
    monkeypatch.delattr(os, "pread", raising=False)
    with RFS2Reader(archive, parallel_workers=4, max_pending_chunks=4) as reader:
        names = list(payloads)
        with ThreadPoolExecutor(max_workers=8) as pool:
            restored = list(pool.map(reader.read_tensor, names * 4))
        assert restored == [payloads[name] for name in names * 4]
        assert reader.verify_integrity() is True
