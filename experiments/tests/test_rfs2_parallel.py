from __future__ import annotations

import random

import pytest

from rfs2.reader import RFS2Reader
from rfs2.writer import RFS2Writer


def _random_bytes(size: int, seed: int = 17) -> bytes:
    return random.Random(seed).randbytes(size)


def _write_archive(path, *, workers: int, codec: str, random_payload: bytes, repeated_payload: bytes):
    metadata = {"experiment": "parallel-v20", "seed": 17}
    with RFS2Writer(
        path,
        model_metadata=metadata,
        max_chunk_bytes=64 * 1024,
        deflate_level=6,
        parallel_workers=workers,
        max_pending_chunks=3,
    ) as writer:
        writer.add_tensor_stream(
            "random",
            [random_payload[:73_111], random_payload[73_111:]],
            dtype="U8",
            shape=[len(random_payload)],
            codec=codec,
        )
        writer.add_tensor_stream(
            "repeated",
            [repeated_payload[:31_337], repeated_payload[31_337:]],
            dtype="U8",
            shape=[len(repeated_payload)],
            codec=codec,
        )
        writer.finalize()


def test_parallel_deflate_is_byte_identical_and_restores_exactly(tmp_path):
    random_payload = _random_bytes(64 * 1024 * 3 + 19)
    repeated_payload = (b"HEL-RFS2-LOSSLESS-" * 12_000)[:64 * 1024 * 2 + 19]
    serial = tmp_path / "serial.rfs2"
    parallel = tmp_path / "parallel.rfs2"

    _write_archive(
        serial, workers=1, codec="deflate",
        random_payload=random_payload, repeated_payload=repeated_payload,
    )
    _write_archive(
        parallel, workers=4, codec="deflate",
        random_payload=random_payload, repeated_payload=repeated_payload,
    )

    assert serial.read_bytes() == parallel.read_bytes()

    with RFS2Reader(parallel, parallel_workers=4, max_pending_chunks=3) as reader:
        assert reader.verify_all()["ok"] is True
        assert reader.read_tensor("random") == random_payload
        assert reader.read_tensor("repeated") == repeated_payload
        assert b"".join(reader.iter_tensor_chunks("random")) == random_payload


def test_auto_codec_uses_raw_for_noise_and_deflate_for_repetition(tmp_path):
    noisy = _random_bytes(64 * 1024 * 2, seed=99)
    repetitive = b"ABCD" * (64 * 1024 // 4) * 2
    path = tmp_path / "auto.rfs2"

    with RFS2Writer(
        path,
        max_chunk_bytes=64 * 1024,
        deflate_level=6,
        parallel_workers=3,
    ) as writer:
        writer.add_tensor("noise", noisy, dtype="U8", shape=[len(noisy)], codec="auto")
        writer.add_tensor(
            "repeat", repetitive, dtype="U8", shape=[len(repetitive)], codec="auto"
        )
        writer.finalize()

    with RFS2Reader(path, parallel_workers=3) as reader:
        noise_codecs = {reader.chunks[cid]["codec"] for cid in reader.tensors["noise"]["chunks"]}
        repeat_codecs = {reader.chunks[cid]["codec"] for cid in reader.tensors["repeat"]["chunks"]}
        assert noise_codecs == {"raw"}
        assert repeat_codecs == {"deflate"}
        assert reader.read_tensor("noise") == noisy
        assert reader.read_tensor("repeat") == repetitive


def test_failed_parallel_tensor_rolls_back_and_writer_can_continue(tmp_path):
    path = tmp_path / "rollback.rfs2"
    valid = b"correct-data-after-rollback" * 3000
    invalid_stream = _random_bytes(64 * 1024 * 6, seed=123)

    with RFS2Writer(
        path,
        max_chunk_bytes=64 * 1024,
        parallel_workers=4,
        max_pending_chunks=2,
    ) as writer:
        with pytest.raises(ValueError, match="does not match"):
            writer.add_tensor_stream(
                "invalid",
                [invalid_stream],
                dtype="U8",
                shape=[64 * 1024 * 8],
                codec="deflate",
            )
        writer.add_tensor(
            "valid",
            valid,
            dtype="U8",
            shape=[len(valid)],
            codec="deflate",
        )
        writer.finalize()

    with RFS2Reader(path, parallel_workers=4) as reader:
        assert list(reader.tensors) == ["valid"]
        assert reader.verify_all()["ok"] is True
        assert reader.read_tensor("valid") == valid


def test_parallel_options_are_validated(tmp_path):
    with pytest.raises(ValueError, match="parallel_workers"):
        RFS2Writer(tmp_path / "bad-workers.rfs2", parallel_workers=0)
    with pytest.raises(ValueError, match="max_pending_chunks"):
        RFS2Writer(
            tmp_path / "bad-pending.rfs2",
            parallel_workers=2,
            max_pending_chunks=0,
        )
