from __future__ import annotations

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from rfs2.format import DEFAULT_MAX_CHUNK_RAW_BYTES, strict_json_loads
from rfs2.reader import RFS2Reader
from rfs2.writer import RFS2Writer


def _random_bytes(size: int, seed: int = 17) -> bytes:
    return random.Random(seed).randbytes(size)


def test_writer_never_exceeds_default_reader_chunk_limit(tmp_path):
    with pytest.raises(ValueError, match="default Reader limit"):
        RFS2Writer(
            tmp_path / "oversized.rfs2",
            max_chunk_bytes=DEFAULT_MAX_CHUNK_RAW_BYTES + 1,
        )

    payload = b"within-limit"
    path = tmp_path / "valid-boundary.rfs2"
    with RFS2Writer(
        path, max_chunk_bytes=DEFAULT_MAX_CHUNK_RAW_BYTES
    ) as writer:
        writer.add_tensor(
            "weights", payload, dtype="U8", shape=[len(payload)], codec="raw"
        )
        writer.finalize()
    with RFS2Reader(path) as reader:
        assert reader.read_tensor("weights") == payload


def test_strict_json_rejects_duplicate_keys_and_nonstandard_numbers():
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        strict_json_loads(
            b'{"outer":{"key":1,"key":2}}', section="test metadata"
        )
    for raw in (b'{"value":NaN}', b'{"value":Infinity}', b'{"value":-Infinity}'):
        with pytest.raises(ValueError, match="non-standard JSON constant"):
            strict_json_loads(raw, section="test metadata")

    assert strict_json_loads(
        '{"label":"веса","nested":{"count":3}}'.encode("utf-8"),
        section="test metadata",
    ) == {"label": "веса", "nested": {"count": 3}}


def test_parallel_reader_global_admission_bounds_concurrent_tensor_reads(tmp_path):
    archive = tmp_path / "global-reader-admission.rfs2"
    payloads = {
        f"tensor_{i}": _random_bytes(16 * 4096, seed=200 + i)
        for i in range(4)
    }
    with RFS2Writer(archive, max_chunk_bytes=4096) as writer:
        for name, payload in payloads.items():
            writer.add_tensor(
                name, payload, dtype="U8", shape=[len(payload)], codec="raw"
            )
        writer.finalize()

    pending = 0
    peak_pending = 0
    lock = threading.Lock()
    with RFS2Reader(
        archive, parallel_workers=4, max_pending_chunks=2
    ) as reader:
        original_submit = reader._executor.submit

        def counted_submit(function, *args, **kwargs):
            nonlocal pending, peak_pending
            future = original_submit(function, *args, **kwargs)
            with lock:
                pending += 1
                peak_pending = max(peak_pending, pending)

            def done(_future):
                nonlocal pending
                with lock:
                    pending -= 1

            future.add_done_callback(done)
            return future

        reader._executor.submit = counted_submit
        names = list(payloads)
        with ThreadPoolExecutor(max_workers=4) as caller_pool:
            results = list(caller_pool.map(reader.read_tensor, names))

    assert results == [payloads[name] for name in names]
    assert peak_pending <= 2
    assert pending == 0


def test_parallel_reader_concurrent_reads_and_integrity_checks(tmp_path):
    archive = tmp_path / "concurrent-reader.rfs2"
    payloads = {
        f"tensor_{index}": _random_bytes(24 * 4096, seed=index * 13 + 1)
        for index in range(4)
    }
    with RFS2Writer(archive, max_chunk_bytes=4096, parallel_workers=4) as writer:
        for name, payload in payloads.items():
            writer.add_tensor(
                name, payload, dtype="U8", shape=[len(payload)], codec="deflate"
            )
        writer.finalize()

    with RFS2Reader(
        archive, parallel_workers=4, max_pending_chunks=4
    ) as reader:
        def read_task(index: int) -> bool:
            if index % 5 == 0:
                assert reader.verify_integrity()
            name = f"tensor_{index % len(payloads)}"
            return reader.read_tensor(name) == payloads[name]

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(read_task, range(40)))

    assert all(results)
