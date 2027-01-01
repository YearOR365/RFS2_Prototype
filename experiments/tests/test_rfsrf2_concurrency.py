"""RFSRF2 exact archive and concurrent Reader regression tests."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import rfs2.rfsrf2 as rfsrf2_module
from rfs2 import RFSRF2Reader, RFSRF2Writer
from rfs2.fractal_discovery import DiscoveryConfig


def _write_archive(path) -> np.ndarray:
    values = np.arange(64, dtype=np.float32).reshape(8, 8)
    config = DiscoveryConfig(
        max_blocks=8,
        max_block_bytes=4096,
        max_total_input_bytes=1024 * 1024,
        max_approximate_block_bytes=4096,
        allow_approximate=False,
        include_non_saving=True,
    )
    with RFSRF2Writer(
        path, version="v1", object_id="rfsrf2-test",
        leaf_bytes=4096, discovery_config=config,
    ) as writer:
        writer.add_tensor("weights", values)
        report = writer.finalize()
    assert report["ok"] is True
    assert report["format"] == "RFSRF2"
    return values


def _single_leaf(reader: RFSRF2Reader) -> tuple[str, dict]:
    for node_id, node in reader.nodes.items():
        if node.get("op") == "leaf":
            return node_id, node
    raise AssertionError("test fixture should contain at least one LEAF")


def test_rfsrf2_writer_reader_roundtrip_and_footer(tmp_path) -> None:
    archive = tmp_path / "weights.rfsrf"
    expected = _write_archive(archive)

    with RFSRF2Reader(archive, cache_bytes=4096) as reader:
        assert reader.format_version == 2
        np.testing.assert_array_equal(
            reader.read_tensor("v1", "weights"), expected
        )
        report = reader.verify_all()
        assert report["ok"] is True
        assert report["version"] == reader.manifest["version"]


def test_rfsrf2_simultaneous_leaf_misses_are_single_flight(tmp_path, monkeypatch) -> None:
    archive = tmp_path / "single-flight.rfsrf"
    _write_archive(archive)
    calls = 0
    calls_lock = threading.Lock()
    original = rfsrf2_module._decode_encoded_leaf

    def slow_decode(*args, **kwargs):
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.05)
        return original(*args, **kwargs)

    monkeypatch.setattr(rfsrf2_module, "_decode_encoded_leaf", slow_decode)

    with RFSRF2Reader(archive, cache_bytes=0) as reader:
        node_id, node = _single_leaf(reader)
        workers = 12
        barrier = threading.Barrier(workers)

        def read_same_leaf():
            barrier.wait(timeout=5)
            return reader._decode_leaf(node_id, node)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda _: read_same_leaf(), range(workers)))

        assert all(result == results[0] for result in results)
        assert calls == 1
        assert reader._stats_snapshot()["leaf_decode_count"] == 1
        assert reader.cache_info()["inflight_decodes"] == 0


def test_rfsrf2_reader_wide_working_set_budget_serializes_peak_regions(
    tmp_path, monkeypatch
) -> None:
    archive = tmp_path / "working-set.rfsrf"
    expected = _write_archive(archive)
    original = rfsrf2_module._decode_encoded_leaf

    def slow_decode(*args, **kwargs):
        time.sleep(0.025)
        return original(*args, **kwargs)

    monkeypatch.setattr(rfsrf2_module, "_decode_encoded_leaf", slow_decode)

    with RFSRF2Reader(
        archive, cache_bytes=0, max_concurrent_working_bytes=2048
    ) as reader:
        estimate = reader.estimate_region_working_bytes("v1", "weights")
        assert 0 < estimate <= 2048

        def read_region():
            return reader.read_region_bytes("v1", "weights")[0]

        with ThreadPoolExecutor(max_workers=4) as pool:
            payloads = list(pool.map(lambda _: read_region(), range(4)))

        expected_bytes = expected.tobytes(order="C")
        assert payloads == [expected_bytes] * 4
        info = reader.working_set_info()
        assert info["limit_bytes"] == 2048
        assert info["peak_reserved_bytes"] <= 2048
        assert info["current_reserved_bytes"] == 0


def test_rfsrf2_reader_wide_working_set_rejects_one_oversized_region(tmp_path) -> None:
    archive = tmp_path / "working-set-reject.rfsrf"
    _write_archive(archive)

    with RFSRF2Reader(
        archive, cache_bytes=0, max_concurrent_working_bytes=1
    ) as reader:
        with pytest.raises(MemoryError, match="One region requires"):
            reader.read_region_bytes("v1", "weights")


def test_domain_ref_accepts_canonical_discovery_block_identity(tmp_path) -> None:
    """Writer and Reader agree on FractalBlock's hashed logical block ID."""
    from rfs2.fractal_discovery import DiscoveryConfig

    rng = np.random.default_rng(20270101)
    base = rng.standard_normal((1024, 1024), dtype=np.float32)
    target = base.copy()
    # Four tiles have sparse exact XOR residuals; this forces DOMAIN_REF
    # rather than the ordinary exact-block REF path.
    target[:16, :] += np.float32(0.001)
    archive = tmp_path / "canonical-domain-ref.rfsrf"
    config = DiscoveryConfig(
        max_blocks=64,
        max_block_bytes=256 * 1024,
        max_total_input_bytes=16 * 1024 * 1024,
        max_approximate_block_bytes=256 * 1024,
        max_candidates_per_target=8,
        max_total_candidates=1024,
        max_bucket_entries_per_target=512,
        max_index_entries=8192,
        max_pair_evaluations=4096,
        max_pair_raw_bytes=128 * 1024 * 1024,
        allow_approximate=False,
        include_non_saving=True,
        cross_group_search=True,
    )

    with RFSRF2Writer(
        archive,
        version="v1",
        object_id="canonical-domain-ref-test",
        leaf_bytes=256 * 1024,
        discovery_config=config,
    ) as writer:
        writer.add_tensor("base", base, block_shape=(256, 256))
        writer.add_tensor("target", target, block_shape=(256, 256))
        report = writer.finalize()

    assert report["selected_domain_ref_count"] > 0
    assert report["exact_residual_domain_ref_count"] > 0

    with RFSRF2Reader(archive, verify_footer=True, cache_bytes=2 * 1024 * 1024) as reader:
        assert reader.verify_all()["ok"] is True
        np.testing.assert_array_equal(reader.read_tensor("v1", "base"), base)
        np.testing.assert_array_equal(reader.read_tensor("v1", "target"), target)



def test_rfsrf2_verify_all_uses_bounded_parallel_tensor_workers(
    tmp_path, monkeypatch
) -> None:
    archive = tmp_path / "parallel-verify-all.rfsrf"
    config = DiscoveryConfig(
        max_blocks=8,
        max_block_bytes=4096,
        max_total_input_bytes=1024 * 1024,
        max_approximate_block_bytes=4096,
        allow_approximate=False,
        include_non_saving=True,
    )
    expected = {}
    with RFSRF2Writer(
        archive,
        version="v1",
        object_id="rfsrf2-parallel-verify",
        leaf_bytes=4096,
        discovery_config=config,
    ) as writer:
        for index in range(4):
            value = (
                np.arange(64, dtype=np.float32).reshape(8, 8)
                + np.float32(index * 1000)
            )
            expected[f"weights_{index}"] = value
            writer.add_tensor(f"weights_{index}", value)
        assert writer.finalize()["ok"] is True

    active = 0
    peak_active = 0
    lock = threading.Lock()
    with RFSRF2Reader(
        archive,
        cache_bytes=0,
        parallel_workers=4,
        max_pending_tensors=2,
    ) as reader:
        original = reader.iter_tensor_blocks

        def delayed_iter(*args, **kwargs):
            nonlocal active, peak_active
            with lock:
                active += 1
                peak_active = max(peak_active, active)
            try:
                time.sleep(0.03)
                yield from original(*args, **kwargs)
            finally:
                with lock:
                    active -= 1

        monkeypatch.setattr(reader, "iter_tensor_blocks", delayed_iter)
        report = reader.verify_all()

        assert report["ok"] is True
        assert report["versions"] == [{
            "version": "v1",
            "tensor_count": len(expected),
            "logical_bytes": sum(x.nbytes for x in expected.values()),
        }]
        assert peak_active > 1
        assert peak_active <= 2
