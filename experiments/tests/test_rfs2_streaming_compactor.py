from __future__ import annotations

import hashlib

import numpy as np
import pytest

from rfs2.compactor import compact_family_lineage
from rfs2.family import extract_family_tensor_bytes, verify_family_archive
from rfs2.reader import RFS2Reader
from rfs2.recursive_family import RFSRecursiveFamilyReader, RFSRecursiveFamilyWriter
from rfs2.runtime import stream_linear_from_chunks
from rfs2.writer import RFS2Writer


def _xor(left: bytes, right: bytes) -> bytes:
    assert len(left) == len(right)
    return bytes(a ^ b for a, b in zip(left, right))


def _blocks(payload: bytes, sizes: tuple[int, ...]):
    offset = 0
    index = 0
    while offset < len(payload):
        size = sizes[index % len(sizes)]
        yield payload[offset : offset + size]
        offset += size
        index += 1


def _write_family_pair(
    path,
    base: bytes,
    target: bytes,
    *,
    base_version: str,
    target_version: str,
    max_chunk_bytes: int,
) -> None:
    assert len(base) == len(target)
    delta = _xor(base, target)
    name = "weights"
    base_tensor = f"__rfs2_family__/base/{base_version}/{name}"
    delta_tensor = f"__rfs2_family__/xor/{base_version}_to_{target_version}/{name}"
    metadata = {
        "family_format": "RFS2-FAMILY-XOR",
        "family_version": 1,
        "architecture": "test-model",
        "base_version": base_version,
        "target_version": target_version,
        "delta_encoding": "bytewise_xor",
        "reconstruction": "target_tensor_bytes = base_tensor_bytes XOR delta_tensor_bytes",
        "tensor_count": 1,
    }
    pair = {
        "logical_name": name,
        "dtype": "U8",
        "shape": [len(base)],
        "nbytes": len(base),
        "base_tensor": base_tensor,
        "delta_tensor": delta_tensor,
        "base_sha256": hashlib.sha256(base).hexdigest(),
        "target_sha256": hashlib.sha256(target).hexdigest(),
        "delta_sha256": hashlib.sha256(delta).hexdigest(),
    }
    with RFS2Writer(
        path,
        model_metadata=metadata,
        max_chunk_bytes=max_chunk_bytes,
    ) as writer:
        writer.add_tensor_stream(
            base_tensor,
            _blocks(base, (173, 911, 127)),
            dtype="U8",
            shape=(len(base),),
            codec="deflate",
            metadata={"family_role": "base", "logical_name": name, "version": base_version},
        )
        writer.add_tensor_stream(
            delta_tensor,
            _blocks(delta, (701, 53, 509)),
            dtype="U8",
            shape=(len(delta),),
            codec="deflate",
            metadata={
                "family_role": "xor_delta",
                "logical_name": name,
                "base_version": base_version,
                "target_version": target_version,
            },
        )
        writer.model_metadata["tensor_pairs"] = [pair]
        writer.model_metadata["total_base_raw_bytes"] = len(base)
        writer.model_metadata["total_delta_raw_bytes"] = len(delta)
        writer.finalize()


def test_streaming_compactor_collapses_three_archives_without_mutating_sources(tmp_path):
    size = 257 * 1024 + 19
    base = bytes((index * 17 + 3) & 0xFF for index in range(size))
    target_b = bytes((value ^ ((index * 7 + 11) & 0xFF)) for index, value in enumerate(base))
    target_c = bytes((value ^ ((index * 5 + 29) & 0xFF)) for index, value in enumerate(target_b))
    target_d = bytes((value ^ ((index * 13 + 47) & 0xFF)) for index, value in enumerate(target_c))

    first = tmp_path / "v1-v2.rfs2"
    second = tmp_path / "v2-v3.rfs2"
    third = tmp_path / "v3-v4.rfs2"
    output = tmp_path / "compacted.rfs2"
    _write_family_pair(first, base, target_b, base_version="v1", target_version="v2", max_chunk_bytes=4093)
    _write_family_pair(second, target_b, target_c, base_version="v2", target_version="v3", max_chunk_bytes=8191)
    _write_family_pair(third, target_c, target_d, base_version="v3", target_version="v4", max_chunk_bytes=2053)

    source_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (first, second, third)
    }
    report = compact_family_lineage(
        [first, second, third],
        output,
        max_chunk_bytes=4091,
        io_block_bytes=997,
    )

    assert report["ok"] is True
    assert report["source_count"] == 3
    assert report["version_path"] == ["v1", "v2", "v3", "v4"]
    assert report["base_version"] == "v1"
    assert report["target_version"] == "v4"
    assert report["source_archives_modified"] is False
    assert report["output_integrity_verified"] is True
    assert verify_family_archive(output)["ok"] is True

    descriptor, observed_base = extract_family_tensor_bytes(output, "weights", "v1")
    assert descriptor["sha256"] == hashlib.sha256(base).hexdigest()
    assert observed_base == base
    descriptor, observed_target = extract_family_tensor_bytes(output, "weights", "v4")
    assert descriptor["sha256"] == hashlib.sha256(target_d).hexdigest()
    assert observed_target == target_d

    with RFS2Reader(output) as reader:
        compact_meta = reader.manifest["model"]["compaction"]
        assert compact_meta["kind"] == "streaming_family_lineage_compaction"
        assert len(compact_meta["source_archives"]) == 3
        assert compact_meta["source_archives"][0]["sha256"] == source_hashes[first]

    for path, digest in source_hashes.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_streaming_compactor_rejects_broken_hash_chain_before_publishing(tmp_path):
    base = b"A" * 8192
    middle = b"B" * 8192
    wrong_middle = b"C" * 8192
    final = b"D" * 8192
    first = tmp_path / "first.rfs2"
    broken = tmp_path / "broken.rfs2"
    output = tmp_path / "must-not-exist.rfs2"
    _write_family_pair(first, base, middle, base_version="a", target_version="b", max_chunk_bytes=1024)
    _write_family_pair(
        broken, wrong_middle, final, base_version="b", target_version="c", max_chunk_bytes=2048
    )

    with pytest.raises(ValueError, match="Base hash does not continue"):
        compact_family_lineage([first, broken], output, io_block_bytes=256)
    assert not output.exists()
    assert first.is_file() and broken.is_file()


def test_streaming_compactor_refuses_output_that_is_a_source(tmp_path):
    base = b"A" * 4096
    target = b"B" * 4096
    first = tmp_path / "first.rfs2"
    second = tmp_path / "second.rfs2"
    _write_family_pair(first, base, target, base_version="a", target_version="b", max_chunk_bytes=512)
    _write_family_pair(second, target, base, base_version="b", target_version="c", max_chunk_bytes=512)

    with pytest.raises(ValueError, match="must not overwrite"):
        compact_family_lineage([first, second], first)


def test_recursive_family_tensor_blocks_respect_limit_for_wide_rows(tmp_path):
    archive = tmp_path / "wide-row.rfsrf"
    base = np.arange(3 * 4097, dtype=np.float32).reshape(3, 4097)
    target = base.copy()
    target[1, 2000:2100] += np.float32(0.5)

    with RFSRecursiveFamilyWriter(
        archive,
        leaf_bytes=4096,
        sample_bytes=4096,
        codec_search="sampled",
    ) as writer:
        writer.add_tensor_pair("weights", base, target)
        writer.finalize()

    with RFSRecursiveFamilyReader(archive, cache_bytes=8192) as reader:
        blocks = list(reader.iter_tensor_blocks("target", "weights", max_block_bytes=1000))
        assert blocks
        assert max(len(block) for block in blocks) <= 1000
        assert b"".join(blocks) == target.tobytes(order="C")
        assert hashlib.sha256(b"".join(blocks)).hexdigest() == hashlib.sha256(
            target.tobytes(order="C")
        ).hexdigest()


def test_cpu_streaming_linear_writes_into_single_preallocated_result():
    torch = pytest.importorskip("torch")
    generator = torch.Generator(device="cpu").manual_seed(7)
    weight = torch.randn((37, 19), generator=generator, dtype=torch.float32)
    inputs = torch.randn((5, 19), generator=generator, dtype=torch.float32)
    bias = torch.randn((37,), generator=generator, dtype=torch.float32)
    raw = weight.contiguous().numpy().tobytes()
    chunks = [raw[:71], raw[71:997], raw[997:4099], raw[4099:]]

    output, stats = stream_linear_from_chunks(
        chunks,
        shape=(37, 19),
        dtype="F32",
        inputs=inputs,
        bias=bias,
    )
    expected = torch.nn.functional.linear(inputs, weight, bias)
    assert torch.allclose(output, expected, atol=1e-6, rtol=1e-6)
    assert tuple(output.shape) == (5, 37)
    assert stats["full_weight_materialized"] is False


def test_w16_5_decode_queue_respects_weighted_byte_budget(monkeypatch):
    from collections import OrderedDict
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO
    from threading import RLock
    from types import SimpleNamespace

    import rfs2.w16_5_adaptive_delta_runtime as w165

    class ReaderStub:
        def __init__(self, total_bytes: int):
            self._file = BytesIO(b"x" * total_bytes)
            self._io_lock = RLock()
            self._file_lock = self._io_lock
            self._cache_lock = RLock()
            self._stats_lock = RLock()
            self._cache = OrderedDict()
            self._cache_size = 0
            self.cache_limit = 0
            self.data_offset = 0
            self.stats = {
                "leaf_cache_hits": 0,
                "leaf_decode_count": 0,
                "decoded_raw_bytes": 0,
            }

        def _ensure_open(self):
            assert not self._file.closed

    def fake_decode(encoded, node, shape, itemsize):
        assert len(encoded) == int(node["stored_size"])
        return bytes(int(node["raw_size"]))

    monkeypatch.setattr(w165, "_decode_encoded_leaf", fake_decode)

    groups = {}
    for index in range(4):
        node_id = f"n{index}"
        node = {
            "offset": index * 40,
            "stored_size": 40,
            "raw_size": 70,
            "shape": [70],
            "itemsize": 1,
        }
        groups[node_id] = w165._LeafGroup(
            node_id=node_id,
            node=node,
            uses=[w165._LeafUse("xor", (), (70,))],
        )

    reader = ReaderStub(total_bytes=4 * 40)
    consumed = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        metrics = w165._decode_group_kind(
            reader,
            groups,
            "xor",
            executor=executor,
            max_pending=8,
            max_pending_bytes=220,
            consume=lambda group, raw: consumed.append((group.node_id, len(raw))),
        )

    assert len(consumed) == 4
    assert metrics["max_pending_decode_tasks"] <= 2
    assert metrics["max_pending_encoded_bytes"] <= 220
    assert metrics["max_estimated_inflight_bytes"] <= 220
    assert metrics["oversized_decode_task_count"] == 0


def test_w16_5_oversized_leaf_runs_alone_and_is_reported(monkeypatch):
    from collections import OrderedDict
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO
    from threading import RLock

    import rfs2.w16_5_adaptive_delta_runtime as w165

    class ReaderStub:
        def __init__(self):
            self._file = BytesIO(b"x" * (2 * 120))
            self._io_lock = RLock()
            self._file_lock = self._io_lock
            self._cache_lock = RLock()
            self._stats_lock = RLock()
            self._cache = OrderedDict()
            self._cache_size = 0
            self.cache_limit = 0
            self.data_offset = 0
            self.stats = {
                "leaf_cache_hits": 0,
                "leaf_decode_count": 0,
                "decoded_raw_bytes": 0,
            }

        def _ensure_open(self):
            assert not self._file.closed

    monkeypatch.setattr(
        w165,
        "_decode_encoded_leaf",
        lambda encoded, node, shape, itemsize: bytes(int(node["raw_size"])),
    )
    groups = {}
    for index in range(2):
        node_id = f"large{index}"
        node = {
            "offset": index * 120,
            "stored_size": 120,
            "raw_size": 280,
            "shape": [280],
            "itemsize": 1,
        }
        groups[node_id] = w165._LeafGroup(
            node_id=node_id,
            node=node,
            uses=[w165._LeafUse("xor", (), (280,))],
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        metrics = w165._decode_group_kind(
            ReaderStub(),
            groups,
            "xor",
            executor=executor,
            max_pending=8,
            max_pending_bytes=200,
            consume=lambda group, raw: None,
        )

    assert metrics["max_pending_decode_tasks"] == 1
    assert metrics["oversized_decode_task_count"] == 2
    assert metrics["max_estimated_inflight_bytes"] == 400


def test_rfs2_reader_runs_chunk_decoders_concurrently(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from types import SimpleNamespace

    import rfs2.reader as reader_module

    archive = tmp_path / "parallel-decode.rfs2"
    payloads = {f"tensor_{i}": bytes([i + 1]) * 4096 for i in range(4)}
    with RFS2Writer(archive, max_chunk_bytes=4096) as writer:
        for name, payload in payloads.items():
            writer.add_tensor(name, payload, dtype="U8", shape=(len(payload),), codec="raw")
        writer.finalize()

    barrier = Barrier(4, timeout=3)

    def decode(encoded, raw_size, max_output):
        barrier.wait()
        assert len(encoded) == raw_size <= max_output
        return encoded

    monkeypatch.setattr(
        reader_module,
        "get_codec",
        lambda name: SimpleNamespace(decode=decode),
    )

    with RFS2Reader(archive) as reader:
        chunk_ids = list(reader.chunks)
        assert len(chunk_ids) == 4
        with ThreadPoolExecutor(max_workers=4) as executor:
            decoded = list(executor.map(reader.read_chunk, chunk_ids))
        assert decoded == list(payloads.values())


def test_recursive_family_reader_decodes_distinct_leaves_concurrently(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import rfs2.recursive_family as recursive_module

    archive = tmp_path / "parallel-family-decode.rfsrf"
    base = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
    target = base.copy()
    target[::2, ::3] += np.float32(0.125)
    with RFSRecursiveFamilyWriter(
        archive,
        leaf_bytes=512,
        sample_bytes=4096,
        codec_search="sampled",
    ) as writer:
        writer.add_tensor_pair("weights", base, target)
        writer.finalize()

    original_decode = recursive_module._decode_encoded_leaf
    barrier = Barrier(4, timeout=3)

    def synchronized_decode(encoded, descriptor, shape, itemsize):
        barrier.wait()
        return original_decode(encoded, descriptor, shape, itemsize)

    monkeypatch.setattr(recursive_module, "_decode_encoded_leaf", synchronized_decode)
    with RFSRecursiveFamilyReader(archive, cache_bytes=64 * 1024) as reader:
        leaves = [
            (node_id, node)
            for node_id, node in reader.nodes.items()
            if node.get("op") == "leaf"
        ][:4]
        assert len(leaves) == 4
        with ThreadPoolExecutor(max_workers=4) as executor:
            decoded = list(
                executor.map(lambda item: reader._decode_leaf(item[0], item[1]), leaves)
            )
        assert all(len(raw) == int(node["raw_size"]) for raw, (_node_id, node) in zip(decoded, leaves))


def test_w16_5_applies_xor_leaves_in_single_base_target_staging_buffer(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from rfs2.w16_5_adaptive_delta_runtime import _apply_recursive_delta_to_parameter

    archive = tmp_path / "w16-5-inplace-leaf-apply.rfsrf"
    base = np.arange(128 * 128, dtype=np.float32).reshape(128, 128)
    target = base.copy()
    target[7:11, 13:19] += np.float32(0.375)
    target[91:96, 101:109] -= np.float32(0.625)

    with RFSRecursiveFamilyWriter(
        archive,
        leaf_bytes=4096,
        sample_bytes=4096,
        codec_search="sampled",
    ) as writer:
        writer.add_tensor_pair("weights", base, target)
        writer.finalize()

    parameter = torch.nn.Parameter(torch.from_numpy(base.copy()))
    expected_bytes = target.tobytes(order="C")
    with RFSRecursiveFamilyReader(archive, cache_bytes=64 * 1024) as reader:
        result = _apply_recursive_delta_to_parameter(
            torch,
            parameter,
            reader,
            "weights",
            "base",
            "target",
            decode_workers=4,
            decode_memory_budget_bytes=16 * 1024,
        )

    assert result["committed"] is True
    assert result["target_sha256_verified_before_commit"] is True
    assert result["xor_leaf_apply_count"] > 0
    assert result["host_stage_peak_bytes"] == len(expected_bytes)
    assert result["decode_memory_budget_bytes"] == 16 * 1024
    assert result["cpu_xor_seconds"] >= 0.0
    assert parameter.detach().contiguous().numpy().tobytes(order="C") == expected_bytes


def test_streaming_compactor_never_replaces_existing_output_without_flag(tmp_path):
    base = b"A" * 8192
    middle = b"B" * 8192
    final = b"C" * 8192
    first = tmp_path / "first.rfs2"
    second = tmp_path / "second.rfs2"
    output = tmp_path / "already-there.rfs2"
    _write_family_pair(first, base, middle, base_version="v1", target_version="v2", max_chunk_bytes=1024)
    _write_family_pair(second, middle, final, base_version="v2", target_version="v3", max_chunk_bytes=2048)
    sentinel = b"existing output must survive"
    output.write_bytes(sentinel)

    with pytest.raises(FileExistsError):
        compact_family_lineage([first, second], output)

    assert output.read_bytes() == sentinel


def test_streaming_compactor_overwrite_replaces_only_the_output(tmp_path):
    base = b"A" * 8192
    middle = b"B" * 8192
    final = b"C" * 8192
    first = tmp_path / "first.rfs2"
    second = tmp_path / "second.rfs2"
    output = tmp_path / "existing-output.rfs2"
    _write_family_pair(first, base, middle, base_version="v1", target_version="v2", max_chunk_bytes=1024)
    _write_family_pair(second, middle, final, base_version="v2", target_version="v3", max_chunk_bytes=2048)
    first_hash = hashlib.sha256(first.read_bytes()).hexdigest()
    second_hash = hashlib.sha256(second.read_bytes()).hexdigest()
    output.write_bytes(b"old output")

    report = compact_family_lineage([first, second], output, overwrite=True, io_block_bytes=513)

    assert report["ok"] is True
    assert verify_family_archive(output)["ok"] is True
    assert hashlib.sha256(first.read_bytes()).hexdigest() == first_hash
    assert hashlib.sha256(second.read_bytes()).hexdigest() == second_hash
