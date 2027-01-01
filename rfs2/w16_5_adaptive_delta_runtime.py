"""W16.5: adaptive, batched, host-staged exact delta application.

This iteration attacks W16.3's per-leaf CUDA transfer/kernel overhead:
- collect target graph operations per tensor;
- decode compressed leaves with a bounded ThreadPoolExecutor;
- copy resident Base bytes to one host staging buffer and verify Base SHA;
- decode bounded leaf batches and XOR each leaf directly into its disjoint staging region;
- apply any FULL/non-base REF replacements, verify Target SHA;
- commit the validated tensor with one CPU->CPU or CPU->CUDA copy.

The archive and on-disk format are unchanged. Each parameter remains validation-atomic:
no model parameter is modified until all payloads and the reconstructed target hash pass.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from .recursive_family import RFSRecursiveFamilyReader, _decode_encoded_leaf
from .w16_2_recursive_runtime import (
    _load_model_from_recursive_graph,
    _safetensors_schema,
    _validate_graph_schema,
    _stats_delta,
)
from .w15_12_all_gpu import (
    _atomic_json,
    _build_hf_model,
    _compare_outputs,
    _gpu_prefill_and_greedy_decode,
    _load_safetensors_into_mixed_model,
    _move_transformer_stack,
    _vram_preflight,
)
from .w15_5_gpt_neox_layer import _load_pythia_config
from .w15_9_persistent_reader import _memory_preflight, _validate_source_schema


def _resolve_ref(reader: RFSRecursiveFamilyReader, node_id: str) -> str:
    seen: set[str] = set()
    current = node_id
    while reader.nodes[current]["op"] == "ref":
        if current in seen:
            raise ValueError(f"REF cycle detected at {current}")
        seen.add(current)
        current = reader.nodes[current]["target"]
    return current


@dataclass
class _LeafUse:
    kind: str  # "xor" or "replace"
    dst_slices: tuple[slice, ...]
    region_shape: tuple[int, ...]


@dataclass
class _LeafGroup:
    node_id: str
    node: dict[str, Any]
    uses: list[_LeafUse] = field(default_factory=list)


def _collect_target_leaf_groups(
    reader: RFSRecursiveFamilyReader,
    tensor_name: str,
    base_version: str,
    target_version: str,
) -> tuple[dict[str, _LeafGroup], dict[str, Any]]:
    tensor = reader.tensors[tensor_name]
    base_root = tensor["roots"][base_version]
    target_root = tensor["roots"][target_version]
    if tuple(reader.nodes[base_root]["shape"]) != tuple(tensor["shape"]):
        raise ValueError(f"Base root shape mismatch for {tensor_name}")
    if tuple(reader.nodes[target_root]["shape"]) != tuple(tensor["shape"]):
        raise ValueError(f"Target root shape mismatch for {tensor_name}")
    groups: dict[str, _LeafGroup] = {}
    counts = {
        "xor_leaf_apply_count": 0,
        "full_leaf_apply_count": 0,
        "ref_noop_count": 0,
        "ref_payload_read_count": 0,
        "split_visit_count": 0,
        "delta_raw_bytes": 0,
        "full_raw_bytes": 0,
        "ref_raw_bytes": 0,
        "base_dependency_nodes_read": 0,
        "unique_delta_leaf_count": 0,
        "unique_replacement_leaf_count": 0,
        "paired_node_visit_count": 0,
    }

    def add_use(node_id: str, kind: str, dst_slices: tuple[slice, ...], region_shape: tuple[int, ...]) -> None:
        canonical = _resolve_ref(reader, node_id)
        node = reader.nodes[canonical]
        if node["op"] != "leaf":
            raise ValueError(f"Expected a stored leaf at {canonical}, got {node['op']!r}")
        if tuple(int(x) for x in node["shape"]) != region_shape:
            raise ValueError(f"Leaf region shape mismatch at {canonical}: {node['shape']} != {region_shape}")
        if int(node["itemsize"]) != int(reader.nodes[tensor["roots"][base_version]]["itemsize"]):
            raise ValueError(f"Leaf itemsize mismatch at {canonical}")
        group = groups.get(canonical)
        if group is None:
            group = _LeafGroup(canonical, node)
            groups[canonical] = group
        group.uses.append(_LeafUse(kind, dst_slices, region_shape))

    def visit(base_id: str, target_id: str, dst_slices: tuple[slice, ...]) -> None:
        counts["paired_node_visit_count"] += 1
        base_node = reader.nodes[base_id]
        target_node = reader.nodes[target_id]
        base_shape = tuple(int(x) for x in base_node["shape"])
        target_shape = tuple(int(x) for x in target_node["shape"])
        if base_shape != target_shape:
            raise ValueError(f"Paired shape mismatch for {tensor_name}: {base_id}/{target_id}")
        if base_node["dtype"] != target_node["dtype"]:
            raise ValueError(f"Paired dtype mismatch for {tensor_name}: {base_id}/{target_id}")
        op = target_node["op"]
        if op == "split":
            if base_node["op"] != "split":
                raise ValueError(f"Target SPLIT is not paired with Base SPLIT for {tensor_name}")
            axis = int(target_node["axis"])
            midpoint = int(target_node["midpoint"])
            if int(base_node["axis"]) != axis or int(base_node["midpoint"]) != midpoint:
                raise ValueError(f"Split geometry mismatch for {tensor_name}/{target_id}")
            start = int(dst_slices[axis].start or 0)
            stop = int(dst_slices[axis].stop)
            left_slices = list(dst_slices)
            right_slices = list(dst_slices)
            left_slices[axis] = slice(start, start + midpoint)
            right_slices[axis] = slice(start + midpoint, stop)
            counts["split_visit_count"] += 1
            visit(base_node["left"], target_node["left"], tuple(left_slices))
            visit(base_node["right"], target_node["right"], tuple(right_slices))
            return
        if op == "xor":
            if target_node["base"] != base_id:
                raise ValueError(f"XOR Base edge mismatch for {tensor_name}/{target_id}")
            delta_id = _resolve_ref(reader, target_node["delta"])
            add_use(delta_id, "xor", dst_slices, target_shape)
            counts["xor_leaf_apply_count"] += 1
            counts["delta_raw_bytes"] += (math.prod(target_shape) if target_shape else 1) * int(target_node["itemsize"])
            return
        if op == "ref":
            if _resolve_ref(reader, target_id) == _resolve_ref(reader, base_id):
                counts["ref_noop_count"] += 1
                return
            add_use(target_id, "replace", dst_slices, target_shape)
            counts["ref_payload_read_count"] += 1
            counts["ref_raw_bytes"] += (math.prod(target_shape) if target_shape else 1) * int(target_node["itemsize"])
            return
        if op == "leaf":
            add_use(target_id, "replace", dst_slices, target_shape)
            counts["full_leaf_apply_count"] += 1
            counts["full_raw_bytes"] += (math.prod(target_shape) if target_shape else 1) * int(target_node["itemsize"])
            return
        raise ValueError(f"Unsupported target graph op {op!r} in {tensor_name}/{target_id}")

    shape = tuple(int(x) for x in tensor["shape"])
    visit(base_root, target_root, tuple(slice(0, dim) for dim in shape))
    counts["unique_delta_leaf_count"] = sum(1 for g in groups.values() if any(u.kind == "xor" for u in g.uses))
    counts["unique_replacement_leaf_count"] = sum(1 for g in groups.values() if any(u.kind == "replace" for u in g.uses))
    reader.stats["node_visit_count"] += int(counts["paired_node_visit_count"])
    return groups, counts


def _cache_put(reader: RFSRecursiveFamilyReader, node_id: str, raw: bytes) -> None:
    if not reader.cache_limit or len(raw) > reader.cache_limit:
        return
    cache_lock = getattr(reader, "_cache_lock", reader._io_lock)
    with cache_lock:
        previous = reader._cache.pop(node_id, None)
        if previous is not None:
            reader._cache_size -= len(previous)
        reader._cache[node_id] = raw
        reader._cache_size += len(raw)
        while reader._cache_size > reader.cache_limit and reader._cache:
            _, evicted = reader._cache.popitem(last=False)
            reader._cache_size -= len(evicted)


def _decode_group_kind(
    reader: RFSRecursiveFamilyReader,
    groups: dict[str, _LeafGroup],
    kind: str,
    *,
    executor: ThreadPoolExecutor,
    max_pending: int,
    max_pending_bytes: int = 64 * 1024 * 1024,
    consume,
) -> dict[str, Any]:
    """Decode selected leaves with both task-count and byte-weighted bounds.

    The byte estimate includes the encoded payload retained by the Future and
    its decoded raw result. A single leaf larger than the budget is processed
    alone and reported as oversized; it never shares a batch with other leaves.
    """
    selected = [g for g in groups.values() if any(use.kind == kind for use in g.uses)]
    selected.sort(key=lambda g: (int(g.node["offset"]), g.node_id))
    metrics = {
        "unique_leaf_count": len(selected),
        "encoded_payload_bytes_read": 0,
        "payload_read_seconds": 0.0,
        "decode_wall_seconds": 0.0,
        "cache_hits": 0,
        "max_pending_decode_tasks": 0,
        "max_pending_encoded_bytes": 0,
        "max_estimated_inflight_bytes": 0,
        "max_pending_bytes_budget": max(1, int(max_pending_bytes)),
        "oversized_decode_task_count": 0,
    }
    batch_limit = max(1, int(max_pending))
    byte_budget = max(1, int(max_pending_bytes))
    cursor = 0

    while cursor < len(selected):
        batch: list[tuple[_LeafGroup, int]] = []
        reserved_bytes = 0
        while cursor < len(selected) and len(batch) < batch_limit:
            group = selected[cursor]
            node = group.node
            estimate = int(node["stored_size"]) + int(node["raw_size"])
            if batch and reserved_bytes + estimate > byte_budget:
                break
            batch.append((group, estimate))
            reserved_bytes += estimate
            cursor += 1
            if estimate > byte_budget:
                metrics["oversized_decode_task_count"] += 1
                # One over-budget leaf may run alone, never alongside another.
                break

        futures = {}
        immediate = []
        submitted_encoded_bytes = 0
        submitted_working_set_bytes = 0
        cache_lock = getattr(reader, "_cache_lock", reader._io_lock)
        file_lock = getattr(reader, "_file_lock", reader._io_lock)
        stats_lock = getattr(reader, "_stats_lock", reader._io_lock)

        for group, estimate in batch:
            with cache_lock:
                cached = reader._cache.get(group.node_id)
                if cached is not None:
                    reader._cache.move_to_end(group.node_id)
            if cached is not None:
                with stats_lock:
                    reader.stats["leaf_cache_hits"] += 1
                metrics["cache_hits"] += 1
                immediate.append((group, cached))
                continue

            node = group.node
            stored_size = int(node["stored_size"])
            read_start = time.perf_counter()
            with file_lock:
                reader._ensure_open()
                reader._file.seek(reader.data_offset + int(node["offset"]))
                encoded = reader._file.read(stored_size)
            metrics["payload_read_seconds"] += time.perf_counter() - read_start
            if len(encoded) != stored_size:
                raise ValueError(f"Truncated payload for graph leaf {group.node_id}")
            metrics["encoded_payload_bytes_read"] += stored_size
            future = executor.submit(
                _decode_encoded_leaf, encoded, node,
                tuple(int(x) for x in node["shape"]), int(node["itemsize"])
            )
            futures[future] = group
            submitted_encoded_bytes += stored_size
            submitted_working_set_bytes += estimate

        metrics["max_pending_decode_tasks"] = max(
            metrics["max_pending_decode_tasks"], len(futures)
        )
        metrics["max_pending_encoded_bytes"] = max(
            metrics["max_pending_encoded_bytes"], submitted_encoded_bytes
        )
        metrics["max_estimated_inflight_bytes"] = max(
            metrics["max_estimated_inflight_bytes"], submitted_working_set_bytes
        )
        decode_start = time.perf_counter()
        for group, raw in immediate:
            consume(group, raw)

        last_future = None
        last_raw = None
        for future in as_completed(futures):
            group = futures[future]
            raw = future.result()  # SHA-256 and CRC32 are verified inside the decoder.
            with stats_lock:
                reader.stats["leaf_decode_count"] += 1
                reader.stats["decoded_raw_bytes"] += len(raw)
            _cache_put(reader, group.node_id, raw)
            consume(group, raw)
            last_future = future
            last_raw = raw

        metrics["decode_wall_seconds"] += time.perf_counter() - decode_start
        # Release completed Future results before scheduling the next batch.
        futures.clear()
        immediate.clear()
        batch.clear()
        if last_raw is not None:
            del last_raw
            del raw
        if last_future is not None:
            del future
            del last_future

    return metrics

def _apply_recursive_delta_to_parameter(
    torch: Any,
    parameter: Any,
    reader: RFSRecursiveFamilyReader,
    tensor_name: str,
    base_version: str,
    target_version: str,
    *,
    executor: ThreadPoolExecutor | None = None,
    decode_workers: int = 4,
    decode_memory_budget_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    if int(decode_memory_budget_bytes) <= 0:
        raise ValueError("decode_memory_budget_bytes must be positive")
    tensor = reader.tensors[tensor_name]
    shape = tuple(int(x) for x in tensor["shape"])
    dtype_name = str(tensor["dtype"]).upper()
    if list(parameter.shape) != list(shape):
        raise ValueError(f"Resident parameter shape mismatch for {tensor_name}")
    if not parameter.is_contiguous():
        raise ValueError(f"Resident parameter must be contiguous: {tensor_name}")
    itemsize = int(parameter.element_size())
    if itemsize != int(reader.nodes[tensor["roots"][base_version]]["itemsize"]):
        raise ValueError(f"Resident parameter itemsize mismatch for {tensor_name}")
    expected_base_hash = tensor["sha256"][base_version]
    expected_target_hash = tensor["sha256"][target_version]
    started = time.perf_counter()

    own_executor = executor is None
    if own_executor:
        pool = ThreadPoolExecutor(max_workers=max(1, int(decode_workers)), thread_name_prefix="rfs-leaf-decode")
    else:
        pool = executor

    try:
        # One D2H for CUDA parameters (or one local copy for CPU parameters).
        base_copy_start = time.perf_counter()
        resident_bytes = parameter.detach().view(torch.uint8).reshape(-1)
        if parameter.device.type == "cuda":
            host_tensor = resident_bytes.to(device="cpu", non_blocking=False)
            base_host = host_tensor.numpy()
        else:
            base_host = np.array(resident_bytes.numpy(), dtype=np.uint8, copy=True)
        base_copy_seconds = time.perf_counter() - base_copy_start

        base_hash_start = time.perf_counter()
        base_hash = hashlib.sha256(memoryview(base_host).cast("B")).hexdigest()
        base_hash_seconds = time.perf_counter() - base_hash_start
        if base_hash != expected_base_hash:
            raise ValueError(
                f"Resident base SHA-256 mismatch before transition for {tensor_name}: "
                f"{base_hash} != {expected_base_hash}"
            )
        byte_count = int(parameter.numel() * itemsize)
        if expected_base_hash == expected_target_hash:
            return {
                "tensor": tensor_name, "shape": list(shape), "dtype": dtype_name,
                "resident_base_sha256_verified": True, "target_sha256_verified_before_commit": True,
                "identical_tensor_noop": True, "committed": True,
                "xor_leaf_apply_count": 0, "full_leaf_apply_count": 0,
                "ref_noop_count": 0, "ref_payload_read_count": 0, "split_visit_count": 0,
                "delta_raw_bytes": 0, "full_raw_bytes": 0, "ref_raw_bytes": 0,
                "base_dependency_nodes_read": 0,
                "resident_base_bytes_hashed": byte_count, "target_bytes_verified": byte_count,
                "parameter_device": str(parameter.device), "elapsed_seconds": time.perf_counter() - started,
                "base_copy_seconds": base_copy_seconds, "base_hash_seconds": base_hash_seconds,
                "delta_decode_wall_seconds": 0.0, "delta_payload_read_seconds": 0.0,
                "cpu_xor_seconds": 0.0, "target_hash_seconds": 0.0,
                "commit_seconds": 0.0, "host_stage_peak_bytes": byte_count,
                "host_to_device_bytes": 0, "device_to_host_bytes": byte_count if parameter.device.type == "cuda" else 0,
                "cuda_commit_copy_count": 0, "cuda_xor_kernel_count": 0,
                "decode_workers_configured": max(1, int(decode_workers)),
                "decode_memory_budget_bytes": int(decode_memory_budget_bytes),
                "decode_max_pending_tasks": 0,
            }

        groups, counts = _collect_target_leaf_groups(reader, tensor_name, base_version, target_version)
        # The verified Base host copy is also the Target staging buffer. SPLIT
        # regions are disjoint, so each decoded XOR leaf is applied directly to
        # its target region without allocating a second full-tensor Delta.
        target_view = base_host.reshape(shape + (itemsize,))
        max_pending = max(1, max(1, int(decode_workers)) * 2)
        cpu_xor_seconds = 0.0

        def put_leaf(group: _LeafGroup, raw: bytes, kind: str) -> None:
            nonlocal cpu_xor_seconds
            raw_view_shape = group.uses[0].region_shape + (itemsize,)
            raw_array = np.frombuffer(raw, dtype=np.uint8).reshape(
                raw_view_shape if group.uses[0].region_shape else (itemsize,)
            )
            for use in group.uses:
                if use.kind != kind:
                    continue
                if len(raw) != (math.prod(use.region_shape) if use.region_shape else 1) * itemsize:
                    raise ValueError(f"Leaf byte length mismatch for {tensor_name}/{group.node_id}")
                if use.region_shape:
                    dest_slices = use.dst_slices + (slice(None),)
                    destination = target_view[dest_slices]
                else:
                    destination = target_view
                if kind == "xor":
                    xor_start = time.perf_counter()
                    np.bitwise_xor(destination, raw_array, out=destination)
                    cpu_xor_seconds += time.perf_counter() - xor_start
                else:
                    destination[...] = raw_array

        before_stats = dict(reader.stats)
        delta_metrics = _decode_group_kind(
            reader, groups, "xor", executor=pool, max_pending=max_pending,
            max_pending_bytes=int(decode_memory_budget_bytes),
            consume=lambda g, raw: put_leaf(g, raw, "xor"),
        )
        replacement_metrics = _decode_group_kind(
            reader, groups, "replace", executor=pool, max_pending=max_pending,
            max_pending_bytes=int(decode_memory_budget_bytes),
            consume=lambda g, raw: put_leaf(g, raw, "replace"),
        )
        target_hash_start = time.perf_counter()
        target_hash = hashlib.sha256(memoryview(base_host).cast("B")).hexdigest()
        target_hash_seconds = time.perf_counter() - target_hash_start
        if target_hash != expected_target_hash:
            raise ValueError(
                f"Target SHA-256 mismatch after adaptive resident delta apply for {tensor_name}: "
                f"{target_hash} != {expected_target_hash}"
            )

        # Validated host buffer is committed to the existing parameter in one copy.
        commit_start = time.perf_counter()
        host_target_tensor = torch.from_numpy(base_host)
        with torch.no_grad():
            parameter.view(torch.uint8).reshape(-1).copy_(host_target_tensor, non_blocking=False)
        if parameter.device.type == "cuda":
            torch.cuda.synchronize(parameter.device)
        commit_seconds = time.perf_counter() - commit_start
        stats_after = dict(reader.stats)
        return {
            "tensor": tensor_name, "shape": list(shape), "dtype": dtype_name,
            "resident_base_sha256_verified": True, "target_sha256_verified_before_commit": True,
            "identical_tensor_noop": False, "committed": True,
            **counts,
            "resident_base_bytes_hashed": byte_count, "target_bytes_verified": byte_count,
            "parameter_device": str(parameter.device),
            "elapsed_seconds": time.perf_counter() - started,
            "base_copy_seconds": base_copy_seconds, "base_hash_seconds": base_hash_seconds,
            "delta_payload_read_seconds": float(delta_metrics["payload_read_seconds"]),
            "delta_decode_wall_seconds": float(delta_metrics["decode_wall_seconds"]),
            "replacement_payload_read_seconds": float(replacement_metrics["payload_read_seconds"]),
            "replacement_decode_wall_seconds": float(replacement_metrics["decode_wall_seconds"]),
            "cpu_xor_seconds": cpu_xor_seconds, "target_hash_seconds": target_hash_seconds,
            "commit_seconds": commit_seconds,
            "delta_encoded_payload_bytes_read": int(delta_metrics["encoded_payload_bytes_read"]),
            "replacement_encoded_payload_bytes_read": int(replacement_metrics["encoded_payload_bytes_read"]),
            "delta_unique_leaf_decodes": int(delta_metrics["unique_leaf_count"]),
            "replacement_unique_leaf_decodes": int(replacement_metrics["unique_leaf_count"]),
            "decode_cache_hits": int(delta_metrics["cache_hits"] + replacement_metrics["cache_hits"]),
            "decode_workers_configured": max(1, int(decode_workers)),
            "decode_memory_budget_bytes": int(decode_memory_budget_bytes),
            "decode_max_pending_tasks": max(int(delta_metrics["max_pending_decode_tasks"]), int(replacement_metrics["max_pending_decode_tasks"])),
            "decode_max_pending_encoded_bytes": max(int(delta_metrics["max_pending_encoded_bytes"]), int(replacement_metrics["max_pending_encoded_bytes"])),
            "decode_max_estimated_inflight_bytes": max(int(delta_metrics["max_estimated_inflight_bytes"]), int(replacement_metrics["max_estimated_inflight_bytes"])),
            "decode_pending_bytes_budget": max(int(delta_metrics["max_pending_bytes_budget"]), int(replacement_metrics["max_pending_bytes_budget"])),
            "decode_oversized_leaf_task_count": int(delta_metrics["oversized_decode_task_count"]) + int(replacement_metrics["oversized_decode_task_count"]),
            "host_stage_peak_bytes": byte_count,
            "device_to_host_bytes": byte_count if parameter.device.type == "cuda" else 0,
            "host_to_device_bytes": byte_count if parameter.device.type == "cuda" else 0,
            "cuda_commit_copy_count": 1 if parameter.device.type == "cuda" else 0,
            "cuda_xor_kernel_count": 0,
            "cpu_xor_bytes": int(counts["delta_raw_bytes"]),
            "reader_stats_delta": _stats_delta(before_stats, stats_after),
        }
    finally:
        if own_executor:
            pool.shutdown(wait=True, cancel_futures=True)


def _stats_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {key: int(after.get(key, 0) - before.get(key, 0)) for key in after}


def _apply_recursive_version_to_model(
    torch: Any,
    model: Any,
    reader: RFSRecursiveFamilyReader,
    base_version: str,
    target_version: str,
    *,
    progress_every: int = 24,
    decode_workers: int = 4,
    decode_memory_budget_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    if not 1 <= int(decode_workers) <= 8:
        raise ValueError("decode_workers must be between 1 and 8")
    if int(decode_memory_budget_bytes) <= 0:
        raise ValueError("decode_memory_budget_bytes must be positive")
    params = dict(model.named_parameters())
    missing = sorted(set(params) - set(reader.tensors))
    if missing:
        raise KeyError("Recursive Family graph is missing model parameters: " + ", ".join(missing[:20]))
    started = time.perf_counter()
    stats_before = dict(reader.stats)
    tensor_reports = []
    totals = defaultdict(int)
    # Explicitly materialize aggregate counters even when their count is zero.
    # In particular, a family may have no fully identical trainable parameter
    # tensors; the report builder must still emit a numeric zero, not KeyError.
    totals["identical_tensor_noop_count"] = 0
    totals["target_parameter_bytes_retained_noop"] = 0
    totals["target_parameter_bytes_committed"] = 0
    max_decode_pending_tasks = 0
    max_decode_pending_encoded_bytes = 0
    max_estimated_inflight_bytes = 0
    max_decode_pending_bytes_budget = 0
    keys = (
        "xor_leaf_apply_count", "full_leaf_apply_count", "ref_noop_count", "ref_payload_read_count",
        "split_visit_count", "delta_raw_bytes", "full_raw_bytes", "ref_raw_bytes",
        "base_dependency_nodes_read", "resident_base_bytes_hashed", "target_bytes_verified",
        "host_to_device_bytes", "device_to_host_bytes", "cuda_commit_copy_count", "cuda_xor_kernel_count",
        "cpu_xor_bytes", "delta_encoded_payload_bytes_read", "replacement_encoded_payload_bytes_read",
        "delta_unique_leaf_decodes", "replacement_unique_leaf_decodes", "decode_cache_hits",
        "host_stage_peak_bytes", "base_copy_seconds", "base_hash_seconds", "delta_payload_read_seconds",
        "delta_decode_wall_seconds", "replacement_payload_read_seconds", "replacement_decode_wall_seconds",
        "cpu_xor_seconds", "target_hash_seconds", "commit_seconds",
        "decode_oversized_leaf_task_count",
    )
    with ThreadPoolExecutor(max_workers=int(decode_workers), thread_name_prefix="rfs-decode") as executor:
        for index, (name, parameter) in enumerate(params.items(), start=1):
            item = _apply_recursive_delta_to_parameter(
                torch, parameter, reader, name, base_version, target_version,
                executor=executor,
                decode_workers=decode_workers,
                decode_memory_budget_bytes=decode_memory_budget_bytes,
            )
            tensor_reports.append(item)
            max_decode_pending_tasks = max(max_decode_pending_tasks, int(item.get("decode_max_pending_tasks", 0)))
            max_decode_pending_encoded_bytes = max(
                max_decode_pending_encoded_bytes,
                int(item.get("decode_max_pending_encoded_bytes", 0)),
            )
            max_estimated_inflight_bytes = max(
                max_estimated_inflight_bytes,
                int(item.get("decode_max_estimated_inflight_bytes", 0)),
            )
            max_decode_pending_bytes_budget = max(
                max_decode_pending_bytes_budget,
                int(item.get("decode_pending_bytes_budget", 0)),
            )
            if item.get("identical_tensor_noop"):
                totals["identical_tensor_noop_count"] += 1
            for key in keys:
                totals[key] += item.get(key, 0)
            tensor_bytes = int(parameter.numel() * parameter.element_size())
            if item.get("identical_tensor_noop"):
                totals["target_parameter_bytes_retained_noop"] += tensor_bytes
            else:
                totals["target_parameter_bytes_committed"] += tensor_bytes
            if progress_every and (index % progress_every == 0 or index == len(params)):
                print(f"    adaptive-delta-applied {index}/{len(params)} parameter tensors for {target_version}", flush=True)
    stats_after = dict(reader.stats)
    total_seconds = time.perf_counter() - started
    return {
        "base_version": base_version, "target_version": target_version,
        "loaded_parameter_tensors": len(tensor_reports), "parameter_tensor_count": len(params),
        "load_seconds": total_seconds,
        "update_mode": "cpu_staged_batched_xor_threaded_decode",
        "one_model_instance_reused": True, "reader_instance_reused": True,
        "transactional_per_tensor_commit": True,
        "per_tensor_target_sha256_verified_before_commit": True,
        "decode_workers_configured": int(decode_workers),
        "decode_memory_budget_bytes": int(decode_memory_budget_bytes),
        "decode_max_pending_tasks": max_decode_pending_tasks,
        "decode_max_pending_encoded_bytes": max_decode_pending_encoded_bytes,
        "decode_max_estimated_inflight_bytes": max_estimated_inflight_bytes,
        "decode_pending_bytes_budget": max_decode_pending_bytes_budget,
        "target_base_dependency_nodes_read": int(totals["base_dependency_nodes_read"]),
        "base_graph_dependency_nodes_read": int(totals["base_dependency_nodes_read"]),
        "reader_stats_delta": _stats_delta(stats_before, stats_after),
        **dict(totals),
        "parameter_devices": sorted({str(parameter.device) for parameter in params.values()}),
        "tensor_reports": tensor_reports,
    }


def _compact_report_payload(value: Any) -> Any:
    """Remove verbose per-tensor records while preserving aggregate counts."""
    if isinstance(value, dict):
        compact: dict[str, Any] = {}
        for key, child in value.items():
            if key == "tensor_reports" and isinstance(child, list):
                compact["tensor_report_count"] = len(child)
                continue
            compact[key] = _compact_report_payload(child)
        return compact
    if isinstance(value, list):
        return [_compact_report_payload(item) for item in value]
    return value


def _write_report(path: Path, report: dict[str, Any], *, verbose: bool = False) -> None:
    """Write a compact report by default; retain per-tensor details only on request."""
    payload = report if verbose else _compact_report_payload(report)
    _atomic_json(path, payload)


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers

    graph_path = Path(args.graph).resolve()
    sources = {
        "step142000": Path(args.base_source).resolve(),
        "step143000": Path(args.target_source).resolve(),
    }
    report_path = Path(args.report).resolve()
    for path in [graph_path, *sources.values()]:
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")
    if report_path.exists() and not args.force_report:
        raise FileExistsError(f"Report exists; refusing to overwrite: {report_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no model or CUDA layers were allocated")
    if not 1 <= int(args.decode_workers) <= 8:
        raise ValueError("--decode-workers must be between 1 and 8")

    cfg_data = _load_pythia_config(args.config)
    if int(cfg_data.get("num_hidden_layers", 24)) != 24:
        raise ValueError("W16.5 is designed for the 24-layer Pythia-1.4B model")
    torch.set_num_threads(max(1, min(int(args.threads), 8)))

    cache_bytes = int(args.cache_mib) * 1024 * 1024
    if cache_bytes < 0:
        raise ValueError("--cache-mib must be non-negative")
    source_schema_preflight = _safetensors_schema(sources["step142000"])
    dtype_sizes = {"BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2, "F16": 2,
                   "BF16": 2, "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
    largest_tensor_bytes = max(
        (int(np.prod(shape, dtype=np.int64) if shape else 1) * dtype_sizes[dtype]
         for dtype, shape in source_schema_preflight.values()), default=0
    )
    # One resident Base copy doubles as the Target staging buffer; XOR leaves
    # are applied directly into disjoint regions, so no dense Delta tensor is needed.
    host_stage_bytes = largest_tensor_bytes
    decode_memory_budget_bytes = int(args.decode_memory_budget_mib) * 1024 * 1024
    if decode_memory_budget_bytes <= 0:
        raise ValueError("--decode-memory-budget-mib must be positive")

    # A single graph leaf may exceed the configured concurrency budget. W16.5
    # runs such a leaf alone, so preflight must include that one-leaf working
    # set rather than pretending the configured budget is a hard per-leaf cap.
    with RFSRecursiveFamilyReader(graph_path, verify_footer=False, cache_bytes=0) as graph_probe:
        max_single_leaf_decode_bytes = max(
            (
                int(node.get("stored_size", 0)) + int(node.get("raw_size", 0))
                for node in graph_probe.nodes.values()
                if node.get("op") == "leaf"
            ),
            default=0,
        )
    decode_queue_bytes = max(decode_memory_budget_bytes, max_single_leaf_decode_bytes)
    ram_preflight = _memory_preflight(
        sources["step142000"], reserve_bytes=int(args.ram_reserve_mib) * 1024 * 1024
    )
    ram_preflight["recursive_graph_leaf_cache_bytes"] = cache_bytes
    ram_preflight["adaptive_delta_host_stage_bytes"] = host_stage_bytes
    ram_preflight["adaptive_delta_decode_queue_bytes"] = decode_queue_bytes
    ram_preflight["adaptive_delta_decode_budget_bytes"] = decode_memory_budget_bytes
    ram_preflight["adaptive_delta_largest_single_leaf_decode_bytes"] = max_single_leaf_decode_bytes
    ram_preflight["adaptive_delta_largest_tensor_bytes"] = largest_tensor_bytes
    ram_preflight["required_available_ram_bytes"] = (
        int(ram_preflight["required_available_ram_bytes"]) + cache_bytes + host_stage_bytes + decode_queue_bytes
    )
    ram_preflight["passed"] = int(ram_preflight["available_physical_ram_bytes"]) >= int(
        ram_preflight["required_available_ram_bytes"]
    )
    print("RAM preflight (includes graph leaf cache):", json.dumps(ram_preflight, ensure_ascii=False), flush=True)
    if not ram_preflight["passed"]:
        raise MemoryError("Insufficient system RAM for the FP16 model and configured graph cache; no model was allocated")

    torch.manual_seed(int(args.seed))
    model = _build_hf_model(torch, cfg_data, threads=int(args.threads))
    model.eval()
    params = dict(model.named_parameters())
    source_schema = {
        version: _validate_source_schema(path, set(params))
        for version, path in sources.items()
    }
    source_tensor_schemas = {
        version: _safetensors_schema(path) for version, path in sources.items()
    }

    reader = RFSRecursiveFamilyReader(graph_path, verify_footer=True, cache_bytes=cache_bytes)
    try:
        graph_schema = _validate_graph_schema(
            reader, model, ("step142000", "step143000"), source_tensor_schemas
        )
        # W16.5 reconstructs and verifies one parameter in host RAM, then performs
        # one validated host-to-device commit. No full-size staging tensor is
        # allocated on CUDA; retain a 32 MiB safety allowance for transfer/runtime work.
        largest_cuda_stage_bytes = 0
        stage_workspace_mib = 32
        effective_workspace_mib = int(args.workspace_mib) + int(stage_workspace_mib)
        graph_vram_preflight = _vram_preflight(
            torch, model,
            workspace_mib=effective_workspace_mib,
            reserve_mib=int(args.gpu_reserve_mib),
        )
        graph_vram_preflight["activation_workspace_allowance_bytes"] = int(args.workspace_mib) * 1024 * 1024
        graph_vram_preflight["resident_delta_largest_cuda_stage_bytes"] = largest_cuda_stage_bytes
        graph_vram_preflight["resident_delta_extra_workspace_bytes"] = int(stage_workspace_mib) * 1024 * 1024
        graph_vram_preflight["total_additional_workspace_bytes"] = effective_workspace_mib * 1024 * 1024
        print("GPU preflight:", json.dumps(graph_vram_preflight, ensure_ascii=False), flush=True)
        report: dict[str, Any] = {
            "ok": False,
            "stage": "W16.5.1_ADAPTIVE_DELTA_RUNTIME_HOTFIX",
            "graph_archive": str(graph_path),
            "graph_file_bytes": graph_path.stat().st_size,
            "graph_footer_sha256_verified_on_open": bool(reader._footer_verified),
            "source_checkpoints": {key: str(value) for key, value in sources.items()},
            "source_schema": source_schema,
            "graph_schema": graph_schema,
            "ram_preflight": ram_preflight,
            "gpu_preflight": graph_vram_preflight,
            "graph_cache_limit_bytes": cache_bytes,
            "decode_workers": int(args.decode_workers),
            "decode_memory_budget_bytes": decode_memory_budget_bytes,
            "decode_largest_single_leaf_working_set_bytes": max_single_leaf_decode_bytes,
            "delta_apply_mode": "cpu_staged_batched_xor_threaded_decode",
            "compute_dtype": "FP16",
            "device": "CUDA",
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "attention_backend": "eager",
            "prompt_token_ids": [int(x) for x in args.prompt_ids.split(",") if x.strip()],
            "max_new_tokens": int(args.max_new_tokens),
            "versions": [],
            "limitations": [
                "This reuses the already verified W15.12 mixed CPU/CUDA execution path; it is not a new inference algorithm.",
                "All 24 transformer layers, final LayerNorm and root RoPE are on CUDA; input embedding and LM head remain on CPU.",
                "One FP16 model instance and one persistent graph reader are reused.",
                "Target XOR leaves are decoded in a byte-budgeted thread pool and applied directly to disjoint regions in the Base host staging buffer.",
                "One host copy of the active parameter doubles as the Target staging buffer; no second full-tensor Delta buffer is allocated. The complete Target SHA-256 is checked before a single commit copy.",
                "GPU resident Base parameters are copied to host once for Base SHA-256 and exact host-side leaf XOR; verified Target bytes are copied back once for commit.",
                "FULL and non-base REF leaves still need their own payload reads.",
                "Leaf payloads are read by the parent Reader and decoded by a bounded ThreadPoolExecutor; these are local diagnostic measurements, not standardized benchmarks.",
            ],
        }
        _write_report(report_path, report, verbose=bool(getattr(args, "verbose_report", False)))
        if not graph_vram_preflight["passed"]:
            report["failure_reason"] = "Insufficient free VRAM; no CUDA layer was allocated."
            _write_report(report_path, report, verbose=bool(getattr(args, "verbose_report", False)))
            raise MemoryError("Insufficient free VRAM for all 24 transformer layers with configured workspace/reserve")

        prompt_ids = [int(x.strip()) for x in args.prompt_ids.split(",") if x.strip()]
        vocab_size = int(cfg_data["vocab_size"])
        if not prompt_ids or any(token < 0 or token >= vocab_size for token in prompt_ids):
            raise ValueError("prompt_token_ids must be non-empty and within model vocabulary")
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device="cpu")
        device = torch.device("cuda:0")
        torch.cuda.reset_peak_memory_stats(device)
        all_started = time.perf_counter()

        try:
            print("[step142000] Loading base parameters from Recursive Family Graph...", flush=True)
            base_graph_load = _load_model_from_recursive_graph(
                torch, model, reader, "step142000", progress_every=int(args.progress_every)
            )
            print("[GPU] Moving 24 transformer layers to CUDA...", flush=True)
            gpu_transfer_seconds = _move_transformer_stack(model, device, progress=True)
            torch.cuda.reset_peak_memory_stats(device)
            print("[step142000] Running graph-backed model (full prefill + KV decode)...", flush=True)
            base_graph_output = _gpu_prefill_and_greedy_decode(
                torch, model, input_ids, max_new_tokens=int(args.max_new_tokens)
            )
            torch.cuda.synchronize(device)
            print("[step142000] Loading independent Safetensors base reference...", flush=True)
            base_reference_load = _load_safetensors_into_mixed_model(
                torch, model, sources["step142000"], progress_every=int(args.progress_every)
            )
            torch.cuda.synchronize(device)
            base_reference_output = _gpu_prefill_and_greedy_decode(
                torch, model, input_ids, max_new_tokens=int(args.max_new_tokens)
            )
            base_comparison = _compare_outputs(
                torch, base_graph_output, base_reference_output,
                atol=float(args.atol), rtol=float(args.rtol)
            )
            base_peak_allocated = int(torch.cuda.max_memory_allocated(device))
            base_peak_reserved = int(torch.cuda.max_memory_reserved(device))
            base_item = {
                "version": "step142000",
                "graph_load": base_graph_load,
                "source_reference_load": base_reference_load,
                "gpu_layer_transfer_seconds": gpu_transfer_seconds,
                "graph_prefill_seconds": base_graph_output["prefill_seconds"],
                "source_prefill_seconds": base_reference_output["prefill_seconds"],
                "graph_decode_seconds": base_graph_output["decode_seconds"],
                "source_decode_seconds": base_reference_output["decode_seconds"],
                "comparison": base_comparison,
                "kv_cache_type": base_graph_output["kv_cache_type"],
                "kv_cache_layers": base_graph_output["kv_cache_layers"],
                "kv_cache_verified": base_graph_output["kv_cache_verified"],
                "kv_cache_report": base_graph_output["kv_cache_report"],
                "cuda_peak_allocated_bytes": base_peak_allocated,
                "cuda_peak_reserved_bytes": base_peak_reserved,
                "passed": base_comparison["all_passed"],
            }
            report["versions"].append(base_item)
            _write_report(report_path, report, verbose=bool(getattr(args, "verbose_report", False)))
            del base_graph_output, base_reference_output
            gc.collect()
            torch.cuda.empty_cache()
            if not base_item["passed"]:
                raise AssertionError("W16.5 base graph output differs from direct Safetensors reference")

            # The model now contains the independently verified step142000 source weights.
            # The following transition must not read the paired Base graph subtree.
            print("[step143000] Applying target XOR leaves to resident step142000 weights...", flush=True)
            target_delta_apply = _apply_recursive_version_to_model(
                torch, model, reader, "step142000", "step143000",
                progress_every=int(args.progress_every),
                decode_workers=int(args.decode_workers),
                decode_memory_budget_bytes=decode_memory_budget_bytes,
            )
            torch.cuda.synchronize(device)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            print("[step143000] Running resident-delta target version (full prefill + KV decode)...", flush=True)
            target_graph_output = _gpu_prefill_and_greedy_decode(
                torch, model, input_ids, max_new_tokens=int(args.max_new_tokens)
            )
            torch.cuda.synchronize(device)
            print("[step143000] Loading independent Safetensors target reference...", flush=True)
            target_reference_load = _load_safetensors_into_mixed_model(
                torch, model, sources["step143000"], progress_every=int(args.progress_every)
            )
            torch.cuda.synchronize(device)
            target_reference_output = _gpu_prefill_and_greedy_decode(
                torch, model, input_ids, max_new_tokens=int(args.max_new_tokens)
            )
            target_comparison = _compare_outputs(
                torch, target_graph_output, target_reference_output,
                atol=float(args.atol), rtol=float(args.rtol)
            )
            target_peak_allocated = int(torch.cuda.max_memory_allocated(device))
            target_peak_reserved = int(torch.cuda.max_memory_reserved(device))
            target_item = {
                "version": "step143000",
                "resident_delta_apply": target_delta_apply,
                "source_reference_load": target_reference_load,
                "graph_prefill_seconds": target_graph_output["prefill_seconds"],
                "source_prefill_seconds": target_reference_output["prefill_seconds"],
                "graph_decode_seconds": target_graph_output["decode_seconds"],
                "source_decode_seconds": target_reference_output["decode_seconds"],
                "comparison": target_comparison,
                "kv_cache_type": target_graph_output["kv_cache_type"],
                "kv_cache_layers": target_graph_output["kv_cache_layers"],
                "kv_cache_verified": target_graph_output["kv_cache_verified"],
                "kv_cache_report": target_graph_output["kv_cache_report"],
                "cuda_peak_allocated_bytes": target_peak_allocated,
                "cuda_peak_reserved_bytes": target_peak_reserved,
                "passed": target_comparison["all_passed"],
            }
            report["versions"].append(target_item)
            reader_stats = dict(reader.stats)
            report["graph_reader_final_stats"] = reader_stats
            report["version_switch_metrics"] = {
                "one_model_instance_reused": True,
                "reader_instance_reused": True,
                "manifest_parse_count": 1,
                "footer_verification_count": 1,
                "switch_mode": "cpu_staged_batched_xor_threaded_decode",
                "target_load_seconds": target_delta_apply["load_seconds"],
                "target_parameter_bytes_committed": target_delta_apply["target_parameter_bytes_committed"],
                "target_parameter_bytes_retained_noop": target_delta_apply["target_parameter_bytes_retained_noop"],
                "target_delta_raw_bytes_decoded": target_delta_apply["delta_raw_bytes"],
                "target_full_raw_bytes_decoded": target_delta_apply["full_raw_bytes"],
                "target_ref_raw_bytes_decoded": target_delta_apply["ref_raw_bytes"],
                "target_xor_leaf_apply_count": target_delta_apply["xor_leaf_apply_count"],
                "target_full_leaf_apply_count": target_delta_apply["full_leaf_apply_count"],
                "target_ref_noop_count": target_delta_apply["ref_noop_count"],
                "target_identical_tensor_noop_count": target_delta_apply["identical_tensor_noop_count"],
                "target_base_dependency_nodes_read": target_delta_apply["base_graph_dependency_nodes_read"],
                "target_reader_stats_delta": target_delta_apply["reader_stats_delta"],
                "decode_workers_configured": target_delta_apply["decode_workers_configured"],
                "host_to_device_bytes": target_delta_apply["host_to_device_bytes"],
                "device_to_host_bytes": target_delta_apply["device_to_host_bytes"],
                "cuda_commit_copy_count": target_delta_apply["cuda_commit_copy_count"],
                "cpu_xor_bytes": target_delta_apply["cpu_xor_bytes"],
                "cpu_xor_seconds": target_delta_apply["cpu_xor_seconds"],
                "delta_decode_wall_seconds": target_delta_apply["delta_decode_wall_seconds"],
                "target_hash_seconds": target_delta_apply["target_hash_seconds"],
                "commit_seconds": target_delta_apply["commit_seconds"],
                "host_stage_peak_bytes": target_delta_apply["host_stage_peak_bytes"],
                "delta_encoded_payload_bytes_read": target_delta_apply["delta_encoded_payload_bytes_read"],
                "decode_max_pending_tasks": target_delta_apply["decode_max_pending_tasks"],
                "decode_max_pending_encoded_bytes": target_delta_apply["decode_max_pending_encoded_bytes"],
                "decode_max_estimated_inflight_bytes": target_delta_apply["decode_max_estimated_inflight_bytes"],
                "decode_pending_bytes_budget": target_delta_apply["decode_pending_bytes_budget"],
                "decode_memory_budget_bytes": target_delta_apply["decode_memory_budget_bytes"],
                "decode_oversized_leaf_task_count": target_delta_apply["decode_oversized_leaf_task_count"],
                "base_graph_load_reader_stats_delta": base_graph_load["graph_reader_stats_delta"],
                "resident_base_bytes_hashed": target_delta_apply["resident_base_bytes_hashed"],
                "target_bytes_verified": target_delta_apply["target_bytes_verified"],
                "interpretation": (
                    "The switch copies each resident Base tensor to one host staging buffer, verifies Base SHA-256, applies byte-budgeted decoded XOR leaves directly to their disjoint regions, applies FULL/REF replacements, verifies complete Target SHA-256, and commits the same staging buffer in one copy."
                ),
            }
            del target_graph_output, target_reference_output
            gc.collect()

            report["all_24_transformer_layers_on_cuda"] = True
            report["gpu_resident_layer_count"] = 24
            report["gpu_resident_final_layer_norm"] = True
            report["gpu_resident_root_rotary_embedding"] = True
            report["input_embedding_device"] = "cpu"
            report["lm_head_device"] = "cpu"
            report["max_cuda_peak_allocated_bytes"] = max(base_peak_allocated, target_peak_allocated)
            report["max_cuda_peak_reserved_bytes"] = max(base_peak_reserved, target_peak_reserved)
            report["versions_passed"] = sum(1 for item in report["versions"] if item["passed"])
            report["elapsed_seconds"] = time.perf_counter() - all_started
            report["ok"] = report["versions_passed"] == 2 and len(report["versions"]) == 2
            _write_report(report_path, report, verbose=bool(getattr(args, "verbose_report", False)))
            return report
        finally:
            try:
                for layer in model.gpt_neox.layers:
                    if any(parameter.device.type == "cuda" for parameter in layer.parameters()):
                        layer.to(device="cpu")
                if any(parameter.device.type == "cuda" for parameter in model.gpt_neox.final_layer_norm.parameters()):
                    model.gpt_neox.final_layer_norm.to(device="cpu")
                if any(buffer.device.type == "cuda" for buffer in model.gpt_neox.rotary_emb.buffers()):
                    model.gpt_neox.rotary_emb.to(device="cpu")
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
            except Exception:
                pass
            gc.collect()
            if report_path.exists():
                report["elapsed_seconds"] = time.perf_counter() - all_started
                _write_report(report_path, report, verbose=bool(getattr(args, "verbose_report", False)))
    finally:
        reader.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="W16.5: batched host-side XOR application with parallel lossless leaf decoding"
    )
    parser.add_argument("--graph", required=True, help="W16.1 .rfsrf Recursive Family Graph")
    parser.add_argument("--base-source", required=True, help="Independent step142000 Safetensors reference")
    parser.add_argument("--target-source", required=True, help="Independent step143000 Safetensors reference")
    parser.add_argument("--config")
    parser.add_argument("--report", required=True)
    parser.add_argument("--threads", type=int, default=6, help="PyTorch CPU intra-op threads")
    parser.add_argument("--decode-workers", type=int, default=4, help="Bounded parallel leaf decoder threads (1-8)")
    parser.add_argument(
        "--decode-memory-budget-mib",
        type=int,
        default=64,
        help="Estimated in-flight encoded+decoded leaf memory budget in MiB (single oversized leaf may exceed it)",
    )
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--prompt-ids", default="1,42,314,2718")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--ram-reserve-mib", type=int, default=768)
    parser.add_argument("--workspace-mib", type=int, default=128)
    parser.add_argument("--gpu-reserve-mib", type=int, default=384)
    parser.add_argument("--cache-mib", type=int, default=512)
    parser.add_argument("--progress-every", type=int, default=24)
    parser.add_argument("--force-report", action="store_true")
    parser.add_argument("--verbose-report", action="store_true", help="Include per-tensor diagnostic records in the JSON report (large).")
    return parser


def _chat_summary(report: dict[str, Any]) -> dict[str, Any]:
    switch = report.get("version_switch_metrics", {})
    versions = report.get("versions", [])
    target = next((item for item in versions if item.get("version") == "step143000"), {})
    comparison = target.get("comparison", {})
    prefill = comparison.get("prefill_logits", {})
    decode = comparison.get("kv_decode_logits", {})
    return {
        "ok": report.get("ok", False),
        "stage": report.get("stage"),
        "versions_passed": report.get("versions_passed", 0),
        "decode_workers_configured": switch.get("decode_workers_configured"),
        "decode_memory_budget_bytes": switch.get("decode_memory_budget_bytes"),
        "switch_mode": switch.get("switch_mode"),
        "target_load_seconds": switch.get("target_load_seconds"),
        "target_delta_raw_bytes_decoded": switch.get("target_delta_raw_bytes_decoded"),
        "target_encoded_payload_bytes_read": switch.get("delta_encoded_payload_bytes_read"),
        "target_base_dependency_nodes_read": switch.get("target_base_dependency_nodes_read"),
        "cpu_xor_seconds": switch.get("cpu_xor_seconds"),
        "delta_decode_wall_seconds": switch.get("delta_decode_wall_seconds"),
        "target_hash_seconds": switch.get("target_hash_seconds"),
        "commit_seconds": switch.get("commit_seconds"),
        "device_to_host_bytes": switch.get("device_to_host_bytes"),
        "host_to_device_bytes": switch.get("host_to_device_bytes"),
        "cuda_commit_copy_count": switch.get("cuda_commit_copy_count"),
        "host_stage_peak_bytes": switch.get("host_stage_peak_bytes"),
        "decode_max_pending_tasks": switch.get("decode_max_pending_tasks"),
        "decode_max_pending_encoded_bytes": switch.get("decode_max_pending_encoded_bytes"),
        "decode_max_estimated_inflight_bytes": switch.get("decode_max_estimated_inflight_bytes"),
        "decode_pending_bytes_budget": switch.get("decode_pending_bytes_budget"),
        "decode_oversized_leaf_task_count": switch.get("decode_oversized_leaf_task_count"),
        "prefill_max_absolute_error": prefill.get("max_absolute_error"),
        "decode_max_absolute_error": decode.get("max_absolute_error"),
        "generated_token_ids_match": comparison.get("generated_token_ids_match"),
        "generated_token_ids": comparison.get("rfs2_generated_token_ids"),
        "max_cuda_peak_allocated_bytes": report.get("max_cuda_peak_allocated_bytes"),
        "elapsed_seconds": report.get("elapsed_seconds"),
        "full_report": report.get("report_path"),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run(args)
    except Exception as exc:
        print(f"W16.5 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2
    report["report_path"] = str(Path(args.report).resolve())
    summary = _chat_summary(report)
    report_path = Path(args.report).resolve()
    summary_path = report_path.with_name(report_path.stem + "_summary_for_chat.json")
    _atomic_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Compact report: {report_path}", flush=True)
    print(f"Chat summary: {summary_path}", flush=True)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
