"""W16.6: pinned-host transfer pipeline for adaptive Recursive Family delta apply.

This iteration keeps W16.5's exact, per-tensor transactional CPU XOR path, but:
- allocates one reusable page-locked host staging buffer when CUDA supports it;
- starts D2H transfer of the resident Base tensor on a dedicated CUDA stream;
- overlaps that D2H transfer with CPU decoding of the XOR leaves;
- commits the verified Target from the same pinned buffer asynchronously;
- falls back safely to the W16.5 pageable path when pinned allocation is unavailable.

No archive-format change and no full-delta allocation on the GPU. The graph and
source checkpoints remain read-only. The target parameter is not changed until
its SHA-256 has been verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import w16_5_adaptive_delta_runtime as w165


def _cuda_event_seconds(start_event: Any, end_event: Any) -> float:
    """Return elapsed CUDA event time in seconds after the end event is complete."""
    end_event.synchronize()
    return float(start_event.elapsed_time(end_event)) / 1000.0


def _apply_recursive_delta_to_parameter(
    torch_mod: Any,
    parameter: Any,
    reader: Any,
    tensor_name: str,
    base_version: str,
    target_version: str,
    *,
    executor: ThreadPoolExecutor | None = None,
    decode_workers: int = 4,
    pinned_buffer: Any | None = None,
    transfer_stream: Any | None = None,
) -> dict[str, Any]:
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
    byte_count = int(parameter.numel() * itemsize)
    started = time.perf_counter()
    is_cuda = parameter.device.type == "cuda"
    use_pinned = bool(is_cuda and pinned_buffer is not None and transfer_stream is not None)
    if use_pinned and pinned_buffer.numel() < byte_count:
        raise ValueError("Reusable pinned staging buffer is smaller than the current tensor")

    own_executor = executor is None
    pool = executor or ThreadPoolExecutor(
        max_workers=max(1, int(decode_workers)), thread_name_prefix="rfs-leaf-decode"
    )

    try:
        resident_bytes = parameter.detach().view(torch_mod.uint8).reshape(-1)
        pin_view = None
        base_host_tensor = None
        d2h_event_seconds = 0.0
        h2d_event_seconds = 0.0
        d2h_started_at = 0.0
        d2h_decode_overlap_seconds = 0.0
        decode_phase_seconds = 0.0

        # Start Base D2H first, then use the CPU while DMA is in flight to
        # traverse/decode all XOR leaves into a separate bounded per-tensor buffer.
        if is_cuda and use_pinned:
            pin_view = pinned_buffer[:byte_count]
            current_stream = torch_mod.cuda.current_stream(parameter.device)
            transfer_stream.wait_stream(current_stream)
            d2h_start = torch_mod.cuda.Event(enable_timing=True)
            d2h_end = torch_mod.cuda.Event(enable_timing=True)
            with torch_mod.cuda.stream(transfer_stream):
                d2h_start.record(transfer_stream)
                pin_view.copy_(resident_bytes, non_blocking=True)
                d2h_end.record(transfer_stream)
            base_host = pin_view.numpy()
        elif is_cuda:
            copy_started = time.perf_counter()
            base_host_tensor = resident_bytes.to(device="cpu", copy=True).contiguous()
            base_host = base_host_tensor.numpy().reshape(-1)
            d2h_event_seconds = time.perf_counter() - copy_started
        else:
            base_copy_started = time.perf_counter()
            base_host = np.array(resident_bytes.detach().numpy(), dtype=np.uint8, copy=True)
            d2h_event_seconds = time.perf_counter() - base_copy_started

        # If graph metadata declares the whole tensor identical, only verify the
        # resident bytes and skip graph traversal/payload reads entirely.
        if expected_base_hash == expected_target_hash:
            if is_cuda and use_pinned:
                d2h_event_seconds = _cuda_event_seconds(d2h_start, d2h_end)
            base_hash_started = time.perf_counter()
            base_digest = hashlib.sha256(memoryview(base_host).cast("B")).hexdigest()
            base_hash_seconds = time.perf_counter() - base_hash_started
            if base_digest != expected_base_hash:
                raise ValueError(
                    f"Resident base SHA-256 mismatch before no-op for {tensor_name}: "
                    f"{base_digest} != {expected_base_hash}"
                )
            return {
                "tensor": tensor_name, "shape": list(shape), "dtype": dtype_name,
                "resident_base_sha256_verified": True,
                "target_sha256_verified_before_commit": True,
                "identical_tensor_noop": True, "committed": True,
                "xor_leaf_apply_count": 0, "full_leaf_apply_count": 0,
                "ref_noop_count": 0, "ref_payload_read_count": 0, "split_visit_count": 0,
                "delta_raw_bytes": 0, "full_raw_bytes": 0, "ref_raw_bytes": 0,
                "base_dependency_nodes_read": 0, "resident_base_bytes_hashed": byte_count,
                "target_bytes_verified": byte_count, "parameter_device": str(parameter.device),
                "elapsed_seconds": time.perf_counter() - started,
                "base_copy_seconds": d2h_event_seconds, "base_hash_seconds": base_hash_seconds,
                "delta_decode_wall_seconds": 0.0, "delta_payload_read_seconds": 0.0,
                "cpu_xor_seconds": 0.0, "target_hash_seconds": 0.0, "commit_seconds": 0.0,
                "host_stage_peak_bytes": byte_count, "host_stage_bytes_for_tensor": byte_count,
                "host_to_device_bytes": 0, "device_to_host_bytes": byte_count if is_cuda else 0,
                "cuda_commit_copy_count": 0, "cuda_xor_kernel_count": 0,
                "decode_workers_configured": max(1, int(decode_workers)),
                "decode_max_pending_tasks": 0, "pinned_memory_used": use_pinned,
                "pinned_transfer_buffer_bytes": int(pinned_buffer.numel()) if use_pinned else 0,
                "d2h_transfer_seconds": d2h_event_seconds if is_cuda else 0.0,
                "h2d_transfer_seconds": 0.0,
                "d2h_decode_overlap_seconds": 0.0,
                "d2h_decode_overlap_ratio": 0.0,
                "transfer_mode": "pinned_overlap" if use_pinned else ("pageable_fallback" if is_cuda else "cpu"),
            }

        stats_before = dict(reader.stats)
        groups, counts = w165._collect_target_leaf_groups(
            reader, tensor_name, base_version, target_version
        )
        delta_host = np.zeros(byte_count, dtype=np.uint8) if counts["xor_leaf_apply_count"] else None
        delta_view = delta_host.reshape(shape + (itemsize,)) if delta_host is not None else None
        target_view = base_host.reshape(shape + (itemsize,))
        max_pending = max(1, max(1, int(decode_workers)) * 2)

        def put_leaf(group: Any, raw: bytes, kind: str) -> None:
            uses = [use for use in group.uses if use.kind == kind]
            if not uses:
                return
            region_shape = uses[0].region_shape
            raw_array_shape = region_shape + (itemsize,) if region_shape else (itemsize,)
            raw_array = np.frombuffer(raw, dtype=np.uint8).reshape(raw_array_shape)
            for use in uses:
                expected_len = (math.prod(use.region_shape) if use.region_shape else 1) * itemsize
                if len(raw) != expected_len:
                    raise ValueError(f"Leaf byte length mismatch for {tensor_name}/{group.node_id}")
                if use.region_shape:
                    destination = (delta_view if kind == "xor" else target_view)[
                        use.dst_slices + (slice(None),)
                    ]
                else:
                    destination = delta_view if kind == "xor" else target_view
                destination[...] = raw_array

        delta_metrics = w165._decode_group_kind(
            reader, groups, "xor", executor=pool, max_pending=max_pending,
            consume=lambda group, raw: put_leaf(group, raw, "xor"),
        )
        decode_phase_seconds = float(delta_metrics["decode_wall_seconds"])

        # Complete asynchronous Base transfer only after decode work has run.
        if is_cuda and use_pinned:
            d2h_event_seconds = _cuda_event_seconds(d2h_start, d2h_end)
            d2h_decode_overlap_seconds = min(d2h_event_seconds, decode_phase_seconds)
        base_hash_started = time.perf_counter()
        base_digest = hashlib.sha256(memoryview(base_host).cast("B")).hexdigest()
        base_hash_seconds = time.perf_counter() - base_hash_started
        if base_digest != expected_base_hash:
            raise ValueError(
                f"Resident base SHA-256 mismatch before transition for {tensor_name}: "
                f"{base_digest} != {expected_base_hash}"
            )

        cpu_xor_seconds = 0.0
        if delta_host is not None:
            xor_started = time.perf_counter()
            np.bitwise_xor(base_host, delta_host, out=base_host)
            cpu_xor_seconds = time.perf_counter() - xor_started

        replacement_metrics = w165._decode_group_kind(
            reader, groups, "replace", executor=pool, max_pending=max_pending,
            consume=lambda group, raw: put_leaf(group, raw, "replace"),
        )
        target_hash_started = time.perf_counter()
        target_digest = hashlib.sha256(memoryview(base_host).cast("B")).hexdigest()
        target_hash_seconds = time.perf_counter() - target_hash_started
        if target_digest != expected_target_hash:
            raise ValueError(
                f"Target SHA-256 mismatch after W16.6 pinned pipeline for {tensor_name}: "
                f"{target_digest} != {expected_target_hash}"
            )

        commit_started = time.perf_counter()
        if is_cuda and use_pinned:
            current_stream = torch_mod.cuda.current_stream(parameter.device)
            transfer_stream.wait_stream(current_stream)
            h2d_start = torch_mod.cuda.Event(enable_timing=True)
            h2d_end = torch_mod.cuda.Event(enable_timing=True)
            with torch_mod.cuda.stream(transfer_stream):
                h2d_start.record(transfer_stream)
                resident_bytes.copy_(pin_view, non_blocking=True)
                h2d_end.record(transfer_stream)
            h2d_transfer_seconds = _cuda_event_seconds(h2d_start, h2d_end)
            commit_seconds = time.perf_counter() - commit_started
        else:
            host_target = torch_mod.from_numpy(base_host)
            with torch_mod.no_grad():
                resident_bytes.copy_(host_target, non_blocking=False)
            if is_cuda:
                torch_mod.cuda.synchronize(parameter.device)
            commit_seconds = time.perf_counter() - commit_started
            h2d_transfer_seconds = commit_seconds if is_cuda else 0.0

        stats_after = dict(reader.stats)
        host_stage_peak = byte_count * (2 if delta_host is not None else 1)
        return {
            "tensor": tensor_name, "shape": list(shape), "dtype": dtype_name,
            "resident_base_sha256_verified": True,
            "target_sha256_verified_before_commit": True,
            "identical_tensor_noop": False, "committed": True,
            **counts,
            "resident_base_bytes_hashed": byte_count, "target_bytes_verified": byte_count,
            "parameter_device": str(parameter.device),
            "elapsed_seconds": time.perf_counter() - started,
            "base_copy_seconds": d2h_event_seconds,
            "base_hash_seconds": base_hash_seconds,
            "delta_payload_read_seconds": float(delta_metrics["payload_read_seconds"]),
            "delta_decode_wall_seconds": float(delta_metrics["decode_wall_seconds"]),
            "replacement_payload_read_seconds": float(replacement_metrics["payload_read_seconds"]),
            "replacement_decode_wall_seconds": float(replacement_metrics["decode_wall_seconds"]),
            "cpu_xor_seconds": cpu_xor_seconds,
            "target_hash_seconds": target_hash_seconds,
            "commit_seconds": commit_seconds,
            "delta_encoded_payload_bytes_read": int(delta_metrics["encoded_payload_bytes_read"]),
            "replacement_encoded_payload_bytes_read": int(replacement_metrics["encoded_payload_bytes_read"]),
            "delta_unique_leaf_decodes": int(delta_metrics["unique_leaf_count"]),
            "replacement_unique_leaf_decodes": int(replacement_metrics["unique_leaf_count"]),
            "decode_cache_hits": int(delta_metrics["cache_hits"] + replacement_metrics["cache_hits"]),
            "decode_workers_configured": max(1, int(decode_workers)),
            "decode_max_pending_tasks": max(
                int(delta_metrics["max_pending_decode_tasks"]),
                int(replacement_metrics["max_pending_decode_tasks"]),
            ),
            "host_stage_peak_bytes": host_stage_peak,
            "host_stage_bytes_for_tensor": host_stage_peak,
            "device_to_host_bytes": byte_count if is_cuda else 0,
            "host_to_device_bytes": byte_count if is_cuda else 0,
            "cuda_commit_copy_count": 1 if is_cuda else 0,
            "cuda_xor_kernel_count": 0,
            "cpu_xor_bytes": int(counts["delta_raw_bytes"]),
            "reader_stats_delta": w165._stats_delta(stats_before, stats_after),
            "pinned_memory_used": use_pinned,
            "pinned_transfer_buffer_bytes": int(pinned_buffer.numel()) if use_pinned else 0,
            "d2h_transfer_seconds": d2h_event_seconds if is_cuda else 0.0,
            "h2d_transfer_seconds": h2d_transfer_seconds,
            "d2h_decode_overlap_seconds": d2h_decode_overlap_seconds,
            "d2h_decode_overlap_ratio": (
                d2h_decode_overlap_seconds / decode_phase_seconds if decode_phase_seconds > 0 else 0.0
            ),
            "transfer_mode": "pinned_overlap" if use_pinned else ("pageable_fallback" if is_cuda else "cpu"),
        }
    finally:
        if own_executor:
            pool.shutdown(wait=True, cancel_futures=True)


def _apply_recursive_version_to_model(
    torch_mod: Any,
    model: Any,
    reader: Any,
    base_version: str,
    target_version: str,
    *,
    progress_every: int = 24,
    decode_workers: int = 4,
) -> dict[str, Any]:
    if not 1 <= int(decode_workers) <= 8:
        raise ValueError("decode_workers must be between 1 and 8")
    params = dict(model.named_parameters())
    missing = sorted(set(params) - set(reader.tensors))
    if missing:
        raise KeyError("Recursive Family graph is missing model parameters: " + ", ".join(missing[:20]))

    cuda_params = [p for p in params.values() if p.device.type == "cuda"]
    # Only CUDA-resident parameters need the pinned DMA buffer. CPU-resident
    # embeddings/LM head are handled directly in pageable host memory.
    max_tensor_bytes = max(
        (int(p.numel()) * int(p.element_size()) for p in cuda_params), default=0
    )
    pinned_buffer = None
    transfer_stream = None
    pinned_mode = False
    pin_error = None
    if cuda_params and max_tensor_bytes:
        try:
            pinned_buffer = torch_mod.empty(
                max_tensor_bytes, dtype=torch_mod.uint8, device="cpu", pin_memory=True
            )
            if not pinned_buffer.is_pinned():
                raise RuntimeError("PyTorch returned a non-pinned host buffer")
            transfer_stream = torch_mod.cuda.Stream(device=cuda_params[0].device)
            pinned_mode = True
        except Exception as exc:
            pinned_buffer = None
            transfer_stream = None
            pin_error = f"{type(exc).__name__}: {exc}"

    started = time.perf_counter()
    stats_before = dict(reader.stats)
    tensor_reports: list[dict[str, Any]] = []
    totals: dict[str, float] = defaultdict(float)
    max_decode_pending_tasks = 0
    max_host_stage_peak_bytes = 0
    max_pinned_buffer_bytes = int(pinned_buffer.numel()) if pinned_buffer is not None else 0
    pinned_memory_tensor_count = 0
    pageable_fallback_tensor_count = 0
    sum_keys = (
        "xor_leaf_apply_count", "full_leaf_apply_count", "ref_noop_count", "ref_payload_read_count",
        "split_visit_count", "delta_raw_bytes", "full_raw_bytes", "ref_raw_bytes",
        "base_dependency_nodes_read", "resident_base_bytes_hashed", "target_bytes_verified",
        "host_to_device_bytes", "device_to_host_bytes", "cuda_commit_copy_count", "cuda_xor_kernel_count",
        "cpu_xor_bytes", "delta_encoded_payload_bytes_read", "replacement_encoded_payload_bytes_read",
        "delta_unique_leaf_decodes", "replacement_unique_leaf_decodes", "decode_cache_hits",
        "base_copy_seconds", "base_hash_seconds", "delta_payload_read_seconds",
        "delta_decode_wall_seconds", "replacement_payload_read_seconds", "replacement_decode_wall_seconds",
        "cpu_xor_seconds", "target_hash_seconds", "commit_seconds", "d2h_transfer_seconds",
        "h2d_transfer_seconds", "d2h_decode_overlap_seconds", "host_stage_bytes_for_tensor",
    )
    totals["identical_tensor_noop_count"] = 0
    totals["target_parameter_bytes_retained_noop"] = 0
    totals["target_parameter_bytes_committed"] = 0

    with ThreadPoolExecutor(max_workers=int(decode_workers), thread_name_prefix="rfs-decode") as executor:
        for index, (name, parameter) in enumerate(params.items(), start=1):
            item = _apply_recursive_delta_to_parameter(
                torch_mod, parameter, reader, name, base_version, target_version,
                executor=executor, decode_workers=decode_workers,
                pinned_buffer=pinned_buffer, transfer_stream=transfer_stream,
            )
            tensor_reports.append(item)
            max_decode_pending_tasks = max(
                max_decode_pending_tasks, int(item.get("decode_max_pending_tasks", 0))
            )
            max_host_stage_peak_bytes = max(
                max_host_stage_peak_bytes, int(item.get("host_stage_peak_bytes", 0))
            )
            if item.get("pinned_memory_used"):
                pinned_memory_tensor_count += 1
            elif parameter.device.type == "cuda":
                pageable_fallback_tensor_count += 1
            if item.get("identical_tensor_noop"):
                totals["identical_tensor_noop_count"] += 1
            for key in sum_keys:
                totals[key] += float(item.get(key, 0))
            tensor_bytes = int(parameter.numel() * parameter.element_size())
            if item.get("identical_tensor_noop"):
                totals["target_parameter_bytes_retained_noop"] += tensor_bytes
            else:
                totals["target_parameter_bytes_committed"] += tensor_bytes
            if progress_every and (index % progress_every == 0 or index == len(params)):
                print(
                    f"    pinned-pipeline-applied {index}/{len(params)} parameter tensors for {target_version}",
                    flush=True,
                )

    stats_after = dict(reader.stats)
    return {
        "base_version": base_version,
        "target_version": target_version,
        "loaded_parameter_tensors": len(tensor_reports),
        "parameter_tensor_count": len(params),
        "load_seconds": time.perf_counter() - started,
        "update_mode": "pinned_host_d2h_decode_overlap_cpu_xor",
        "one_model_instance_reused": True,
        "reader_instance_reused": True,
        "transactional_per_tensor_commit": True,
        "per_tensor_target_sha256_verified_before_commit": True,
        "decode_workers_configured": int(decode_workers),
        "decode_max_pending_tasks": max_decode_pending_tasks,
        "target_base_dependency_nodes_read": int(totals["base_dependency_nodes_read"]),
        "base_graph_dependency_nodes_read": int(totals["base_dependency_nodes_read"]),
        "reader_stats_delta": w165._stats_delta(stats_before, stats_after),
        **dict(totals),
        "host_stage_peak_bytes": max_host_stage_peak_bytes,
        "host_stage_peak_definition": "maximum simultaneous per-tensor Base+Delta host staging; not the sum over tensors",
        "host_stage_total_bytes_processed": int(totals["host_stage_bytes_for_tensor"]),
        "pinned_transfer_buffer_bytes": max_pinned_buffer_bytes,
        "pinned_memory_used": pinned_mode,
        "pinned_memory_tensor_count": pinned_memory_tensor_count,
        "pageable_fallback_tensor_count": pageable_fallback_tensor_count,
        "pinned_memory_error": pin_error,
        "d2h_decode_overlap_ratio": (
            totals["d2h_decode_overlap_seconds"] / totals["delta_decode_wall_seconds"]
            if totals["delta_decode_wall_seconds"] > 0 else 0.0
        ),
        "transfer_mode": "pinned_host_overlap" if pinned_mode else ("pageable_fallback" if cuda_params else "cpu"),
        "parameter_devices": sorted({str(parameter.device) for parameter in params.values()}),
        "tensor_reports": tensor_reports,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run W16.5's proven experiment with W16.6's pinned transfer pipeline."""
    original_apply = w165._apply_recursive_delta_to_parameter
    original_version_apply = w165._apply_recursive_version_to_model
    w165._apply_recursive_delta_to_parameter = _apply_recursive_delta_to_parameter
    w165._apply_recursive_version_to_model = _apply_recursive_version_to_model
    try:
        report = w165.run(args)
    finally:
        w165._apply_recursive_delta_to_parameter = original_apply
        w165._apply_recursive_version_to_model = original_version_apply

    report["stage"] = "W16.6_PINNED_HOST_TRANSFER_OVERLAP"
    report["delta_apply_mode"] = "pinned_host_d2h_decode_overlap_cpu_xor"
    report["limitations"] = [
        "W16.6 overlaps the resident Base D2H transfer with CPU lossless leaf decoding using reusable pinned host memory when supported.",
        "The exact bytewise XOR remains on CPU; this iteration does not claim GPU-side XOR.",
        "One parameter at a time is staged; there is no full-model or full-delta VRAM allocation.",
        "Target SHA-256 is verified before committing each parameter; a failed tensor is not committed.",
        "If pinned allocation is unavailable, the runtime automatically falls back to the W16.5 pageable transfer path.",
        "The input .rfsrf graph and Safetensors sources are read-only.",
    ]
    switch = report.get("version_switch_metrics", {})
    switch.update({
        "switch_mode": report.get("delta_apply_mode"),
        "transfer_mode": report.get("versions", [{}])[-1].get("resident_delta_apply", {}).get("transfer_mode"),
        "pinned_memory_used": report.get("versions", [{}])[-1].get("resident_delta_apply", {}).get("pinned_memory_used"),
        "pinned_transfer_buffer_bytes": report.get("versions", [{}])[-1].get("resident_delta_apply", {}).get("pinned_transfer_buffer_bytes"),
        "host_stage_peak_bytes": report.get("versions", [{}])[-1].get("resident_delta_apply", {}).get("host_stage_peak_bytes"),
        "d2h_transfer_seconds": report.get("versions", [{}])[-1].get("resident_delta_apply", {}).get("d2h_transfer_seconds"),
        "h2d_transfer_seconds": report.get("versions", [{}])[-1].get("resident_delta_apply", {}).get("h2d_transfer_seconds"),
        "d2h_decode_overlap_seconds": report.get("versions", [{}])[-1].get("resident_delta_apply", {}).get("d2h_decode_overlap_seconds"),
        "d2h_decode_overlap_ratio": report.get("versions", [{}])[-1].get("resident_delta_apply", {}).get("d2h_decode_overlap_ratio"),
        "interpretation": (
            "Pinned host staging allows asynchronous D2H of resident Base to overlap with lossless CPU decoding of XOR leaves. "
            "After Base and Target SHA-256 checks, the validated host buffer is committed to the existing parameter. "
            "No full-size temporary tensor is allocated on CUDA."
        ),
    })
    report["version_switch_metrics"] = switch
    report["pinned_transfer_pipeline"] = {
        "enabled_if_supported": True,
        "decode_workers": int(getattr(args, "decode_workers", 4)),
        "mode": switch.get("transfer_mode"),
        "host_stage_peak_bytes_is_max_per_tensor": True,
        "d2h_decode_overlap_seconds": switch.get("d2h_decode_overlap_seconds"),
        "d2h_decode_overlap_ratio": switch.get("d2h_decode_overlap_ratio"),
    }
    report_path = Path(args.report).resolve()
    w165._write_report(report_path, report, verbose=bool(getattr(args, "verbose_report", False)))
    return report


def _compact_summary(report: dict[str, Any], report_path: Path) -> dict[str, Any]:
    switch = report.get("version_switch_metrics", {})
    versions = report.get("versions", [])
    target = next((item for item in versions if item.get("version") == "step143000"), {})
    comparison = target.get("comparison", {})
    prefill = comparison.get("prefill_logits", {})
    decode = comparison.get("kv_decode_logits", {})
    return {
        "ok": bool(report.get("ok", False)),
        "stage": report.get("stage"),
        "versions_passed": report.get("versions_passed", 0),
        "switch_mode": switch.get("switch_mode"),
        "target_load_seconds": switch.get("target_load_seconds"),
        "pinned_memory_used": switch.get("pinned_memory_used"),
        "pinned_transfer_buffer_bytes": switch.get("pinned_transfer_buffer_bytes"),
        "decode_workers": switch.get("decode_workers_configured"),
        "d2h_transfer_seconds": switch.get("d2h_transfer_seconds"),
        "h2d_transfer_seconds": switch.get("h2d_transfer_seconds"),
        "delta_decode_wall_seconds": switch.get("delta_decode_wall_seconds"),
        "d2h_decode_overlap_seconds": switch.get("d2h_decode_overlap_seconds"),
        "d2h_decode_overlap_ratio": switch.get("d2h_decode_overlap_ratio"),
        "cpu_xor_seconds": switch.get("cpu_xor_seconds"),
        "target_hash_seconds": switch.get("target_hash_seconds"),
        "commit_seconds": switch.get("commit_seconds"),
        "target_delta_raw_bytes_decoded": switch.get("target_delta_raw_bytes_decoded"),
        "target_encoded_payload_bytes_read": switch.get("delta_encoded_payload_bytes_read"),
        "target_base_dependency_nodes_read": switch.get("target_base_dependency_nodes_read"),
        "host_stage_peak_bytes": switch.get("host_stage_peak_bytes"),
        "host_stage_peak_definition": switch.get("host_stage_peak_definition"),
        "host_to_device_bytes": switch.get("host_to_device_bytes"),
        "device_to_host_bytes": switch.get("device_to_host_bytes"),
        "prefill_max_absolute_error": prefill.get("max_absolute_error"),
        "decode_max_absolute_error": decode.get("max_absolute_error"),
        "generated_token_ids_match": comparison.get("generated_token_ids_match"),
        "generated_token_ids": comparison.get("rfs2_generated_token_ids"),
        "max_cuda_peak_allocated_bytes": report.get("max_cuda_peak_allocated_bytes"),
        "elapsed_seconds": report.get("elapsed_seconds"),
        "full_report": str(report_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = w165.build_parser()
    parser.description = "W16.6: pinned-host transfer pipeline with D2H/decode overlap"
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report_path = Path(args.report).resolve()
    try:
        report = run(args)
    except Exception as exc:
        print(f"W16.6 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2
    summary = _compact_summary(report, report_path)
    summary_path = report_path.with_name(report_path.stem + "_summary_for_chat.json")
    w165._atomic_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Compact report: {report_path}", flush=True)
    print(f"Chat summary: {summary_path}", flush=True)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
