"""W16.8: GPU-resident delta pipeline with no full-tensor D2H readback.

The archive footer is verified when the recursive-family Reader opens. The base
parameter is trusted only while its source SHA-256 token, data pointer and
PyTorch version counter remain valid. Every decoded XOR leaf is authenticated
by the existing decoder with SHA-256 and CRC32 before it is applied.

In provenance mode, the target is derived by deterministic bytewise XOR on the
GPU. The complete result is NOT copied back to CPU for a second full SHA-256
pass. The report makes this distinction explicit: target SHA-256 is present as
the authenticated manifest expectation, while the result integrity is
established by the verified input/dependency chain. End-to-end logits and
outputs are still compared against the independent Safetensors reference.

Strict readback mode remains available as a control and delegates to W16.7.
No archive-format changes; source checkpoints and .rfsrf remain read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import w16_7_gpu_delta_runtime as w167

_INTEGRITY_MODE = "provenance"
_PIPELINE_METRICS: list[dict[str, Any]] = []


def _provenance_chain_check(
    *, footer_verified: bool, base_trusted: bool, expected_leaf_count: int,
    decoded_leaf_count: int, pure_xor_only: bool,
) -> dict[str, Any]:
    """Validate the conditions needed for a no-readback integrity chain."""
    problems: list[str] = []
    if not footer_verified:
        problems.append("archive_footer_not_verified")
    if not base_trusted:
        problems.append("resident_base_not_trusted")
    if not pure_xor_only:
        problems.append("target_contains_non_xor_payload_nodes")
    if int(expected_leaf_count) != int(decoded_leaf_count):
        problems.append("not_all_expected_delta_leaves_were_decoded")
    if expected_leaf_count <= 0:
        problems.append("no_delta_leaves_to_verify")
    return {
        "verified": not problems,
        "mode": "verified_input_provenance_no_device_readback",
        "archive_footer_verified": bool(footer_verified),
        "resident_base_sha256_trusted": bool(base_trusted),
        "delta_leaf_sha256_and_crc32_verified": not problems and decoded_leaf_count == expected_leaf_count,
        "expected_delta_leaf_count": int(expected_leaf_count),
        "decoded_delta_leaf_count": int(decoded_leaf_count),
        "pure_xor_only": bool(pure_xor_only),
        "deterministic_operation": "bitwise_xor(base_bytes, delta_bytes)",
        "target_tensor_sha256_directly_recomputed": False,
        "problems": problems,
    }


def _stage_bytes(stage: Any, raw: np.ndarray, nbytes: int) -> None:
    stage[:nbytes].numpy().reshape(-1)[:] = raw[:nbytes]


def _apply_tiled_xor_ring(
    torch_mod: Any,
    resident_bytes: Any,
    delta_host: np.ndarray,
    *,
    tile_bytes: int,
    device_tile: Any,
    host_stages: list[Any],
    stream: Any | None,
    use_cuda: bool,
) -> dict[str, Any]:
    """Apply XOR using a small pinned-host ring; never reads target bytes back.

    In CUDA mode, a per-slot event is recorded after each H2D copy. A pinned
    host slot is reused only after its transfer event has completed. All H2D
    copies and XOR kernels are queued on one stream; there is one final sync,
    rather than a synchronization after every tile.
    """
    if not host_stages:
        raise ValueError("At least one host staging buffer is required")
    if int(tile_bytes) <= 0:
        raise ValueError("tile_bytes must be positive")
    byte_count = int(delta_host.size)
    if int(resident_bytes.numel()) != byte_count:
        raise ValueError(f"Delta/resident byte size mismatch: {byte_count} != {resident_bytes.numel()}")

    started = time.perf_counter()
    stage_copy_seconds = 0.0
    xor_events: list[tuple[Any, Any]] = []
    slot_events: list[Any | None] = [None] * len(host_stages)
    h2d_bytes = 0
    d2h_bytes = 0
    queued_end = 0
    tile_count = 0
    pipeline_event_start = pipeline_event_end = None

    if use_cuda:
        if stream is None:
            raise ValueError("CUDA mode requires a transfer stream")
        pipeline_event_start = torch_mod.cuda.Event(enable_timing=True)
        pipeline_event_end = torch_mod.cuda.Event(enable_timing=True)
        with torch_mod.cuda.stream(stream):
            pipeline_event_start.record(stream)

    try:
        for tile_index, offset in enumerate(range(0, byte_count, int(tile_bytes))):
            n = min(int(tile_bytes), byte_count - offset)
            slot_index = tile_index % len(host_stages)
            previous_event = slot_events[slot_index]
            if use_cuda and previous_event is not None:
                # Wait only for this host slot's H2D copy, not for the XOR kernel.
                previous_event.synchronize()

            copy_start = time.perf_counter()
            _stage_bytes(host_stages[slot_index], delta_host[offset:offset + n], n)
            stage_copy_seconds += time.perf_counter() - copy_start
            target_slice = resident_bytes[offset:offset + n]

            if use_cuda:
                xor_start = torch_mod.cuda.Event(enable_timing=True)
                xor_end = torch_mod.cuda.Event(enable_timing=True)
                h2d_done = torch_mod.cuda.Event()
                with torch_mod.cuda.stream(stream):
                    device_tile[:n].copy_(host_stages[slot_index][:n], non_blocking=True)
                    h2d_done.record(stream)
                    xor_start.record(stream)
                    torch_mod.bitwise_xor(target_slice, device_tile[:n], out=target_slice)
                    xor_end.record(stream)
                slot_events[slot_index] = h2d_done
                xor_events.append((xor_start, xor_end))
                h2d_bytes += n
            else:
                device_tile[:n].copy_(host_stages[slot_index][:n])
                torch_mod.bitwise_xor(target_slice, device_tile[:n], out=target_slice)

            queued_end = offset + n
            tile_count += 1

        if use_cuda:
            with torch_mod.cuda.stream(stream):
                pipeline_event_end.record(stream)
            stream.synchronize()
            xor_seconds = sum(float(a.elapsed_time(b)) / 1000.0 for a, b in xor_events)
            device_pipeline_seconds = float(pipeline_event_start.elapsed_time(pipeline_event_end)) / 1000.0
        else:
            xor_seconds = 0.0
            device_pipeline_seconds = 0.0

    except Exception:
        # All successfully enqueued XOR tiles are rolled back. Since XOR is
        # involutive, applying the same delta to the committed prefix restores
        # the resident Base. If rollback cannot be completed, the caller
        # invalidates the resident trust token and aborts the transition.
        if queued_end:
            if use_cuda:
                torch_mod.cuda.synchronize(resident_bytes.device)
            _rollback_prefix(
                torch_mod, resident_bytes, delta_host, byte_limit=queued_end,
                tile_bytes=tile_bytes, device_tile=device_tile,
                host_stages=host_stages, stream=stream, use_cuda=use_cuda,
            )
        raise

    return {
        "tile_count": int(tile_count),
        "tile_bytes": int(tile_bytes),
        "host_ring_buffer_count": len(host_stages),
        "host_stage_copy_seconds": float(stage_copy_seconds),
        "gpu_xor_kernel_seconds": float(xor_seconds),
        "gpu_pipeline_device_seconds": float(device_pipeline_seconds),
        "pipeline_wall_seconds": time.perf_counter() - started,
        "host_to_device_bytes": int(h2d_bytes),
        "device_to_host_bytes": int(d2h_bytes),
        "rollback_prefix_bytes": 0,
    }


def _rollback_prefix(
    torch_mod: Any, resident_bytes: Any, delta_host: np.ndarray, *, byte_limit: int,
    tile_bytes: int, device_tile: Any, host_stages: list[Any],
    stream: Any | None, use_cuda: bool,
) -> None:
    stage_index = 0
    for offset in range(0, int(byte_limit), int(tile_bytes)):
        n = min(int(tile_bytes), int(byte_limit) - offset)
        stage = host_stages[stage_index % len(host_stages)]
        stage_index += 1
        _stage_bytes(stage, delta_host[offset:offset + n], n)
        target_slice = resident_bytes[offset:offset + n]
        if use_cuda:
            with torch_mod.cuda.stream(stream):
                device_tile[:n].copy_(stage[:n], non_blocking=True)
                torch_mod.bitwise_xor(target_slice, device_tile[:n], out=target_slice)
            # Exception path favours correctness over overlap: do not reuse the
            # pinned host slot until its transfer and XOR have completed.
            stream.synchronize()
        else:
            device_tile[:n].copy_(stage[:n])
            torch_mod.bitwise_xor(target_slice, device_tile[:n], out=target_slice)
    if use_cuda:
        stream.synchronize()


def _apply_gpu_delta_provenance(
    torch_mod: Any, parameter: Any, reader: Any, tensor_name: str,
    base_version: str, target_version: str, *, groups: dict[str, Any], counts: dict[str, Any],
    executor: Any, workers: int, device_tile: Any, host_stage: Any,
    tile_bytes: int, transfer_stream: Any,
) -> dict[str, Any]:
    tensor = reader.tensors[tensor_name]
    shape = tuple(int(x) for x in tensor["shape"])
    itemsize = int(parameter.element_size())
    expected_base = str(tensor["sha256"][base_version])
    expected_target = str(tensor["sha256"][target_version])
    trusted, trust_reason = w167._trusted_base_matches(parameter, tensor_name, expected_base)
    if not trusted:
        raise RuntimeError(f"GPU XOR trust token is not valid for {tensor_name}: {trust_reason}")

    pure_xor_only = not counts.get("full_leaf_apply_count", 0) and not counts.get("ref_payload_read_count", 0)
    if not pure_xor_only:
        raise RuntimeError("Provenance no-readback path accepts only XOR plus no-op REF leaves")
    if not bool(getattr(reader, "_footer_verified", False)):
        raise RuntimeError("Archive footer was not verified; refusing provenance mode")

    started = time.perf_counter()
    stats_before = dict(reader.stats)
    byte_count = int(parameter.numel() * itemsize)
    delta_host, decode_metrics = w167._decode_delta_to_host(
        reader, tensor_name, groups, itemsize, shape, executor, workers
    )
    expected_leaf_count = int(counts.get("unique_delta_leaf_count", decode_metrics.get("unique_leaf_count", 0)))
    chain = _provenance_chain_check(
        footer_verified=bool(reader._footer_verified),
        base_trusted=trusted,
        expected_leaf_count=expected_leaf_count,
        decoded_leaf_count=int(decode_metrics.get("unique_leaf_count", 0)),
        pure_xor_only=pure_xor_only,
    )
    if not chain["verified"]:
        raise RuntimeError("No-readback integrity chain failed: " + ", ".join(chain["problems"]))

    # Allocate a second bounded pinned stage to overlap CPU preparation of the
    # next tile with the current tile's H2D transfer and XOR kernel.
    second_stage = None
    try:
        second_stage = torch_mod.empty(int(tile_bytes), dtype=torch_mod.uint8, device="cpu", pin_memory=True)
        if not second_stage.is_pinned():
            raise RuntimeError("Second staging buffer is not pinned")
        host_stages = [host_stage, second_stage]
    except Exception:
        # One pinned slot is still correct and bounded; it simply offers less
        # overlap. Do not silently drop to the old D2H path.
        host_stages = [host_stage]

    resident_bytes = parameter.detach().view(torch_mod.uint8).reshape(-1)
    transfer_stream.wait_stream(torch_mod.cuda.current_stream(parameter.device))
    try:
        pipeline = _apply_tiled_xor_ring(
            torch_mod, resident_bytes, delta_host, tile_bytes=tile_bytes,
            device_tile=device_tile, host_stages=host_stages,
            stream=transfer_stream, use_cuda=True,
        )
    except Exception:
        # The ring helper rolls back the committed prefix. Restore the trusted
        # Base token to the current storage/version only after rollback returns.
        # If rollback itself raised, the token must not be trusted for a later
        # transition.
        w167._TRUSTED_RESIDENT.pop(tensor_name, None)
        raise

    # The target SHA is bound by the authenticated manifest/footer. Its bytes
    # are derived from the verified Base and every SHA/CRC-checked Delta leaf.
    # No D2H readback is performed, so do not claim a direct output hash.
    w167._TRUSTED_RESIDENT[tensor_name] = {
        "sha256": expected_target,
        "data_ptr": int(parameter.data_ptr()),
        "version": int(parameter._version),
        "device": str(parameter.device),
    }
    stats_after = dict(reader.stats)
    report = {
        "tensor": tensor_name,
        "shape": list(shape),
        "dtype": str(tensor["dtype"]).upper(),
        "resident_base_sha256_verified": True,
        "resident_base_verification_mode": trust_reason,
        "resident_base_bytes_hashed": 0,
        "target_sha256_expected_from_authenticated_manifest": expected_target,
        "target_sha256_directly_verified_after_gpu_xor": False,
        "target_integrity_chain_verified": True,
        "target_integrity_mode": chain["mode"],
        "target_integrity_chain": chain,
        "target_hash_readback_bytes": 0,
        "target_bytes_derived": byte_count,
        "identical_tensor_noop": False,
        "committed": True,
        **counts,
        "parameter_device": str(parameter.device),
        "elapsed_seconds": time.perf_counter() - started,
        "delta_payload_read_seconds": float(decode_metrics["payload_read_seconds"]),
        "delta_decode_wall_seconds": float(decode_metrics["decode_wall_seconds"]),
        "delta_encoded_payload_bytes_read": int(decode_metrics["encoded_payload_bytes_read"]),
        "delta_unique_leaf_decodes": int(decode_metrics["unique_leaf_count"]),
        "decode_cache_hits": int(decode_metrics["cache_hits"]),
        "decode_workers_configured": int(workers),
        "decode_max_pending_tasks": int(decode_metrics["max_pending_decode_tasks"]),
        "gpu_xor_seconds": pipeline["gpu_xor_kernel_seconds"],
        "gpu_xor_pipeline_wall_seconds": pipeline["pipeline_wall_seconds"],
        "gpu_pipeline_device_seconds": pipeline["gpu_pipeline_device_seconds"],
        "gpu_host_stage_copy_seconds": pipeline["host_stage_copy_seconds"],
        "gpu_xor_tile_bytes": int(tile_bytes),
        "gpu_xor_kernel_count": int(pipeline["tile_count"]),
        "gpu_xor_bytes": byte_count,
        "cpu_xor_bytes": 0,
        "host_to_device_bytes": int(pipeline["host_to_device_bytes"]),
        "device_to_host_bytes": 0,
        "cuda_commit_copy_count": 0,
        "target_hash_seconds": 0.0,
        "commit_seconds": 0.0,
        "host_stage_peak_bytes": int(sum(int(x.numel()) for x in host_stages)),
        "host_stage_bytes_for_tensor": int(sum(int(x.numel()) for x in host_stages)),
        "pinned_memory_used": all(bool(x.is_pinned()) for x in host_stages),
        "pinned_transfer_buffer_bytes": int(sum(int(x.numel()) for x in host_stages)),
        "host_ring_buffer_count": len(host_stages),
        "target_parameter_bytes_committed": byte_count,
        "target_parameter_bytes_retained_noop": 0,
        "target_base_dependency_nodes_read": 0,
        "reader_stats_delta": w167.w165._stats_delta(stats_before, stats_after),
        "gpu_xor_mode": "resident_tiled_gpu_xor_provenance_no_readback",
    }
    _PIPELINE_METRICS.append({
        "tensor": tensor_name,
        "bytes": byte_count,
        "tile_count": pipeline["tile_count"],
        "pipeline_wall_seconds": pipeline["pipeline_wall_seconds"],
        "gpu_pipeline_device_seconds": pipeline["gpu_pipeline_device_seconds"],
        "host_stage_copy_seconds": pipeline["host_stage_copy_seconds"],
        "host_to_device_bytes": pipeline["host_to_device_bytes"],
        "device_to_host_bytes": 0,
        "ring_buffers": len(host_stages),
    })
    return report


def run(args: argparse.Namespace) -> dict[str, Any]:
    global _INTEGRITY_MODE, _PIPELINE_METRICS
    _INTEGRITY_MODE = str(getattr(args, "integrity_mode", "provenance"))
    if _INTEGRITY_MODE not in {"provenance", "strict_readback"}:
        raise ValueError("integrity_mode must be provenance or strict_readback")
    _PIPELINE_METRICS = []

    old_apply = w167._apply_gpu_delta_to_parameter
    if _INTEGRITY_MODE == "provenance":
        w167._apply_gpu_delta_to_parameter = _apply_gpu_delta_provenance
    try:
        report = w167.run(args)
    finally:
        w167._apply_gpu_delta_to_parameter = old_apply

    report["stage"] = "W16.8_GPU_RESIDENT_DELTA_NO_READBACK"
    report["delta_apply_mode"] = (
        "gpu_resident_tiled_xor_provenance_no_readback"
        if _INTEGRITY_MODE == "provenance"
        else "w16_7_strict_sha256_readback_control"
    )
    report["integrity_mode"] = _INTEGRITY_MODE
    target_apply_summary = next((
        version.get("resident_delta_apply", {})
        for version in report.get("versions", [])
        if version.get("version") == "step143000"
    ), {})
    report["gpu_resident_pipeline"] = {
        "enabled": _INTEGRITY_MODE == "provenance",
        "ring_buffer_count": 2 if _INTEGRITY_MODE == "provenance" else 1,
        "target_device_readback_bytes": (
            0 if _INTEGRITY_MODE == "provenance"
            else int(target_apply_summary.get("device_to_host_bytes", 0))
        ),
        "host_to_device_bytes": (
            sum(int(x["host_to_device_bytes"]) for x in _PIPELINE_METRICS)
            if _INTEGRITY_MODE == "provenance"
            else int(target_apply_summary.get("host_to_device_bytes", 0))
        ),
        "pipeline_tensor_count": len(_PIPELINE_METRICS),
        "tensor_pipeline_sample": _PIPELINE_METRICS[:12],
        "integrity_note": (
            "Provenance mode does not directly recompute target tensor SHA-256 from device memory. "
            "It verifies archive footer, trusted resident Base SHA token, and every decoded Delta leaf SHA-256/CRC32; "
            "then derives Target by deterministic bytewise XOR. Independent inference outputs are compared with source Safetensors."
            if _INTEGRITY_MODE == "provenance" else
            "Strict readback mode retains W16.7 direct SHA-256 readback of the GPU target."
        ),
    }
    if _INTEGRITY_MODE == "provenance":
        for version in report.get("versions", []):
            apply = version.get("resident_delta_apply")
            if isinstance(apply, dict):
                per_tensor = apply.get("tensor_reports", [])
                apply["per_tensor_target_sha256_verified"] = False
                apply["per_tensor_target_integrity_chain_verified"] = True
                apply["target_hash_readback_bytes"] = sum(
                    int(item.get("target_hash_readback_bytes", 0)) for item in per_tensor
                )
                apply["target_sha256_directly_verified"] = False
                apply["target_integrity_chain_verified"] = all(
                    bool(item.get("target_integrity_chain_verified", item.get("target_sha256_verified_before_commit", True)))
                    for item in per_tensor
                )
                apply["target_integrity_tensor_count"] = len(per_tensor)
                apply["target_sha256_directly_verified_tensor_count"] = sum(
                    bool(item.get("target_sha256_directly_verified_after_gpu_xor", item.get("target_sha256_verified_before_commit", False)))
                    for item in per_tensor
                )
        gpu_pipeline = report.setdefault("gpu_delta_pipeline", {})
        gpu_pipeline["target_sha256_streamed_from_device"] = False
        gpu_pipeline["target_sha256_direct_readback"] = False
        gpu_pipeline["target_integrity_chain_verified"] = True
        gpu_pipeline["target_integrity_mode"] = "verified_input_provenance_no_device_readback"
        switch = report.setdefault("version_switch_metrics", {})
        switch["switch_mode"] = report["delta_apply_mode"]
        switch["interpretation"] = (
            "Base stays resident on GPU. Every Delta leaf is decoded and SHA-256/CRC32 checked, "
            "then applied by tiled GPU XOR using a two-slot pinned host ring. Target bytes are not copied back to CPU; "
            "integrity is checked through the authenticated graph footer, trusted Base token and verified Delta leaves. "
            "Independent inference output is compared with the source Safetensors reference."
        )
        # Remove stale wording inherited from W16.7, which performed a full
        # device-to-host readback for direct SHA-256 of every target tensor.
        report["limitations"] = [
            item for item in report.get("limitations", [])
            if "Target bytes are streamed back" not in item and "target SHA-256" not in item
        ]
        report.setdefault("limitations", []).append(
            "W16.8 provenance mode does not D2H-read target bytes for a direct target SHA-256 recomputation. "
            "Integrity is established from the authenticated graph footer, trusted Base SHA token, SHA-256/CRC32-verified Delta leaves and deterministic GPU XOR. "
            "This does not detect arbitrary post-kernel VRAM corruption as a direct output hash would; use --integrity-mode strict_readback for the W16.7 direct target SHA control."
        )
    report_path = Path(args.report).resolve()
    w167.w165._write_report(report_path, report, verbose=bool(getattr(args, "verbose_report", False)))
    return report


def _compact_summary(report: dict[str, Any], report_path: Path) -> dict[str, Any]:
    versions = report.get("versions", [])
    target = next((v for v in versions if v.get("version") == "step143000"), {})
    apply = target.get("resident_delta_apply", {})
    comparison = target.get("comparison", {})
    prefill = comparison.get("prefill_logits", {})
    decode = comparison.get("kv_decode_logits", {})
    pipeline = report.get("gpu_resident_pipeline", {})
    scheduler = report.get("adaptive_decode_scheduler", {})
    return {
        "ok": bool(report.get("ok", False)),
        "stage": report.get("stage"),
        "versions_passed": report.get("versions_passed", 0),
        "switch_mode": report.get("delta_apply_mode"),
        "integrity_mode": report.get("integrity_mode"),
        "target_load_seconds": apply.get("load_seconds"),
        "gpu_xor_enabled": apply.get("gpu_xor_enabled"),
        "gpu_xor_tensor_count": apply.get("gpu_xor_tensor_count"),
        "gpu_xor_tile_bytes": apply.get("gpu_xor_tile_bytes"),
        "gpu_xor_kernel_count": apply.get("gpu_xor_kernel_count"),
        "gpu_xor_kernel_seconds": apply.get("gpu_xor_seconds"),
        "gpu_pipeline_device_seconds": apply.get("gpu_pipeline_device_seconds"),
        "gpu_pipeline_wall_seconds": apply.get("gpu_xor_pipeline_wall_seconds"),
        "host_stage_copy_seconds": apply.get("gpu_host_stage_copy_seconds"),
        "host_ring_buffer_count": apply.get("host_ring_buffer_count"),
        "host_to_device_bytes": apply.get("host_to_device_bytes"),
        "device_to_host_bytes": apply.get("device_to_host_bytes"),
        "target_hash_readback_bytes": apply.get("target_hash_readback_bytes", apply.get("device_to_host_bytes")) ,
        "target_sha256_directly_verified": apply.get("target_sha256_directly_verified"),
        "target_integrity_chain_verified": apply.get("target_integrity_chain_verified"),
        "target_integrity_tensor_count": apply.get("target_integrity_tensor_count"),
        "target_sha256_directly_verified_tensor_count": apply.get("target_sha256_directly_verified_tensor_count"),
        "target_encoded_payload_bytes_read": apply.get("target_encoded_payload_bytes_read"),
        "target_delta_raw_bytes_decoded": apply.get("target_delta_raw_bytes_decoded"),
        "target_base_dependency_nodes_read": apply.get("target_base_dependency_nodes_read"),
        "target_hash_seconds": apply.get("target_hash_seconds"),
        "commit_seconds": apply.get("commit_seconds"),
        "decode_worker_mode": scheduler.get("mode"),
        "decode_workers_max_allowed": scheduler.get("max_workers_allowed"),
        "decode_workers_histogram": apply.get("decode_worker_histogram"),
        "prefill_max_absolute_error": prefill.get("max_absolute_error"),
        "decode_max_absolute_error": decode.get("max_absolute_error"),
        "generated_token_ids_match": comparison.get("generated_token_ids_match"),
        "generated_token_ids": comparison.get("rfs2_generated_token_ids"),
        "max_cuda_peak_allocated_bytes": report.get("max_cuda_peak_allocated_bytes"),
        "elapsed_seconds": report.get("elapsed_seconds"),
        "full_report": str(report_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = w167.build_parser()
    parser.description = "W16.8: GPU-resident tiled XOR with provenance integrity and no full D2H readback"
    parser.add_argument(
        "--integrity-mode", choices=("provenance", "strict_readback"), default="provenance",
        help="provenance: verify footer/Base/Delta leaves and skip target D2H hash; strict_readback: W16.7 control",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report_path = Path(args.report).resolve()
    try:
        report = run(args)
    except Exception as exc:
        print(f"W16.8 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2
    summary = _compact_summary(report, report_path)
    summary_path = report_path.with_name(report_path.stem + "_summary_for_chat.json")
    w167.w165._atomic_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Compact report: {report_path}", flush=True)
    print(f"Chat summary: {summary_path}", flush=True)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
