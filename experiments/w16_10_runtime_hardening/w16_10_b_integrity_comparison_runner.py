from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import w16_10_b_phase_timing_runner as phase

baseline = phase.baseline

METRIC_KEYS = (
    "parent_subprocess_wall_seconds",
    "w16_5_run_wall_seconds",
    "w16_7_run_wall_seconds",
    "w16_8_run_wall_seconds",
    "w16_9_run_wall_seconds",
    "sidecar_prepare_wall_seconds",
    "runtime_reader_constructor_wall_seconds",
    "runtime_reader_open_manifest_parse_index_residual_seconds",
    "sidecar_reader_manifest_validation_wall_seconds",
    "runtime_footer_sha256_wall_seconds",
    "runtime_manifest_validation_wall_seconds",
    "runtime_manifest_structural_validation_residual_seconds",
    "runtime_version_graph_validation_wall_seconds",
    "runtime_node_dag_validation_wall_seconds",
    "base_graph_tensor_loader_wall_seconds",
    "base_leaf_read_decode_wall_seconds",
    "base_leaf_payload_read_plus_wrapper_overhead_estimate_seconds",
    "base_encoded_leaf_bytes_requested",
    "base_leaf_payload_read_count",
    "base_encoded_leaf_decode_integrity_wall_seconds",
    "base_inflate_wall_seconds",
    "base_inverse_transform_wall_seconds",
    "base_leaf_sha256_wall_seconds",
    "base_leaf_crc32_wall_seconds",
    "base_logical_tensor_sha256_wall_seconds",
    "source_reference_loader_wall_seconds",
    "source_reference_base_loader_wall_seconds",
    "source_reference_target_loader_wall_seconds",
    "graph_load_plus_gpu_transfer_seconds",
    "direct_source_load_seconds",
    "target_switch_seconds",
    "delta_payload_read_seconds",
    "delta_decode_wall_seconds",
    "gpu_xor_kernel_seconds",
    "gpu_xor_pipeline_wall_seconds",
    "target_hash_seconds_reported",
    "commit_seconds",
    "host_to_device_bytes",
    "target_data_d2h_bytes",
    "gpu_peak_allocated_bytes",
    "process_peak_working_set_bytes",
    "process_peak_pagefile_usage_bytes",
    "elapsed_seconds",
)


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _summarize_backend(rows: list[dict[str, Any]], atol: float) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for key in METRIC_KEYS:
        values = [
            float(row[key])
            for row in rows
            if isinstance(row.get(key), (int, float))
        ]
        metrics[key] = {
            "median": _median(values),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "n": len(values),
        }
    return {
        "trial_count": len(rows),
        "all_ok": bool(rows) and all(row.get("ok") is True for row in rows),
        "all_timing_validation_pass": bool(rows)
        and all(row.get("timing_validation") == "PASS" for row in rows),
        "all_parameter_integrity_verified": bool(rows)
        and all(row.get("target_integrity_all_parameters") is True for row in rows),
        "all_token_parity_passed": bool(rows)
        and all(row.get("generated_token_ids_match") is True for row in rows),
        "all_process_memory_counters_available": bool(rows)
        and all(row.get("process_memory_counters_available") is True for row in rows),
        "all_logits_errors_within_atol": bool(rows)
        and all(
            isinstance(row.get("prefill_max_absolute_error"), (int, float))
            and row.get("prefill_max_absolute_error") <= atol
            and isinstance(row.get("decode_max_absolute_error"), (int, float))
            and row.get("decode_max_absolute_error") <= atol
            for row in rows
        ),
        "all_gpu_sidecar_cache_hits": (
            all(row.get("sidecar_cache_hit") is True for row in rows)
            if rows and rows[0].get("integrity_backend_selected") == "custom_cuda_sha256_chunks"
            else None
        ),
        "metrics": metrics,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Paired W16.10-B comparison: GPU chunk SHA-256 versus direct strict "
            "Target readback, with Base/reader phase timing."
        )
    )
    parser.add_argument("--runs", type=int, default=3, help="Measured paired runs per backend")
    parser.add_argument("--hash-chunk-kib", type=int, default=16)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--gpu-tile-mib", type=int, default=16)
    parser.add_argument("--cache-mib", type=int, default=512)
    parser.add_argument("--ram-reserve-mib", type=int, default=768)
    parser.add_argument("--workspace-mib", type=int, default=128)
    parser.add_argument("--gpu-reserve-mib", type=int, default=384)
    parser.add_argument("--prompt-ids", default="1,42,314,2718")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--skip-tests", action="store_true")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if args.runs < 1 or args.hash_chunk_kib < 1 or args.threads < 1 or args.max_new_tokens < 1:
        raise ValueError("runs, hash chunk, threads and max-new-tokens must be positive")
    baseline.require_inputs()

    output_dir = baseline.PROJECT_ROOT / "outputs" / "w16_10_runtime_hardening" / (
        "integrity_comparison_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    print("RFS2 W16.10-B — paired GPU-SHA256 / strict-readback comparison")
    print("Package root:", baseline.PACKAGE_ROOT)
    print("Model project root:", baseline.PROJECT_ROOT)
    print("Python:", sys.executable)
    print("Output:", output_dir)
    print("Protocol: one primer per backend, then", args.runs, "paired measured trials")
    print("Measured order alternates GPU→strict and strict→GPU")
    print("Worker policy: auto for both; no Runtime defaults changed")

    if not args.skip_tests:
        print("\n[1/3] Compile package and run regression tests", flush=True)
        subprocess.run(
            [sys.executable, "-m", "compileall", "-q", "rfs2", "tests"],
            cwd=baseline.PACKAGE_ROOT,
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=baseline.PACKAGE_ROOT,
            check=True,
        )
    else:
        print("\n[1/3] Regression tests skipped by explicit request", flush=True)

    warmups: dict[str, dict[str, Any]] = {}
    for backend_name in ("gpu_sha256", "strict_readback"):
        args.integrity_backend = backend_name
        print(f"\n[2/3] Warm-cache primer: {backend_name}", flush=True)
        row = phase.run_trial(f"{backend_name}_warmup", output_dir, args)
        row["is_warmup"] = True
        row["paired_trial_index"] = None
        warmups[backend_name] = row

    trials: list[dict[str, Any]] = []
    by_backend: dict[str, list[dict[str, Any]]] = {
        "gpu_sha256": [],
        "strict_readback": [],
    }
    trial_order: list[dict[str, Any]] = []

    for pair_index in range(1, args.runs + 1):
        order = (
            ("gpu_sha256", "strict_readback")
            if pair_index % 2 == 1
            else ("strict_readback", "gpu_sha256")
        )
        for backend_name in order:
            args.integrity_backend = backend_name
            label = f"{backend_name}_trial_{pair_index}"
            print(f"\n[3/3] Measured pair {pair_index}/{args.runs}: {backend_name}", flush=True)
            row = phase.run_trial(label, output_dir, args)
            row["is_warmup"] = False
            row["paired_trial_index"] = pair_index
            trials.append(row)
            by_backend[backend_name].append(row)
            trial_order.append({
                "pair_index": pair_index,
                "backend": backend_name,
                "report_path": row.get("report_path"),
            })

    for row in by_backend["gpu_sha256"]:
        if row.get("sidecar_cache_hit") is not True:
            raise RuntimeError(
                "Measured GPU-SHA run did not hit the primed sidecar cache; "
                "comparison is not warm-cache balanced."
            )

    summaries = {
        name: _summarize_backend(rows, args.atol)
        for name, rows in by_backend.items()
    }

    comparisons: dict[str, Any] = {}
    for key in METRIC_KEYS:
        gpu = summaries["gpu_sha256"]["metrics"][key]["median"]
        strict = summaries["strict_readback"]["metrics"][key]["median"]
        if isinstance(gpu, (int, float)) and isinstance(strict, (int, float)):
            comparisons[key] = {
                "gpu_sha256_median": gpu,
                "strict_readback_median": strict,
                "gpu_minus_strict": gpu - strict,
                "gpu_relative_change_percent_vs_strict": (
                    (gpu - strict) / strict * 100.0 if strict != 0 else None
                ),
            }

    all_rows = [warmups["gpu_sha256"], warmups["strict_readback"], *trials]
    csv_path = output_dir / "w16_10_b_integrity_comparison.csv"
    json_path = output_dir / "w16_10_b_integrity_comparison.json"

    fields = list(all_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {
        "stage": "W16.10_B_GPU_SHA256_VS_STRICT_READBACK",
        "ok": all(
            item["all_ok"]
            and item["all_timing_validation_pass"]
            and item["all_parameter_integrity_verified"]
            and item["all_token_parity_passed"]
            and item["all_process_memory_counters_available"]
            and item["all_logits_errors_within_atol"]
            and item["all_gpu_sidecar_cache_hits"] is not False
            for item in summaries.values()
        ),
        "worker_policy": "auto",
        "measured_pairs_per_backend": args.runs,
        "warmups": warmups,
        "trial_order": trial_order,
        "by_backend": summaries,
        "median_comparison": comparisons,
        "integrity_semantics": {
            "gpu_sha256": (
                "290 GPU-resident parameters are checked chunk-by-chunk with CUDA SHA-256 "
                "against a sidecar whose full source tensor hashes are bound to the authenticated "
                "Recursive Family target hashes; 2 CPU fallback parameters use direct full SHA-256. "
                "Target parameter data D2H is expected to be zero."
            ),
            "strict_readback": (
                "The W16.7 control reads Target parameter bytes back from GPU in bounded transfers "
                "and directly recomputes full-tensor SHA-256 on CPU before per-tensor commit. "
                "Non-zero Target data D2H is expected and is not a validation failure."
            ),
        },
        "notes": [
            "One warm-up per backend is excluded from medians. GPU warm-up creates the target chunk-hash sidecar; all measured GPU runs must report sidecar_cache_hit=true.",
            "Measured runs are interleaved in GPU→strict, strict→GPU, GPU→strict order (for three pairs) to reduce order/thermal bias.",
            "All runs use the same graph, checkpoints, prompt, token count, CUDA tile, memory reserves, cache limit, hash chunk size and worker policy auto.",
            "Strict-readback intentionally has non-zero Target D2H. This is the integrity control, not an error.",
            "GPU chunk-SHA has zero Target data D2H but transfers expected chunk digests H2D and small scalar verification status D2H; these are distinct from Target parameter readback.",
            "Footer validation remains enabled in both backends.",
            "Reader constructor includes footer/hash and manifest validation; its subphase timers are nested and must not be added again.",
            "leaf_read_decode includes encoded_leaf_decode_integrity; read_region/read_tensor and stage wall timers are inclusive/nested.",
            "The legacy report elapsed_seconds is not full process startup time. parent_subprocess_wall_seconds includes Python startup, imports, runtime execution and process teardown.",
            "This is diagnostic instrumentation with Python wrapper overhead. If it reveals a meaningful backend performance gap, confirm without overlay before changing defaults.",
            "No Runtime source, archive, checkpoint, format contract, CUDA kernel or global default is modified by this experiment.",
        ],
        "csv_report": str(csv_path),
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print("\nW16.10-B MEDIAN SUMMARY", flush=True)
    for backend_name, backend_summary in summaries.items():
        print(f"\n{backend_name} (n={backend_summary['trial_count']})", flush=True)
        for key in ("parent_subprocess_wall_seconds", "runtime_reader_constructor_wall_seconds",
                    "base_graph_tensor_loader_wall_seconds", "target_switch_seconds",
                    "delta_decode_wall_seconds", "target_data_d2h_bytes",
                    "gpu_peak_allocated_bytes", "process_peak_working_set_bytes",
                    "process_peak_pagefile_usage_bytes"):
            print(
                f"  {key:<48} {backend_summary['metrics'][key]['median']}",
                flush=True,
            )
    print("\nFull reports:", output_dir)
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("W16.10-B INTEGRITY COMPARISON COMPLETED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"W16.10-B COMPARISON ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
