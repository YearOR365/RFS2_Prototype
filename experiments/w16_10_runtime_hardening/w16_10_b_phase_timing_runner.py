from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import w16_10_worker_sweep as baseline

SCRIPT_DIR = Path(__file__).resolve().parent


def _metric(event: dict[str, Any] | None, key: str) -> float | None:
    if not isinstance(event, dict):
        return None
    value = event.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _validate_report(report: dict[str, Any], atol: float, requested_backend: str) -> list[str]:
    problems: list[str] = []
    if report.get("ok") is not True:
        problems.append("runtime report ok is not true")

    phase = report.get("w16_10_b_phase_timing")
    if not isinstance(phase, dict):
        problems.append("W16.10-B overlay timing block is missing")
        return problems
    if phase.get("instrumentation") != "W16.10-B-python-overlay-v1":
        problems.append("unexpected W16.10-B instrumentation version")

    selection = report.get("w16_9_backend_selection", {})
    selected_backend = selection.get("selected")
    if selection.get("requested") != requested_backend:
        problems.append(
            f"requested integrity backend mismatch: expected {requested_backend}, "
            f"got {selection.get('requested')}"
        )

    events = phase.get("reader_open_events")
    if not isinstance(events, list):
        events = []
    runtime_footer_events = [
        item for item in events
        if item.get("verify_footer_requested") is True
        and float(item.get("footer_sha256_wall_seconds", 0.0) or 0.0) > 0.0
    ]
    if not runtime_footer_events:
        problems.append("runtime reader footer SHA-256 pass was not timed")

    helpers = phase.get("helper_calls", {})
    if not helpers.get("_load_model_from_recursive_graph", {}).get("calls"):
        problems.append("Base/Target graph tensor loader timing is missing")

    versions = report.get("versions", [])
    target = next((item for item in versions if item.get("version") == "step143000"), {})
    apply = target.get("resident_delta_apply", {})
    integrity = report.get("gpu_integrity_verification", {})
    comparison = target.get("comparison", {})

    # The two backends intentionally have different readback contracts.
    # GPU chunk SHA compares device-computed chunk hashes with a graph-bound
    # source sidecar and must not read Target tensor bytes back to the host.
    # strict_readback is the direct W16.7 full-tensor SHA control and must
    # perform a non-zero D2H readback.
    if selected_backend == "custom_cuda_sha256_chunks":
        if integrity.get("all_model_parameter_integrity_verified") is not True:
            problems.append("GPU chunk-SHA did not verify all model parameters")
        gpu_count = int(integrity.get("gpu_chunk_sha256_verified_parameter_tensors", 0) or 0)
        cpu_count = int(integrity.get("cpu_fallback_full_sha256_verified_parameter_tensors", 0) or 0)
        if gpu_count + cpu_count != 292:
            problems.append(f"GPU/CPU integrity coverage is {gpu_count + cpu_count}/292, expected 292")
        chunk_count = int(integrity.get("gpu_chunk_sha256_verified_chunks", 0) or 0)
        if chunk_count <= 0:
            problems.append("GPU chunk-SHA count is missing or zero")
        target_d2h = apply.get(
            "target_data_d2h_bytes",
            integrity.get("target_data_d2h_bytes"),
        )
        if target_d2h != 0:
            problems.append(f"GPU chunk-SHA unexpectedly read back {target_d2h} Target bytes")
        if not any(item.get("verify_footer_requested") is False for item in events):
            problems.append("GPU chunk-SHA sidecar reader (footer scan disabled) was not observed")
    elif selected_backend == "w16_7_strict_readback_sha256":
        if apply.get("per_tensor_target_sha256_verified") is not True:
            problems.append("strict-readback per-tensor SHA-256 verification is not confirmed")
        tensor_reports = apply.get("tensor_reports", [])
        if isinstance(tensor_reports, list) and tensor_reports:
            verified = sum(
                1 for item in tensor_reports
                if item.get("target_sha256_verified_after_gpu_xor") is True
                or item.get("target_sha256_verified_before_commit") is True
            )
            if verified != 292:
                problems.append(f"strict-readback directly verified {verified}/292 parameter tensors")
        elif int(apply.get("loaded_parameter_tensors", 0) or 0) != 292:
            problems.append("strict-readback report does not confirm 292 loaded parameter tensors")
        target_d2h = integrity.get("target_data_d2h_bytes")
        if target_d2h is None:
            target_d2h = apply.get("device_to_host_bytes")
        if target_d2h is None:
            target_d2h = report.get("version_switch_metrics", {}).get("device_to_host_bytes")
        if not isinstance(target_d2h, (int, float)) or target_d2h <= 0:
            problems.append("strict-readback control did not report non-zero Target D2H bytes")
    else:
        problems.append(f"unexpected selected integrity backend: {selected_backend!r}")

    if comparison.get("generated_token_ids_match") is not True:
        problems.append("generated token IDs do not match")
    for label, obj in (
        ("prefill", comparison.get("prefill_logits", {})),
        ("decode", comparison.get("kv_decode_logits", {})),
    ):
        value = obj.get("max_absolute_error") if isinstance(obj, dict) else None
        if not isinstance(value, (int, float)) or value > atol:
            problems.append(f"{label} logits error is missing or exceeds atol={atol}")
    return problems


def _trial_command(args: argparse.Namespace, report_path: Path) -> list[str]:
    command = [
        sys.executable,
        "-c",
        "from rfs2.w16_9_gpu_integrity_runtime import main; raise SystemExit(main())",
        "--graph", str(baseline.GRAPH),
        "--base-source", str(baseline.BASE_SOURCE),
        "--target-source", str(baseline.TARGET_SOURCE),
    ]
    if baseline.CONFIG.is_file():
        command += ["--config", str(baseline.CONFIG)]
    command += [
        "--report", str(report_path),
        "--threads", str(args.threads),
        "--decode-workers", "auto",
        "--gpu-tile-mib", str(args.gpu_tile_mib),
        "--cache-mib", str(args.cache_mib),
        "--ram-reserve-mib", str(args.ram_reserve_mib),
        "--workspace-mib", str(args.workspace_mib),
        "--gpu-reserve-mib", str(args.gpu_reserve_mib),
        "--prompt-ids", args.prompt_ids,
        "--max-new-tokens", str(args.max_new_tokens),
        "--atol", str(args.atol),
        "--rtol", str(args.rtol),
        "--integrity-backend", args.integrity_backend,
        "--hash-chunk-kib", str(args.hash_chunk_kib),
    ]
    return command


def run_trial(label: str, output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    report_path = output_dir / f"w16_10_b_{label}.json"
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite report: {report_path}")
    command = _trial_command(args, report_path)
    env = os.environ.copy()
    env["RFS_W16_10_B_TIMING"] = "1"
    env["RFS_W16_9_DECODE_WORKERS"] = "auto"
    env["RFS_W16_9_INTEGRITY_BACKEND"] = args.integrity_backend
    env["RFS_W16_9_HASH_CHUNK_KIB"] = str(args.hash_chunk_kib)
    env["TOKENIZERS_PARALLELISM"] = "false"
    previous_pythonpath = env.get("PYTHONPATH", "")
    python_paths = [str(SCRIPT_DIR), str(baseline.PACKAGE_ROOT)]
    if previous_pythonpath:
        python_paths.append(previous_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(python_paths)

    print("\n" + "=" * 88, flush=True)
    print(f"W16.10-B PROFILE: {label} | workers=auto | integrity={args.integrity_backend}", flush=True)
    print("Report:", report_path, flush=True)
    print("=" * 88, flush=True)
    process_started = time.perf_counter()
    completed = subprocess.run(command, cwd=baseline.PACKAGE_ROOT, env=env, check=False)
    parent_wall = time.perf_counter() - process_started
    if completed.returncode != 0:
        raise RuntimeError(f"Profile child failed ({completed.returncode}); see preserved reports in {output_dir}")
    with report_path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    problems = _validate_report(report, args.atol, args.integrity_backend)
    if problems:
        raise RuntimeError("W16.10-B report validation failed: " + "; ".join(problems))

    phase = report["w16_10_b_phase_timing"]
    process_memory = phase.get("process_memory_peak", {})
    events = phase.get("reader_open_events", [])
    sidecar_reader = next((item for item in events if item.get("verify_footer_requested") is False), {})
    runtime_reader = next((item for item in events if item.get("verify_footer_requested") is True), {})
    helpers = phase.get("helper_calls", {})
    w169_helpers = phase.get("w16_9_helper_calls", {})
    graph_loader = helpers.get("_load_model_from_recursive_graph", {})
    graph_loader_calls = graph_loader.get("samples_wall_seconds", [])
    graph_loader_reader_deltas = graph_loader.get("reader_event_deltas", [])
    base_reader_delta = graph_loader_reader_deltas[0] if graph_loader_reader_deltas else {}
    versions = report.get("versions", [])
    target = next((item for item in versions if item.get("version") == "step143000"), {})
    apply = target.get("resident_delta_apply", {})
    integrity = report.get("gpu_integrity_verification", {})
    tensor_reports = apply.get("tensor_reports", [])
    direct_sha256_tensor_count = sum(
        1 for item in tensor_reports
        if item.get("target_sha256_verified_after_gpu_xor") is True
        or item.get("target_sha256_verified_before_commit") is True
    ) if isinstance(tensor_reports, list) else 0
    selected_backend = report.get("w16_9_backend_selection", {}).get("selected")
    row = baseline.extract_summary(report_path, label, "auto")
    stage_wall = phase.get("stage_wall_seconds", {})
    row.update({
        "parent_subprocess_wall_seconds": parent_wall,
        "w16_5_run_wall_seconds": stage_wall.get("w16_5_run_wall_seconds"),
        "w16_7_run_wall_seconds": stage_wall.get("w16_7_run_wall_seconds"),
        "w16_8_run_wall_seconds": stage_wall.get("w16_8_run_wall_seconds"),
        "w16_9_run_wall_seconds": stage_wall.get("w16_9_run_wall_seconds"),
        "sidecar_prepare_wall_seconds": w169_helpers.get("_build_or_load_sidecar", {}).get("wall_seconds"),
        "sidecar_reader_constructor_wall_seconds": sidecar_reader.get("constructor_wall_seconds"),
        "runtime_reader_constructor_wall_seconds": runtime_reader.get("constructor_wall_seconds"),
        "runtime_reader_open_manifest_parse_index_residual_seconds": max(0.0, float(runtime_reader.get("constructor_wall_seconds", 0.0)) - float(runtime_reader.get("footer_sha256_wall_seconds", 0.0)) - float(runtime_reader.get("manifest_validation_wall_seconds", 0.0))),
        "sidecar_reader_manifest_validation_wall_seconds": sidecar_reader.get("manifest_validation_wall_seconds"),
        "runtime_footer_sha256_wall_seconds": runtime_reader.get("footer_sha256_wall_seconds"),
        "runtime_footer_sha256_bytes": runtime_reader.get("footer_sha256_bytes"),
        "runtime_manifest_validation_wall_seconds": runtime_reader.get("manifest_validation_wall_seconds"),
        "runtime_manifest_structural_validation_residual_seconds": max(0.0, float(runtime_reader.get("manifest_validation_wall_seconds", 0.0)) - float(runtime_reader.get("version_graph_validation_wall_seconds", 0.0)) - float(runtime_reader.get("node_dag_validation_wall_seconds", 0.0))),
        "runtime_version_graph_validation_wall_seconds": runtime_reader.get("version_graph_validation_wall_seconds"),
        "runtime_node_dag_validation_wall_seconds": runtime_reader.get("node_dag_validation_wall_seconds"),
        "base_graph_tensor_loader_wall_seconds": graph_loader_calls[0] if graph_loader_calls else None,
        "target_graph_tensor_loader_wall_seconds": graph_loader_calls[1] if len(graph_loader_calls) > 1 else None,
        "base_leaf_read_decode_wall_seconds": base_reader_delta.get("leaf_read_decode_wall_seconds"),
        "base_leaf_payload_read_plus_wrapper_overhead_estimate_seconds": max(0.0, float(base_reader_delta.get("leaf_read_decode_wall_seconds", 0.0)) - float(base_reader_delta.get("encoded_leaf_decode_integrity_wall_seconds", 0.0))),
        "base_encoded_leaf_bytes_requested": base_reader_delta.get("encoded_leaf_bytes_requested"),
        "base_leaf_payload_read_count": base_reader_delta.get("leaf_payload_read_count"),
        "base_encoded_leaf_decode_integrity_wall_seconds": base_reader_delta.get("encoded_leaf_decode_integrity_wall_seconds"),
        "base_inflate_wall_seconds": base_reader_delta.get("inflate_wall_seconds"),
        "base_inverse_transform_wall_seconds": base_reader_delta.get("inverse_transform_wall_seconds"),
        "base_leaf_sha256_wall_seconds": base_reader_delta.get("leaf_sha256_wall_seconds"),
        "base_leaf_crc32_wall_seconds": base_reader_delta.get("leaf_crc32_wall_seconds"),
        "base_logical_tensor_sha256_wall_seconds": base_reader_delta.get("logical_tensor_sha256_wall_seconds"),
        "base_read_region_inclusive_wall_seconds": base_reader_delta.get("read_region_inclusive_wall_seconds"),
        "base_read_tensor_inclusive_wall_seconds": base_reader_delta.get("read_tensor_inclusive_wall_seconds"),
        "source_reference_loader_wall_seconds": helpers.get("_tracked_load_safetensors_into_mixed_model", {}).get("wall_seconds"),
        "source_reference_loader_calls": helpers.get("_tracked_load_safetensors_into_mixed_model", {}).get("calls"),
        "source_reference_base_loader_wall_seconds": (helpers.get("_tracked_load_safetensors_into_mixed_model", {}).get("samples_wall_seconds", [None, None]) + [None, None])[0],
        "source_reference_target_loader_wall_seconds": (helpers.get("_tracked_load_safetensors_into_mixed_model", {}).get("samples_wall_seconds", [None, None]) + [None, None])[1],
        "source_schema_scan_wall_seconds": (helpers.get("_validate_source_schema", {}).get("wall_seconds", 0.0) + helpers.get("_safetensors_schema", {}).get("wall_seconds", 0.0)),
        "helper_timing_json": json.dumps(helpers, ensure_ascii=False, sort_keys=True),
        "reader_events_json": json.dumps(events, ensure_ascii=False, sort_keys=True),
        "integrity_backend_requested": args.integrity_backend,
        "integrity_backend_selected": report.get("w16_9_backend_selection", {}).get("selected"),
        "integrity_mode": report.get("integrity_mode"),
        "target_integrity_all_parameters": (
            integrity.get("all_model_parameter_integrity_verified")
            if selected_backend == "custom_cuda_sha256_chunks"
            else apply.get("per_tensor_target_sha256_verified") is True
        ),
        "direct_target_sha256_verified_parameter_tensors": (
            direct_sha256_tensor_count
            if selected_backend == "w16_7_strict_readback_sha256"
            else 0
        ),
        "integrity_verification_semantics": integrity.get("verification_semantics"),
        "target_data_d2h_bytes": integrity.get(
            "target_data_d2h_bytes", apply.get("device_to_host_bytes")
        ),
        "host_to_device_bytes": apply.get("host_to_device_bytes"),
        "gpu_peak_allocated_bytes": report.get("max_cuda_peak_allocated_bytes"),
        "process_peak_working_set_bytes": process_memory.get("peak_working_set_bytes"),
        "process_peak_pagefile_usage_bytes": process_memory.get("peak_pagefile_usage_bytes"),
        "process_memory_counters_available": process_memory.get("available"),
        "process_memory_measurement": process_memory.get("measurement"),
        "target_full_tensor_sha256_readback_direct": (
            report.get("w16_9_backend_selection", {}).get("selected") == "w16_7_strict_readback_sha256"
        ),
        "timing_validation": "PASS",
        "report_path": str(report_path),
    })
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="W16.10-B full startup and Base load phase timing (non-invasive overlay).")
    parser.add_argument("--runs", type=int, default=3, help="Measured warm-cache runs after one primer")
    parser.add_argument("--integrity-backend", choices=("gpu_sha256", "auto", "strict_readback"), default="gpu_sha256")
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
    args = parser.parse_args()
    if args.runs < 1 or args.hash_chunk_kib < 1 or args.threads < 1 or args.max_new_tokens < 1:
        raise ValueError("runs, hash chunk, threads and max-new-tokens must be positive")
    baseline.require_inputs()

    output_dir = baseline.PROJECT_ROOT / "outputs" / "w16_10_runtime_hardening" / (
        "phase_timing_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    print("RFS2 W16.10-B — full startup / Base load phase timing")
    print("Package root:", baseline.PACKAGE_ROOT)
    print("Model project root:", baseline.PROJECT_ROOT)
    print("Python:", sys.executable)
    print("Output:", output_dir)
    print("Protocol: one auto primer +", args.runs, "measured auto runs")
    print("Overlay: non-invasive; Runtime source files are not modified")

    if not args.skip_tests:
        print("\n[1/3] Compile package and run regression tests")
        subprocess.run([sys.executable, "-m", "compileall", "-q", "rfs2", "tests"], cwd=baseline.PACKAGE_ROOT, check=True)
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=baseline.PACKAGE_ROOT, check=True)
    else:
        print("\n[1/3] Regression tests skipped by explicit request")

    print("\n[2/3] Warm-cache primer")
    primer = run_trial("warm_cache_primer", output_dir, args)
    primer["is_warmup"] = True
    rows: list[dict[str, Any]] = []
    for index in range(1, args.runs + 1):
        rows.append(run_trial(f"auto_profile_{index}", output_dir, args))

    all_rows = [primer, *rows]
    csv_path = output_dir / "w16_10_b_phase_timing_summary.csv"
    json_path = output_dir / "w16_10_b_phase_timing_summary.json"
    fields = list(all_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    metric_keys = [
        "parent_subprocess_wall_seconds",
        "w16_5_run_wall_seconds",
        "w16_7_run_wall_seconds",
        "w16_8_run_wall_seconds",
        "w16_9_run_wall_seconds",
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
        "base_read_region_inclusive_wall_seconds",
        "base_read_tensor_inclusive_wall_seconds",
        "source_reference_loader_wall_seconds",
        "source_reference_base_loader_wall_seconds",
        "source_reference_target_loader_wall_seconds",
    ]
    medians = {}
    for key in metric_keys:
        values = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
        medians[key] = _median(values)

    summary = {
        "stage": "W16.10_B_FULL_STARTUP_AND_BASE_PHASE_TIMING",
        "ok": True,
        "integrity_backend": args.integrity_backend,
        "worker_policy": "auto",
        "warmup": primer,
        "trials": rows,
        "median_warm_runs": medians,
        "notes": [
            "Parent subprocess wall includes Python startup, imports, CUDA extension/sidecar work, runtime work and process teardown.",
            "W16.5 run wall begins at W16.5.run entry and includes model construction; W16.7 and W16.8 run timers are nested wrappers.",
            "W16.9 run wall also includes CUDA SHA backend setup and sidecar preparation; parent subprocess wall additionally includes interpreter startup, imports and teardown.",
            "The legacy report elapsed_seconds starts after model construction, reader open, schema checks and preflight; it is not full process startup time.",
            "Reader constructor includes footer/hash and manifest validation; its subphase timers are nested and must not be added again.",
            "leaf_read_decode includes encoded_leaf_decode_integrity; do not add these values.",
            "read_region and read_tensor are inclusive nested timers; they are not additive to leaf timers.",
            "W16.5, W16.7, W16.8 and W16.9 run wall timers are nested; do not add them.",
            "Helper timing totals may be nested inside W16.5 and outer stage wall timers.",
            "Base reader deltas are captured during the first _load_model_from_recursive_graph call; target load is the second call.",
            "No Runtime source file, archive, checkpoint, format contract, worker default or CUDA kernel is modified.",
            "The overlay wraps functions at runtime and is active only when RFS_W16_10_B_TIMING=1.",
        ],
        "csv_report": str(csv_path),
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print("\n[3/3] W16.10-B phase timing medians")
    for key, value in medians.items():
        print(f"{key:<55} {value if value is not None else 'n/a'}")
    print("\nFull reports:", output_dir)
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("W16.10-B PHASE TIMING COMPLETED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"W16.10-B ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)