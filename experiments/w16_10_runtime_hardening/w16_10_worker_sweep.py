from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


# The package and model project are separate directories in the W16.x layout:
#   <project>\\RFS2_Prototype\\rfs2
#   <project>\\models and <project>\\outputs
DEFAULT_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(
    os.environ.get("RFS2_PACKAGE_ROOT", str(DEFAULT_PACKAGE_ROOT))
).expanduser().resolve()
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


def _has_w16_inputs(root: Path) -> bool:
    graph_rel = Path("outputs/w16_1/pythia14b_step142000_step143000_recursive_family.rfsrf")
    base_rel = Path("models/pythia-1.4b/step142000/model.safetensors")
    target_rel = Path("models/pythia-1.4b/step143000/model.safetensors")
    return (root / graph_rel).is_file() and (root / base_rel).is_file() and (root / target_rel).is_file()


def locate_project_root() -> Path:
    # The BAT launcher knows the model-project root. Prefer that explicit path;
    # this avoids assuming that the model project is an ancestor of the package.
    configured_root = os.environ.get("RFS2_PROJECT_ROOT")
    if configured_root:
        explicit = Path(configured_root).expanduser().resolve()
        if _has_w16_inputs(explicit):
            return explicit
        expected = (
            explicit / "outputs/w16_1/pythia14b_step142000_step143000_recursive_family.rfsrf",
            explicit / "models/pythia-1.4b/step142000/model.safetensors",
            explicit / "models/pythia-1.4b/step143000/model.safetensors",
        )
        missing = "\n".join(f"  - {path}" for path in expected if not path.is_file())
        raise FileNotFoundError(
            f"RFS2_PROJECT_ROOT is set to '{explicit}', but required W16.9 inputs are missing:\n{missing}"
        )

    candidates = (
        PACKAGE_ROOT.parent,
        PACKAGE_ROOT.parent / "RFSW11_Local_Windows",
        PACKAGE_ROOT,
        *PACKAGE_ROOT.parents[1:],
    )
    unique_candidates = tuple(dict.fromkeys(path.resolve() for path in candidates))
    for candidate in unique_candidates:
        if _has_w16_inputs(candidate):
            return candidate
    searched = "\n".join(str(item) for item in unique_candidates)
    raise FileNotFoundError(
        "Could not locate the W16.9 project root containing outputs/w16_1 and models/pythia-1.4b. "
        "Set RFS2_PROJECT_ROOT to that directory. Searched:\n"
        + searched
    )


PROJECT_ROOT = locate_project_root()
GRAPH = PROJECT_ROOT / "outputs" / "w16_1" / "pythia14b_step142000_step143000_recursive_family.rfsrf"
BASE_SOURCE = PROJECT_ROOT / "models" / "pythia-1.4b" / "step142000" / "model.safetensors"
TARGET_SOURCE = PROJECT_ROOT / "models" / "pythia-1.4b" / "step143000" / "model.safetensors"
CONFIG = PROJECT_ROOT / "models" / "pythia-1.4b" / "config.json"


def require_inputs() -> None:
    missing = [path for path in (GRAPH, BASE_SOURCE, TARGET_SOURCE) if not path.is_file()]
    if missing:
        rendered = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "W16.10 expects the existing W16.9 Pythia inputs. Missing:\n" + rendered
        )


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if result == result and abs(result) != float("inf") else None


def first_number(*values: Any) -> float | None:
    for value in values:
        result = finite_number(value)
        if result is not None:
            return result
    return None


def extract_summary(report_path: Path, worker_label: str, requested_workers: str) -> dict[str, Any]:
    with report_path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)

    versions = report.get("versions") or []
    base_version = next(
        (item for item in versions if item.get("version") == "step142000"), {}
    )
    target_version = next(
        (item for item in versions if item.get("version") == "step143000"), {}
    )

    apply = target_version.get("resident_delta_apply") or {}
    tensor_reports = apply.get("tensor_reports") or []
    gpu_chunk_hash_seconds = sum(
        finite_number(item.get("gpu_chunk_hash_seconds")) or 0.0
        for item in tensor_reports
    ) if tensor_reports else None
    per_tensor_elapsed_sum = sum(
        finite_number(item.get("elapsed_seconds")) or 0.0
        for item in tensor_reports
    ) if tensor_reports else None
    switch = report.get("version_switch_metrics") or {}
    integrity = report.get("gpu_integrity_verification") or {}
    scheduler = report.get("adaptive_decode_scheduler") or {}

    graph_load = base_version.get("graph_load") or {}
    source_load = (
        base_version.get("source_reference_load")
        or base_version.get("source_load")
        or {}
    )

    graph_load_s = first_number(graph_load.get("load_seconds"))
    gpu_transfer_s = first_number(base_version.get("gpu_layer_transfer_seconds"))
    source_load_s = first_number(source_load.get("load_seconds"))

    payload_bytes = first_number(
        apply.get("target_encoded_payload_bytes_read"),
        switch.get("target_encoded_payload_bytes_read"),
    )
    decoded_bytes = first_number(
        apply.get("target_delta_raw_bytes_decoded"),
        switch.get("target_delta_raw_bytes_decoded"),
    )
    decode_wall_s = first_number(apply.get("delta_decode_wall_seconds"))
    read_wall_s = first_number(apply.get("delta_payload_read_seconds"))

    return {
        "worker_label": worker_label,
        "requested_workers": requested_workers,
        "ok": bool(report.get("ok", False)),
        "stage": report.get("stage"),
        "integrity_backend": integrity.get("backend"),
        "integrity_mode": report.get("integrity_mode"),
        "sidecar_cache_hit": integrity.get("sidecar_cache_hit"),
        "sidecar_prepare_seconds": first_number(integrity.get("sidecar_prepare_seconds")),
        "graph_archive_bytes": first_number(report.get("graph_file_bytes")),
        "graph_load_seconds": graph_load_s,
        "gpu_layer_transfer_seconds": gpu_transfer_s,
        "graph_load_plus_gpu_transfer_seconds": (
            graph_load_s + gpu_transfer_s
            if graph_load_s is not None and gpu_transfer_s is not None else None
        ),
        "direct_source_load_seconds": source_load_s,
        "target_switch_seconds": first_number(apply.get("load_seconds"), switch.get("target_load_seconds")),
        "delta_payload_read_seconds": read_wall_s,
        "delta_decode_wall_seconds": decode_wall_s,
        "encoded_payload_bytes": payload_bytes,
        "decoded_delta_bytes": decoded_bytes,
        "encoded_read_mib_per_second": (
            payload_bytes / (1024 ** 2) / read_wall_s
            if payload_bytes is not None and read_wall_s and read_wall_s > 0 else None
        ),
        "decoded_mib_per_second": (
            decoded_bytes / (1024 ** 2) / decode_wall_s
            if decoded_bytes is not None and decode_wall_s and decode_wall_s > 0 else None
        ),
        "gpu_xor_tensor_count": first_number(apply.get("gpu_xor_tensor_count")),
        "cpu_fallback_tensor_count": first_number(apply.get("cpu_fallback_tensor_count")),
        "gpu_xor_kernel_count": first_number(apply.get("gpu_xor_kernel_count")),
        "gpu_xor_kernel_seconds": first_number(apply.get("gpu_xor_seconds")),
        "gpu_xor_pipeline_wall_seconds": first_number(apply.get("gpu_xor_pipeline_wall_seconds")),
        "cpu_xor_seconds": first_number(apply.get("cpu_xor_seconds")),
        "cpu_xor_bytes": first_number(apply.get("cpu_xor_bytes")),
        "target_hash_seconds_reported": first_number(apply.get("target_hash_seconds")),
        "gpu_chunk_hash_seconds_aggregate": gpu_chunk_hash_seconds,
        "per_tensor_elapsed_sum_seconds": per_tensor_elapsed_sum,
        "verbose_tensor_report_count": len(tensor_reports),
        "commit_seconds": first_number(apply.get("commit_seconds")),
        "host_to_device_bytes": first_number(apply.get("host_to_device_bytes")),
        "device_to_host_bytes": first_number(apply.get("device_to_host_bytes")),
        "target_data_d2h_bytes": first_number(integrity.get("target_data_d2h_bytes")),
        "gpu_sha256_tensor_count": first_number(integrity.get("gpu_chunk_sha256_verified_parameter_tensors")),
        "gpu_sha256_chunk_count": first_number(integrity.get("gpu_chunk_sha256_verified_chunks")),
        "cpu_full_sha256_fallback_tensor_count": first_number(integrity.get("cpu_fallback_full_sha256_verified_parameter_tensors")),
        "target_integrity_all_parameters": integrity.get("all_model_parameter_integrity_verified"),
        "target_base_dependency_nodes_read": first_number(apply.get("target_base_dependency_nodes_read")),
        "decode_worker_histogram": json.dumps(
            apply.get("decode_worker_histogram")
            or scheduler.get("workers_used_histogram")
            or {},
            sort_keys=True,
        ),
        "max_cuda_peak_allocated_bytes": first_number(report.get("max_cuda_peak_allocated_bytes")),
        "elapsed_seconds": first_number(report.get("elapsed_seconds")),
        "prefill_max_absolute_error": first_number(
            (target_version.get("comparison") or {}).get("prefill_logits", {}).get("max_absolute_error")
        ),
        "decode_max_absolute_error": first_number(
            (target_version.get("comparison") or {}).get("kv_decode_logits", {}).get("max_absolute_error")
        ),
        "generated_token_ids_match": (
            (target_version.get("comparison") or {}).get("generated_token_ids_match")
        ),
        "report_path": str(report_path),
    }


def run_trial(
    *,
    python: str,
    label: str,
    workers: str,
    output_dir: Path,
    integrity_backend: str,
    hash_chunk_kib: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    report_path = output_dir / f"w16_10_{label}.json"

    command = [
        python,
        "-m",
        "rfs2.w16_9_gpu_integrity_runtime",
        "--graph", str(GRAPH),
        "--base-source", str(BASE_SOURCE),
        "--target-source", str(TARGET_SOURCE),
    ]
    if CONFIG.is_file():
        command += ["--config", str(CONFIG)]

    command += [
        "--report", str(report_path),
        "--threads", str(args.threads),
        "--decode-workers", workers,
        "--gpu-tile-mib", str(args.gpu_tile_mib),
        "--cache-mib", str(args.cache_mib),
        "--ram-reserve-mib", str(args.ram_reserve_mib),
        "--workspace-mib", str(args.workspace_mib),
        "--gpu-reserve-mib", str(args.gpu_reserve_mib),
        "--prompt-ids", args.prompt_ids,
        "--max-new-tokens", str(args.max_new_tokens),
        "--atol", str(args.atol),
        "--rtol", str(args.rtol),
        "--integrity-backend", integrity_backend,
        "--hash-chunk-kib", str(hash_chunk_kib),
    ]

    # Preserve detailed per-tensor diagnostics when this W16.9 build exposes
    # the option. The benchmark remains read-only with respect to source data.
    try:
        from rfs2 import w16_9_gpu_integrity_runtime as w169
        if "--verbose-report" in w169.build_parser()._option_string_actions:
            command.append("--verbose-report")
    except Exception:
        pass

    env = os.environ.copy()
    env["RFS_W16_9_DECODE_WORKERS"] = workers
    env["RFS_W16_9_INTEGRITY_BACKEND"] = integrity_backend
    env["RFS_W16_9_HASH_CHUNK_KIB"] = str(hash_chunk_kib)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    print("\n" + "=" * 88, flush=True)
    print(f"W16.10 TRIAL: {label} | decode_workers={workers}", flush=True)
    print("Report:", report_path, flush=True)
    print("=" * 88, flush=True)

    completed = subprocess.run(command, cwd=PACKAGE_ROOT, env=env, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"W16.9 child run failed for {label} with exit code {completed.returncode}. "
            f"Earlier reports were preserved in {output_dir}"
        )
    if not report_path.is_file():
        raise FileNotFoundError(f"Child process returned success but report is missing: {report_path}")

    row = extract_summary(report_path, label, workers)
    if not row["ok"]:
        raise RuntimeError(f"Report {report_path} has ok=false; stopping the sweep.")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(
        description="W16.10 controlled decode-worker sweep over the validated W16.9 GPU integrity runtime."
    )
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

    if args.hash_chunk_kib < 1:
        raise ValueError("--hash-chunk-kib must be >= 1")
    if args.threads < 1 or args.max_new_tokens < 1:
        raise ValueError("threads and max-new-tokens must be positive")

    require_inputs()

    python = sys.executable
    print("RFS2 W16.10 Runtime Hardening — decode worker screening sweep")
    print("Package root:", PACKAGE_ROOT)
    print("Model project root:", PROJECT_ROOT)
    print("Python:", python)
    print("Graph:", GRAPH)
    print("GPU SHA backend:", args.integrity_backend)
    print("Runs: auto cold primer, auto warm baseline, workers 1 / 2 / 4 / 8")
    print("Prompt IDs:", args.prompt_ids, "| max_new_tokens:", args.max_new_tokens)

    if not args.skip_tests:
        print("\n[1/3] Compile package and run regression suite")
        subprocess.run(
            [python, "-m", "compileall", "-q", "rfs2", "tests"],
            cwd=PACKAGE_ROOT,
            check=True,
        )
        subprocess.run(
            [python, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=PACKAGE_ROOT,
            check=True,
        )
    else:
        print("\n[1/3] Regression tests skipped by explicit request")

    output_dir = PROJECT_ROOT / "outputs" / "w16_10_runtime_hardening" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=False)

    print("\n[2/3] Run cold-cache primer, then warm-cache worker comparisons")
    trials = [
        ("auto_cold_primer", "auto"),
        ("auto_warm", "auto"),
        ("workers_1", "1"),
        ("workers_2", "2"),
        ("workers_4", "4"),
        ("workers_8", "8"),
    ]

    rows: list[dict[str, Any]] = []
    for label, workers in trials:
        rows.append(
            run_trial(
                python=python,
                label=label,
                workers=workers,
                output_dir=output_dir,
                integrity_backend=args.integrity_backend,
                hash_chunk_kib=args.hash_chunk_kib,
                args=args,
            )
        )

    csv_path = output_dir / "w16_10_worker_sweep_summary.csv"
    json_path = output_dir / "w16_10_worker_sweep_summary.json"
    fields = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "stage": "W16.10_DECODE_WORKER_SCREENING",
        "ok": all(row["ok"] for row in rows),
        "integrity_backend": args.integrity_backend,
        "trials": rows,
        "notes": [
            "auto_cold_primer warms the operating-system file cache and may create the target SHA-256 sidecar.",
            "auto_warm and workers_1/2/4/8 are the comparable warm-cache screening runs.",
            "Each trial is a separate process with a fresh model instance and the same graph/source/prompt settings.",
            "One run per worker count is a screening experiment, not a final statistical benchmark; repeat the best candidate before accepting it.",
            "delta_payload_read_seconds is a sub-phase of delta_decode_wall_seconds and must not be added to it.",
            "GPU XOR kernel time is nested within GPU pipeline wall time; do not add both as independent wall-clock phases.",
            "The script does not modify graph archives, source checkpoints, model code, or CUDA sources.",
        ],
        "csv_report": str(csv_path),
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    warm_rows = [row for row in rows if row["worker_label"] != "auto_cold_primer"]
    comparable = [row for row in warm_rows if row["target_switch_seconds"] is not None]
    best = min(comparable, key=lambda row: row["target_switch_seconds"]) if comparable else None

    print("\n[3/3] W16.10 screening summary")
    print("trial                workers    target-switch(s)    decode(s)    payload-read(s)    sidecar-cache")
    for row in rows:
        print(
            f"{row['worker_label']:<20} {row['requested_workers']:<8} "
            f"{(row['target_switch_seconds'] if row['target_switch_seconds'] is not None else float('nan')):>16.3f} "
            f"{(row['delta_decode_wall_seconds'] if row['delta_decode_wall_seconds'] is not None else float('nan')):>11.3f} "
            f"{(row['delta_payload_read_seconds'] if row['delta_payload_read_seconds'] is not None else float('nan')):>18.3f} "
            f"{str(row['sidecar_cache_hit']):>14}"
        )

    if best:
        print(
            f"\nFastest warm-cache screening candidate: {best['worker_label']} "
            f"({best['target_switch_seconds']:.3f}s)."
        )
        print("This is a screening result only; repeat the winner before changing the default.")

    print("\nFull reports:", output_dir)
    print("CSV summary:", csv_path)
    print("JSON summary:", json_path)
    print("W16.10 WORKER SWEEP COMPLETED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"W16.10 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
