from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

import w16_10_worker_sweep as baseline


def median_metric(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
    return statistics.median(values) if values else None


def summarize_group(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    result: dict[str, Any] = {"policy": label, "runs": len(rows)}
    for source_key, output_key in (
        ("target_switch_seconds", "median_target_switch_seconds"),
        ("delta_decode_wall_seconds", "median_delta_decode_wall_seconds"),
        ("delta_payload_read_seconds", "median_payload_read_seconds"),
        ("graph_load_seconds", "median_graph_load_seconds"),
        ("elapsed_seconds", "median_process_elapsed_seconds"),
    ):
        result[output_key] = median_metric(rows, source_key)
    switch_values = [
        row["target_switch_seconds"]
        for row in rows
        if isinstance(row.get("target_switch_seconds"), (int, float))
    ]
    result["target_switch_min_seconds"] = min(switch_values) if switch_values else None
    result["target_switch_max_seconds"] = max(switch_values) if switch_values else None
    return result


def validate_row(row: dict[str, Any], atol: float) -> list[str]:
    problems: list[str] = []
    label = row.get("worker_label", "unknown")

    if row.get("ok") is not True:
        problems.append(f"{label}: report ok is not true")
    if row.get("target_integrity_all_parameters") is not True:
        problems.append(f"{label}: all-parameter integrity flag is not true")
    if row.get("target_data_d2h_bytes") != 0:
        problems.append(f"{label}: target data D2H is not zero")
    if row.get("generated_token_ids_match") is not True:
        problems.append(f"{label}: generated token IDs do not match")
    for key in ("prefill_max_absolute_error", "decode_max_absolute_error"):
        value = row.get(key)
        if not isinstance(value, (int, float)) or value > atol:
            problems.append(f"{label}: {key} is missing or exceeds atol={atol}")
    if row.get("gpu_sha256_tensor_count") != 290:
        problems.append(f"{label}: expected 290 GPU SHA-256 parameter tensors")
    if row.get("cpu_full_sha256_fallback_tensor_count") != 2:
        problems.append(f"{label}: expected 2 CPU full-SHA fallback tensors")

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repeat W16.10-A auto vs workers=4 under the same warm-cache protocol."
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

    if args.hash_chunk_kib < 1 or args.threads < 1 or args.max_new_tokens < 1:
        raise ValueError("hash chunk, threads and max-new-tokens must be positive")

    baseline.require_inputs()
    output_dir = baseline.PROJECT_ROOT / "outputs" / "w16_10_runtime_hardening" / (
        "repeat_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    print("RFS2 W16.10-A — repeated warm-cache policy comparison")
    print("Package root:", baseline.PACKAGE_ROOT)
    print("Model project root:", baseline.PROJECT_ROOT)
    print("Python:", baseline.sys.executable)
    print("Output:", output_dir)
    print("Protocol: one auto warm-up, then 3 auto + 3 workers=4 in alternating order")
    print("All trial settings are inherited from the validated W16.10-A runner.")

    if not args.skip_tests:
        print("\n[1/3] Compile package and run regression suite")
        baseline.subprocess.run(
            [baseline.sys.executable, "-m", "compileall", "-q", "rfs2", "tests"],
            cwd=baseline.PACKAGE_ROOT,
            check=True,
        )
        baseline.subprocess.run(
            [baseline.sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=baseline.PACKAGE_ROOT,
            check=True,
        )
    else:
        print("\n[1/3] Regression tests skipped by explicit request")

    print("\n[2/3] Warm-cache primer")
    primer = baseline.run_trial(
        python=baseline.sys.executable,
        label="warm_cache_primer",
        workers="auto",
        output_dir=output_dir,
        integrity_backend=args.integrity_backend,
        hash_chunk_kib=args.hash_chunk_kib,
        args=args,
    )
    primer["is_warmup"] = True

    trial_plan = [
        ("auto_repeat_1", "auto"),
        ("workers4_repeat_1", "4"),
        ("auto_repeat_2", "auto"),
        ("workers4_repeat_2", "4"),
        ("auto_repeat_3", "auto"),
        ("workers4_repeat_3", "4"),
    ]

    rows: list[dict[str, Any]] = []
    for index, (label, workers) in enumerate(trial_plan, start=1):
        print(f"\n[repeat {index}/6]")
        row = baseline.run_trial(
            python=baseline.sys.executable,
            label=label,
            workers=workers,
            output_dir=output_dir,
            integrity_backend=args.integrity_backend,
            hash_chunk_kib=args.hash_chunk_kib,
            args=args,
        )
        row["is_warmup"] = False
        rows.append(row)

    all_rows = [primer, *rows]
    csv_path = output_dir / "w16_10_worker_policy_repeats.csv"
    json_path = output_dir / "w16_10_worker_policy_repeats.json"
    fields = list(all_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    auto_rows = [row for row in rows if row["requested_workers"] == "auto"]
    workers4_rows = [row for row in rows if row["requested_workers"] == "4"]
    auto_summary = summarize_group(auto_rows, "auto")
    workers4_summary = summarize_group(workers4_rows, "workers=4")

    auto_median = auto_summary["median_target_switch_seconds"]
    workers4_median = workers4_summary["median_target_switch_seconds"]
    difference_pct = None
    fastest = None
    near_tie_3pct = None
    if auto_median is not None and workers4_median is not None:
        faster = min(auto_median, workers4_median)
        slower = max(auto_median, workers4_median)
        difference_pct = ((slower - faster) / slower * 100.0) if slower else 0.0
        fastest = "auto" if auto_median <= workers4_median else "workers=4"
        near_tie_3pct = difference_pct <= 3.0

    validation_problems: list[str] = []
    validation_problems.extend(validate_row(primer, args.atol))
    for row in rows:
        validation_problems.extend(validate_row(row, args.atol))

    summary = {
        "stage": "W16.10_A_REPEATED_WORKER_POLICY_SCREENING",
        "ok": not validation_problems and len(auto_rows) == 3 and len(workers4_rows) == 3,
        "integrity_backend": args.integrity_backend,
        "warmup": primer,
        "trials": rows,
        "comparison": {
            "auto": auto_summary,
            "workers_4": workers4_summary,
            "fastest_by_median_target_switch": fastest,
            "median_target_switch_difference_percent": difference_pct,
            "within_3_percent_near_tie": near_tie_3pct,
            "default_policy_changed": False,
        },
        "validation_problems": validation_problems,
        "notes": [
            "The warm-up is not included in the three-run policy medians.",
            "The six measured runs alternate auto and workers=4 to reduce order and thermal drift.",
            "Each measured trial is a fresh process using the same graph, source checkpoints and W16.10-A settings.",
            "delta_payload_read_seconds is nested inside delta_decode_wall_seconds; do not add them.",
            "No worker default is changed by this experiment.",
        ],
        "csv_report": str(csv_path),
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print("\n[3/3] REPEATED POLICY SUMMARY")
    for group in (auto_summary, workers4_summary):
        print(
            f"{group['policy']:<12} n={group['runs']}  "
            f"median switch={group['median_target_switch_seconds']} s  "
            f"median decode={group['median_delta_decode_wall_seconds']} s  "
            f"switch range={group['target_switch_min_seconds']}..{group['target_switch_max_seconds']} s"
        )
    print("Fastest by median:", fastest)
    print("Median difference (%):", difference_pct)
    print("Within 3%:", near_tie_3pct)
    print("Validation:", "PASS" if not validation_problems else "FAIL")
    if validation_problems:
        for problem in validation_problems:
            print("  -", problem)
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("All full reports:", output_dir)

    if validation_problems or len(auto_rows) != 3 or len(workers4_rows) != 3:
        return 2
    print("W16.10-A REPEAT SCREENING COMPLETED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"W16.10 REPEAT ERROR: {type(exc).__name__}: {exc}", file=baseline.sys.stderr, flush=True)
        raise SystemExit(2)
