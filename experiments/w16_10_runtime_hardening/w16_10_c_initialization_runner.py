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
EXPECTED_PARAMETERS = 292
EXPECTED_MODEL_BUFFERS = 73
EXPECTED_GRAPH_BUFFERS = 72
W16_10_B_STANDARD_BUILDER_MEDIAN_SECONDS = 52.2591265


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _pythonpath(env: dict[str, str]) -> None:
    paths = [str(SCRIPT_DIR), str(baseline.PACKAGE_ROOT)]
    previous = env.get("PYTHONPATH", "")
    if previous:
        paths.append(previous)
    env["PYTHONPATH"] = os.pathsep.join(paths)


def _capture_baseline_builder(args: argparse.Namespace, output_dir: Path) -> Path:
    reference_path = output_dir / "w16_10_c_standard_builder_buffer_reference.json"
    if reference_path.exists():
        raise FileExistsError(f"Refusing to overwrite baseline buffer reference: {reference_path}")

    code = (
        "import os, torch; "
        "from rfs2.w15_5_gpt_neox_layer import _load_pythia_config; "
        "from rfs2.w16_5_adaptive_delta_runtime import _build_hf_model; "
        "threads=int(os.environ['RFS_W16_10_C_THREADS']); "
        "torch.set_num_threads(threads); "
        "torch.manual_seed(int(os.environ['RFS_W16_10_C_SEED'])); "
        "cfg=_load_pythia_config(os.environ.get('RFS_W16_10_C_CONFIG') or None); "
        "model=_build_hf_model(torch, cfg, threads=threads); "
        "print('W16.10-C standard builder captured: parameters=%d buffers=%d' % "
        "(len(dict(model.named_parameters())), len(dict(model.named_buffers()))), flush=True)"
    )
    env = os.environ.copy()
    env.pop("RFS_W16_10_B_TIMING", None)
    env["RFS_W16_10_C_MODE"] = "baseline_profile"
    env["RFS_W16_10_C_BUFFER_REFERENCE"] = str(reference_path)
    env["RFS_W16_10_C_THREADS"] = str(args.threads)
    env["RFS_W16_10_C_SEED"] = str(args.seed)
    env["RFS_W16_10_C_CONFIG"] = str(baseline.CONFIG) if baseline.CONFIG.is_file() else ""
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUTF8"] = "1"
    _pythonpath(env)

    print("\n[2/4] Capture standard GPT-NeoX builder / initialization / buffers", flush=True)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=baseline.PACKAGE_ROOT,
        env=env,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Standard builder reference capture failed with exit code {completed.returncode}")
    if not reference_path.is_file():
        raise RuntimeError("Standard builder did not write the structural buffer reference")
    with reference_path.open("r", encoding="utf-8") as handle:
        reference = json.load(handle)

    if reference.get("format") != "RFS-W16-10-C-STRUCTURAL-REFERENCE":
        raise RuntimeError("Unexpected baseline reference manifest format")
    if int(reference.get("parameter_count", -1)) != EXPECTED_PARAMETERS:
        raise RuntimeError(
            f"Expected {EXPECTED_PARAMETERS} baseline parameters, got {reference.get('parameter_count')}"
        )
    if int(reference.get("buffer_count", -1)) != EXPECTED_MODEL_BUFFERS:
        raise RuntimeError(
            f"Expected {EXPECTED_MODEL_BUFFERS} baseline buffers, got {reference.get('buffer_count')}"
        )
    print(
        "Standard builder wall: %.6f s | parameter init calls: %s | unique parameter storages: %s"
        % (
            float(reference.get("model_build_wall_seconds", 0.0)),
            reference.get("initialization_profile", {}).get("aggregate", {}).get("parameter_initializer_calls"),
            reference.get("initialization_profile", {}).get("aggregate", {}).get("unique_parameter_storage_count_seen_by_initializers"),
        ),
        flush=True,
    )
    print(
        "Structural reference: %d buffers / %d bytes"
        % (int(reference["buffer_count"]), int(reference["buffer_bytes"])),
        flush=True,
    )
    return reference_path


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
        "--seed", str(args.seed),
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
        "--integrity-backend", "gpu_sha256",
        "--hash-chunk-kib", str(args.hash_chunk_kib),
    ]
    return command


def _validate_report(report: dict[str, Any], args: argparse.Namespace) -> list[str]:
    problems: list[str] = []
    if report.get("ok") is not True:
        problems.append("W16.9 report ok is not true")

    phase = report.get("w16_10_b_phase_timing")
    if not isinstance(phase, dict):
        problems.append("W16.10-B startup phase block missing")
        return problems
    if phase.get("instrumentation") != "W16.10-B-python-overlay-v1":
        problems.append("unexpected W16.10-B instrumentation version")

    c = phase.get("w16_10_c_initialization")
    if not isinstance(c, dict):
        problems.append("W16.10-C model initialization block missing")
        return problems
    if c.get("mode") != "skip_parameter_init":
        problems.append("W16.10-C did not run in skip_parameter_init mode")
    if c.get("parameter_schema_matches_standard_builder") is not True:
        problems.append("parameter schema differs from standard builder")
    if c.get("buffers_match_standard_builder_exactly") is not True:
        problems.append("structural buffers differ from standard builder")
    if int(c.get("parameter_count", -1)) != EXPECTED_PARAMETERS:
        problems.append("constructed model parameter count is not 292")
    if int(c.get("buffer_count", -1)) != EXPECTED_MODEL_BUFFERS:
        problems.append("constructed model buffer count is not 73")

    init_aggregate = c.get("initialization_profile", {}).get("aggregate", {})
    if int(init_aggregate.get("skipped_parameter_initializer_calls", 0)) < EXPECTED_PARAMETERS:
        problems.append("fewer than 292 registered Parameter initializer calls were skipped")
    if int(init_aggregate.get("unique_parameter_storage_count_seen_by_initializers", 0)) < EXPECTED_PARAMETERS:
        problems.append("initializer hooks did not observe all 292 Parameter storage objects")

    post = c.get("post_base_verification", {})
    if post.get("all_parameters_match_graph_base") is not True:
        problems.append("post-load verification did not match all 292 parameters to graph Base")
    if int(post.get("parameter_hashes_verified_after_copy", 0)) != EXPECTED_PARAMETERS:
        problems.append("post-load parameter hash count is not 292")
    if int(post.get("graph_buffer_tensors_verified", 0)) != EXPECTED_GRAPH_BUFFERS:
        problems.append("graph buffer verification count is not 72")
    if int(post.get("graph_non_parameter_tensor_count", 0)) != EXPECTED_GRAPH_BUFFERS:
        problems.append("graph non-parameter tensor count is not 72")
    if post.get("derived_model_buffer_names") != ["gpt_neox.rotary_emb.inv_freq"]:
        problems.append("expected exactly one documented derived root RoPE buffer")
    if post.get("derived_root_rope_matches_all_24_graph_layer_copies") is not True:
        problems.append("root RoPE buffer does not match all 24 graph layer copies")
    if post.get("all_model_buffers_verified") is not True:
        problems.append("not all model buffers are verified")

    events = phase.get("reader_open_events")
    if not isinstance(events, list):
        problems.append("reader-open events are missing")
    else:
        if not any(item.get("verify_footer_requested") is False for item in events):
            problems.append("W16.9 sidecar reader without footer scan was not observed")
        if not any(
            item.get("verify_footer_requested") is True
            and float(item.get("footer_sha256_wall_seconds", 0.0)) > 0
            for item in events
        ):
            problems.append("verified Runtime graph footer scan was not observed")

    versions = report.get("versions", [])
    base = next((item for item in versions if item.get("version") == "step142000"), {})
    target = next((item for item in versions if item.get("version") == "step143000"), {})
    base_graph = base.get("graph_load", {})
    if int(base_graph.get("loaded_parameter_tensors", -1)) != EXPECTED_PARAMETERS:
        problems.append("Base graph loader did not report all 292 parameter tensors")
    if base.get("passed") is not True or target.get("passed") is not True:
        problems.append("Base or Target source-reference comparison did not pass")
    if int(report.get("versions_passed", 0)) != 2:
        problems.append("W16.9 did not pass both Base and Target versions")

    apply = target.get("resident_delta_apply", {})
    integrity = report.get("gpu_integrity_verification", {})
    comparison = target.get("comparison", {})
    if integrity.get("all_model_parameter_integrity_verified") is not True:
        problems.append("W16.9 model parameter integrity verification failed")
    if int(integrity.get("gpu_chunk_sha256_verified_parameter_tensors", -1)) != 290:
        problems.append("GPU chunk SHA-256 parameter count is not 290")
    if int(integrity.get("gpu_chunk_sha256_verified_chunks", -1)) != 147650:
        problems.append("GPU SHA-256 chunk count is not 147650")
    if int(integrity.get("cpu_fallback_full_sha256_verified_parameter_tensors", -1)) != 2:
        problems.append("CPU full-SHA fallback parameter count is not 2")
    if int(apply.get("target_integrity_verified_parameter_count", -1)) != EXPECTED_PARAMETERS:
        problems.append("Target transition did not verify all 292 parameters")
    if int(apply.get("target_data_d2h_bytes", integrity.get("target_data_d2h_bytes", -1))) != 0:
        problems.append("Target tensor D2H is not zero")
    if comparison.get("generated_token_ids_match") is not True:
        problems.append("generated token IDs do not match source reference")
    for label, obj in (
        ("prefill", comparison.get("prefill_logits", {})),
        ("decode", comparison.get("kv_decode_logits", {})),
    ):
        value = obj.get("max_absolute_error") if isinstance(obj, dict) else None
        if not isinstance(value, (int, float)) or float(value) != 0.0:
            problems.append(f"{label} logits are not exactly equal to source reference")
    return problems


def run_trial(
    label: str,
    output_dir: Path,
    args: argparse.Namespace,
    reference_path: Path,
    reference: dict[str, Any],
) -> dict[str, Any]:
    report_path = output_dir / f"w16_10_c_{label}.json"
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite report: {report_path}")

    env = os.environ.copy()
    env["RFS_W16_10_B_TIMING"] = "1"
    env["RFS_W16_10_C_MODE"] = "skip_parameter_init"
    env["RFS_W16_10_C_BUFFER_REFERENCE"] = str(reference_path)
    env["RFS_W16_10_C_DIAGNOSTIC_PATH"] = str(
        output_dir / f"w16_10_c_{label}_post_load_diagnostic.json"
    )
    env["RFS_W16_9_DECODE_WORKERS"] = "auto"
    env["RFS_W16_9_INTEGRITY_BACKEND"] = "gpu_sha256"
    env["RFS_W16_9_HASH_CHUNK_KIB"] = str(args.hash_chunk_kib)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUTF8"] = "1"
    _pythonpath(env)

    command = _trial_command(args, report_path)
    print("\n" + "=" * 92, flush=True)
    print(f"W16.10-C PROFILE: {label} | mode=skip_parameter_init | workers=auto | integrity=GPU SHA-256", flush=True)
    print("Report:", report_path, flush=True)
    print("=" * 92, flush=True)
    process_started = time.perf_counter()
    completed = subprocess.run(command, cwd=baseline.PACKAGE_ROOT, env=env, check=False)
    parent_wall = time.perf_counter() - process_started
    if completed.returncode != 0:
        raise RuntimeError(
            f"W16.10-C child failed ({completed.returncode}); preserved diagnostics are in {output_dir}"
        )

    with report_path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    problems = _validate_report(report, args)
    if problems:
        raise RuntimeError("W16.10-C report validation failed: " + "; ".join(problems))

    phase = report["w16_10_b_phase_timing"]
    c = phase["w16_10_c_initialization"]
    stage = phase.get("stage_wall_seconds", {})
    helpers = phase.get("helper_calls", {})
    build_samples = helpers.get("_build_hf_model", {}).get("samples_wall_seconds", [])
    build_seconds = (
        float(build_samples[0]) if build_samples
        else float(c.get("model_build_wall_seconds", 0.0))
    )
    reference_build = float(reference["model_build_wall_seconds"])
    init_aggregate = c.get("initialization_profile", {}).get("aggregate", {})
    post = c.get("post_base_verification", {})
    row = baseline.extract_summary(report_path, label, "auto")
    row.update({
        "parent_subprocess_wall_seconds": parent_wall,
        "w16_5_run_wall_seconds": stage.get("w16_5_run_wall_seconds"),
        "w16_7_run_wall_seconds": stage.get("w16_7_run_wall_seconds"),
        "w16_8_run_wall_seconds": stage.get("w16_8_run_wall_seconds"),
        "w16_9_run_wall_seconds": stage.get("w16_9_run_wall_seconds"),
        "model_build_standard_seconds": reference_build,
        "model_build_skip_init_seconds": build_seconds,
        "model_build_seconds_saved": reference_build - build_seconds,
        "model_build_speedup": (reference_build / build_seconds) if build_seconds > 0 else None,
        "model_build_saved_percent": (
            100.0 * (reference_build - build_seconds) / reference_build
            if reference_build > 0 else None
        ),
        "parameter_initializer_calls_skipped": init_aggregate.get("skipped_parameter_initializer_calls"),
        "parameter_initializer_bytes_skipped": init_aggregate.get("skipped_parameter_initializer_bytes"),
        "unique_parameter_storages_seen": init_aggregate.get("unique_parameter_storage_count_seen_by_initializers"),
        "parameter_schema_matches_standard_builder": c.get("parameter_schema_matches_standard_builder"),
        "buffer_count_matches_standard_builder": c.get("buffer_count"),
        "buffers_match_standard_builder_exactly": c.get("buffers_match_standard_builder_exactly"),
        "post_load_parameter_hashes_verified": post.get("parameter_hashes_verified_after_copy"),
        "post_load_parameter_bytes_checked": post.get("parameter_bytes_checked_after_copy"),
        "post_load_parameter_verification_seconds": post.get("total_post_load_verification_wall_seconds"),
        "graph_buffers_verified": post.get("graph_buffer_tensors_verified"),
        "derived_model_buffer_names": json.dumps(post.get("derived_model_buffer_names", [])),
        "derived_root_rope_matches_all_24_graph_layer_copies": post.get("derived_root_rope_matches_all_24_graph_layer_copies"),
        "all_model_buffers_verified": post.get("all_model_buffers_verified"),
        "graph_buffer_bytes_checked": post.get("graph_buffer_bytes_checked"),
        "graph_buffer_dtype_normalization_counts": json.dumps(
            post.get("normalized_buffer_dtype_conversions", {}), sort_keys=True
        ),
        "graph_buffer_verification_seconds": post.get("buffer_verify_wall_seconds"),
        "all_buffers_match_graph_base_exactly": post.get("all_model_buffers_verified"),
        "model_initialization_json": json.dumps(c, ensure_ascii=False, sort_keys=True),
        "timing_validation": "PASS",
        "report_path": str(report_path),
    })
    return row


def _validate_environment() -> dict[str, Any]:
    import torch
    import transformers

    if sys.version_info[:3] != (3, 11, 9):
        raise RuntimeError(f"W16.10-C requires Python 3.11.9 from the W16.10-B environment; got {sys.version}")
    if str(torch.__version__) != "2.5.1+cu121":
        raise RuntimeError(f"W16.10-C requires PyTorch 2.5.1+cu121; got {torch.__version__}")
    if str(torch.version.cuda) != "12.1":
        raise RuntimeError(f"W16.10-C requires PyTorch CUDA 12.1; got {torch.version.cuda}")
    if str(transformers.__version__) != "4.46.3":
        raise RuntimeError(f"W16.10-C requires Transformers 4.46.3; got {transformers.__version__}")
    if not torch.cuda.is_available():
        raise RuntimeError("W16.10-C requires a working CUDA device; CUDA is unavailable")
    device = torch.cuda.get_device_properties(0)
    capability = tuple(int(x) for x in torch.cuda.get_device_capability(0))
    if capability != (7, 5):
        raise RuntimeError(f"W16.10-C expects GTX 1650 / SM75; got {device.name} capability={capability}")
    if str(torch.get_default_dtype()) != "torch.float32":
        raise RuntimeError(
            "PyTorch default dtype must be float32 before W16.10-C starts; "
            f"got {torch.get_default_dtype()}"
        )
    return {
        "python": sys.version,
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "transformers": str(transformers.__version__),
        "device_name": str(device.name),
        "compute_capability": list(capability),
        "default_dtype_before_runner": str(torch.get_default_dtype()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="W16.10-C: skip redundant Parameter initialization and prove exact RFS Base/structural state."
    )
    parser.add_argument("--runs", type=int, default=3, help="Measured skip-init runs after one skip-init primer")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--gpu-tile-mib", type=int, default=16)
    parser.add_argument("--cache-mib", type=int, default=512)
    parser.add_argument("--ram-reserve-mib", type=int, default=768)
    parser.add_argument("--workspace-mib", type=int, default=128)
    parser.add_argument("--gpu-reserve-mib", type=int, default=384)
    parser.add_argument("--hash-chunk-kib", type=int, default=16)
    parser.add_argument("--prompt-ids", default="1,42,314,2718")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    environment = _validate_environment()

    if args.runs < 1 or args.threads < 1 or args.max_new_tokens < 1 or args.hash_chunk_kib < 1:
        raise ValueError("runs, threads, max-new-tokens and hash chunk must be positive")
    baseline.require_inputs()

    output_dir = (
        baseline.PROJECT_ROOT / "outputs" / "w16_10_runtime_hardening"
        / ("model_init_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    print("=" * 92)
    print("RFS2 W16.10-C — REDUNDANT PARAMETER INITIALIZATION EXPERIMENT")
    print("=" * 92)
    print("Package root:", baseline.PACKAGE_ROOT)
    print("Model project root:", baseline.PROJECT_ROOT)
    print("Python:", sys.executable)
    print("Environment:", json.dumps(environment, ensure_ascii=False))
    print("Output:", output_dir)
    print("Standard builder: normal PyTorch / Transformers initialization")
    print("Candidate builder: skip writes only to registered nn.Parameter storage")
    print("Buffers: 73 model buffers; 72 archived graph buffers plus one derived root RoPE buffer")
    print("Runtime source modifications: NONE")

    if not args.skip_tests:
        print("\n[1/4] Compile and run regression tests")
        subprocess.run(
            [sys.executable, "-m", "compileall", "-q", "rfs2", "tests"],
            cwd=baseline.PACKAGE_ROOT,
            check=True,
        )
        subprocess.run(
            [
                sys.executable, "-m", "unittest", "discover",
                "-s", "tests", "-v",
            ],
            cwd=baseline.PACKAGE_ROOT,
            check=True,
        )
    else:
        print("\n[1/4] Regression tests skipped by explicit request")

    reference_path = _capture_baseline_builder(args, output_dir)
    with reference_path.open("r", encoding="utf-8") as handle:
        reference = json.load(handle)

    print("\n[3/4] Skip-initialization warm-cache primer")
    primer = run_trial("warmup", output_dir, args, reference_path, reference)
    primer["is_warmup"] = True

    rows: list[dict[str, Any]] = []
    print("\n[4/4] Measured skip-initialization runs")
    for index in range(1, args.runs + 1):
        rows.append(run_trial(f"skip_init_{index}", output_dir, args, reference_path, reference))

    all_rows = [primer, *rows]
    csv_path = output_dir / "w16_10_c_initialization_summary.csv"
    json_path = output_dir / "w16_10_c_initialization_summary.json"
    fields = list(all_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    metric_keys = [
        "parent_subprocess_wall_seconds",
        "model_build_standard_seconds",
        "model_build_skip_init_seconds",
        "model_build_seconds_saved",
        "model_build_speedup",
        "model_build_saved_percent",
        "post_load_parameter_verification_seconds",
        "graph_buffer_verification_seconds",
        "graph_load_seconds",
        "gpu_layer_transfer_seconds",
        "target_switch_seconds",
        "elapsed_seconds",
    ]
    medians: dict[str, float | None] = {}
    for key in metric_keys:
        values = [
            float(row[key]) for row in rows
            if isinstance(row.get(key), (int, float))
        ]
        medians[key] = _median(values)

    standard_build = float(reference["model_build_wall_seconds"])
    candidate_build = medians.get("model_build_skip_init_seconds")
    saved = (
        standard_build - candidate_build
        if isinstance(candidate_build, (int, float)) else None
    )
    saved_vs_w16_10_b = (
        W16_10_B_STANDARD_BUILDER_MEDIAN_SECONDS - candidate_build
        if isinstance(candidate_build, (int, float)) else None
    )
    summary = {
        "stage": "W16.10_C_SKIP_REDUNDANT_PARAMETER_INITIALIZATION",
        "ok": True,
        "mode": "skip_parameter_init",
        "integrity_backend": "gpu_sha256",
        "worker_policy": "auto",
        "expected_parameter_count": EXPECTED_PARAMETERS,
        "expected_model_buffer_count": EXPECTED_MODEL_BUFFERS,
        "expected_archived_non_parameter_tensor_count": EXPECTED_GRAPH_BUFFERS,
        "baseline_builder_reference": str(reference_path),
        "baseline_model_build_wall_seconds": standard_build,
        "baseline_initialization_profile": reference.get("initialization_profile"),
        "warmup": primer,
        "trials": rows,
        "median_measured_runs": medians,
        "estimated_model_build_seconds_saved_vs_standard": saved,
        "estimated_model_build_saved_percent_vs_standard": (
            100.0 * saved / standard_build if saved is not None and standard_build > 0 else None
        ),
        "w16_10_b_standard_builder_median_seconds": W16_10_B_STANDARD_BUILDER_MEDIAN_SECONDS,
        "estimated_model_build_seconds_saved_vs_w16_10_b_median": saved_vs_w16_10_b,
        "estimated_model_build_saved_percent_vs_w16_10_b_median": (
            100.0 * saved_vs_w16_10_b / W16_10_B_STANDARD_BUILDER_MEDIAN_SECONDS
            if saved_vs_w16_10_b is not None and W16_10_B_STANDARD_BUILDER_MEDIAN_SECONDS > 0 else None
        ),
        "acceptance": {
            "all_parameter_schema_matches_standard_builder": all(
                row.get("parameter_schema_matches_standard_builder") is True for row in rows
            ),
            "all_structural_buffers_match_standard_builder": all(
                row.get("buffers_match_standard_builder_exactly") is True for row in rows
            ),
            "all_292_parameters_match_graph_base_after_copy": all(
                row.get("post_load_parameter_hashes_verified") == EXPECTED_PARAMETERS for row in rows
            ),
            "all_72_archived_buffers_match_after_exact_dtype_normalization": all(
                row.get("graph_buffers_verified") == EXPECTED_GRAPH_BUFFERS
                and row.get("all_model_buffers_verified") is True
                and row.get("derived_root_rope_matches_all_24_graph_layer_copies") is True
                and row.get("graph_buffer_dtype_normalization_counts") == json.dumps(
                    {"bool_to_uint8": 24, "exact": 24, "float32_to_float16": 24},
                    sort_keys=True,
                )
                for row in rows
            ),
            "all_target_integrity_checks_passed": all(
                row.get("target_integrity_all_parameters") is True
                and row.get("target_data_d2h_bytes") == 0
                for row in rows
            ),
            "all_prefill_decode_and_token_parity_checks_passed": all(
                row.get("prefill_max_absolute_error") == 0.0
                and row.get("decode_max_absolute_error") == 0.0
                and row.get("generated_token_ids_match") is True
                for row in rows
            ),
        },
        "notes": [
            "The standard builder reference is captured in a separate process with the same Torch, Transformers, seed and thread count.",
            "Only initializer writes to registered nn.Parameter storages are skipped. Initializer calls on non-Parameter tensors and all buffer construction remain enabled.",
            "Both torch.nn.init entry points and in-place Tensor methods such as normal_(), zero_() and fill_() are instrumented.",
            "Candidate buffers are SHA-256 compared with the standard builder before any RFS weights are loaded.",
            "After Base load, every model Parameter is SHA-256 compared with its authenticated step142000 Recursive Family manifest hash.",
            "All 72 archived buffers are independently read through RFSRecursiveFamilyReader (leaf/footer integrity remains enabled). Comparison is exact after only two validated dtype normalizations: model bool masks to graph uint8 (graph values must be 0/1), and model float32 RoPE frequencies to graph float16; 24 masked_bias buffers compare byte-for-byte without conversion.",
            "The post-load parameter and buffer checks add diagnostic wall time after the model build. They do not change the measured model_build wall.",
            "The W16.9 GPU chunk SHA-256 integrity, zero Target tensor D2H, inference parity and generated token checks remain mandatory.",
            "The experiment does not modify Runtime source, archive format, model checkpoints, CUDA kernels or global worker defaults.",
            "The baseline and candidate use the same Python process configuration, Torch/Transformers versions, seed and CPU thread count.",
            "The candidate is not accepted unless all structural, parameter, buffer and inference parity checks pass.",
        ],
        "csv_report": str(csv_path),
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print("\nW16.10-C MEDIANS")
    for key, value in medians.items():
        print(f"{key:<54} {value if value is not None else 'n/a'}")
    print("\nStandard model builder:", f"{standard_build:.6f} s")
    if candidate_build is not None:
        print("Candidate model builder:", f"{float(candidate_build):.6f} s")
        print("Estimated build time saved:", f"{float(saved):.6f} s")
    print("\nBaseline reference:", reference_path)
    print("Full reports:", output_dir)
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("W16.10-C EXPERIMENT COMPLETED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"W16.10-C ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
