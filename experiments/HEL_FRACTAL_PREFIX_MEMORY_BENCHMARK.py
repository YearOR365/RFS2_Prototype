from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 import (
    build_target_windows,
    make_batch,
)
from hel.fractal_instruct_storage import (
    DEFAULT_DATA_STORE,
    DEFAULT_MODEL_STORE,
    DATA_FAMILY_ID,
    MODEL_FAMILY_ID,
    load_instruction_dataset,
    load_model_from_rfs2,
    resolve_model_revision,
)
from rfs2.hel_native_store import RFS2HelStore


def choose_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def measure_candidate(
    model,
    dataset,
    windows,
    *,
    batch_size: int,
    sequence_bytes: int,
    device: torch.device,
    repeats: int,
    amp: bool,
) -> dict:
    if len(windows) < batch_size:
        return {"batch": batch_size, "fits": False, "reason": "not enough windows"}
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    model.train()
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        baseline_allocated = torch.cuda.memory_allocated(device)
        baseline_reserved = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        baseline_allocated = baseline_reserved = 0

    def forward_backward() -> None:
        inputs, targets = make_batch(
            dataset,
            windows[:batch_size],
            sequence_bytes,
            torch.Generator(device="cpu"),
            device,
        )
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
            if device.type == "cuda" and amp else nullcontext()
        )
        with autocast:
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
        loss.backward()
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError("non-finite loss during benchmark probe")
        model.zero_grad(set_to_none=True)

    try:
        forward_backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(repeats):
            forward_backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = max(1e-6, time.perf_counter() - started)
        if device.type == "cuda":
            peak_allocated = torch.cuda.max_memory_allocated(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)
            extra_peak = max(
                0,
                peak_allocated - baseline_allocated,
                peak_reserved - baseline_reserved,
            )
        else:
            extra_peak = 0
        throughput = batch_size * sequence_bytes * repeats / elapsed
        return {
            "batch": batch_size,
            "fits": True,
            "input_bytes_per_second": round(throughput, 2),
            "elapsed_seconds": round(elapsed, 4),
            "extra_peak_mib": round(extra_peak / 1024**2, 2),
        }
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"batch": batch_size, "fits": False, "reason": "CUDA OOM"}
    finally:
        model.zero_grad(set_to_none=True)
        model.train(False)
        torch.set_rng_state(cpu_rng)
        if device.type == "cuda" and cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only dense vs fractal-prefix HEL forward/backward benchmark. "
            "No optimizer step and no RFS2 writes are performed."
        )
    )
    parser.add_argument("--model-store-dir", type=Path, default=DEFAULT_MODEL_STORE)
    parser.add_argument("--data-store-dir", type=Path, default=DEFAULT_DATA_STORE)
    parser.add_argument("--revision", default="best")
    parser.add_argument("--dataset-revision", default="latest")
    parser.add_argument("--sequence-bytes", type=int)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24, 32])
    parser.add_argument("--local-window", type=int, default=64)
    parser.add_argument("--query-tile", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--profile-unvalidated-revision",
        action="store_true",
        help=(
            "Allow profiling one explicitly named immutable RFS2 revision that has "
            "not passed full held-out validation. This is read-only benchmarking "
            "only; generation quality gates remain unchanged."
        ),
    )
    args = parser.parse_args()

    if args.repeats < 1 or any(size < 1 for size in args.batch_sizes):
        raise ValueError("repeats and batch sizes must be positive")
    if args.local_window < 1 or args.query_tile < 1:
        raise ValueError("local window and query tile must be positive")
    device = choose_device(args.device)
    threads = args.cpu_threads if args.cpu_threads > 0 else (os.cpu_count() or torch.get_num_threads())
    torch.set_num_threads(max(1, threads))

    data_revision = args.dataset_revision
    if data_revision == "latest":
        data_revision = RFS2HelStore(
            args.data_store_dir, DATA_FAMILY_ID
        ).latest_revision()
    dataset = load_instruction_dataset(args.data_store_dir, data_revision)
    if args.profile_unvalidated_revision:
        if args.revision in {"best", "latest"}:
            raise ValueError(
                "--profile-unvalidated-revision requires an explicit immutable "
                "RFS2 revision ID, not 'best' or 'latest'."
            )
        # This opt-in path is intentionally local to the read-only benchmark.
        # Generation continues to call resolve_model_revision with its strict
        # complete-held-out quality gate.
        profile_store = RFS2HelStore(args.model_store_dir, MODEL_FAMILY_ID)
        profile_metadata = profile_store.load_family_graph(args.revision).metadata
        model_revision = args.revision
        quality_report = profile_metadata.get("validation_report", {})
        quality_gate_passed = bool(profile_metadata.get("base_quality_gate_passed", False))
        full_validation = (
            isinstance(quality_report, dict)
            and bool(quality_report.get("full_split", False))
        )
        print(
            "[FPM BENCH] PROFILE-ONLY revision override "
            f"| revision={model_revision} "
            f"| quality_gate={str(quality_gate_passed).lower()} "
            f"| full_validation={str(full_validation).lower()} "
            "| generation remains blocked until its normal quality gate passes",
            flush=True,
        )
    else:
        model_revision = resolve_model_revision(args.model_store_dir, args.revision)
        profile_store = RFS2HelStore(args.model_store_dir, MODEL_FAMILY_ID)
        profile_metadata = profile_store.load_family_graph(model_revision).metadata
        quality_report = profile_metadata.get("validation_report", {})
        quality_gate_passed = bool(profile_metadata.get("base_quality_gate_passed", False))
        full_validation = (
            isinstance(quality_report, dict)
            and bool(quality_report.get("full_split", False))
        )
    model, metadata = load_model_from_rfs2(
        args.model_store_dir, model_revision, device
    )
    sequence_bytes = int(
        args.sequence_bytes
        if args.sequence_bytes is not None
        else metadata.get("training_config", {}).get("sequence_bytes", 384)
    )
    windows = build_target_windows(
        dataset, dataset.train_ids, sequence_bytes
    )
    amp = device.type == "cuda" and not args.no_amp

    report = {
        "model_revision": model_revision,
        "resolved_model_step": metadata.get("global_step"),
        "dataset_revision": data_revision,
        "sequence_bytes": sequence_bytes,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_threads": threads,
        "amp": amp,
        "local_window": args.local_window,
        "query_tile": args.query_tile,
        "repeats": args.repeats,
        "quality": {
            "base_quality_gate_passed": quality_gate_passed,
            "full_held_out_validation": full_validation,
            "mean_validation_loss": (
                quality_report.get("mean_loss")
                if isinstance(quality_report, dict) else None
            ),
            "unvalidated_revision_override_for_benchmark_only": bool(
                args.profile_unvalidated_revision
            ),
            "generation_gate_modified": False,
        },
        "results": {},
        "persistence": "read-only; no RFS2 revision or external checkpoint is written",
    }

    original_mode = model.attention_mode
    original_window = model.fractal_local_window
    original_tile = model.fractal_query_tile
    try:
        for mode in ("dense", "fractal-prefix"):
            model.set_attention_policy(
                mode,
                args.local_window,
                args.query_tile,
            )
            rows = []
            for batch_size in args.batch_sizes:
                row = measure_candidate(
                    model,
                    dataset,
                    windows,
                    batch_size=batch_size,
                    sequence_bytes=sequence_bytes,
                    device=device,
                    repeats=args.repeats,
                    amp=amp,
                )
                rows.append(row)
                print(
                    f"[FPM BENCH] mode={mode} batch={batch_size} "
                    + (
                        f"throughput={row.get('input_bytes_per_second')} B/s "
                        f"extra_peak={row.get('extra_peak_mib')} MiB"
                        if row.get("fits") else f"fits=false reason={row.get('reason')}"
                    ),
                    flush=True,
                )
            report["results"][mode] = rows
    finally:
        model.set_attention_policy(
            original_mode, original_window, original_tile
        )
        model.eval()

    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
