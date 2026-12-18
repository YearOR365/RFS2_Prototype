from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rfs2 import w16_9_gpu_integrity_runtime as w169


def _parse_int_list(value: str, label: str) -> list[int]:
    try:
        result = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{label} must be a comma-separated integer list") from exc
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError(f"{label} values must all be positive")
    return sorted(set(result))


def _cpu_chunk_hashes(payload: np.ndarray, chunk_bytes: int) -> tuple[np.ndarray, float]:
    view = memoryview(payload).cast("B")
    started = time.perf_counter()
    hashes = [
        hashlib.sha256(view[offset:offset + chunk_bytes]).digest()
        for offset in range(0, len(view), chunk_bytes)
    ]
    elapsed = time.perf_counter() - started
    matrix = np.frombuffer(b"".join(hashes), dtype=np.uint8).copy().reshape(len(hashes), 32)
    return matrix, elapsed


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="W16.10-E3 CUDA SHA-256 performance and memory benchmark"
    )
    parser.add_argument("--sizes-mib", default="1,8,32",
                        help="Comma-separated input sizes in MiB (default: 1,8,32)")
    parser.add_argument("--chunk-kib", default="1,4,16,64",
                        help="Comma-separated independent SHA-256 chunk sizes in KiB")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--output", default=None, help="JSON report path")
    parser.add_argument("--max-free-vram-fraction", type=float, default=0.65,
                        help="Skip a size if conservative estimate exceeds this fraction of currently free VRAM")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sizes_mib = _parse_int_list(args.sizes_mib, "--sizes-mib")
    chunks_kib = _parse_int_list(args.chunk_kib, "--chunk-kib")
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("--warmup must be >=0 and --repeats must be >=1")
    if not 0.1 <= args.max_free_vram_fraction <= 0.9:
        raise ValueError("--max-free-vram-fraction must be between 0.1 and 0.9")

    chunks_bytes = [w169._validate_chunk_bytes(value * 1024) for value in chunks_kib]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    load_started = time.perf_counter()
    extension = w169._load_cuda_sha256_backend()
    extension_load_seconds = time.perf_counter() - load_started
    if extension is None:
        raise RuntimeError(f"W16.9 CUDA SHA-256 extension unavailable: {w169._EXTENSION_ERROR}")

    device = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(device)
    capability = torch.cuda.get_device_capability(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    rows: list[dict[str, object]] = []

    print("W16.10-E3 CUDA SHA-256 BENCHMARK", flush=True)
    print(f"GPU={device_name} capability={capability} torch={torch.__version__} cuda={torch.version.cuda}", flush=True)
    print(f"extension_load_seconds={extension_load_seconds:.6f}", flush=True)
    print(f"VRAM_free_start={free_bytes} VRAM_total={total_bytes}", flush=True)
    print("size_mib,chunk_kib,chunks,gpu_ms,gb_per_s,cpu_seconds,peak_alloc_delta,peak_reserved_delta,status", flush=True)

    for size_mib in sizes_mib:
        input_bytes = size_mib * 1024 * 1024
        estimated_digest_bytes = ((input_bytes + min(chunks_bytes) - 1) // min(chunks_bytes)) * 32
        free_now, _ = torch.cuda.mem_get_info(device)
        conservative_estimate = input_bytes + (estimated_digest_bytes * 2) + (32 * 1024 * 1024)
        if conservative_estimate > int(free_now * args.max_free_vram_fraction):
            row = {
                "size_mib": size_mib,
                "status": "skipped_low_free_vram",
                "estimated_required_bytes": conservative_estimate,
                "free_vram_bytes": free_now,
            }
            rows.append(row)
            print(f"{size_mib},-,0,0,0,0,0,0,skipped_low_free_vram", flush=True)
            continue

        rng = np.random.default_rng(args.seed + size_mib)
        payload = rng.integers(0, 256, size=input_bytes, dtype=np.uint8)
        try:
            source_gpu = torch.from_numpy(payload).to(
                device=f"cuda:{device}", non_blocking=False
            )
            torch.cuda.synchronize(device)
        except RuntimeError as exc:
            if not _is_oom(exc):
                raise
            rows.append({
                "size_mib": size_mib,
                "status": "oom_allocating_input",
                "error": str(exc),
            })
            print(f"{size_mib},-,0,0,0,0,0,0,oom_allocating_input", flush=True)
            torch.cuda.empty_cache()
            continue

        for chunk_bytes in chunks_bytes:
            chunk_kib = chunk_bytes // 1024
            expected_cpu, cpu_seconds = _cpu_chunk_hashes(payload, chunk_bytes)
            expected_gpu = torch.from_numpy(expected_cpu).to(
                device=source_gpu.device, non_blocking=False
            )
            for _ in range(args.warmup):
                last_output = extension.sha256_chunks(source_gpu, chunk_bytes)
            torch.cuda.synchronize(device)
            del last_output
            torch.cuda.empty_cache()

            baseline_allocated = torch.cuda.memory_allocated(device)
            baseline_reserved = torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            start_event.record()
            for _ in range(args.repeats):
                last_output = extension.sha256_chunks(source_gpu, chunk_bytes)
            end_event.record()
            torch.cuda.synchronize(device)

            total_gpu_ms = float(start_event.elapsed_time(end_event))
            gpu_ms = total_gpu_ms / args.repeats
            matched = bool(torch.equal(last_output, expected_gpu))
            # Diagnostic readback verifies bytes against hashlib. Production
            # W16.9 compares digest matrices on-device and transfers no target bytes.
            actual_cpu = last_output.detach().cpu().numpy().tobytes()
            expected_bytes = expected_cpu.tobytes()
            if actual_cpu != expected_bytes:
                raise AssertionError(
                    f"SHA-256 mismatch at size={size_mib} MiB chunk={chunk_kib} KiB"
                )
            if not matched:
                raise AssertionError(
                    f"On-device digest comparison failed at size={size_mib} MiB chunk={chunk_kib} KiB"
                )

            peak_allocated = torch.cuda.max_memory_allocated(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)
            digest_bytes = int(last_output.numel())
            throughput_gb_s = (input_bytes / (gpu_ms / 1000.0)) / 1_000_000_000.0
            row = {
                "size_mib": size_mib,
                "chunk_kib": chunk_kib,
                "chunk_count": int(last_output.shape[0]),
                "gpu_kernel_ms_per_call": gpu_ms,
                "gpu_input_throughput_gb_s": throughput_gb_s,
                "cpu_hashlib_seconds": cpu_seconds,
                "repeats": args.repeats,
                "warmup": args.warmup,
                "peak_allocated_bytes": int(peak_allocated),
                "peak_reserved_bytes": int(peak_reserved),
                "peak_allocated_delta_bytes": int(max(0, peak_allocated - baseline_allocated)),
                "peak_reserved_delta_bytes": int(max(0, peak_reserved - baseline_reserved)),
                "expected_digest_h2d_bytes": digest_bytes,
                "benchmark_digest_d2h_bytes": digest_bytes,
                "production_target_d2h_bytes": 0,
                "on_device_match": matched,
                "cpu_digest_match": True,
                "status": "pass",
            }
            rows.append(row)
            print(
                f"{size_mib},{chunk_kib},{row['chunk_count']},{gpu_ms:.4f},"
                f"{throughput_gb_s:.4f},{cpu_seconds:.4f},"
                f"{row['peak_allocated_delta_bytes']},{row['peak_reserved_delta_bytes']},pass",
                flush=True,
            )
            del last_output, expected_gpu, expected_cpu
        del source_gpu, payload
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    passed = sum(1 for row in rows if row.get("status") == "pass")
    skipped = sum(
        1 for row in rows
        if str(row.get("status", "")).startswith("skipped")
        or str(row.get("status", "")).startswith("oom_")
    )
    failed = len(rows) - passed - skipped
    report = {
        "format": "RFS2-W16.10-E3-CUDA-SHA256-BENCHMARK",
        "version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": device_name,
        "compute_capability": list(capability),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "extension_load_seconds": extension_load_seconds,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "requested_sizes_mib": sizes_mib,
        "requested_chunk_kib": chunks_kib,
        "passed_cases": passed,
        "skipped_cases": skipped,
        "failed_cases": failed,
        "total_cases": len(rows),
        "rows": rows,
        "notes": [
            "GPU timing uses CUDA events around extension calls after warmup.",
            "CPU reference uses hashlib.sha256 independently for each chunk.",
            "benchmark_digest_d2h_bytes is a diagnostic-only readback of the digest matrix.",
            "production_target_d2h_bytes remains zero for the W16.9 production verification path.",
            "Chunk SHA-256 digests are not canonical whole-tensor SHA-256 recomputation.",
        ],
    }
    output = Path(args.output) if args.output else Path(
        f"RFS2_W16_10_E3_CUDA_SHA256_BENCHMARK_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"BENCHMARK_PASS={passed} BENCHMARK_SKIPPED={skipped} BENCHMARK_FAILED={failed} TOTAL_ROWS={len(rows)}", flush=True)
    print(f"BENCHMARK_REPORT={output.resolve()}", flush=True)
    return 0 if failed == 0 and len(rows) > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
