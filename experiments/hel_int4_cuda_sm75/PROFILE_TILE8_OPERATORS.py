from __future__ import annotations

import csv
import os
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
ROOT = next(
    (parent for parent in SCRIPT_PATH.parents if (parent / "chat.py").is_file()),
    SCRIPT_PATH.parents[2] if len(SCRIPT_PATH.parents) > 2 else SCRIPT_PATH.parent,
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["RFS2_USE_FUSED_INT4"] = "1"
os.environ["RFS2_INT4_DISPATCH"] = "fused"

import torch
from torch.profiler import profile, ProfilerActivity, record_function

from hel_int4_cuda_sm75 import benchmark_hel_int4_prefill_context_sweep as bench
import core.mistral.int4_runtime as int4_runtime


def sync_cuda() -> None:
    torch.cuda.synchronize(torch.device("cuda:0"))


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError("This profiler requires SM75 / GTX 1650")

    print("=" * 80)
    print("HEL TILE8 - FULL MODEL CUDA OPERATOR PROFILE")
    print("=" * 80)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Context: 512 tokens")
    print("Mode: fused INT4 / Tile8")
    print()

    original_fused = int4_runtime.try_fused_int4_linear
    original_dequantize = int4_runtime._dequantize_packed
    calls = {"fused": 0, "baseline": 0}

    def counted_fused(*args, **kwargs):
        result = original_fused(*args, **kwargs)
        if result is not None:
            calls["fused"] += 1
        return result

    def counted_dequantize(*args, **kwargs):
        calls["baseline"] += 1
        return original_dequantize(*args, **kwargs)

    int4_runtime.try_fused_int4_linear = counted_fused
    int4_runtime._dequantize_packed = counted_dequantize

    loader = None
    model = None
    generator = None

    try:
        loader, model, generator = bench.load_model()
        prompt = bench.build_context_prompts(generator, [512])[512]

        print("Model loaded. Performing one warmup...")
        generator._reset_model_cache()
        with torch.inference_mode():
            warm = generator._forward(prompt)
        sync_cuda()
        del warm

        calls["fused"] = 0
        calls["baseline"] = 0

        generator._reset_model_cache()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))

        print("Starting CUDA profiler...")
        print()

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            with torch.inference_mode():
                with record_function("HEL_TILE8_PREFILL_512"):
                    logits = generator._forward(prompt)
                    sync_cuda()
        del logits

        if calls["fused"] != 98 or calls["baseline"] != 0:
            raise RuntimeError(
                "Unexpected projection path: "
                f"fused={calls['fused']}, baseline={calls['baseline']}. "
                "Expected 98 fused and 0 baseline calls."
            )

        peak_allocated = (
            torch.cuda.max_memory_allocated(torch.device("cuda:0")) / (1024 ** 2)
        )
        peak_reserved = (
            torch.cuda.max_memory_reserved(torch.device("cuda:0")) / (1024 ** 2)
        )

        report_dir = ROOT / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        trace_path = report_dir / f"hel_tile8_trace_{stamp}.json"
        csv_path = report_dir / f"hel_tile8_operators_{stamp}.csv"

        prof.export_chrome_trace(str(trace_path))
        events = prof.key_averages()

        rows = []
        for event in events:
            rows.append({
                "operator": event.key,
                "calls": event.count,
                "self_cpu_ms": event.self_cpu_time_total / 1000.0,
                "cpu_total_ms": event.cpu_time_total / 1000.0,
                "self_cuda_ms": event.self_cuda_time_total / 1000.0,
                "cuda_total_ms": event.cuda_time_total / 1000.0,
            })
        rows.sort(key=lambda item: item["self_cuda_ms"], reverse=True)

        with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "operator",
                    "calls",
                    "self_cpu_ms",
                    "cpu_total_ms",
                    "self_cuda_ms",
                    "cuda_total_ms",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        print("=" * 80)
        print("TOP GPU OPERATORS")
        print("=" * 80)
        print(events.table(sort_by="self_cuda_time_total", row_limit=35))

        print("=" * 80)
        print("TOP CPU OPERATORS")
        print("=" * 80)
        print(events.table(sort_by="self_cpu_time_total", row_limit=25))

        print("=" * 80)
        print("PROFILE SUMMARY")
        print("=" * 80)
        print("Fused INT4 calls:", calls["fused"])
        print("Baseline calls:", calls["baseline"])
        print(f"Peak allocated VRAM: {peak_allocated:.1f} MB")
        print(f"Peak reserved VRAM:  {peak_reserved:.1f} MB")
        print("CSV:", csv_path)
        print("Chrome trace:", trace_path)
        print("PROFILING COMPLETED")
        return 0

    finally:
        int4_runtime.try_fused_int4_linear = original_fused
        int4_runtime._dequantize_packed = original_dequantize
        generator = None
        try:
            if model is not None:
                model.shutdown()
        finally:
            if loader is not None:
                loader.close()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
