from __future__ import annotations

import csv
import gc
import os
import statistics
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"

os.environ["RFS2_USE_FUSED_INT4"] = "1"
os.environ["RFS2_INT4_DISPATCH"] = "fused"

import torch
import torch.nn.functional as F

from hel_int4_cuda_sm75 import benchmark_hel_int4_prefill_context_sweep as bench
import core.mistral.int4_runtime as int4_runtime
from core.mistral.hel_int4_cuda_backend import _load_cached_extension


def sync_cuda() -> None:
    torch.cuda.synchronize(torch.device("cuda:0"))


def compare_logits(full: torch.Tensor, last: torch.Tensor) -> dict:
    if full.shape != last.shape:
        raise RuntimeError(
            f"Last-logit shape mismatch: full={tuple(full.shape)}, "
            f"last={tuple(last.shape)}"
        )
    diff = last - full
    max_abs = float(diff.abs().max().item())
    rmse = float(torch.sqrt(torch.mean(diff.square())).item())
    ref_rms = float(torch.sqrt(torch.mean(full.square())).item())
    relative_rmse = rmse / max(ref_rms, 1e-8)
    cosine = float(
        F.cosine_similarity(full.reshape(1, -1), last.reshape(1, -1), dim=1).item()
    )
    if not torch.isfinite(last).all():
        raise RuntimeError("Last-token LM head produced NaN/Inf logits.")
    if cosine < 0.99999 or relative_rmse > 0.001:
        raise RuntimeError(
            "Last-token LM head parity failed: "
            f"cosine={cosine:.9f}, relative_rmse={relative_rmse:.6g}, "
            f"max_abs={max_abs:.6g}"
        )
    return {
        "max_abs": max_abs,
        "rmse": rmse,
        "relative_rmse": relative_rmse,
        "cosine": cosine,
    }


def run_trial(
    generator,
    prompt_ids: torch.Tensor,
    last_token_only: bool,
    fused_counter: dict[str, int],
) -> dict:
    mode = "last_token_only" if last_token_only else "full_logits"
    fused_counter["calls"] = 0

    generator._reset_model_cache()
    gc.collect()
    torch.cuda.empty_cache()
    sync_cuda()
    torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))

    with torch.inference_mode():
        start = time.perf_counter()
        outputs = generator.model(
            prompt_ids,
            use_cache=True,
            last_token_only=last_token_only,
        )
        sync_cuda()
        elapsed = time.perf_counter() - start

        if outputs.ndim != 3:
            raise RuntimeError(
                f"{mode}: expected [batch, sequence, vocab], got {tuple(outputs.shape)}"
            )
        expected_seq = 1 if last_token_only else int(prompt_ids.shape[-1])
        if outputs.shape[1] != expected_seq:
            raise RuntimeError(
                f"{mode}: expected sequence dimension {expected_seq}, "
                f"got {outputs.shape[1]}"
            )

        final_logits = outputs[:, -1, :].detach().float().cpu()

    if fused_counter["calls"] != 98:
        raise RuntimeError(
            f"{mode}: expected 98 successful Tile8 calls, got {fused_counter['calls']}"
        )

    return {
        "mode": mode,
        "seconds": elapsed,
        "tokens_per_second": int(prompt_ids.shape[-1]) / max(elapsed, 1e-9),
        "fused_calls": fused_counter["calls"],
        "peak_gpu_mb": (
            torch.cuda.max_memory_allocated(torch.device("cuda:0")) / (1024 ** 2)
        ),
        "logits": final_logits,
        "output_sequence": int(outputs.shape[1]),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Full-model A/B for computing all lm_head rows vs only the final row."
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    lengths = sorted(set(args.lengths))
    if not lengths or any(x < 16 for x in lengths):
        raise ValueError("Every context length must be >= 16.")
    if args.repeats < 1 or args.warmup < 0:
        raise ValueError("Invalid repeats/warmup.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")
    if torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError("This benchmark requires SM75 / GTX 1650.")
    if _load_cached_extension() is None:
        raise RuntimeError("Cached fused INT4 extension is unavailable.")

    if not hasattr(int4_runtime, "try_fused_int4_linear"):
        raise RuntimeError("Fused INT4 runtime integration is unavailable.")

    print("=" * 96)
    print("HEL — LM_HEAD FULL-LOGITS vs LAST-TOKEN A/B")
    print("=" * 96)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Contexts:", lengths)
    print("Repeats:", args.repeats)
    print("Warmups:", args.warmup)
    print("Tile8 remains enabled in both modes.")
    print("Only the output-head row count changes.")
    print("No generation or dialogue-quality test.")
    print()

    original_fused = int4_runtime.try_fused_int4_linear
    fused_counter = {"calls": 0}

    def counted_fused(*call_args, **call_kwargs):
        result = original_fused(*call_args, **call_kwargs)
        if result is not None:
            fused_counter["calls"] += 1
        return result

    int4_runtime.try_fused_int4_linear = counted_fused

    loader = model = generator = None
    rows: list[dict] = []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        loader, model, generator = bench.load_model()
        prompts = bench.build_context_prompts(generator, lengths)

        for length in lengths:
            prompt = prompts[length]
            print("\n" + "-" * 96)
            print(f"CONTEXT: {length} TOKENS")
            print("-" * 96)

            for mode in (False, True):
                for index in range(1, args.warmup + 1):
                    warm = run_trial(generator, prompt, mode, fused_counter)
                    print(
                        f"[WARMUP] {warm['mode']:15} {index}/{args.warmup} | "
                        f"{warm['seconds']:.3f}s | "
                        f"output_seq={warm['output_sequence']} | "
                        f"Tile8 calls={warm['fused_calls']}"
                    )
                    del warm
                    gc.collect()

            measured = {"full_logits": [], "last_token_only": []}

            for repeat in range(1, args.repeats + 1):
                order = (
                    (False, True) if repeat % 2 else (True, False)
                )
                pair: dict[str, dict] = {}

                for last_only in order:
                    result = run_trial(generator, prompt, last_only, fused_counter)
                    pair[result["mode"]] = result
                    measured[result["mode"]].append(result)
                    print(
                        f"[{result['mode'].upper():15}] run={repeat} | "
                        f"time={result['seconds']:.3f}s | "
                        f"rate={result['tokens_per_second']:.1f} tok/s | "
                        f"output_seq={result['output_sequence']} | "
                        f"peakVRAM={result['peak_gpu_mb']:.0f} MB | "
                        f"Tile8 calls={result['fused_calls']}"
                    )

                parity = compare_logits(
                    pair["full_logits"]["logits"],
                    pair["last_token_only"]["logits"],
                )
                print(
                    f"[LAST LOGITS PASS] cosine={parity['cosine']:.9f} | "
                    f"relative_RMSE={parity['relative_rmse']:.6g} | "
                    f"max_abs={parity['max_abs']:.6g}"
                )

                for mode_name in ("full_logits", "last_token_only"):
                    result = pair[mode_name]
                    rows.append({
                        "prompt_tokens": length,
                        "repeat": repeat,
                        "mode": mode_name,
                        "prefill_seconds": result["seconds"],
                        "prefill_tokens_per_second": result["tokens_per_second"],
                        "output_sequence": result["output_sequence"],
                        "fused_linear_calls": result["fused_calls"],
                        "peak_gpu_mb": result["peak_gpu_mb"],
                        **parity,
                    })
                del pair
                gc.collect()

            full_median = statistics.median(
                item["seconds"] for item in measured["full_logits"]
            )
            last_median = statistics.median(
                item["seconds"] for item in measured["last_token_only"]
            )
            print(
                f"[MEDIAN] {length:4d} tokens | full={full_median:.3f}s | "
                f"last-only={last_median:.3f}s | "
                f"speedup={full_median / max(last_median, 1e-9):.2f}x | "
                f"saved={full_median - last_median:.3f}s"
            )

        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        report = REPORT_DIR / f"hel_lm_head_last_token_ab_{stamp}.csv"
        fields = [
            "prompt_tokens", "repeat", "mode", "prefill_seconds",
            "prefill_tokens_per_second", "output_sequence",
            "fused_linear_calls", "peak_gpu_mb",
            "max_abs", "rmse", "relative_rmse", "cosine",
        ]
        with report.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        print("\n" + "=" * 96)
        print("LM_HEAD LAST-TOKEN SUMMARY")
        print("=" * 96)
        print("tokens | full_logits_s | last_only_s | speedup | saved_s | parity")
        for length in lengths:
            subset = [row for row in rows if row["prompt_tokens"] == length]
            full = statistics.median(
                row["prefill_seconds"] for row in subset if row["mode"] == "full_logits"
            )
            last = statistics.median(
                row["prefill_seconds"] for row in subset if row["mode"] == "last_token_only"
            )
            parity_cos = min(row["cosine"] for row in subset)
            parity_rmse = max(row["relative_rmse"] for row in subset)
            print(
                f"{length:6d} | {full:13.3f} | {last:11.3f} | "
                f"{full / max(last, 1e-9):6.2f}x | {full-last:7.3f} | "
                f"cos={parity_cos:.9f}, relRMSE={parity_rmse:.6g}"
            )
        print("CSV report:", report)
        print("Every trial used exactly 98 successful Tile8 projection calls.")
        print("LM_HEAD A/B COMPLETED")
        print("=" * 96)
        return 0

    finally:
        int4_runtime.try_fused_int4_linear = original_fused
        generator = None
        gc.collect()
        try:
            if model is not None:
                model.shutdown()
        finally:
            if loader is not None:
                loader.close()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
