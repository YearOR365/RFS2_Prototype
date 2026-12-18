from __future__ import annotations

import argparse
import csv
import gc
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

# This script is copied to <project-root>\hel_int4_cuda_sm75.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chat as chat_app
import torch
import torch.nn.functional as F
from transformers import AutoConfig

from core.mistral.int4_runtime import RFS2Int4LayerLoader
import core.mistral.int4_runtime as int4_runtime
import core.mistral.hel_int4_cuda_backend as hel_int4_backend
from core.mistral.mistral_model import RFS2MistralModel
from core.mistral.text_generator import RFS2TextGenerator
from core.mistral.lora import LoRAConfig
from core.mistral.hel_int4_cuda_backend import _load_cached_extension


REPORT_DIR = ROOT / "reports"


def sync_cuda() -> None:
    torch.cuda.synchronize(torch.device("cuda:0"))


def build_context_prompts(
    generator: RFS2TextGenerator,
    lengths: list[int],
) -> dict[int, torch.Tensor]:
    """Create exact-length nested prefixes from one consistently formatted chat prompt."""
    max_length = max(lengths)
    content_unit = (
        "Prefill context scaling benchmark. "
        "The same fixed token prefix is used at every context length. "
    )
    repeat_count = max(64, max_length // 4)

    while True:
        content = content_unit * repeat_count
        formatted = chat_app.format_history(
            generator.tokenizer,
            [{"role": "user", "content": content}],
        )
        encoded = generator.tokenizer(
            formatted,
            return_tensors="pt",
            add_special_tokens=False,
        )
        all_ids = encoded["input_ids"]
        if all_ids.ndim != 2 or all_ids.shape[0] != 1:
            raise RuntimeError(
                f"Unexpected tokenized prompt shape: {tuple(all_ids.shape)}"
            )
        if int(all_ids.shape[-1]) >= max_length:
            break
        repeat_count *= 2

    # Truncation is intentional: this benchmark measures prefill only, so no
    # assistant-generation suffix is required. Every context is a prefix of
    # exactly the same token sequence, which makes A/B scaling comparable.
    return {
        length: all_ids[:, :length].contiguous().to(generator.device)
        for length in lengths
    }


def run_prefill_trial(
    generator: RFS2TextGenerator,
    prompt_ids: torch.Tensor,
    mode: str,
    dispatch_mode: str,
    call_counter: dict[str, int],
) -> dict:
    if mode not in {"baseline", "fused"}:
        raise ValueError(f"Unknown mode: {mode}")

    os.environ["RFS2_USE_FUSED_INT4"] = "1" if mode == "fused" else "0"
    os.environ["RFS2_INT4_DISPATCH"] = dispatch_mode
    call_counter["fused_calls"] = 0
    call_counter["baseline_calls"] = 0

    generator._reset_model_cache()
    gc.collect()
    torch.cuda.empty_cache()
    sync_cuda()
    torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))

    with torch.inference_mode():
        start = time.perf_counter()
        logits = generator._forward(prompt_ids)
        sync_cuda()
        elapsed = time.perf_counter() - start
        logits_cpu = logits.detach().float().cpu()

    fused_calls = call_counter["fused_calls"]
    baseline_calls = call_counter["baseline_calls"]
    if mode == "baseline":
        if fused_calls != 0 or baseline_calls != 98:
            raise RuntimeError(
                "Baseline control must run the original dequantize path for all "
                f"98 projections; fused={fused_calls}, baseline={baseline_calls}."
            )
    elif dispatch_mode == "fused":
        if fused_calls != 98 or baseline_calls != 0:
            raise RuntimeError(
                "Fused control must invoke all 98 fused projections; "
                f"fused={fused_calls}, baseline={baseline_calls}."
            )
    elif fused_calls + baseline_calls != 98:
        raise RuntimeError(
            "Adaptive prefill must account for all 98 projections; "
            f"fused={fused_calls}, baseline={baseline_calls}."
        )
    if mode == "fused" and dispatch_mode == "auto" and hel_int4_backend._PROFILE is None:
        raise RuntimeError(
            "Adaptive mode did not load a compatible calibration profile. "
            "Check reports/hel_int4_dispatch_profile_sm75.json and its GPU/build metadata."
        )

    peak_gpu_mb = (
        torch.cuda.max_memory_allocated(torch.device("cuda:0")) / (1024 ** 2)
    )
    del logits
    return {
        "prefill_seconds": elapsed,
        "fused_linear_calls": fused_calls,
        "baseline_linear_calls": baseline_calls,
        "peak_gpu_mb": peak_gpu_mb,
        "logits": logits_cpu,
    }


def load_model():
    project = chat_app.load_config()
    model_cfg = project["model"]
    paths_cfg = project.get("paths", {})
    training_cfg = project.get("training", {})

    model_dir = chat_app.resolve_path(model_cfg["huggingface_directory"])
    archive_value = (
        model_cfg.get("rfs2_int4_archive")
        or paths_cfg.get("rfs2_int4_archive")
        or chat_app.DEFAULT_INT4_ARCHIVE
    )
    archive_path = chat_app.resolve_path(archive_value)
    adapter_path = chat_app.resolve_path(
        paths_cfg.get("adapter_checkpoint", chat_app.DEFAULT_ADAPTER)
    )

    for path, label in (
        (model_dir, "HF model/tokenizer directory"),
        (archive_path, "RFS2 INT4 archive"),
        (adapter_path, "SFT adapter"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    hf_config = AutoConfig.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=False,
    )
    loader = RFS2Int4LayerLoader(archive_path=archive_path)
    model = None
    try:
        if loader.num_layers != hf_config.num_hidden_layers:
            raise RuntimeError(
                f"Layer count mismatch: archive={loader.num_layers}, "
                f"config={hf_config.num_hidden_layers}"
            )

        model = RFS2MistralModel(
            config=hf_config,
            loader=loader,
            device="cuda",
            dtype=torch.bfloat16,
        )
        model.load()

        lora_config = LoRAConfig(
            rank=int(training_cfg.get("rank", 8)),
            alpha=int(training_cfg.get("alpha", 16)),
            dropout=float(training_cfg.get("dropout", 0.05)),
        )
        model.enable_lora_inference(config=lora_config, reserve_mb=512)
        chat_app.load_adapter(model, adapter_path)
        model.eval()

        generator = RFS2TextGenerator(
            model=model,
            model_dir=str(model_dir),
            device="cpu",
        )
        return loader, model, generator
    except Exception:
        if model is not None:
            try:
                model.shutdown()
            except Exception:
                pass
        loader.close()
        raise


def compare_logits(baseline: torch.Tensor, fused: torch.Tensor) -> dict:
    if baseline.shape != fused.shape:
        raise RuntimeError(
            f"Logit shape mismatch: baseline={tuple(baseline.shape)}, "
            f"fused={tuple(fused.shape)}"
        )
    diff = fused - baseline
    max_abs = float(diff.abs().max().item())
    rmse = float(torch.sqrt(torch.mean(diff.square())).item())
    ref_rms = float(torch.sqrt(torch.mean(baseline.square())).item())
    relative_rmse = rmse / max(ref_rms, 1e-8)
    cosine = float(
        F.cosine_similarity(
            fused.reshape(1, -1),
            baseline.reshape(1, -1),
            dim=1,
        ).item()
    )
    if not torch.isfinite(fused).all():
        raise RuntimeError("Fused prefill produced NaN/Inf logits.")
    if cosine < 0.999 or relative_rmse > 0.02:
        raise RuntimeError(
            "Full-model prefill logits parity failed: "
            f"cosine={cosine:.8f}, relative_rmse={relative_rmse:.6g}"
        )
    return {
        "max_abs": max_abs,
        "rmse": rmse,
        "relative_rmse": relative_rmse,
        "cosine": cosine,
    }


def save_report(rows: list[dict], stamp: str) -> Path | None:
    if not rows:
        return None
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = REPORT_DIR / f"hel_int4_prefill_context_sweep_{stamp}.csv"
    fields = [
        "prompt_tokens",
        "repeat",
        "mode",
        "dispatch_mode",
        "prefill_seconds",
        "prefill_tokens_per_second",
        "fused_linear_calls",
        "baseline_linear_calls",
        "peak_gpu_mb",
        "max_abs",
        "rmse",
        "relative_rmse",
        "cosine",
    ]
    with report.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Same-process baseline/fused prefill-only context scaling benchmark "
            "for the HEL RFS2 INT4 runtime."
        )
    )
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[128, 256, 512, 1024],
        help="Exact prompt token lengths (default: 128 256 512 1024).",
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--dispatch",
        choices=("fused", "auto"),
        default="fused",
        help="Fused-only control or profile-driven adaptive dispatch.",
    )
    args = parser.parse_args()

    lengths = sorted(set(args.lengths))
    if not lengths or any(length < 16 for length in lengths):
        raise ValueError("Every prompt length must be >= 16 tokens.")
    if args.repeats < 1 or args.warmup < 0:
        raise ValueError("--repeats must be >=1 and --warmup must be >=0.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this benchmark requires the GTX 1650.")
    if torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError(
            f"Expected SM75, got {torch.cuda.get_device_capability(0)}."
        )
    if getattr(int4_runtime, "try_fused_int4_linear", None) is None:
        raise RuntimeError(
            "Fused runtime integration is not installed in core/mistral/int4_runtime.py."
        )
    if _load_cached_extension() is None:
        raise RuntimeError(
            "Compiled fused extension not found. Rebuild it before running this test."
        )

    print("=" * 92)
    print("HEL — PREFILL CONTEXT SCALING A/B / ADAPTIVE DISPATCH")
    print("=" * 92)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Context lengths:", lengths)
    print("Measured repeats per mode/context:", args.repeats)
    print("Warmups per mode/context:", args.warmup)
    print("Mode: prefill only; no token generation and no dialogue-quality test.")
    print("Adaptive candidate:", args.dispatch)
    print("The model, RFS2 archive and LoRA adapter are loaded once and shared by A/B.")
    if args.dispatch == "auto":
        os.environ["RFS2_INT4_DISPATCH_LOG"] = "1"

    call_counter = {"fused_calls": 0, "baseline_calls": 0}
    original_fused = int4_runtime.try_fused_int4_linear
    original_dequantize = int4_runtime._dequantize_packed

    def counted_fused(*call_args, **call_kwargs):
        result = original_fused(*call_args, **call_kwargs)
        if result is not None:
            call_counter["fused_calls"] += 1
        return result

    def counted_dequantize(*call_args, **call_kwargs):
        result = original_dequantize(*call_args, **call_kwargs)
        call_counter["baseline_calls"] += 1
        return result

    int4_runtime.try_fused_int4_linear = counted_fused
    int4_runtime._dequantize_packed = counted_dequantize

    loader = None
    model = None
    generator = None
    rows: list[dict] = []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        os.environ["RFS2_USE_FUSED_INT4"] = "0"
        os.environ["RFS2_INT4_DISPATCH"] = "fused"
        loader, model, generator = load_model()
        prompts = build_context_prompts(generator, lengths)
        print("Exact input token counts:", {
            length: int(ids.shape[-1]) for length, ids in prompts.items()
        })

        for length in lengths:
            prompt_ids = prompts[length]
            print("\n" + "-" * 92)
            print(f"CONTEXT: {length} TOKENS")
            print("-" * 92)

            for mode in ("baseline", "fused"):
                for warm_index in range(1, args.warmup + 1):
                    warm = run_prefill_trial(
                        generator, prompt_ids, mode, args.dispatch, call_counter
                    )
                    print(
                        f"[WARMUP] {mode:8} {warm_index}/{args.warmup} | "
                        f"{warm['prefill_seconds']:.3f}s | "
                        f"fused_calls={warm['fused_linear_calls']} | "
                        f"baseline_calls={warm['baseline_linear_calls']}"
                    )
                    del warm
                    gc.collect()

            measured: dict[str, list[dict]] = {"baseline": [], "fused": []}
            for repeat in range(1, args.repeats + 1):
                order = (
                    ("baseline", "fused")
                    if repeat % 2
                    else ("fused", "baseline")
                )
                pair: dict[str, dict] = {}
                for mode in order:
                    result = run_prefill_trial(
                        generator, prompt_ids, mode, args.dispatch, call_counter
                    )
                    pair[mode] = result
                    measured[mode].append(result)
                    print(
                        f"[{mode.upper():8}] run={repeat} | "
                        f"prefill={result['prefill_seconds']:.3f}s | "
                        f"rate={length / max(result['prefill_seconds'], 1e-9):.1f} tok/s | "
                        f"fused_calls={result['fused_linear_calls']} | "
                        f"baseline_calls={result['baseline_linear_calls']} | "
                        f"peakVRAM={result['peak_gpu_mb']:.0f} MB"
                    )

                parity = compare_logits(
                    pair["baseline"]["logits"],
                    pair["fused"]["logits"],
                )
                print(
                    f"[LOGITS PASS] cosine={parity['cosine']:.9f} | "
                    f"relative_RMSE={parity['relative_rmse']:.6g} | "
                    f"max_abs={parity['max_abs']:.6g}"
                )
                for mode in ("baseline", "fused"):
                    result = pair[mode]
                    rows.append({
                        "prompt_tokens": length,
                        "repeat": repeat,
                        "mode": mode,
                        "dispatch_mode": args.dispatch,
                        "prefill_seconds": result["prefill_seconds"],
                        "prefill_tokens_per_second": (
                            length / max(result["prefill_seconds"], 1e-9)
                        ),
                        "fused_linear_calls": result["fused_linear_calls"],
                        "baseline_linear_calls": result["baseline_linear_calls"],
                        "peak_gpu_mb": result["peak_gpu_mb"],
                        **parity,
                    })
                del pair
                gc.collect()

            base_median = statistics.median(
                item["prefill_seconds"] for item in measured["baseline"]
            )
            fused_median = statistics.median(
                item["prefill_seconds"] for item in measured["fused"]
            )
            speedup = base_median / max(fused_median, 1e-9)
            print(
                f"[MEDIAN] {length:4d} tokens | "
                f"baseline={base_median:.3f}s | fused={fused_median:.3f}s | "
                f"speedup={speedup:.2f}x | "
                f"fused_rate={length / max(fused_median, 1e-9):.1f} tok/s"
            )
            del prompt_ids
            gc.collect()

        report = save_report(rows, stamp)
        print("\n" + "=" * 92)
        print("PREFILL CONTEXT SCALING SUMMARY")
        print("=" * 92)
        print("tokens | baseline_s | candidate_s | speedup | candidate_tok_s | path mix")
        for length in lengths:
            subset = [row for row in rows if row["prompt_tokens"] == length]
            baseline = statistics.median(
                row["prefill_seconds"] for row in subset
                if row["mode"] == "baseline"
            )
            fused = statistics.median(
                row["prefill_seconds"] for row in subset
                if row["mode"] == "fused"
            )
            fused_calls = round(statistics.median(
                row["fused_linear_calls"] for row in subset if row["mode"] == "fused"
            ))
            baseline_calls = round(statistics.median(
                row["baseline_linear_calls"] for row in subset if row["mode"] == "fused"
            ))
            print(
                f"{length:6d} | {baseline:10.3f} | {fused:11.3f} | "
                f"{baseline / max(fused, 1e-9):6.2f}x | "
                f"{length / max(fused, 1e-9):14.1f} | "
                f"fused={fused_calls}, gemm={baseline_calls}"
            )
        print("CSV report:", report)
        print("Each candidate prefill must account for exactly 98 projections across fused and baseline paths.")
        print("Feature flag is restored to disabled before exit.")
        print("=" * 92)
        return 0
    except Exception:
        report = save_report(rows, stamp)
        if report is not None:
            print("Partial CSV report:", report)
        raise
    finally:
        os.environ["RFS2_USE_FUSED_INT4"] = "0"
        os.environ["RFS2_INT4_DISPATCH"] = "fused"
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
