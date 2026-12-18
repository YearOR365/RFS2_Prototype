from __future__ import annotations

import argparse
import csv
import gc
import os
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

# This script is copied to <project-root>\hel_int4_cuda_sm75.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Match the application's own loader, prompt formatter and adapter setup.
import chat as chat_app
import torch
from transformers import AutoConfig

from core.mistral.int4_runtime import RFS2Int4LayerLoader
import core.mistral.int4_runtime as int4_runtime
from core.mistral.mistral_model import RFS2MistralModel
from core.mistral.text_generator import RFS2TextGenerator
from core.mistral.lora import LoRAConfig
from core.mistral.hel_int4_cuda_backend import _load_cached_extension


DEFAULT_PROMPT = (
    "Объясни простыми словами, зачем языковой модели нужен KV-кэш "
    "и как он ускоряет генерацию текста."
)
REPORT_DIR = ROOT / "reports"


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize(torch.device("cuda:0"))


def build_prompt(generator: RFS2TextGenerator, prompt: str) -> torch.Tensor:
    history = [{"role": "user", "content": prompt}]
    formatted = chat_app.format_history(generator.tokenizer, history)
    encoded = generator.tokenizer(
        formatted,
        return_tensors="pt",
        add_special_tokens=False,
    )
    prompt_ids = encoded["input_ids"].to(generator.device)
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[-1] == 0:
        raise RuntimeError(f"Unexpected tokenized prompt shape: {tuple(prompt_ids.shape)}")
    return prompt_ids


def run_trial(
    generator: RFS2TextGenerator,
    prompt_ids: torch.Tensor,
    mode: str,
    token_count: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    seed: int,
    fused_counter: dict[str, int],
) -> dict:
    if mode not in {"baseline", "fused"}:
        raise ValueError(f"Unknown mode: {mode}")

    os.environ["RFS2_USE_FUSED_INT4"] = "1" if mode == "fused" else "0"
    fused_counter["calls"] = 0
    random.seed(seed)
    torch.manual_seed(seed)

    generator._reset_model_cache()
    sync_cuda()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))

    # Prefill: one full prompt pass, timed with CUDA synchronization.
    with torch.inference_mode():
        prefill_start = time.perf_counter()
        logits = generator._forward(prompt_ids)
        sync_cuda()
        prefill_seconds = time.perf_counter() - prefill_start

    generated_tokens: list[torch.Tensor] = []
    eos_id = generator.tokenizer.eos_token_id

    # Keep the output length identical in A/B. EOS is masked only in this
    # benchmark loop so an early stop cannot make one side do less work.
    generation_start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(token_count):
            if generated_tokens:
                history_ids = torch.cat([prompt_ids] + generated_tokens, dim=-1)
            else:
                history_ids = prompt_ids

            adjusted_logits = generator._apply_repetition_penalty(
                logits.clone(),
                history_ids,
                repetition_penalty,
            )
            if eos_id is not None:
                adjusted_logits[:, int(eos_id)] = float("-inf")

            next_token = generator._sample(
                adjusted_logits,
                temperature,
                top_p,
            )
            generated_tokens.append(next_token)

            # Match the production generator: process the newly sampled token
            # through the model and KV cache, including the final step.
            logits = generator._forward(next_token)

    sync_cuda()
    generation_seconds = time.perf_counter() - generation_start
    actual_tokens = len(generated_tokens)

    if actual_tokens != token_count:
        raise RuntimeError(
            f"{mode}: expected {token_count} generated tokens, got {actual_tokens}"
        )
    if mode == "baseline" and fused_counter["calls"] != 0:
        raise RuntimeError(
            f"Baseline unexpectedly invoked fused CUDA kernel "
            f"{fused_counter['calls']} times."
        )
    if mode == "fused" and fused_counter["calls"] == 0:
        raise RuntimeError(
            "Fused mode completed without a successful fused INT4 call. "
            "The runtime likely fell back; this is not a valid A/B result."
        )

    total_seconds = prefill_seconds + generation_seconds
    generation_tps = actual_tokens / max(generation_seconds, 1e-9)
    end_to_end_tps = actual_tokens / max(total_seconds, 1e-9)
    peak_gpu_mb = (
        torch.cuda.max_memory_allocated(torch.device("cuda:0")) / (1024 ** 2)
        if torch.cuda.is_available()
        else 0.0
    )

    return {
        "mode": mode,
        "prompt_tokens": int(prompt_ids.shape[-1]),
        "generated_tokens": actual_tokens,
        "prefill_seconds": prefill_seconds,
        "generation_seconds": generation_seconds,
        "total_seconds": total_seconds,
        "generation_tok_s": generation_tps,
        "end_to_end_tok_s": end_to_end_tps,
        "fused_linear_calls": fused_counter["calls"],
        "peak_gpu_mb": peak_gpu_mb,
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
    generator = None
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Controlled end-to-end A/B benchmark for HEL RFS2 INT4 generation."
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup-tokens", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()

    if args.tokens < 2:
        raise ValueError("--tokens must be >= 2.")
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1.")
    if args.warmup_tokens < 1:
        raise ValueError("--warmup-tokens must be >= 1.")
    if args.temperature < 0:
        raise ValueError("--temperature must be >= 0.")
    if args.temperature > 0 and not 0 < args.top_p <= 1:
        raise ValueError("--top-p must be in (0, 1] when sampling.")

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

    print("=" * 88)
    print("HEL — END-TO-END GENERATION A/B")
    print("=" * 88)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Prompt:", args.prompt)
    print("Fixed generated tokens:", args.tokens)
    print("Repeats per mode:", args.repeats)
    print("Temperature:", args.temperature, "(0 = greedy)")
    print("The RFS2 archive and LoRA adapter are loaded once and shared by A/B.")

    # Count successful fused operator returns at the exact runtime integration
    # point. This detects silent fallback and validates that A/B really differs.
    fused_counter = {"calls": 0}
    original_fused = int4_runtime.try_fused_int4_linear

    def counted_fused(*call_args, **call_kwargs):
        result = original_fused(*call_args, **call_kwargs)
        if result is not None:
            fused_counter["calls"] += 1
        return result

    int4_runtime.try_fused_int4_linear = counted_fused

    loader = None
    model = None
    generator = None
    try:
        os.environ["RFS2_USE_FUSED_INT4"] = "0"
        loader, model, generator = load_model()
        prompt_ids = build_prompt(generator, args.prompt)
        repetition_penalty = project_repetition_penalty()
        print("Prompt tokens:", int(prompt_ids.shape[-1]))
        print("Repetition penalty:", repetition_penalty)

        warmup_tokens = min(args.warmup_tokens, args.tokens)
        print(f"\nWarmup: {warmup_tokens} tokens per mode (excluded from results)")
        for mode in ("baseline", "fused"):
            warm = run_trial(
                generator,
                prompt_ids,
                mode,
                warmup_tokens,
                args.temperature,
                args.top_p,
                repetition_penalty,
                args.seed,
                fused_counter,
            )
            print(
                f"[WARMUP] {mode}: prefill={warm['prefill_seconds']:.2f}s, "
                f"decode={warm['generation_seconds']:.2f}s, "
                f"fused_calls={warm['fused_linear_calls']}"
            )

        rows = []
        print("\nMeasured trials (alternating order):")
        for repeat in range(1, args.repeats + 1):
            order = ("baseline", "fused") if repeat % 2 else ("fused", "baseline")
            for mode in order:
                row = run_trial(
                    generator,
                    prompt_ids,
                    mode,
                    args.tokens,
                    args.temperature,
                    args.top_p,
                    repetition_penalty,
                    args.seed,
                    fused_counter,
                )
                row["repeat"] = repeat
                rows.append(row)
                print(
                    f"[{mode.upper():8}] run={repeat} | "
                    f"prefill={row['prefill_seconds']:.3f}s | "
                    f"generation={row['generation_seconds']:.3f}s | "
                    f"decode={row['generation_tok_s']:.2f} tok/s | "
                    f"end-to-end={row['end_to_end_tok_s']:.2f} tok/s | "
                    f"fused_calls={row['fused_linear_calls']} | "
                    f"peakVRAM={row['peak_gpu_mb']:.0f} MB"
                )

        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report = REPORT_DIR / f"hel_int4_end_to_end_ab_{stamp}.csv"
        fields = [
            "mode", "repeat", "prompt_tokens", "generated_tokens",
            "prefill_seconds", "generation_seconds", "total_seconds",
            "generation_tok_s", "end_to_end_tok_s",
            "fused_linear_calls", "peak_gpu_mb",
        ]
        with report.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        print("\n" + "=" * 88)
        print("MEDIAN RESULTS")
        print("=" * 88)
        summaries = {}
        for mode in ("baseline", "fused"):
            subset = [row for row in rows if row["mode"] == mode]
            summary = {
                key: statistics.median(row[key] for row in subset)
                for key in (
                    "prefill_seconds", "generation_seconds", "total_seconds",
                    "generation_tok_s", "end_to_end_tok_s", "peak_gpu_mb",
                )
            }
            summaries[mode] = summary
            print(
                f"{mode:8} | prefill={summary['prefill_seconds']:.3f}s | "
                f"generation={summary['generation_seconds']:.3f}s | "
                f"total={summary['total_seconds']:.3f}s | "
                f"decode={summary['generation_tok_s']:.2f} tok/s | "
                f"end-to-end={summary['end_to_end_tok_s']:.2f} tok/s"
            )

        base = summaries["baseline"]
        fused = summaries["fused"]
        print("-" * 88)
        print(
            f"Prefill speedup:      {base['prefill_seconds'] / max(fused['prefill_seconds'], 1e-9):.2f}x"
        )
        print(
            f"Decode speedup:       {fused['generation_tok_s'] / max(base['generation_tok_s'], 1e-9):.2f}x"
        )
        print(
            f"End-to-end speedup:   {base['total_seconds'] / max(fused['total_seconds'], 1e-9):.2f}x"
        )
        print("CSV report:", report)
        print("Both modes generated the same fixed number of tokens.")
        print("=" * 88)
        return 0
    finally:
        os.environ["RFS2_USE_FUSED_INT4"] = "0"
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


def project_repetition_penalty() -> float:
    project = chat_app.load_config()
    generation_cfg = project.get("generation", {})
    return float(generation_cfg.get("repetition_penalty", 1.1))


if __name__ == "__main__":
    raise SystemExit(main())
