from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2
from experiments.HEL_FRACTAL_01_TRAIN import load_byte_streams, sample_windows

LANGUAGES = ("ru", "en", "zh")


def byte_label(value: int) -> str:
    if value == 32:
        return "0x20 SPACE"
    if 33 <= value <= 126:
        return f"0x{value:02X} {chr(value)!r}"
    if value == 10:
        return "0x0A LF"
    if value == 13:
        return "0x0D CR"
    if value == 9:
        return "0x09 TAB"
    return f"0x{value:02X}"


def top_histogram(histogram: torch.Tensor, count: int = 10) -> list[dict[str, Any]]:
    total = int(histogram.sum().item())
    values, indices = torch.topk(histogram, k=min(count, histogram.numel()))
    rows = []
    for value, index in zip(values.tolist(), indices.tolist()):
        rows.append(
            {
                "byte": int(index),
                "label": byte_label(int(index)),
                "count": int(value),
                "fraction": float(value / max(total, 1)),
            }
        )
    return rows


@torch.inference_mode()
def inspect_language(
    model: torch.nn.Module,
    stream: torch.Tensor,
    *,
    language: str,
    device: torch.device,
    windows_count: int,
    batch_size: int,
    seed: int,
    prompt_dir: Path | None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    window_batches: list[torch.Tensor] = []
    remaining = windows_count
    while remaining > 0:
        current_batch = min(batch_size, remaining)
        window_batches.append(
            sample_windows(
                stream,
                current_batch,
                model.config.context_bytes,
                device,
            )
        )
        remaining -= current_batch
    windows = torch.cat(window_batches, dim=0)
    # Reuse the exact sampled windows deterministically for every scale.
    scale_count = model.config.context_levels + 1
    loss_sums = [0.0] * scale_count
    correct_counts = [0] * scale_count
    target_counts = [0] * scale_count
    prediction_histograms = [torch.zeros(256, dtype=torch.int64) for _ in range(scale_count)]
    target_histograms = [torch.zeros(256, dtype=torch.int64) for _ in range(scale_count)]
    entropy_sums = [0.0] * scale_count
    top1_probability_sums = [0.0] * scale_count
    space_probability_sums = [0.0] * scale_count

    for offset in range(0, windows.shape[0], batch_size):
        batch = windows[offset : offset + batch_size].to(device=device)
        nodes = model.encode_bytes(batch[:, :-1])
        prototypes = model.symbol_prototypes(device)

        for scale in range(scale_count):
            span = 1 << scale
            targets = batch[:, span::span].to(dtype=torch.long)
            logits = model.score_nodes(nodes, prototypes).float()
            flat_logits = logits.reshape(-1, 256)
            flat_targets = targets.reshape(-1)

            loss_sums[scale] += float(
                F.cross_entropy(flat_logits, flat_targets, reduction="sum").cpu()
            )
            probabilities = torch.softmax(flat_logits, dim=-1)
            log_probabilities = torch.log_softmax(flat_logits, dim=-1)
            entropy_sums[scale] += float(
                (-(probabilities * log_probabilities).sum(dim=-1)).sum().cpu()
            )
            top_values, predictions = probabilities.max(dim=-1)
            correct_counts[scale] += int(predictions.eq(flat_targets).sum().cpu())
            top1_probability_sums[scale] += float(top_values.sum().cpu())
            space_probability_sums[scale] += float(probabilities[:, 32].sum().cpu())
            target_counts[scale] += int(flat_targets.numel())
            prediction_histograms[scale] += torch.bincount(
                predictions.detach().cpu(), minlength=256
            )
            target_histograms[scale] += torch.bincount(
                flat_targets.detach().cpu(), minlength=256
            )

            if scale < model.config.context_levels:
                residual = model.context_node_residuals[scale].unsqueeze(0)
                nodes = model.composer(
                    nodes[:, 0::2, :],
                    nodes[:, 1::2, :],
                    level=model.config.bit_levels + scale,
                    node_residual=residual,
                )

    scale_rows: dict[str, Any] = {}
    for scale in range(scale_count):
        span = 1 << scale
        count = max(1, target_counts[scale])
        loss = loss_sums[scale] / count
        accuracy = correct_counts[scale] / count
        baseline_accuracy = float(target_histograms[scale].max().item() / count)
        scale_rows[f"span_{span}"] = {
            "cross_entropy_nats": loss,
            "byte_perplexity": math.exp(min(loss, 50.0)),
            "top1_accuracy": accuracy,
            "most_frequent_target_baseline_accuracy": baseline_accuracy,
            "top1_minus_frequency_baseline": accuracy - baseline_accuracy,
            "mean_predictive_entropy_nats": entropy_sums[scale] / count,
            "mean_top1_probability": top1_probability_sums[scale] / count,
            "mean_probability_of_space_byte": space_probability_sums[scale] / count,
            "prediction_histogram_top10": top_histogram(prediction_histograms[scale]),
            "target_histogram_top10": top_histogram(target_histograms[scale]),
            "targets": target_counts[scale],
        }

    # Inspect exact next-byte distribution for sampled validation contexts.
    context_examples: list[dict[str, Any]] = []
    example_count = min(3, windows.shape[0])
    for index in range(example_count):
        context = windows[index : index + 1, :-1].to(device=device)
        logits = model.next_byte_logits(context)[0].float()
        probabilities = torch.softmax(logits, dim=-1)
        values, indices = torch.topk(probabilities, k=12)
        actual = int(windows[index, -1].item())
        context_examples.append(
            {
                "example": index,
                "actual_next_byte": actual,
                "actual_label": byte_label(actual),
                "top12": [
                    {
                        "byte": int(byte_id),
                        "label": byte_label(int(byte_id)),
                        "probability": float(probability),
                    }
                    for probability, byte_id in zip(values.cpu().tolist(), indices.cpu().tolist())
                ],
            }
        )

    prompt_examples: list[dict[str, Any]] = []
    if prompt_dir is not None:
        prompt_path = prompt_dir / f"{language}.txt"
        if prompt_path.is_file():
            prompt_text = prompt_path.read_text(encoding="utf-8-sig")
            prompt = prompt_text.encode("utf-8")
            context = prompt[-model.config.context_bytes:]
            if len(context) < model.config.context_bytes:
                context = (b" " * (model.config.context_bytes - len(context))) + context
            input_tensor = torch.tensor(
                list(context), dtype=torch.uint8, device=device
            ).unsqueeze(0)
            logits = model.next_byte_logits(input_tensor)[0].float()
            probabilities = torch.softmax(logits, dim=-1)
            values, indices = torch.topk(probabilities, k=20)
            prompt_examples.append(
                {
                    "prompt_file": str(prompt_path),
                    "prompt_utf8_bytes": len(prompt),
                    "top20": [
                        {
                            "byte": int(byte_id),
                            "label": byte_label(int(byte_id)),
                            "probability": float(probability),
                        }
                        for probability, byte_id in zip(values.cpu().tolist(), indices.cpu().tolist())
                    ],
                }
            )

    sampled_bytes = windows.reshape(-1).to(dtype=torch.long).cpu()
    byte_histogram = torch.bincount(sampled_bytes, minlength=256)
    high_bytes = int(byte_histogram[128:].sum().item())
    ascii_bytes = int(byte_histogram[:128].sum().item())

    return {
        "sampled_windows": int(windows.shape[0]),
        "sampled_context_and_target_bytes": int(sampled_bytes.numel()),
        "sampled_byte_distribution": {
            "space_fraction": float(byte_histogram[32].item() / max(1, sampled_bytes.numel())),
            "ascii_fraction": float(ascii_bytes / max(1, sampled_bytes.numel())),
            "high_byte_fraction": float(high_bytes / max(1, sampled_bytes.numel())),
            "top20": top_histogram(byte_histogram, 20),
        },
        "scales": scale_rows,
        "teacher_forced_full_context_examples": context_examples,
        "prompt_next_byte_distribution": prompt_examples,
    }


def prompt_logit_signature(
    model: torch.nn.Module,
    prompt_path: Path,
    *,
    device: torch.device,
) -> dict[str, Any]:
    prompt_text = prompt_path.read_text(encoding="utf-8-sig")
    prompt_bytes = prompt_text.encode("utf-8")
    context = prompt_bytes[-model.config.context_bytes:]
    if len(context) < model.config.context_bytes:
        context = (b" " * (model.config.context_bytes - len(context))) + context
    input_tensor = torch.tensor(
        list(context), dtype=torch.uint8, device=device
    ).unsqueeze(0)
    logits = model.next_byte_logits(input_tensor)[0].float()
    probabilities = torch.softmax(logits, dim=-1)
    values, indices = torch.topk(probabilities, k=20)
    logits_cpu = logits.detach().cpu().contiguous()
    return {
        "prompt_file": str(prompt_path),
        "prompt_utf8_bytes": len(prompt_bytes),
        "prompt_sha256": sha256_bytes(prompt_bytes),
        "context_tail_hex": context[-32:].hex(),
        "logits_min": float(logits_cpu.min().item()),
        "logits_max": float(logits_cpu.max().item()),
        "logits_std": float(logits_cpu.std(unbiased=False).item()),
        "argmax_byte": int(torch.argmax(logits).item()),
        "argmax_label": byte_label(int(torch.argmax(logits).item())),
        "top20": [
            {
                "byte": int(byte_id),
                "label": byte_label(int(byte_id)),
                "probability": float(probability),
            }
            for probability, byte_id in zip(values.cpu().tolist(), indices.cpu().tolist())
        ],
        "_logits_vector": logits_cpu.tolist(),
    }


def compare_prompt_signatures(prompt_rows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    names = list(prompt_rows)
    comparisons: list[dict[str, Any]] = []
    for left_index in range(len(names)):
        for right_index in range(left_index + 1, len(names)):
            left_name = names[left_index]
            right_name = names[right_index]
            left = torch.tensor(prompt_rows[left_name]["_logits_vector"], dtype=torch.float64)
            right = torch.tensor(prompt_rows[right_name]["_logits_vector"], dtype=torch.float64)
            difference = left - right
            cosine = F.cosine_similarity(left.unsqueeze(0), right.unsqueeze(0), dim=-1).item()
            comparisons.append(
                {
                    "left": left_name,
                    "right": right_name,
                    "same_prompt_bytes": (
                        prompt_rows[left_name]["prompt_sha256"]
                        == prompt_rows[right_name]["prompt_sha256"]
                    ),
                    "max_abs_logit_difference": float(difference.abs().max().item()),
                    "mean_abs_logit_difference": float(difference.abs().mean().item()),
                    "logit_cosine_similarity": float(cosine),
                    "identical_logits": bool(torch.equal(left, right)),
                }
            )
    return comparisons

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect HEL Fractal on the existing validation byte streams. "
            "This is an evaluation diagnostic, not a software test suite."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation",), default="validation")
    parser.add_argument("--windows-per-language", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--gpu-data-limit-mb", type=int, default=512)
    parser.add_argument("--prompt-dir", type=Path)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    if args.windows_per_language <= 0 or args.batch_size <= 0:
        raise ValueError("Window count and batch size must be positive.")
    if args.gpu_data_limit_mb <= 0:
        raise ValueError("GPU data limit must be positive.")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model, metadata, _ = load_fractal_rfs2(args.checkpoint, device=device)
    model.eval()
    training_state = metadata.get("training_state", {})
    print(
        f"HEL Fractal | checkpoint_step={training_state.get('step', 'unknown')} "
        f"| device={device} | parameters={model.parameter_count():,}",
        flush=True,
    )

    streams, dataset_sha, total_bytes = load_byte_streams(
        args.data_dir,
        args.split,
        device,
        args.gpu_data_limit_mb * 1024 * 1024,
        expected_metadata_sha256=training_state.get("dataset_metadata_sha256"),
    )
    print(
        f"Validation manifest SHA-256={dataset_sha} | total_bytes={total_bytes:,}",
        flush=True,
    )

    results: dict[str, Any] = {}
    prompt_signatures: dict[str, dict[str, Any]] = {}
    for index, language in enumerate(LANGUAGES):
        print(f"\n=== VALIDATION DIAGNOSTIC: {language} ===", flush=True)
        result = inspect_language(
            model,
            streams[language],
            language=language,
            device=device,
            windows_count=args.windows_per_language,
            batch_size=args.batch_size,
            seed=args.seed + index,
            prompt_dir=None,
        )
        results[language] = result

        for scale_name, values in result["scales"].items():
            print(
                f"{scale_name:>9} | loss={values['cross_entropy_nats']:.4f} "
                f"| ppl={values['byte_perplexity']:.2f} "
                f"| top1={values['top1_accuracy']:.4f} "
                f"| freq_baseline={values['most_frequent_target_baseline_accuracy']:.4f} "
                f"| entropy={values['mean_predictive_entropy_nats']:.4f} "
                f"| P(space)={values['mean_probability_of_space_byte']:.4f}",
                flush=True,
            )

        final_scale = result["scales"][f"span_{model.config.context_bytes}"]
        print("Final-scale predicted bytes:", flush=True)
        for row in final_scale["prediction_histogram_top10"]:
            print(
                f"  {row['label']:<14} count={row['count']:<7} "
                f"fraction={row['fraction']:.4f}",
                flush=True,
            )

    if args.prompt_dir is not None:
        print("\n=== PROMPT CONTEXT SENSITIVITY ===", flush=True)
        for language in LANGUAGES:
            prompt_path = args.prompt_dir / f"{language}.txt"
            if prompt_path.is_file():
                row = prompt_logit_signature(model, prompt_path, device=device)
                prompt_signatures[language] = row
                print(
                    f"{language}: bytes={row['prompt_utf8_bytes']} "
                    f"sha256={row['prompt_sha256']} "
                    f"context_tail_hex={row['context_tail_hex']} "
                    f"argmax={row['argmax_label']} "
                    f"logit_std={row['logits_std']:.6f}",
                    flush=True,
                )
                for item in row["top20"][:12]:
                    print(
                        f"  {item['label']:<14} p={item['probability']:.5f}",
                        flush=True,
                    )
        prompt_comparisons = compare_prompt_signatures(prompt_signatures)
        print("\nPrompt-to-prompt logit comparisons:", flush=True)
        for row in prompt_comparisons:
            print(
                f"  {row['left']} vs {row['right']} | "
                f"same_prompt_bytes={row['same_prompt_bytes']} | "
                f"identical_logits={row['identical_logits']} | "
                f"max_abs_diff={row['max_abs_logit_difference']:.8f} | "
                f"mean_abs_diff={row['mean_abs_logit_difference']:.8f} | "
                f"cosine={row['logit_cosine_similarity']:.8f}",
                flush=True,
            )
    else:
        prompt_comparisons = []

    report = {
        "format": "HEL-FRACTAL-VALIDATION-DIAGNOSTIC-v1",
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": training_state.get("step"),
        "validation_manifest_sha256": dataset_sha,
        "split": args.split,
        "device": str(device),
        "seed": args.seed,
        "results": results,
        "prompt_signatures": {
            language: {key: value for key, value in row.items() if key != "_logits_vector"}
            for language, row in prompt_signatures.items()
        },
        "prompt_pairwise_comparisons": prompt_comparisons,
        "note": (
            "This reuses the already observed validation split; it is not an independent "
            "test-set result. The frequency baseline is computed from each sampled "
            "scale's target bytes."
        ),
    }

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved diagnostic report: {args.report.resolve()}", flush=True)

    print("\nValidation diagnostic finished.", flush=True)


if __name__ == "__main__":
    main()
