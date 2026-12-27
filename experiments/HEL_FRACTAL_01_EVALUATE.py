from __future__ import annotations

import argparse
import bisect
import copy
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2

LANGUAGES = ("ru", "en", "zh")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_test_documents(test_root: Path, language: str, minimum_bytes: int) -> tuple[list[bytes], list[dict[str, Any]]]:
    language_root = test_root / language
    if language_root.is_symlink() or not language_root.is_dir():
        raise FileNotFoundError(
            f"Missing independent test directory for {language}: {language_root}"
        )

    documents: list[bytes] = []
    manifest: list[dict[str, Any]] = []
    for path in sorted(language_root.rglob("*.txt")):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Test source must be a regular file: {path}")
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Test document is not valid UTF-8: {path}") from exc

        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        payload = text.encode("utf-8")
        if len(payload) < minimum_bytes:
            continue

        documents.append(payload)
        manifest.append(
            {
                "file": path.relative_to(test_root).as_posix(),
                "bytes": len(payload),
                "sha256": sha256_bytes(payload),
            }
        )

    if not documents:
        raise ValueError(
            f"No {language} test document has at least {minimum_bytes} UTF-8 bytes."
        )
    return documents, manifest


def sample_test_windows(
    documents: list[bytes],
    *,
    context_bytes: int,
    requested_windows: int,
    seed: int,
) -> torch.Tensor:
    # Each valid start produces one sequence of context_bytes + 1 bytes.
    valid_counts = [len(document) - context_bytes for document in documents]
    cumulative: list[int] = []
    running = 0
    for count in valid_counts:
        running += count
        cumulative.append(running)

    total = running
    if total <= 0:
        raise ValueError("The test documents contain no complete context/target windows.")

    take = min(total, requested_windows)
    selected = random.Random(seed).sample(range(total), take)
    rows: list[torch.Tensor] = []
    for global_start in selected:
        document_index = bisect.bisect_right(cumulative, global_start)
        previous_total = cumulative[document_index - 1] if document_index else 0
        local_start = global_start - previous_total
        payload = documents[document_index][
            local_start : local_start + context_bytes + 1
        ]
        rows.append(torch.tensor(list(payload), dtype=torch.uint8))

    return torch.stack(rows, dim=0)


@torch.inference_mode()
def evaluate_windows(
    model: torch.nn.Module,
    windows: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    scale_count = model.config.context_levels + 1
    loss_sums = [0.0] * scale_count
    correct_counts = [0] * scale_count
    target_counts = [0] * scale_count

    for offset in range(0, windows.shape[0], batch_size):
        batch = windows[offset : offset + batch_size].to(device=device)
        nodes = model.encode_bytes(batch[:, :-1])
        prototypes = model.symbol_prototypes(device)

        for scale in range(scale_count):
            span = 1 << scale
            targets = batch[:, span::span].to(dtype=torch.long)
            logits = model.score_nodes(nodes, prototypes)

            loss_sums[scale] += float(
                F.cross_entropy(
                    logits.reshape(-1, 256),
                    targets.reshape(-1),
                    reduction="sum",
                ).cpu()
            )
            predictions = logits.argmax(dim=-1)
            correct_counts[scale] += int(
                predictions.eq(targets).sum().cpu()
            )
            target_counts[scale] += int(targets.numel())

            if scale < model.config.context_levels:
                residual = model.context_node_residuals[scale].unsqueeze(0)
                nodes = model.composer(
                    nodes[:, 0::2, :],
                    nodes[:, 1::2, :],
                    level=model.config.bit_levels + scale,
                    node_residual=residual,
                )

    scale_metrics: dict[str, dict[str, float | int]] = {}
    losses: list[float] = []
    accuracies: list[float] = []
    for scale in range(scale_count):
        span = 1 << scale
        loss = loss_sums[scale] / max(1, target_counts[scale])
        accuracy = correct_counts[scale] / max(1, target_counts[scale])
        losses.append(loss)
        accuracies.append(accuracy)
        scale_metrics[f"span_{span}"] = {
            "cross_entropy_nats": loss,
            "byte_perplexity": math.exp(min(loss, 50.0)),
            "top1_accuracy": accuracy,
            "targets": target_counts[scale],
        }

    return {
        "multi_scale_mean_loss": sum(losses) / len(losses),
        "multi_scale_mean_top1_accuracy": sum(accuracies) / len(accuracies),
        "scales": scale_metrics,
    }


def architecture_diagnostics(model: torch.nn.Module) -> dict[str, Any]:
    composer = model.composer
    base = composer.base_rule.detach().float()
    base_norm = float(torch.linalg.vector_norm(base).cpu())
    level_rows: list[dict[str, float | int]] = []

    for level in range(model.config.total_levels):
        residual = composer.level_residual[level].detach().float()
        effective = base + residual
        residual_norm = float(torch.linalg.vector_norm(residual).cpu())
        similarity = float(
            F.cosine_similarity(
                base.reshape(1, -1), effective.reshape(1, -1), dim=-1
            ).cpu().item()
        )
        level_rows.append(
            {
                "level": level,
                "residual_norm": residual_norm,
                "residual_to_base_norm": residual_norm / max(base_norm, 1e-12),
                "effective_rule_cosine_to_base": similarity,
            }
        )

    bit_nodes = [
        float(torch.linalg.vector_norm(value.detach().float()).cpu())
        for value in model.bit_node_residuals
    ]
    context_nodes = [
        float(torch.linalg.vector_norm(value.detach().float()).cpu())
        for value in model.context_node_residuals
    ]

    return {
        "base_rule_norm": base_norm,
        "level_operator_residuals": level_rows,
        "bit_node_residual_norms": bit_nodes,
        "context_node_residual_norms": context_nodes,
        "interpretation_note": (
            "Parameter magnitudes and cosine similarities are structural diagnostics, "
            "not a formal fractal-dimension estimate or proof of functional importance."
        ),
    }


def apply_ablation(model: torch.nn.Module, name: str) -> None:
    with torch.no_grad():
        if name in ("no_scale_residuals", "no_all_residuals"):
            model.composer.level_residual.zero_()
        if name in ("no_bit_node_residuals", "no_all_residuals"):
            for parameter in model.bit_node_residuals:
                parameter.zero_()
        if name in ("no_context_node_residuals", "no_all_residuals"):
            for parameter in model.context_node_residuals:
                parameter.zero_()


def print_result(label: str, language: str, result: dict[str, Any]) -> None:
    print(
        f"{label:>24} | {language} | "
        f"mean_loss={result['multi_scale_mean_loss']:.4f} | "
        f"mean_top1={result['multi_scale_mean_top1_accuracy']:.4f}",
        flush=True,
    )
    scale_parts = []
    for span, values in result["scales"].items():
        scale_parts.append(
            f"{span} loss={values['cross_entropy_nats']:.3f}"
            f" acc={values['top1_accuracy']:.3f}"
        )
    print("    " + " | ".join(scale_parts), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained HEL Fractal RFS2 checkpoint on independent UTF-8 "
            "documents. This is model evaluation, not a software test suite."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--windows-per-language", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    if args.windows_per_language <= 0 or args.batch_size <= 0:
        raise ValueError("Window count and batch size must be positive.")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if args.checkpoint.is_symlink() or not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint is missing or unsafe: {args.checkpoint}")

    print(f"Loading checkpoint: {args.checkpoint}", flush=True)
    model, metadata, _ = load_fractal_rfs2(args.checkpoint, device=device)
    model.eval()
    training_state = metadata.get("training_state", {})
    print(
        f"HEL Fractal | step={training_state.get('step', 'unknown')} | "
        f"device={device} | parameters={model.parameter_count():,} | "
        f"context={model.config.context_bytes} bytes",
        flush=True,
    )

    test_root = args.test_dir.resolve(strict=True)
    if not test_root.is_dir():
        raise NotADirectoryError(test_root)

    windows_by_language: dict[str, torch.Tensor] = {}
    test_sources: dict[str, list[dict[str, Any]]] = {}
    for language_index, language in enumerate(LANGUAGES):
        documents, manifest = read_test_documents(
            test_root,
            language,
            model.config.context_bytes + 1,
        )
        windows = sample_test_windows(
            documents,
            context_bytes=model.config.context_bytes,
            requested_windows=args.windows_per_language,
            seed=args.seed + language_index,
        )
        windows_by_language[language] = windows
        test_sources[language] = manifest
        print(
            f"Test {language}: documents={len(documents)} | "
            f"available_windows={sum(len(item) - model.config.context_bytes for item in documents):,} | "
            f"sampled_windows={len(windows):,}",
            flush=True,
        )

    architecture = architecture_diagnostics(model)
    print("\n=== BASE CHECKPOINT ===", flush=True)
    baseline: dict[str, Any] = {}
    for language in LANGUAGES:
        result = evaluate_windows(
            model,
            windows_by_language[language],
            device=device,
            batch_size=args.batch_size,
        )
        baseline[language] = result
        print_result("baseline", language, result)

    ablation_results: dict[str, Any] = {}
    if args.ablate:
        original_state = {
            name: tensor.detach().clone()
            for name, tensor in model.state_dict().items()
        }
        variants = (
            "no_scale_residuals",
            "no_bit_node_residuals",
            "no_context_node_residuals",
            "no_all_residuals",
        )
        for variant in variants:
            model.load_state_dict(original_state, strict=True)
            apply_ablation(model, variant)
            per_language: dict[str, Any] = {}
            print(f"\n=== ABLATION: {variant} ===", flush=True)
            for language in LANGUAGES:
                result = evaluate_windows(
                    model,
                    windows_by_language[language],
                    device=device,
                    batch_size=args.batch_size,
                )
                per_language[language] = result
                result["delta_loss_vs_baseline"] = (
                    result["multi_scale_mean_loss"]
                    - baseline[language]["multi_scale_mean_loss"]
                )
                print_result(variant, language, result)
                print(
                    f"    delta_mean_loss={result['delta_loss_vs_baseline']:+.4f}",
                    flush=True,
                )
            ablation_results[variant] = per_language
        model.load_state_dict(original_state, strict=True)

    report = {
        "format": "HEL-FRACTAL-EVALUATION-v1",
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": training_state.get("step"),
        "checkpoint_best_validation_loss": training_state.get("best_validation_loss"),
        "model_config": model.config_dict(),
        "device": str(device),
        "seed": args.seed,
        "windows_per_language_requested": args.windows_per_language,
        "batch_size": args.batch_size,
        "test_sources": test_sources,
        "architecture_diagnostics": architecture,
        "baseline": baseline,
        "ablations": ablation_results,
        "limitations": [
            "The test documents must be independent of both training and validation sources.",
            "The multi-scale loss is not directly interchangeable with ordinary next-byte perplexity.",
            "Ablations are inference-time counterfactuals; they do not replace controlled retraining.",
            "This report does not measure reasoning, factual knowledge, or dialogue quality.",
        ],
    }

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved evaluation report: {args.report.resolve()}", flush=True)

    print("\nHEL Fractal evaluation finished.", flush=True)


if __name__ == "__main__":
    main()
