from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from rfs2.tprq import encode_hel_state_dict, encode_tree_predictive


def _hierarchical_levels(
    *,
    width: int,
    leaf_rows: int,
    seed: int,
    noise_std: float,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    top_down = [rng.normal(0.0, 0.25, size=(1, width)).astype(np.float32)]
    while top_down[-1].shape[0] < leaf_rows:
        parent = top_down[-1]
        left_slope = rng.uniform(0.65, 1.05, size=(1, width)).astype(np.float32)
        right_slope = rng.uniform(-0.15, 0.45, size=(1, width)).astype(np.float32)
        left_bias = rng.normal(0.0, 0.03, size=(1, width)).astype(np.float32)
        right_bias = rng.normal(0.0, 0.03, size=(1, width)).astype(np.float32)
        left = parent * left_slope + left_bias + rng.normal(
            0.0, noise_std, size=parent.shape
        ).astype(np.float32)
        right = parent * right_slope + right_bias + rng.normal(
            0.0, noise_std, size=parent.shape
        ).astype(np.float32)
        children = np.empty((parent.shape[0] * 2, width), dtype=np.float32)
        children[0::2] = left
        children[1::2] = right
        top_down.append(children)
    return list(reversed(top_down))


def _synthetic_state(seed: int = 1701) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    state: dict[str, np.ndarray] = {
        "bit_atoms": rng.normal(0.0, 0.2, size=(2, 128)).astype(np.float32),
        "composer.base_rule": rng.normal(0.0, 0.2, size=(4, 128)).astype(np.float32),
        "composer.level_residual": rng.normal(0.0, 0.03, size=(10, 4, 128)).astype(np.float32),
        "query_gain": np.ones(128, dtype=np.float32),
        "query_shift": np.full(128, 0.05, dtype=np.float32),
        "query_bias": np.zeros(128, dtype=np.float32),
        "logit_scale": np.asarray(2.0, dtype=np.float32),
    }
    for group, leaf_rows in (("context_node_residuals", 64), ("bit_node_residuals", 4)):
        levels = _hierarchical_levels(
            width=128, leaf_rows=leaf_rows, seed=seed + leaf_rows, noise_std=0.001
        )
        for index, value in enumerate(levels):
            state[f"{group}.{index}"] = value
    return state


def run_synthetic(max_relative_rmse: float) -> dict[str, Any]:
    """Run a deterministic HEL-shaped experiment and an unstructured control."""
    state = _synthetic_state()
    encoded = encode_hel_state_dict(state, max_relative_rmse=max_relative_rmse)
    decoded = encoded.decode()
    exact_names = [
        name for name in state
        if not name.startswith("context_node_residuals.")
        and not name.startswith("bit_node_residuals.")
    ]
    exact_ok = all(np.array_equal(state[name], decoded[name]) for name in exact_names)
    tree_rows = {}
    for name, tree in encoded.trees.items():
        level_metrics = []
        group_original = 0
        group_reconstructed = 0
        for index, (original, restored) in enumerate(zip(
            [state[f"{name}.{i}"] for i in range(len(tree.original_shapes))],
            tree.decode(),
        )):
            group_original += int(original.nbytes)
            group_reconstructed += int(restored.nbytes)
            error = float(
                np.linalg.norm(original.astype(np.float64) - restored.astype(np.float64))
                / max(np.linalg.norm(original.astype(np.float64)), 1e-30)
            )
            level_metrics.append({
                "level": index,
                "shape": list(original.shape),
                "mode": tree.levels[index].mode if index < len(tree.levels) else "root",
                "relative_rmse": error,
            })
        tree_rows[name] = {
            "source_f32_bytes": group_original,
            "tprq_estimated_payload_bytes": tree.storage_bytes,
            "direct_adaptive_quantized_bytes": tree.direct_storage_bytes,
            "storage_ratio_vs_f32": group_original / max(tree.storage_bytes, 1),
            "savings_vs_direct_percent": (
                100.0 * (1.0 - tree.storage_bytes / tree.direct_storage_bytes)
                if tree.direct_storage_bytes else 0.0
            ),
            "levels": level_metrics,
        }

    # Independent random hierarchy control: predictive mode should decline when
    # parent/child structure is absent and direct coding is cheaper.
    rng = np.random.default_rng(99)
    random_levels = [
        rng.normal(0.0, 0.2, size=(64, 128)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(32, 128)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(16, 128)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(8, 128)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(4, 128)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(2, 128)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(1, 128)).astype(np.float32),
    ]
    random_control = encode_tree_predictive(
        random_levels, max_relative_rmse=max_relative_rmse
    )
    return {
        "experiment": "TPRQ-0.1 HEL-shaped synthetic prototype",
        "max_relative_rmse": max_relative_rmse,
        "state_original_parameter_bytes": encoded.original_bytes,
        "state_estimated_payload_bytes": encoded.estimated_payload_bytes,
        "state_compression_ratio": encoded.compression_ratio,
        "non_residual_parameters_bit_exact": exact_ok,
        "groups": tree_rows,
        "exact_fallback_groups": encoded.exact_fallback_groups,
        "unstructured_control": {
            "modes": [level.mode for level in random_control.levels],
            "storage_bytes": random_control.storage_bytes,
            "direct_quantized_bytes": random_control.direct_storage_bytes,
            "predictive_levels": sum(
                level.mode == "predictive" for level in random_control.levels
            ),
        },
        "caveat": (
            "Synthetic HEL-shaped data with deliberately correlated parent/child "
            "residuals. This validates codec mechanics, not compression on a trained HEL checkpoint."
        ),
    }


def run_checkpoint(path: Path, max_relative_rmse: float, prompt: str, new_bytes: int) -> dict[str, Any]:
    """Evaluate an actual HEL Fractal RFS2 checkpoint when one is available."""
    import torch

    from hel.fractal_text import HELFractalModel, load_fractal_rfs2

    model, metadata, _ = load_fractal_rfs2(path, device="cpu")
    model.eval()
    source_state = model.state_dict()
    encoded = encode_hel_state_dict(source_state, max_relative_rmse=max_relative_rmse)
    decoded_state = encoded.decode()

    candidate = HELFractalModel(model.config).cpu()
    candidate.load_state_dict(
        {
            name: torch.from_numpy(value).to(dtype=source_state[name].dtype)
            for name, value in decoded_state.items()
        },
        strict=True,
    )
    candidate.eval()

    prompt_bytes = prompt.encode("utf-8")
    if not prompt_bytes:
        raise ValueError("Prompt must not be empty")
    context = torch.tensor([list(prompt_bytes)], dtype=torch.uint8)
    with torch.inference_mode():
        baseline_logits = model.next_byte_logits(context)
        candidate_logits = candidate.next_byte_logits(context)
        baseline_probs = torch.softmax(baseline_logits, dim=-1)
        baseline_log_probs = torch.log_softmax(baseline_logits, dim=-1)
        candidate_log_probs = torch.log_softmax(candidate_logits, dim=-1)
        kl = torch.sum(
            baseline_probs * (baseline_log_probs - candidate_log_probs), dim=-1
        ).mean()
        logit_rmse = torch.sqrt(torch.mean((baseline_logits - candidate_logits) ** 2))
        baseline_norm = torch.sqrt(torch.mean(baseline_logits ** 2)).clamp_min(1e-30)
        relative_logit_rmse = logit_rmse / baseline_norm

        def greedy(model_to_run: Any) -> list[int]:
            history = list(prompt_bytes)
            generated: list[int] = []
            for _ in range(new_bytes):
                token_context = torch.tensor([history], dtype=torch.uint8)
                logits = model_to_run.next_byte_logits(token_context)
                token = int(torch.argmax(logits[0]).item())
                generated.append(token)
                history.append(token)
            return generated

        baseline_generated = greedy(model)
        candidate_generated = greedy(candidate)

    same_tokens = sum(
        left == right for left, right in zip(baseline_generated, candidate_generated)
    )
    token_match_fraction = (
        same_tokens / max(len(baseline_generated), 1)
    )
    report = encoded.report()
    report.update({
        "experiment": "TPRQ-0.1 real HEL checkpoint evaluation",
        "checkpoint": str(path),
        "checkpoint_model_metadata": metadata.get("model_config", {}),
        "max_relative_rmse": max_relative_rmse,
        "prompt_utf8_bytes": len(prompt_bytes),
        "generated_bytes_compared": new_bytes,
        "first_step_logit_relative_rmse": float(relative_logit_rmse.item()),
        "first_step_kl_baseline_to_tprq": float(kl.item()),
        "greedy_generated_bytes_equal": baseline_generated == candidate_generated,
        "greedy_generated_byte_match_fraction": token_match_fraction,
        "baseline_generated_byte_ids": baseline_generated,
        "tprq_generated_byte_ids": candidate_generated,
        "quality_note": (
            "One prompt is a smoke test only; use held-out document windows and "
            "language-specific validation for any model-quality claim."
        ),
    })
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="TPRQ prototype benchmark for HEL Fractal weights")
    parser.add_argument("--synthetic", action="store_true", help="Run deterministic HEL-shaped synthetic tests")
    parser.add_argument("--checkpoint", type=Path, help="Path to a real HEL Fractal .rfs2 checkpoint")
    parser.add_argument("--max-relative-rmse", type=float, default=0.02)
    parser.add_argument("--prompt", default="Проверка TPRQ")
    parser.add_argument("--new-bytes", type=int, default=16)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    if args.synthetic == (args.checkpoint is not None):
        parser.error("Choose exactly one of --synthetic or --checkpoint")
    if args.new_bytes < 0:
        parser.error("--new-bytes must be non-negative")

    if args.synthetic:
        result = run_synthetic(args.max_relative_rmse)
    else:
        result = run_checkpoint(
            args.checkpoint, args.max_relative_rmse, args.prompt, args.new_bytes
        )

    rendered = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
