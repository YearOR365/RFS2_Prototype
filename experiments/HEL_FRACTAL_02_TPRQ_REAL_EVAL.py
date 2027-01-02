from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.HEL_FRACTAL_01_ON_POLICY import fixed_validation_windows
from experiments.HEL_FRACTAL_02_LARGE_CORPUS_BENCH import (
    generate_from_context,
    load_split,
    prompt_contexts,
)
from hel.fractal_text import HELFractalModel, load_fractal_rfs2
from rfs2.reader import RFS2Reader
from rfs2.tprq import encode_hel_state_dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def _evaluate_pair(
    baseline: HELFractalModel,
    candidate: HELFractalModel,
    stream: torch.Tensor,
    *,
    sample_count: int,
    seed: int,
    batch_size: int,
) -> dict[str, Any]:
    context_bytes = baseline.config.context_bytes
    windows = fixed_validation_windows(
        stream,
        context_bytes=context_bytes,
        sample_count=sample_count,
        seed=seed,
        device=torch.device("cpu"),
    )
    baseline.eval()
    candidate.eval()

    totals = {
        "baseline_teacher_forcing_ce": 0.0,
        "candidate_teacher_forcing_ce": 0.0,
        "baseline_root_ce": 0.0,
        "candidate_root_ce": 0.0,
        "baseline_root_accuracy": 0.0,
        "candidate_root_accuracy": 0.0,
        "kl_baseline_to_candidate": 0.0,
        "logit_squared_error": 0.0,
        "baseline_logit_squared_norm": 0.0,
        "top1_agreement": 0.0,
        "baseline_predictive_entropy": 0.0,
        "candidate_predictive_entropy": 0.0,
        "baseline_max_probability": 0.0,
        "candidate_max_probability": 0.0,
    }
    per_scale_baseline: dict[str, float] = {}
    per_scale_candidate: dict[str, float] = {}
    argmax_counts = torch.zeros(256, dtype=torch.int64)
    seen = 0

    for offset in range(0, len(windows), batch_size):
        batch = windows[offset:offset + batch_size]
        targets = batch[:, -1].long()
        contexts = batch[:, :-1]

        baseline_teacher, baseline_scales = baseline.training_loss(batch)
        candidate_teacher, candidate_scales = candidate.training_loss(batch)
        baseline_logits = baseline.next_byte_logits(contexts).float()
        candidate_logits = candidate.next_byte_logits(contexts).float()

        baseline_log_probs = torch.log_softmax(baseline_logits, dim=-1)
        candidate_log_probs = torch.log_softmax(candidate_logits, dim=-1)
        baseline_probs = baseline_log_probs.exp()
        candidate_probs = candidate_log_probs.exp()

        baseline_argmax = baseline_logits.argmax(dim=-1)
        candidate_argmax = candidate_logits.argmax(dim=-1)
        baseline_entropy = -(baseline_probs * baseline_log_probs).sum(dim=-1)
        candidate_entropy = -(candidate_probs * candidate_log_probs).sum(dim=-1)
        kl = (
            baseline_probs * (baseline_log_probs - candidate_log_probs)
        ).sum(dim=-1)

        n = len(batch)
        totals["baseline_teacher_forcing_ce"] += float(baseline_teacher) * n
        totals["candidate_teacher_forcing_ce"] += float(candidate_teacher) * n
        totals["baseline_root_ce"] += float(
            F.cross_entropy(baseline_logits, targets)
        ) * n
        totals["candidate_root_ce"] += float(
            F.cross_entropy(candidate_logits, targets)
        ) * n
        totals["baseline_root_accuracy"] += float(
            (baseline_argmax == targets).float().mean()
        ) * n
        totals["candidate_root_accuracy"] += float(
            (candidate_argmax == targets).float().mean()
        ) * n
        totals["kl_baseline_to_candidate"] += float(kl.mean()) * n
        squared_error = (baseline_logits - candidate_logits).double().pow(2).sum()
        squared_norm = baseline_logits.double().pow(2).sum()
        totals["logit_squared_error"] += float(squared_error)
        totals["baseline_logit_squared_norm"] += float(squared_norm)
        totals["top1_agreement"] += float(
            (baseline_argmax == candidate_argmax).float().mean()
        ) * n
        totals["baseline_predictive_entropy"] += float(baseline_entropy.mean()) * n
        totals["candidate_predictive_entropy"] += float(candidate_entropy.mean()) * n
        totals["baseline_max_probability"] += float(
            baseline_probs.max(dim=-1).values.mean()
        ) * n
        totals["candidate_max_probability"] += float(
            candidate_probs.max(dim=-1).values.mean()
        ) * n
        argmax_counts += torch.bincount(
            baseline_argmax.cpu(), minlength=256
        )
        seen += n

        for name, value in baseline_scales.items():
            per_scale_baseline[name] = (
                per_scale_baseline.get(name, 0.0) + float(value) * n
            )
        for name, value in candidate_scales.items():
            per_scale_candidate[name] = (
                per_scale_candidate.get(name, 0.0) + float(value) * n
            )

    result = {
        key: value / seen
        for key, value in totals.items()
        if key not in ("logit_squared_error", "baseline_logit_squared_norm")
    }
    result["logit_rmse"] = float(
        np.sqrt(totals["logit_squared_error"] / (seen * 256))
    )
    baseline_rms = float(
        np.sqrt(totals["baseline_logit_squared_norm"] / (seen * 256))
    )
    result["relative_logit_rmse"] = result["logit_rmse"] / max(baseline_rms, 1e-30)
    result["baseline_per_scale_teacher_forcing_ce"] = {
        key: value / seen for key, value in per_scale_baseline.items()
    }
    result["candidate_per_scale_teacher_forcing_ce"] = {
        key: value / seen for key, value in per_scale_candidate.items()
    }
    result["baseline_argmax_histogram_top16"] = [
        {"byte": int(byte), "count": int(count)}
        for byte, count in zip(
            torch.topk(argmax_counts, 16).indices.tolist(),
            torch.topk(argmax_counts, 16).values.tolist(),
        )
    ]
    result["windows"] = seen
    result["seed"] = seed
    return result


@torch.no_grad()
def _generation_comparison(
    baseline: HELFractalModel,
    candidate: HELFractalModel,
    validation: torch.Tensor,
    *,
    seed: int,
    prompt_count: int,
    byte_budget: int,
) -> dict[str, Any]:
    prompts = prompt_contexts(
        validation, baseline.config.context_bytes, prompt_count, seed
    )
    rows: list[dict[str, Any]] = []
    for index, prompt in enumerate(prompts):
        baseline_greedy = generate_from_context(
            baseline, prompt, seed=seed + 100 + index,
            greedy=True, strict_utf8=True, byte_budget=byte_budget,
        )
        candidate_greedy = generate_from_context(
            candidate, prompt, seed=seed + 100 + index,
            greedy=True, strict_utf8=True, byte_budget=byte_budget,
        )
        baseline_sampled = generate_from_context(
            baseline, prompt, seed=seed + 200 + index,
            greedy=False, strict_utf8=False, byte_budget=byte_budget,
            temperature=0.8, top_k=24,
        )
        candidate_sampled = generate_from_context(
            candidate, prompt, seed=seed + 200 + index,
            greedy=False, strict_utf8=False, byte_budget=byte_budget,
            temperature=0.8, top_k=24,
        )
        rows.append({
            "prompt_index": index,
            "greedy_text_equal": baseline_greedy["text"] == candidate_greedy["text"],
            "greedy_baseline": {
                key: baseline_greedy[key]
                for key in ("valid_utf8", "unique_bytes", "unique_codepoints",
                            "max_repeated_codepoint_run")
            },
            "greedy_tprq": {
                key: candidate_greedy[key]
                for key in ("valid_utf8", "unique_bytes", "unique_codepoints",
                            "max_repeated_codepoint_run")
            },
            "sampled_raw_text_equal": baseline_sampled["text"] == candidate_sampled["text"],
            "sampled_raw_baseline": {
                key: baseline_sampled[key]
                for key in ("valid_utf8", "replacement_characters", "unique_bytes",
                            "unique_codepoints", "max_repeated_codepoint_run")
            },
            "sampled_raw_tprq": {
                key: candidate_sampled[key]
                for key in ("valid_utf8", "replacement_characters", "unique_bytes",
                            "unique_codepoints", "max_repeated_codepoint_run")
            },
        })

    greedy_equal = sum(row["greedy_text_equal"] for row in rows)
    sampled_equal = sum(row["sampled_raw_text_equal"] for row in rows)
    return {
        "prompt_count": len(rows),
        "byte_budget": byte_budget,
        "prompts": rows,
        "greedy_prompt_match_fraction": greedy_equal / max(len(rows), 1),
        "sampled_raw_prompt_match_fraction": sampled_equal / max(len(rows), 1),
    }


def _tree_level_details(encoded: Any, source_state: dict[str, torch.Tensor]) -> dict[str, Any]:
    details: dict[str, Any] = {}
    decoded = encoded.decode()
    for group, tree in encoded.trees.items():
        levels: list[dict[str, Any]] = []
        source_levels = [
            source_state[f"{group}.{index}"].detach().cpu().numpy()
            for index in range(len(tree.original_shapes))
        ]
        decoded_levels = [
            decoded[f"{group}.{index}"]
            for index in range(len(tree.original_shapes))
        ]
        for index, (original, restored) in enumerate(zip(source_levels, decoded_levels)):
            diff = original.astype(np.float64) - restored.astype(np.float64)
            denom = float(np.sqrt(np.mean(original.astype(np.float64) ** 2)))
            rel = float(np.sqrt(np.mean(diff ** 2)) / max(denom, 1e-30))
            is_root = index == len(tree.original_shapes) - 1
            descriptor = tree.root if is_root else tree.levels[index]
            if is_root:
                plane = tree.root
                mode = "root"
                escapes = plane.outlier_count
                plane_modes = {"bits": plane.bits}
            elif descriptor.mode == "direct":
                plane = descriptor.direct
                mode = descriptor.mode
                bits = plane.bits
                escapes = plane.outlier_count
                plane_modes = {"direct_bits": bits}
            else:
                mode = descriptor.mode
                plane_modes = {
                    "mean_error_bits": descriptor.mean_error.bits,
                    "diff_error_bits": descriptor.diff_error.bits,
                    "mean_escape_count": descriptor.mean_error.outlier_count,
                    "diff_escape_count": descriptor.diff_error.outlier_count,
                    "tail_bits": descriptor.tail.bits if descriptor.tail is not None else None,
                }
                escapes = (
                    descriptor.mean_error.outlier_count
                    + descriptor.diff_error.outlier_count
                    + (descriptor.tail.outlier_count if descriptor.tail is not None else 0)
                )
            levels.append({
                "level": index,
                "shape": list(original.shape),
                "relative_rmse": rel,
                "mode": mode,
                "total_escape_values": escapes,
                **plane_modes,
            })
        details[group] = {
            "source_f32_bytes": sum(int(value.nbytes) for value in source_levels),
            "aggregate_relative_rmse": float(tree.relative_rmse),
            "tprq_payload_bytes": tree.storage_bytes,
            "direct_adaptive_baseline_bytes": tree.direct_storage_bytes,
            "predictive_levels": sum(level.mode == "predictive" for level in tree.levels),
            "direct_levels": sum(level.mode == "direct" for level in tree.levels),
            "levels_including_root": levels,
        }
    return details


def run(
    checkpoint: Path,
    data_dir: Path,
    *,
    max_relative_rmse: float,
    batch_size: int,
    sample_count: int,
    prompt_count: int,
    generation_bytes: int,
    validation_only: bool = False,
) -> dict[str, Any]:
    if not checkpoint.is_file() or checkpoint.is_symlink():
        raise FileNotFoundError(f"Missing or unsafe checkpoint: {checkpoint}")
    if not data_dir.is_dir() or data_dir.is_symlink():
        raise FileNotFoundError(f"Missing or unsafe dataset directory: {data_dir}")

    with RFS2Reader(checkpoint) as reader:
        reader.verify_all()
    baseline, metadata, _ = load_fractal_rfs2(checkpoint, device="cpu")
    baseline.eval()
    source_state = baseline.state_dict()
    source_bytes = sum(int(tensor.numel() * tensor.element_size()) for tensor in source_state.values())

    encoded = encode_hel_state_dict(
        source_state, max_relative_rmse=max_relative_rmse
    )
    decoded_state = encoded.decode()
    candidate = HELFractalModel(baseline.config).cpu()
    candidate.load_state_dict(
        {
            name: torch.from_numpy(value).to(dtype=source_state[name].dtype)
            for name, value in decoded_state.items()
        },
        strict=True,
    )
    candidate.eval()

    tree_names = (
        "context_node_residuals.",
        "bit_node_residuals.",
    )
    exact_non_tree = all(
        np.array_equal(
            source_state[name].detach().cpu().numpy(),
            decoded_state[name],
        )
        for name in source_state
        if not name.startswith(tree_names)
    )
    tree_errors_ok = True
    for group in encoded.trees:
        for item in _tree_level_details(encoded, source_state)[group]["levels_including_root"]:
            tree_errors_ok &= item["relative_rmse"] <= max_relative_rmse + 1e-6

    manifest_path = data_dir / "metadata.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = _sha256(manifest_path)
    training_state = metadata.get("training_state", {})
    if training_state.get("dataset_metadata_sha256") != manifest_sha:
        raise ValueError("TPRQ dataset manifest differs from the checkpoint provenance")
    checkpoint_split_hashes = training_state.get("dataset_split_hashes", {}).get("ru", {})
    manifest_splits = manifest.get("languages", {}).get("ru", {})
    for split_name in ("train", "validation"):
        split_info = manifest_splits.get(split_name)
        if not isinstance(split_info, dict):
            raise ValueError(f"Dataset is missing ru/{split_name} metadata")
        if checkpoint_split_hashes.get(split_name) != split_info.get("sha256"):
            raise ValueError(
                f"TPRQ dataset {split_name} hash differs from checkpoint provenance"
            )
    validation = load_split(data_dir, manifest, "validation")
    test = (
        None
        if validation_only
        else load_split(data_dir, manifest, "test")
    )
    validation_metrics = _evaluate_pair(
        baseline, candidate, validation,
        sample_count=sample_count, seed=20275111, batch_size=batch_size,
    )
    test_metrics = (
        None
        if test is None
        else _evaluate_pair(
            baseline, candidate, test,
            sample_count=sample_count, seed=20279104, batch_size=batch_size,
        )
    )
    generation = _generation_comparison(
        baseline, candidate, validation,
        seed=20276111, prompt_count=prompt_count,
        byte_budget=generation_bytes,
    )
    report = encoded.report()
    report.update({
        "experiment": (
            "TPRQ-0.1 validation-only real HEL evaluation"
            if validation_only
            else "TPRQ-0.1 full real HEL checkpoint validation/test evaluation"
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "checkpoint_archive_bytes": checkpoint.stat().st_size,
        "checkpoint_model_config": metadata.get("model_config", {}),
        "dataset_manifest_sha256": manifest_sha,
        "checkpoint_dataset_provenance_match": True,
        "dataset_test_split_accessed": not validation_only,
        "test_split_used_for_training_or_selection": False,
        "max_relative_rmse": max_relative_rmse,
        "original_parameter_bytes_recomputed": source_bytes,
        "parameter_bytes_match_tprq_source": source_bytes == encoded.original_bytes,
        "non_tree_parameters_bit_exact": exact_non_tree,
        "tree_error_budget_passed": bool(tree_errors_ok),
        "tree_level_quantization_details": _tree_level_details(encoded, source_state),
        "validation_baseline_vs_tprq": validation_metrics,
        "independent_test_baseline_vs_tprq": test_metrics,
        "generation_comparison": generation,
        "archive_integration": {
            "written_as_rfs2_quantized_descriptors": False,
            "note": "TPRQ remains an in-memory reference transform. The source RFS2 checkpoint is unchanged; estimated payload is not a finished RFS2 archive size.",
        },
    })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full-window TPRQ evaluation on an actual HEL RFS2 checkpoint."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--max-relative-rmse", type=float, default=0.02)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sample-count", type=int, default=384)
    parser.add_argument("--prompt-count", type=int, default=4)
    parser.add_argument("--generation-bytes", type=int, default=96)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Do not read the independent test split; use this for quantization-budget sweeps.",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or args.sample_count < 1 or args.prompt_count < 1:
        raise ValueError("batch-size, sample-count and prompt-count must be positive")
    result = run(
        args.checkpoint,
        args.data_dir,
        max_relative_rmse=args.max_relative_rmse,
        batch_size=args.batch_size,
        sample_count=args.sample_count,
        prompt_count=args.prompt_count,
        generation_bytes=args.generation_bytes,
        validation_only=args.validation_only,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
