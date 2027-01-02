from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch

from experiments.HEL_FRACTAL_01_TRAIN import (
    LANGUAGES,
    FractalGraphFlow,
    load_byte_streams,
    normalize_validation_history,
    dataset_languages,
    capture_runtime_state,
    save_checkpoint,
    sample_windows,
    sha256_file,
)
from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2


def propose_width(current_width: int, growth_factor: float = 1.25) -> int:
    """Choose one geometric width-growth step; resource budgets remain the real ceiling."""
    if type(current_width) is not int or current_width < 8:
        raise ValueError("current_width must be an integer of at least 8")
    if not math.isfinite(growth_factor) or not 1.01 <= growth_factor <= 4.0:
        raise ValueError("growth_factor must be between 1.01 and 4.0")
    return max(current_width + 1, math.ceil(current_width * growth_factor))


def summarize_validation_plateau(
    validation_history: list[dict[str, int | float]],
) -> dict[str, Any]:
    """Estimate train progress from prior per-language validation points; never reads test."""
    history = normalize_validation_history(validation_history)
    if len(history) < 4:
        return {
            "status": "insufficient_history",
            "points": len(history),
            "window_points": len(history),
            "relative_improvement": None,
            "by_language": {},
            "plateau_score": None,
        }

    window = history[-8:]
    midpoint = len(window) // 2
    early = window[:midpoint]
    late = window[midpoint:]
    languages = tuple(language for language in LANGUAGES if language in history[0])
    if not languages:
        raise ValueError("Validation history does not contain language metrics")
    trends: dict[str, float] = {}
    for language in languages:
        early_loss = sum(float(item[language]) for item in early) / len(early)
        late_loss = sum(float(item[language]) for item in late) / len(late)
        trends[language] = (early_loss - late_loss) / max(abs(early_loss), 1e-8)

    # A language regressing by more than 1% is instability, not useful evidence
    # that simply adding more channels is the right response.
    if any(value < -0.01 for value in trends.values()):
        score = 0.0
        status = "regressing"
    else:
        scores = [
            min(1.0, max(0.0, (0.01 - value) / 0.01))
            for value in trends.values()
        ]
        score = sum(scores) / len(scores)
        status = "plateau" if score >= 0.75 else "improving"

    return {
        "status": status,
        "points": len(history),
        "window_points": len(window),
        "relative_improvement": sum(trends.values()) / len(trends),
        "by_language": trends,
        "plateau_score": score,
    }


def adaptive_growth_factor(
    diagnostics: dict[str, float],
    plateau_score: float | None = None,
) -> float:
    """Map measured channel pressure to a conservative next-width proposal."""
    keys = (
        "channel_utilization",
        "active_gradient_fraction",
        "saturation_fraction",
    )
    values: dict[str, float] = {}
    for key in keys:
        value = float(diagnostics[key])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{key} must be finite and between 0 and 1")
        values[key] = value

    channel_pressure = (
        0.40 * values["channel_utilization"]
        + 0.40 * values["active_gradient_fraction"]
        + 0.20 * values["saturation_fraction"]
    )
    if plateau_score is None:
        pressure = channel_pressure
    else:
        plateau = float(plateau_score)
        if not math.isfinite(plateau) or not 0.0 <= plateau <= 1.0:
            raise ValueError("plateau_score must be finite and between 0 and 1")
        pressure = 0.75 * channel_pressure + 0.25 * plateau
    if pressure >= 0.80:
        return 1.50
    if pressure >= 0.50:
        return 1.25
    if pressure <= 0.25:
        return 1.05
    return 1.10


def model_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        cpu = tensor.detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(cpu.shape)).encode("ascii"))
        digest.update(str(cpu.dtype).encode("ascii"))
        digest.update(cpu.numpy().tobytes(order="C"))
    return digest.hexdigest()


def make_fixed_batches(
    streams: dict[str, torch.Tensor],
    context_bytes: int,
    batch_size: int,
    batches: int,
    seed: int,
    device: torch.device,
) -> dict[str, list[torch.Tensor]]:
    """Materialize one deterministic set so baseline/candidate see identical windows."""
    result: dict[str, list[torch.Tensor]] = {}
    languages = tuple(streams)
    if not languages:
        raise ValueError("Fixed evaluation requires at least one language stream")
    for language_index, language in enumerate(languages):
        stream = streams[language]
        max_start = stream.numel() - context_bytes - 1
        if max_start < 1:
            raise ValueError(
                f"{language} stream needs at least {context_bytes + 2} bytes "
                "for fixed-context evaluation"
            )
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + 1009 * language_index)
        offsets = torch.arange(context_bytes + 1, dtype=torch.long)
        language_batches: list[torch.Tensor] = []
        for _ in range(batches):
            starts = torch.randint(
                0,
                max_start + 1,
                (batch_size,),
                generator=generator,
                device="cpu",
            )
            windows = stream[starts[:, None] + offsets[None, :]]
            language_batches.append(windows.to(device=device, non_blocking=True))
        result[language] = language_batches
    return result


@torch.no_grad()
def evaluate_fixed_batches(
    model: torch.nn.Module,
    batches: dict[str, list[torch.Tensor]],
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    report: dict[str, float] = {}
    languages = tuple(batches)
    if not languages:
        raise ValueError("Fixed evaluation requires at least one language stream")
    for language in languages:
        losses: list[float] = []
        for windows in batches[language]:
            loss, _ = model.training_loss(windows)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite evaluation loss for {language}")
            losses.append(float(loss.detach().cpu()))
        report[language] = sum(losses) / len(losses)
    report["mean"] = sum(report[language] for language in languages) / len(languages)
    model.train(was_training)
    return report


def collect_channel_diagnostics(
    model: torch.nn.Module,
    batches: dict[str, list[torch.Tensor]],
) -> dict[str, float]:
    """Measure composer activity and backpropagated channel gradients on train-only probes."""
    width = int(model.config.width)
    activation_square_sum = torch.zeros(width, dtype=torch.float64, device="cpu")
    gradient_square_sum = torch.zeros(width, dtype=torch.float64, device="cpu")
    activation_rows = 0
    gradient_rows = 0
    saturated_values = 0
    was_training = model.training

    def capture_forward(
        _module: torch.nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        nonlocal activation_rows, saturated_values
        if not isinstance(output, torch.Tensor) or output.shape[-1] != width:
            raise RuntimeError("FractalComposer diagnostic received an unexpected output shape")
        flattened = output.detach().reshape(-1, width).to(
            device="cpu", dtype=torch.float64
        )
        activation_square_sum.add_(flattened.square().sum(dim=0))
        activation_rows += int(flattened.shape[0])
        saturated_values += int((flattened.abs() >= 0.95).sum().item())

        if output.requires_grad:
            def capture_gradient(gradient: torch.Tensor) -> torch.Tensor:
                nonlocal gradient_rows
                grad_flat = gradient.detach().reshape(-1, width).to(
                    device="cpu", dtype=torch.float64
                )
                gradient_square_sum.add_(grad_flat.square().sum(dim=0))
                gradient_rows += int(grad_flat.shape[0])
                return gradient

            output.register_hook(capture_gradient)

    hook = model.composer.register_forward_hook(capture_forward)
    try:
        model.train(was_training)
        for language in batches:
            for windows in batches[language]:
                model.zero_grad(set_to_none=True)
                loss, _ = model.training_loss(windows)
                if not bool(torch.isfinite(loss.detach())):
                    raise FloatingPointError(
                        f"Non-finite diagnostic loss for {language}"
                    )
                loss.backward()
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    if activation_rows < 1 or gradient_rows < 1:
        raise RuntimeError("No composer activations or gradients were collected")

    activation_rms = torch.sqrt(activation_square_sum / activation_rows)
    gradient_rms = torch.sqrt(gradient_square_sum / gradient_rows)
    activation_threshold = max(float(activation_rms.max().item()) * 0.02, 1e-8)
    gradient_threshold = max(float(gradient_rms.max().item()) * 0.02, 1e-12)
    return {
        "width": float(width),
        "channel_utilization": float(
            (activation_rms > activation_threshold).to(torch.float64).mean().item()
        ),
        "active_gradient_fraction": float(
            (gradient_rms > gradient_threshold).to(torch.float64).mean().item()
        ),
        "saturation_fraction": float(
            saturated_values / (activation_rows * width)
        ),
        "activation_rms_mean": float(activation_rms.mean().item()),
        "gradient_rms_mean": float(gradient_rms.mean().item()),
        "activation_rows": float(activation_rows),
        "gradient_rows": float(gradient_rows),
    }


def validation_gate(
    baseline: dict[str, float],
    candidate: dict[str, float],
    *,
    min_mean_improvement: float,
    max_language_regression: float,
) -> dict[str, Any]:
    reasons: list[str] = []
    required_mean = baseline["mean"] * (1.0 - min_mean_improvement)
    if candidate["mean"] > required_mean:
        reasons.append("validation_mean_did_not_meet_minimum_improvement")
    languages = tuple(language for language in baseline if language != "mean")
    if not languages or set(candidate) != set(baseline):
        raise ValueError("Baseline and candidate validation metrics must have matching languages")
    for language in languages:
        ceiling = baseline[language] * (1.0 + max_language_regression)
        if candidate[language] > ceiling:
            reasons.append(f"validation_{language}_regression_exceeds_limit")
    return {"passed": not reasons, "reasons": reasons}


def test_gate(
    baseline: dict[str, float],
    candidate: dict[str, float],
    *,
    max_language_regression: float,
) -> dict[str, Any]:
    reasons: list[str] = []
    mean_ceiling = baseline["mean"] * (1.0 + max_language_regression)
    if candidate["mean"] > mean_ceiling:
        reasons.append("test_mean_regression_exceeds_limit")
    languages = tuple(language for language in baseline if language != "mean")
    if not languages or set(candidate) != set(baseline):
        raise ValueError("Baseline and candidate test metrics must have matching languages")
    for language in languages:
        ceiling = baseline[language] * (1.0 + max_language_regression)
        if candidate[language] > ceiling:
            reasons.append(f"test_{language}_regression_exceeds_limit")
    return {"passed": not reasons, "reasons": reasons}


def dataset_corpus_fingerprint(dataset_metadata: dict[str, Any]) -> str:
    """Hash the language-tagged source corpus independent of split assignments."""
    languages = dataset_metadata.get("languages")
    if not isinstance(languages, dict):
        raise ValueError("Dataset metadata has no language document inventory")

    documents: set[tuple[str, str]] = set()
    for language in dataset_languages(dataset_metadata):
        language_data = languages.get(language)
        if not isinstance(language_data, dict):
            raise ValueError(f"Dataset metadata is missing {language} document inventory")
        for split_name in ("train", "validation", "test"):
            split = language_data.get(split_name)
            if not isinstance(split, dict):
                raise ValueError(f"Dataset metadata is missing {language}/{split_name}")
            source_files = split.get("source_files")
            if not isinstance(source_files, list):
                raise ValueError(f"Dataset metadata has invalid {language}/{split_name} sources")
            for source in source_files:
                digest = source.get("source_sha256") if isinstance(source, dict) else None
                if (
                    not isinstance(digest, str)
                    or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest.lower())
                ):
                    raise ValueError(
                        f"Dataset metadata has an invalid source SHA-256 in {language}/{split_name}"
                    )
                documents.add((language, digest.lower()))

    if not documents:
        raise ValueError("Dataset corpus fingerprint cannot be empty")
    canonical = "\n".join(
        f"{language}:{digest}" for language, digest in sorted(documents)
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def claim_untouched_test(
    data_dir: Path,
    baseline_sha256: str,
    dataset_sha256: str,
    corpus_sha256: str,
    candidate_width: int,
) -> Path:
    """Atomically reserve this source corpus's test for one evolution lineage."""
    claims_dir = data_dir / ".hel_fractal_test_claims"
    if claims_dir.is_symlink():
        raise ValueError("Test claim directory must not be a symlink")
    claims_dir.mkdir(mode=0o700, exist_ok=True)
    # Key by the full source-document inventory, not the manifest: changing the
    # split seed or val/test fractions must not make the same documents reusable.
    claim_path = claims_dir / f"{corpus_sha256}.json"
    payload = {
        "format": "HEL-FRACTAL-TEST-CLAIM-v1",
        "baseline_checkpoint_sha256": baseline_sha256,
        "dataset_metadata_sha256": dataset_sha256,
        "dataset_corpus_sha256": corpus_sha256,
        "candidate_width": candidate_width,
        "claimed_unix_time": int(time.time()),
        "policy": "one independent test opening per language-tagged source corpus across all split seeds and baseline checkpoints",
    }
    try:
        with claim_path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except FileExistsError as exc:
        raise RuntimeError(
            "The untouched test has already been claimed for this source corpus. "
            "Changing split seed or manifest is not a new corpus; use genuinely new documents."
        ) from exc
    return claim_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate an isolated HEL Fractal topology candidate."
    )
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Explicit target width; omit to use automatic geometric growth.",
    )
    parser.add_argument(
        "--growth-factor",
        type=float,
        default=None,
        help="Override the diagnostic growth factor when --width is omitted (1.01 to 4.0).",
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument(
        "--continuation-total-steps",
        type=int,
        default=40000,
        help="Global LR schedule horizon for continuing the resulting checkpoint.",
    )
    parser.add_argument(
        "--continuation-learning-rate",
        type=float,
        default=0.00166,
        help="Base LR for future resume after the short candidate-only run.",
    )
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--min-validation-improvement", type=float, default=0.002)
    parser.add_argument("--max-language-regression", type=float, default=0.01)
    parser.add_argument("--max-model-state-mib", type=float, default=1024.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    baseline_input = args.baseline_checkpoint.expanduser()
    if baseline_input.is_symlink():
        raise ValueError("Baseline checkpoint must not be a symlink")
    baseline_path = baseline_input.resolve(strict=True)
    if not baseline_path.is_file():
        raise ValueError("Baseline checkpoint must be a regular file")

    data_input = args.data_dir.expanduser()
    if data_input.is_symlink():
        raise ValueError("Dataset directory must not be a symlink")
    data_dir = data_input.resolve(strict=True)
    if not data_dir.is_dir():
        raise ValueError("Dataset path must be a directory")

    output_input = args.output_dir.expanduser()
    if output_input.is_symlink():
        raise ValueError("Candidate output directory must not be a symlink")
    output_dir = output_input.resolve()
    if output_dir == baseline_path or output_dir == baseline_path.parent:
        raise ValueError("Candidate output must not overwrite or equal the baseline checkpoint")
    if output_dir == data_dir or data_dir in output_dir.parents:
        raise ValueError("Candidate output must be outside the immutable dataset directory tree")
    if not 0.0 <= args.min_validation_improvement <= 0.5:
        raise ValueError("--min-validation-improvement must be between 0 and 0.5")
    if not 0.0 <= args.max_language_regression <= 0.5:
        raise ValueError("--max-language-regression must be between 0 and 0.5")
    if args.steps < 1 or args.batch_size < 1 or args.eval_batches < 1:
        raise ValueError("steps, batch-size and eval-batches must be positive")
    if (
        args.learning_rate <= 0
        or args.continuation_learning_rate <= 0
        or args.continuation_total_steps <= 0
        or args.max_model_state_mib <= 0
    ):
        raise ValueError("learning rates, continuation horizon and memory budget must be positive")

    requested_device = args.device
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    metadata_path = data_dir / "metadata.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise FileNotFoundError("Dataset metadata is missing or unsafe")
    dataset_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if dataset_metadata.get("format") != "HEL-FRACTAL-BYTE-DATA-v2":
        raise ValueError(
            "Evolution requires HEL-FRACTAL-BYTE-DATA-v2 with document-isolated test splits"
        )
    languages = dataset_languages(dataset_metadata)
    for language in languages:
        if not isinstance(dataset_metadata.get("languages", {}).get(language, {}).get("test"), dict):
            raise ValueError(f"Missing untouched test split for {language}")

    baseline_sha256 = sha256_file(baseline_path)
    baseline, baseline_metadata, runtime_state = load_fractal_rfs2(
        baseline_path,
        device=device,
    )
    training_state = baseline_metadata.get("training_state", {})
    baseline_step_for_resume = int(training_state.get("step", 0))
    if args.continuation_total_steps < baseline_step_for_resume + args.steps:
        raise ValueError(
            "--continuation-total-steps must cover the baseline step plus candidate steps"
        )
    validation_history = normalize_validation_history(
        training_state.get("validation_history", []),
        languages=languages,
    )
    validation_plateau = summarize_validation_plateau(validation_history)
    dataset_sha256 = sha256_file(metadata_path)
    corpus_sha256 = dataset_corpus_fingerprint(dataset_metadata)
    if training_state.get("dataset_metadata_sha256") != dataset_sha256:
        raise ValueError(
            "Baseline checkpoint was trained on a different dataset manifest. "
            "Do not compare candidates across silently changed corpora."
        )
    if args.growth_factor is not None and (
        not math.isfinite(args.growth_factor)
        or not 1.01 <= args.growth_factor <= 4.0
    ):
        raise ValueError("--growth-factor must be between 1.01 and 4.0")
    if args.width is not None and args.growth_factor is not None:
        raise ValueError("--growth-factor is only valid when --width is omitted")
    if args.width is not None and args.width <= baseline.config.width:
        raise ValueError(
            f"Candidate width {args.width} must exceed baseline width {baseline.config.width}"
        )

    train_streams, _, _ = load_byte_streams(
        data_dir, "train", device, 0, expected_metadata_sha256=dataset_sha256
    )
    validation_streams, _, _ = load_byte_streams(
        data_dir, "validation", device, 0, expected_metadata_sha256=dataset_sha256
    )
    for split_name, streams in (("train", train_streams), ("validation", validation_streams)):
        if tuple(streams) != languages:
            raise ValueError(f"{split_name} language streams do not match dataset metadata")
        for language in languages:
            if streams[language].numel() < baseline.config.context_bytes + 2:
                raise ValueError(
                    f"{split_name}/{language} is too short for the baseline context length"
                )

    channel_diagnostics: dict[str, float] | None = None
    channel_diagnostics: dict[str, float] | None = None
    if args.width is None:
        if args.growth_factor is None:
            diagnostic_batches = make_fixed_batches(
                train_streams,
                baseline.config.context_bytes,
                args.batch_size,
                max(1, min(args.eval_batches, 2)),
                args.seed + 25000,
                device,
            )
            channel_diagnostics = collect_channel_diagnostics(
                baseline,
                diagnostic_batches,
            )
            selected_growth_factor = adaptive_growth_factor(
                channel_diagnostics,
                validation_plateau["plateau_score"],
            )
            proposal_mode = "automatic_channel_diagnostics"
        else:
            selected_growth_factor = args.growth_factor
            proposal_mode = "automatic_geometric_override"
        args.width = propose_width(
            baseline.config.width,
            selected_growth_factor,
        )
        growth_proposal = {
            "mode": proposal_mode,
            "factor": selected_growth_factor,
            "target_width": args.width,
            "channel_diagnostics": channel_diagnostics,
        }
    else:
        growth_proposal = {
            "mode": "explicit",
            "factor": None,
            "target_width": args.width,
            "channel_diagnostics": None,
        }
    if args.width <= baseline.config.width:
        raise ValueError(
            f"Candidate width {args.width} must exceed baseline width {baseline.config.width}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    expected_outputs = (
        "accepted.rfs2",
        "quarantine.rfs2",
        "candidate.pending.rfs2",
        "evolution.json",
    )
    if any((output_dir / name).exists() for name in expected_outputs):
        raise FileExistsError(
            "Candidate output directory already contains a result; use a fresh directory per evolution run"
        )

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(device)

    estimated_candidate_parameters = baseline.parameter_count_for_width(args.width)
    estimated_state_bytes = (
        baseline.parameter_count() + 2 * estimated_candidate_parameters
    ) * 4
    estimated_state_mib = estimated_state_bytes / (1024 * 1024)
    if estimated_state_mib > args.max_model_state_mib:
        raise MemoryError(
            f"Estimated baseline+candidate parameter/gradient state is "
            f"{estimated_state_mib:.1f} MiB, over the {args.max_model_state_mib:.1f} MiB budget"
        )

    # Only allocate after the projected parameter/gradient state passes the budget.
    baseline_digest_before = model_digest(baseline)
    candidate = copy.deepcopy(baseline)
    candidate.grow_width(args.width)
    actual_candidate_parameters = candidate.parameter_count()
    if actual_candidate_parameters != estimated_candidate_parameters:
        raise RuntimeError(
            "Preflight parameter estimate differs from grown candidate: "
            f"predicted {estimated_candidate_parameters}, "
            f"actual {actual_candidate_parameters}"
        )
    candidate.to(device)

    val_batches = make_fixed_batches(
        validation_streams,
        baseline.config.context_bytes,
        args.batch_size,
        args.eval_batches,
        args.seed + 50000,
        device,
    )
    baseline_validation = evaluate_fixed_batches(baseline, val_batches)

    flow = FractalGraphFlow(
        base_rule_lr_scale=0.5,
        residual_lr_scale=0.5,
        residual_l2=0.0005,
        scale_coupling=0.002,
        max_grad_norm=1.5,
    )
    started = time.time()
    candidate.train()
    for step in range(args.steps):
        language = languages[step % len(languages)]
        windows = sample_windows(
            train_streams[language],
            args.batch_size,
            candidate.config.context_bytes,
            device,
        )
        candidate.zero_grad(set_to_none=True)
        loss, _ = candidate.training_loss(windows)
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError(f"Non-finite candidate loss at step {step + 1}")
        loss.backward()
        progress = step / max(1, args.steps)
        warmup = min(1.0, (step + 1) / 50.0)
        learning_rate = args.learning_rate * warmup * (
            0.25 + 0.75 * max(0.0, 1.0 - progress) ** 0.5
        )
        flow.step(candidate, learning_rate)

    candidate_validation = evaluate_fixed_batches(candidate, val_batches)
    validation_decision = validation_gate(
        baseline_validation,
        candidate_validation,
        min_mean_improvement=args.min_validation_improvement,
        max_language_regression=args.max_language_regression,
    )

    test_decision: dict[str, Any] | None = None
    baseline_test: dict[str, float] | None = None
    candidate_test: dict[str, float] | None = None
    test_claim_path: str | None = None
    accepted = False
    decision_reasons = list(validation_decision["reasons"])

    if validation_decision["passed"]:
        try:
            claim = claim_untouched_test(
                data_dir,
                baseline_sha256,
                dataset_sha256,
                corpus_sha256,
                args.width,
            )
        except RuntimeError:
            # The dataset holdout has already been consumed by an earlier
            # generation. Quarantine this candidate without reading test again.
            test_decision = {
                "passed": False,
                "test_opened": False,
                "reasons": ["untouched_test_already_claimed_for_this_source_corpus"],
            }
            decision_reasons.extend(test_decision["reasons"])
        else:
            test_claim_path = claim.relative_to(data_dir).as_posix()
            test_streams, _, _ = load_byte_streams(
                data_dir, "test", device, 0, expected_metadata_sha256=dataset_sha256
            )
            test_batches = make_fixed_batches(
                test_streams,
                baseline.config.context_bytes,
                args.batch_size,
                args.eval_batches,
                args.seed + 90000,
                device,
            )
            baseline_test = evaluate_fixed_batches(baseline, test_batches)
            candidate_test = evaluate_fixed_batches(candidate, test_batches)
            test_decision = test_gate(
                baseline_test,
                candidate_test,
                max_language_regression=args.max_language_regression,
            )
            decision_reasons.extend(test_decision["reasons"])
            accepted = bool(test_decision["passed"])
    else:
        decision_reasons.append("untouched_test_not_opened_because_validation_failed")

    baseline_digest_after = model_digest(baseline)
    if baseline_digest_after != baseline_digest_before:
        raise RuntimeError("Baseline model parameters changed during candidate evolution")

    elapsed_seconds = time.time() - started
    peak_gpu_mib = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else None
    )
    optimizer_config = {
        "base_rule_lr_scale": 0.5,
        "residual_lr_scale": 0.5,
        "residual_l2": 0.0005,
        "scale_coupling": 0.002,
        "max_grad_norm": 1.5,
    }
    train_config = {
        "device": str(device),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "steps": args.continuation_total_steps,
        "schedule_total_steps": args.continuation_total_steps,
        "learning_rate": args.continuation_learning_rate,
        "candidate_training_steps": args.steps,
        "candidate_training_learning_rate": args.learning_rate,
        "optimizer": "FractalGraphFlow",
        "candidate_only_updates": True,
    }
    split_hashes = {
        language: {
            split: dataset_metadata["languages"][language][split]["sha256"]
            for split in ("train", "validation", "test")
        }
        for language in languages
    }
    candidate_validation_history = normalize_validation_history(
        [
            *validation_history,
            {
                "step": int(training_state.get("step", 0)) + args.steps,
                **{
                    language: float(candidate_validation[language])
                    for language in (*languages, "mean")
                },
            },
        ],
        languages=languages,
    )
    evolution_metadata = {
        "format": "HEL-FRACTAL-EVOLUTION-v1",
        "growth_proposal": growth_proposal,
        "validation_plateau": validation_plateau,
        "baseline_checkpoint_sha256": baseline_sha256,
        "baseline_parameter_digest_before": baseline_digest_before,
        "baseline_parameter_digest_after": baseline_digest_after,
        "dataset_metadata_sha256": dataset_sha256,
        "dataset_corpus_sha256": corpus_sha256,
        "candidate_validation": candidate_validation,
        "baseline_validation": baseline_validation,
        "candidate_test": candidate_test,
        "baseline_test": baseline_test,
        "validation_decision": validation_decision,
        "test_decision": test_decision,
        "accepted": accepted,
        "reasons": decision_reasons,
        "test_claim": test_claim_path,
        "validation_history_points": len(candidate_validation_history),
        "estimated_parameter_and_gradient_state_mib": estimated_state_mib,
        "peak_cuda_allocated_mib": peak_gpu_mib,
        "elapsed_seconds": elapsed_seconds,
    }

    output_path = output_dir / "candidate.pending.rfs2"
    save_checkpoint(
        output_path,
        candidate,
        step=int(training_state.get("step", 0)) + args.steps,
        best_validation_loss=candidate_validation["mean"],
        bytes_seen=int(training_state.get("bytes_seen", 0))
        + args.steps * args.batch_size * candidate.config.context_bytes,
        config={"model": candidate.config_dict(), "training": train_config},
        dataset_metadata_sha256=dataset_sha256,
        dataset_split_hashes=split_hashes,
        optimizer_config=optimizer_config,
        device=device,
        evolution_metadata=evolution_metadata,
        validation_history=candidate_validation_history,
        candidate_metadata={
            "kind": "width_growth_candidate",
            "baseline_checkpoint_sha256": baseline_sha256,
            "candidate_width": candidate.config.width,
            "candidate_training_steps": args.steps,
            "candidate_training_learning_rate": args.learning_rate,
            "test_split_accessed": bool(test_claim_path),
            "test_claim": test_claim_path,
        },
        runtime_state=capture_runtime_state(runtime_state, device),
    )

    final_name = "accepted.rfs2" if accepted else "quarantine.rfs2"
    final_path = output_dir / final_name
    os.replace(output_path, final_path)
    report = {
        "format": "HEL-FRACTAL-EVOLUTION-REPORT-v1",
        "accepted": accepted,
        "checkpoint": final_name,
        "checkpoint_sha256": sha256_file(final_path),
        "baseline_checkpoint_sha256": baseline_sha256,
        "dataset_metadata_sha256": dataset_sha256,
        "dataset_corpus_sha256": corpus_sha256,
        "baseline_config": baseline.config_dict(),
        "candidate_config": candidate.config_dict(),
        "growth_proposal": growth_proposal,
        "validation_plateau": validation_plateau,
        "validation_history_points": len(candidate_validation_history),
        "training": train_config,
        "baseline_validation": baseline_validation,
        "candidate_validation": candidate_validation,
        "validation_decision": validation_decision,
        "baseline_test": baseline_test,
        "candidate_test": candidate_test,
        "test_decision": test_decision,
        "test_claim": test_claim_path,
        "baseline_parameter_digest_before": baseline_digest_before,
        "baseline_parameter_digest_after": baseline_digest_after,
        "estimated_parameter_and_gradient_state_mib": estimated_state_mib,
        "peak_cuda_allocated_mib": peak_gpu_mib,
        "elapsed_seconds": elapsed_seconds,
        "reasons": decision_reasons,
        "publication": "checkpoint accepted for manual promotion only; no serving alias or baseline pointer is changed",
    }
    report_path = output_dir / "evolution.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
