from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2
from experiments.HEL_FRACTAL_01_TRAIN import (
    dataset_languages,
    load_byte_streams,
    sha256_file,
)


def model_parameter_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(model.state_dict().items()):
        cpu = parameter.detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(cpu.shape)).encode("ascii"))
        digest.update(str(cpu.dtype).encode("ascii"))
        digest.update(cpu.numpy().tobytes(order="C"))
    return digest.hexdigest()


def sample_fixed_windows(
    stream: torch.Tensor,
    *,
    context_bytes: int,
    sample_count: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    max_start = int(stream.numel()) - context_bytes - 1
    if max_start < 1:
        raise ValueError(
            f"Stream requires at least {context_bytes + 2} bytes; "
            f"received {stream.numel()}"
        )
    available = max_start + 1
    count = min(sample_count, available)
    starts = random.Random(seed).sample(range(available), count)
    start_tensor = torch.tensor(starts, dtype=torch.long, device=stream.device)
    offsets = torch.arange(context_bytes + 1, dtype=torch.long, device=stream.device)
    windows = stream[start_tensor[:, None] + offsets[None, :]]
    if windows.device != device:
        windows = windows.to(device=device, non_blocking=True)
    return windows


def build_scale_components(
    model: torch.nn.Module,
    windows: torch.Tensor,
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """Mirror HELFractalModel.training_loss without changing its objective."""
    if windows.ndim != 2 or windows.shape[1] < 2:
        raise ValueError("windows must have shape [batch, context_bytes + 1]")
    if windows.dtype != torch.uint8:
        windows = windows.to(dtype=torch.uint8)

    context_length = windows.shape[1] - 1
    model._ensure_context_capacity(context_length)
    nodes = model.encode_bytes(windows[:, :-1])
    prototypes = model.symbol_prototypes(nodes.device)
    components: list[dict[str, Any]] = []
    loss_scales = context_length.bit_length()

    for scale in range(loss_scales):
        span = 1 << scale
        targets = windows[:, span::span].to(dtype=torch.long)
        active_nodes = nodes[:, : targets.shape[1], :]
        if active_nodes.shape[1] != targets.shape[1]:
            raise RuntimeError(
                f"span={span}: {active_nodes.shape[1]} states for "
                f"{targets.shape[1]} targets"
            )
        logits = model.score_nodes(active_nodes, prototypes)
        loss = F.cross_entropy(
            logits.reshape(-1, 256),
            targets.reshape(-1),
        )
        components.append(
            {
                "span": span,
                "name": f"span_{span}",
                "loss": loss,
                "logits": logits,
                "targets": targets,
                "states": active_nodes,
            }
        )

        if scale + 1 < loss_scales:
            node_count = (nodes.shape[1] + 1) // 2
            if nodes.shape[1] % 2:
                nodes = torch.cat([nodes, torch.zeros_like(nodes[:, :1, :])], dim=1)
            residual = model.context_node_residuals[scale][:node_count].unsqueeze(0)
            nodes = model.composer(
                nodes[:, 0::2, :],
                nodes[:, 1::2, :],
                level=model.config.bit_levels + scale,
                node_residual=residual,
            )

    if context_length & (context_length - 1):
        scale = loss_scales - 1
        while nodes.shape[1] > 1:
            node_count = (nodes.shape[1] + 1) // 2
            if nodes.shape[1] % 2:
                nodes = torch.cat([nodes, torch.zeros_like(nodes[:, :1, :])], dim=1)
            residual = model.context_node_residuals[scale][:node_count].unsqueeze(0)
            nodes = model.composer(
                nodes[:, 0::2, :],
                nodes[:, 1::2, :],
                level=model.config.bit_levels + scale,
                node_residual=residual,
            )
            scale += 1
        root_logits = model.score_nodes(nodes, prototypes)[:, 0, :]
        root_targets = windows[:, -1].to(dtype=torch.long)
        root_loss = F.cross_entropy(root_logits, root_targets)
        components.append(
            {
                "span": context_length,
                "name": f"span_{context_length}",
                "loss": root_loss,
                "logits": root_logits.unsqueeze(1),
                "targets": root_targets.unsqueeze(1),
                "states": nodes,
            }
        )

    root_states = components[-1]["states"][:, 0, :]
    return components, root_states


def _metric_accumulator() -> dict[str, Any]:
    return {
        "nll_sum": 0.0,
        "target_count": 0,
        "correct_count": 0,
        "entropy_sum": 0.0,
        "top1_probability_sum": 0.0,
        "prediction_counts": torch.zeros(256, dtype=torch.int64),
        "target_counts": torch.zeros(256, dtype=torch.int64),
        "batches": 0,
    }


def _update_metrics(accumulator: dict[str, Any], component: dict[str, Any]) -> None:
    logits = component["logits"].detach().float().reshape(-1, 256)
    targets = component["targets"].detach().long().reshape(-1)
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError(f"Non-finite logits at {component['name']}")
    loss = F.cross_entropy(logits, targets)
    probabilities = torch.softmax(logits, dim=-1)
    predictions = logits.argmax(dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)

    count = int(targets.numel())
    accumulator["nll_sum"] += float(loss.cpu()) * count
    accumulator["target_count"] += count
    accumulator["correct_count"] += int((predictions == targets).sum().cpu())
    accumulator["entropy_sum"] += float(entropy.sum().cpu())
    accumulator["top1_probability_sum"] += float(
        probabilities.max(dim=-1).values.sum().cpu()
    )
    accumulator["prediction_counts"] += torch.bincount(
        predictions.cpu(), minlength=256
    )
    accumulator["target_counts"] += torch.bincount(
        targets.cpu(), minlength=256
    )
    accumulator["batches"] += 1


def _finish_metrics(accumulator: dict[str, Any]) -> dict[str, Any]:
    count = accumulator["target_count"]
    if count <= 0:
        raise ValueError("No targets were evaluated")
    loss = accumulator["nll_sum"] / count
    target_counts = accumulator["target_counts"]
    prediction_counts = accumulator["prediction_counts"]
    return {
        "cross_entropy_nats": loss,
        "byte_perplexity_per_scale": math.exp(min(loss, 700.0)),
        "top1_accuracy": accumulator["correct_count"] / count,
        "frequency_baseline_accuracy": float(target_counts.max()) / count,
        "accuracy_minus_frequency_baseline": (
            accumulator["correct_count"] / count
            - float(target_counts.max()) / count
        ),
        "predictive_entropy_nats": accumulator["entropy_sum"] / count,
        "mean_top1_probability": accumulator["top1_probability_sum"] / count,
        "target_count": count,
        "batches": accumulator["batches"],
        "unique_predicted_bytes": int((prediction_counts > 0).sum()),
        "most_common_predictions": _top_counts_from_histogram(prediction_counts),
        "most_common_targets": _top_counts_from_histogram(target_counts),
    }


def _top_counts_from_histogram(counts: torch.Tensor, limit: int = 10) -> list[dict[str, int]]:
    top = torch.topk(counts, min(limit, counts.numel()))
    return [
        {"byte": int(byte_id), "count": int(count)}
        for byte_id, count in zip(top.indices.tolist(), top.values.tolist())
        if count
    ]


def _pairwise_summary(values: torch.Tensor) -> dict[str, float | int | None]:
    matrix = values.detach().float().reshape(values.shape[0], -1)
    count = int(matrix.shape[0])
    if count < 2:
        return {
            "samples": count,
            "mean_pairwise_cosine": None,
            "min_pairwise_cosine": None,
            "max_pairwise_cosine": None,
            "mean_pairwise_l2": None,
            "mean_channel_std": float(matrix.std(dim=0, unbiased=False).mean()),
        }
    normalized = F.normalize(matrix, dim=-1)
    cosine = normalized @ normalized.T
    upper = cosine[torch.triu(
        torch.ones_like(cosine, dtype=torch.bool), diagonal=1
    )]
    distances = torch.pdist(matrix)
    return {
        "samples": count,
        "mean_pairwise_cosine": float(upper.mean().cpu()),
        "min_pairwise_cosine": float(upper.min().cpu()),
        "max_pairwise_cosine": float(upper.max().cpu()),
        "mean_pairwise_l2": float(distances.mean().cpu()),
        "mean_channel_std": float(matrix.std(dim=0, unbiased=False).mean().cpu()),
    }


def _composer_forward_hook(
    accumulator: dict[int, dict[str, Any]],
    width: int,
):
    def hook(
        module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: torch.Tensor,
    ) -> None:
        if len(args) < 2:
            raise RuntimeError("FractalComposer hook did not receive both child states")
        left, right = args[0], args[1]
        level = kwargs.get("level")
        if level is None:
            if len(args) < 3:
                raise RuntimeError("FractalComposer hook cannot identify its scale")
            level = args[2]
        node_residual = kwargs.get("node_residual")
        if node_residual is None and len(args) >= 4:
            node_residual = args[3]

        operator_level = int(level)
        base_rule = module.base_rule.detach()
        scale_residual = module.level_residual[operator_level].detach()
        left_view = torch.roll(left, shifts=1, dims=-1)
        right_view = torch.roll(right, shifts=3, dims=-1)
        cross_view = torch.roll(left * right, shifts=5, dims=-1)

        # Attribute the exact preactivation to shared operator parameters,
        # level-specific residual parameters, and the node-local residual.
        shared_left = base_rule[0] * left_view
        shared_right = base_rule[1] * right_view
        shared_cross = base_rule[2] * cross_view
        if bool(getattr(module, "center_shared_signal", False)):
            shared_signal = shared_left + shared_right + shared_cross
            centering_correction = -shared_signal.mean(
                dim=-1, keepdim=True
            ).expand_as(left_view)
            # This tenth term is part of the executable operator, not a learned
            # parameter. Keeping it explicit makes the attribution sum exact.
            terms = {
                "shared_left": shared_left,
                "shared_right": shared_right,
                "shared_cross": shared_cross,
                "shared_signal_centering_correction": centering_correction,
                "level_left": scale_residual[0] * left_view,
                "level_right": scale_residual[1] * right_view,
                "level_cross": scale_residual[2] * cross_view,
                "shared_channel_bias": base_rule[3].expand_as(left_view),
                "level_channel_bias": scale_residual[3].expand_as(left_view),
            }
        else:
            terms = {
                "shared_left": shared_left,
                "level_left": scale_residual[0] * left_view,
                "shared_right": shared_right,
                "level_right": scale_residual[1] * right_view,
                "shared_cross": shared_cross,
                "level_cross": scale_residual[2] * cross_view,
                "shared_channel_bias": base_rule[3].expand_as(left_view),
                "level_channel_bias": scale_residual[3].expand_as(left_view),
            }
        if node_residual is None:
            terms["node_residual"] = torch.zeros_like(left_view)
        else:
            terms["node_residual"] = node_residual.expand_as(left_view)

        preactivation = torch.zeros_like(left_view)
        for contribution in terms.values():
            preactivation = preactivation + contribution
        pre = preactivation.detach().float().reshape(-1, width)
        post = output.detach().float().reshape(-1, width)
        entry = accumulator.setdefault(
            operator_level,
            {
                "calls": 0,
                "values": 0,
                "pre_sum": 0.0,
                "pre_square_sum": 0.0,
                "post_sum": 0.0,
                "post_square_sum": 0.0,
                "post_saturated": 0,
                "low_tanh_slope": 0,
                "channel_square_sum": torch.zeros(width, dtype=torch.float64),
                "term_stats": {
                    name: {"sum": 0.0, "square_sum": 0.0, "abs_sum": 0.0}
                    for name in terms
                },
            },
        )
        if set(entry["term_stats"]) != set(terms):
            raise RuntimeError("FractalComposer contribution terms changed within a level")
        entry["calls"] += 1
        entry["values"] += int(pre.numel())
        entry["pre_sum"] += float(pre.sum().cpu())
        entry["pre_square_sum"] += float(pre.square().sum().cpu())
        entry["post_sum"] += float(post.sum().cpu())
        entry["post_square_sum"] += float(post.square().sum().cpu())
        entry["post_saturated"] += int((post.abs() >= 0.95).sum().cpu())
        entry["low_tanh_slope"] += int(
            ((1.0 - post.square()) <= 0.10).sum().cpu()
        )
        entry["channel_square_sum"] += post.square().sum(dim=0).cpu().double()
        for name, contribution in terms.items():
            values = contribution.detach().float().reshape(-1, width)
            term_stats = entry["term_stats"][name]
            term_stats["sum"] += float(values.sum().cpu())
            term_stats["square_sum"] += float(values.square().sum().cpu())
            term_stats["abs_sum"] += float(values.abs().sum().cpu())

    return hook


def _finish_composer_stats(
    accumulator: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for level in sorted(accumulator):
        item = accumulator[level]
        count = item["values"]
        pre_mean = item["pre_sum"] / count
        post_mean = item["post_sum"] / count
        pre_rms = math.sqrt(item["pre_square_sum"] / count)
        post_rms = math.sqrt(item["post_square_sum"] / count)
        post_variance = max(0.0, post_rms**2 - post_mean**2)
        channel_rms = torch.sqrt(item["channel_square_sum"] / max(1, count // len(item["channel_square_sum"])))
        maximum = float(channel_rms.max()) if channel_rms.numel() else 0.0
        utilization = float((channel_rms > max(maximum * 0.02, 1e-8)).float().mean())
        result[str(level)] = {
            "calls": item["calls"],
            "activation_values": count,
            "preactivation_mean": pre_mean,
            "preactivation_rms": pre_rms,
            "output_mean": post_mean,
            "output_std": math.sqrt(post_variance),
            "output_rms": post_rms,
            "output_saturation_fraction_abs_ge_0_95": item["post_saturated"] / count,
            "tanh_slope_fraction_le_0_10": item["low_tanh_slope"] / count,
            "channel_utilization_over_2pct_of_max_rms": utilization,
            "preactivation_contribution_by_term": {
                name: {
                    "signed_mean": stats["sum"] / count,
                    "rms": math.sqrt(stats["square_sum"] / count),
                    "mean_absolute": stats["abs_sum"] / count,
                }
                for name, stats in item["term_stats"].items()
            },
            "contribution_means_sum_to_preactivation_mean": abs(
                sum(stats["sum"] / count for stats in item["term_stats"].values())
                - pre_mean
            ) <= 1e-5,
        }
    return result


def _gradient_summary(
    model: torch.nn.Module,
    components: list[dict[str, Any]],
) -> dict[str, Any]:
    named = list(model.named_parameters())
    parameters = [parameter for _, parameter in named]
    result: dict[str, Any] = {}

    for index, component in enumerate(components):
        gradients = torch.autograd.grad(
            component["loss"],
            parameters,
            retain_graph=index < len(components) - 1,
            allow_unused=True,
        )
        grad_by_name = {
            name: gradient for (name, _), gradient in zip(named, gradients)
        }

        def norm(name: str) -> float:
            gradient = grad_by_name.get(name)
            if gradient is None:
                return 0.0
            return float(torch.linalg.vector_norm(gradient.detach()).cpu())

        base = grad_by_name.get("composer.base_rule")
        level = grad_by_name.get("composer.level_residual")
        bit_atoms = grad_by_name.get("bit_atoms")
        query_names = ("query_gain", "query_shift", "query_bias", "logit_scale")
        query_norm = math.sqrt(sum(norm(name) ** 2 for name in query_names))
        total_norm = math.sqrt(
            sum(
                float(gradient.detach().double().square().sum().cpu())
                for gradient in gradients
                if gradient is not None
            )
        )
        result[component["name"]] = {
            "total_parameter_gradient_l2": total_norm,
            "bit_atoms_gradient_l2": (
                float(torch.linalg.vector_norm(bit_atoms.detach()).cpu())
                if bit_atoms is not None else 0.0
            ),
            "shared_base_rule_gradient_l2": norm("composer.base_rule"),
            "shared_base_rule_component_gradient_l2": (
                [float(torch.linalg.vector_norm(base[i].detach()).cpu()) for i in range(base.shape[0])]
                if base is not None else []
            ),
            "operator_level_residual_gradient_l2": (
                [float(torch.linalg.vector_norm(level[i].detach()).cpu()) for i in range(level.shape[0])]
                if level is not None else []
            ),
            "operator_level_residual_component_gradient_l2": (
                [
                    [float(torch.linalg.vector_norm(level[i, component].detach()).cpu()) for component in range(level.shape[1])]
                    for i in range(level.shape[0])
                ]
                if level is not None else []
            ),
            "bit_node_residual_gradient_l2": [
                norm(f"bit_node_residuals.{i}")
                for i in range(len(model.bit_node_residuals))
            ],
            "context_node_residual_gradient_l2": [
                norm(f"context_node_residuals.{i}")
                for i in range(len(model.context_node_residuals))
            ],
            "readout_gradient_l2": query_norm,
        }
    return result


def _residual_parameter_summary(model: torch.nn.Module) -> dict[str, Any]:
    def rms(parameter: torch.Tensor) -> float:
        return float(parameter.detach().float().square().mean().sqrt().cpu())

    base_rms = rms(model.composer.base_rule)
    return {
        "base_rule_rms": base_rms,
        "level_residuals": [
            {
                "level": i,
                "rms": rms(value),
                "rms_over_base_rule": rms(value) / max(base_rms, 1e-12),
            }
            for i, value in enumerate(model.composer.level_residual)
        ],
        "bit_node_residuals": [
            {"level": i, "rms": rms(value)}
            for i, value in enumerate(model.bit_node_residuals)
        ],
        "context_node_residuals": [
            {
                "level": i,
                "node_count": int(value.shape[0]),
                "rms": rms(value),
                "rms_over_base_rule": rms(value) / max(base_rms, 1e-12),
            }
            for i, value in enumerate(model.context_node_residuals)
        ],
        "logit_scale": float(model.logit_scale.detach().cpu()),
        "effective_logit_scale": float(
            torch.exp(model.logit_scale.detach().clamp(math.log(0.5), math.log(32.0))).cpu()
        ),
    }


def _evaluate_ablation(
    model: torch.nn.Module,
    batches_by_language: dict[str, list[torch.Tensor]],
    max_batches: int,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    original = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }
    parameter_digest_before = model_parameter_digest(model)
    variants = (
        "no_scale_residuals",
        "no_bit_node_residuals",
        "no_context_node_residuals",
        "no_all_residuals",
    )
    try:
        for variant in variants:
            model.load_state_dict(original, strict=True)
            with torch.no_grad():
                if variant in ("no_scale_residuals", "no_all_residuals"):
                    model.composer.level_residual.zero_()
                if variant in ("no_bit_node_residuals", "no_all_residuals"):
                    for parameter in model.bit_node_residuals:
                        parameter.zero_()
                if variant in ("no_context_node_residuals", "no_all_residuals"):
                    for parameter in model.context_node_residuals:
                        parameter.zero_()

            variant_report: dict[str, Any] = {}
            with torch.no_grad():
                for language, batches in batches_by_language.items():
                    accumulators: dict[str, dict[str, Any]] = {}
                    for windows in batches[:max_batches]:
                        components, _ = build_scale_components(model, windows)
                        for component in components:
                            bucket = accumulators.setdefault(
                                component["name"], _metric_accumulator()
                            )
                            _update_metrics(bucket, component)
                    variant_report[language] = {
                        name: _finish_metrics(bucket)
                        for name, bucket in accumulators.items()
                    }
            report[variant] = variant_report
    finally:
        model.load_state_dict(original, strict=True)

    parameter_digest_after = model_parameter_digest(model)
    if parameter_digest_after != parameter_digest_before:
        raise RuntimeError("Inference ablation did not restore the original parameters")
    report["restoration_verified"] = True
    report["parameter_digest_before"] = parameter_digest_before
    report["parameter_digest_after"] = parameter_digest_after
    return report


def diagnose_model_windows(
    model: torch.nn.Module,
    batches_by_language: dict[str, list[torch.Tensor]],
    *,
    gradient_probes: int = 1,
    ablate: bool = False,
) -> dict[str, Any]:
    if gradient_probes < 0:
        raise ValueError("gradient_probes must be non-negative")
    if not batches_by_language:
        raise ValueError("At least one language batch is required")

    original_mode = model.training
    before_digest = model_parameter_digest(model)
    model.eval()
    activation_accumulator: dict[int, dict[str, Any]] = {}
    hook = model.composer.register_forward_hook(
        _composer_forward_hook(activation_accumulator, model.config.width),
        with_kwargs=True,
    )

    language_reports: dict[str, Any] = {}
    gradient_samples: dict[str, dict[str, list[dict[str, Any]]]] = {}
    root_samples: dict[str, list[torch.Tensor]] = {}
    prototype_summary: dict[str, Any] | None = None

    try:
        for language, batches in batches_by_language.items():
            accumulators: dict[str, dict[str, Any]] = {}
            gradient_samples[language] = {}
            root_samples[language] = []
            for batch_index, windows in enumerate(batches):
                run_gradients = batch_index < gradient_probes
                context = torch.enable_grad() if run_gradients else torch.no_grad()
                with context:
                    components, roots = build_scale_components(model, windows)
                    for component in components:
                        bucket = accumulators.setdefault(
                            component["name"], _metric_accumulator()
                        )
                        _update_metrics(bucket, component)
                    root_samples[language].append(roots.detach().cpu())

                    if run_gradients:
                        gradient_values = _gradient_summary(model, components)
                        for scale_name, values in gradient_values.items():
                            gradient_samples[language].setdefault(
                                scale_name, []
                            ).append(values)

                    if prototype_summary is None:
                        prototypes = model.symbol_prototypes(windows.device)
                        prototype_summary = _pairwise_summary(prototypes)

            language_reports[language] = {
                "scales": {
                    name: _finish_metrics(bucket)
                    for name, bucket in accumulators.items()
                },
                "gradient_probe_batches": min(gradient_probes, len(batches)),
                "per_scale_gradient_l2": _average_gradient_records(
                    gradient_samples[language]
                ),
                "root_representation": _pairwise_summary(
                    torch.cat(root_samples[language], dim=0)
                ),
            }
    finally:
        hook.remove()
        model.train(original_mode)

    ablation_report = None
    if ablate:
        ablation_report = _evaluate_ablation(
            model,
            batches_by_language,
            max_batches=4,
        )

    after_digest = model_parameter_digest(model)
    if after_digest != before_digest:
        raise RuntimeError("Read-only diagnostics modified model parameters")

    return {
        "parameter_digest_before": before_digest,
        "parameter_digest_after": after_digest,
        "model_parameters_unchanged": True,
        "composer_activation_by_operator_level": _finish_composer_stats(
            activation_accumulator
        ),
        "residual_parameter_summary": _residual_parameter_summary(model),
        "byte_prototype_pairwise": prototype_summary,
        "languages": language_reports,
        "inference_ablations": ablation_report,
        "holdout_accessed": False,
    }


def _average_gradient_records(
    records: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for scale_name, items in records.items():
        if not items:
            continue
        scalar_keys = (
            "total_parameter_gradient_l2",
            "bit_atoms_gradient_l2",
            "shared_base_rule_gradient_l2",
            "readout_gradient_l2",
        )
        values: dict[str, Any] = {
            key: sum(float(item[key]) for item in items) / len(items)
            for key in scalar_keys
        }
        for key in (
            "operator_level_residual_gradient_l2",
            "shared_base_rule_component_gradient_l2",
            "bit_node_residual_gradient_l2",
            "context_node_residual_gradient_l2",
        ):
            lengths = {len(item[key]) for item in items}
            if len(lengths) != 1:
                raise RuntimeError(f"Inconsistent gradient vector length for {key}")
            values[key] = [
                sum(float(item[key][i]) for item in items) / len(items)
                for i in range(next(iter(lengths)))
            ]
        level_component_shapes = {
            (len(item["operator_level_residual_component_gradient_l2"]),
             len(item["operator_level_residual_component_gradient_l2"][0]))
            for item in items
            if item["operator_level_residual_component_gradient_l2"]
        }
        if len(level_component_shapes) > 1:
            raise RuntimeError("Inconsistent level-residual component gradient shape")
        if level_component_shapes:
            levels, components = next(iter(level_component_shapes))
            values["operator_level_residual_component_gradient_l2"] = [
                [
                    sum(
                        float(item["operator_level_residual_component_gradient_l2"][i][j])
                        for item in items
                    ) / len(items)
                    for j in range(components)
                ]
                for i in range(levels)
            ]
        else:
            values["operator_level_residual_component_gradient_l2"] = []
        values["probe_batches"] = len(items)
        result[scale_name] = values
    return result


def diagnose_checkpoint(
    checkpoint_path: Path,
    data_dir: Path,
    *,
    split: str,
    sample_count: int,
    batch_size: int,
    seed: int,
    device_name: str,
    gradient_probes: int,
    ablate: bool,
) -> dict[str, Any]:
    if split not in {"train", "validation"}:
        raise ValueError("Diagnostics may read train or validation only; test is reserved")
    checkpoint_input = checkpoint_path.expanduser()
    if checkpoint_input.is_symlink():
        raise ValueError("Checkpoint must not be a symlink")
    checkpoint = checkpoint_input.resolve(strict=True)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    data_input = data_dir.expanduser()
    if data_input.is_symlink():
        raise ValueError("Dataset directory must not be a symlink")
    data_root = data_input.resolve(strict=True)
    if not data_root.is_dir():
        raise NotADirectoryError(data_root)

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    checkpoint_sha = sha256_file(checkpoint)
    model, metadata, _ = load_fractal_rfs2(checkpoint, device=device)
    training_state = metadata.get("training_state", {})
    expected_manifest_sha = training_state.get("dataset_metadata_sha256")
    if not isinstance(expected_manifest_sha, str) or len(expected_manifest_sha) != 64:
        raise ValueError("Checkpoint has no valid dataset metadata SHA-256")
    metadata_path = data_root / "metadata.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise FileNotFoundError("Dataset metadata is missing or unsafe")
    observed_manifest_sha = sha256_file(metadata_path)
    if observed_manifest_sha != expected_manifest_sha:
        raise ValueError("Dataset manifest SHA-256 does not match the checkpoint")

    metadata_obj = json.loads(metadata_path.read_text(encoding="utf-8"))
    languages = dataset_languages(metadata_obj)
    split_hashes = training_state.get("dataset_split_hashes", {})
    streams, manifest_sha, _ = load_byte_streams(
        data_root,
        split,
        torch.device("cpu"),
        0,
        expected_metadata_sha256=expected_manifest_sha,
    )

    batches_by_language: dict[str, list[torch.Tensor]] = {}
    stream_hashes: dict[str, str] = {}
    sample_counts: dict[str, int] = {}
    for index, language in enumerate(languages):
        expected_split_sha = split_hashes.get(language, {}).get(split)
        observed_split_sha = metadata_obj["languages"][language][split]["sha256"]
        if expected_split_sha != observed_split_sha:
            raise ValueError(
                f"Checkpoint {split} stream hash does not match {language} dataset"
            )
        windows = sample_fixed_windows(
            streams[language],
            context_bytes=model.config.context_bytes,
            sample_count=sample_count,
            seed=seed + 1009 * index,
            device=device,
        )
        batches_by_language[language] = [
            windows[start : start + batch_size]
            for start in range(0, windows.shape[0], batch_size)
        ]
        stream_hashes[language] = observed_split_sha
        sample_counts[language] = int(windows.shape[0])

    diagnostics = diagnose_model_windows(
        model,
        batches_by_language,
        gradient_probes=gradient_probes,
        ablate=ablate,
    )
    return {
        "format": "HEL-FRACTAL-CHECKPOINT-DIAGNOSTIC-v1",
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_step": int(training_state.get("step", 0)),
        "checkpoint_best_validation_loss": float(
            training_state.get("best_validation_loss", float("nan"))
        ),
        "model_config": model.config_dict(),
        "parameter_count": model.parameter_count(),
        "dataset_manifest_sha256": manifest_sha,
        "split": split,
        "split_stream_sha256": stream_hashes,
        "sample_count_per_language": sample_counts,
        "seed": seed,
        "device": str(device),
        "precision": "FP32",
        "diagnostics": diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only multi-scale, activation, gradient and residual diagnostics "
            "for a HEL Fractal RFS2 checkpoint. The test split is never opened."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "validation"),
        default="validation",
    )
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--gradient-probes", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.samples <= 0 or args.batch_size <= 0:
        raise ValueError("--samples and --batch-size must be positive")
    if args.gradient_probes < 0:
        raise ValueError("--gradient-probes must be non-negative")

    report = diagnose_checkpoint(
        args.checkpoint,
        args.data_dir,
        split=args.split,
        sample_count=args.samples,
        batch_size=args.batch_size,
        seed=args.seed,
        device_name=args.device,
        gradient_probes=args.gradient_probes,
        ablate=args.ablate,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output is not None:
        output = args.output.expanduser()
        if output.is_symlink() or output.exists():
            raise FileExistsError(f"Refusing to overwrite diagnostic report: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(rendered)
            stream.write("\n")
        print(f"Diagnostic report saved: {output.name}")
        print(json.dumps({
            "checkpoint_step": report["checkpoint_step"],
            "split": report["split"],
            "sample_count_per_language": report["sample_count_per_language"],
            "model_parameters_unchanged": report["diagnostics"]["model_parameters_unchanged"],
            "holdout_accessed": report["diagnostics"]["holdout_accessed"],
        }, ensure_ascii=False, indent=2))
    else:
        print(rendered)


if __name__ == "__main__":
    main()
