from __future__ import annotations

import math

import pytest
import torch

from experiments.HEL_FRACTAL_01_DIAGNOSE import (
    build_scale_components,
    diagnose_model_windows,
    model_parameter_digest,
    sample_fixed_windows,
)
from hel.fractal_text import HELFractalConfig, HELFractalModel


def _small_model(context_bytes: int = 8, width: int = 16) -> HELFractalModel:
    return HELFractalModel(
        HELFractalConfig(context_bytes=context_bytes, width=width)
    )


@pytest.mark.parametrize("context_bytes", [8, 9])
def test_scale_diagnostic_reproduces_canonical_training_loss(context_bytes: int) -> None:
    torch.manual_seed(101)
    model = _small_model(context_bytes=context_bytes)
    windows = torch.randint(
        0, 256, (3, context_bytes + 1), dtype=torch.uint8
    )

    canonical_loss, canonical_scales = model.training_loss(windows)
    components, roots = build_scale_components(model, windows)

    reconstructed_loss = torch.stack(
        [component["loss"] for component in components]
    ).mean()

    assert torch.allclose(reconstructed_loss, canonical_loss, atol=1e-7, rtol=1e-7)
    assert roots.shape == (3, model.config.width)
    assert set(canonical_scales) == {
        component["name"] for component in components
    }
    for component in components:
        assert torch.allclose(
            component["loss"].detach(),
            canonical_scales[component["name"]],
            atol=1e-7,
            rtol=1e-7,
        )


def test_diagnostics_measure_scales_gradients_and_restore_ablations() -> None:
    torch.manual_seed(2027)
    model = _small_model(context_bytes=9)
    windows = torch.randint(0, 256, (4, 10), dtype=torch.uint8)
    before = model_parameter_digest(model)
    was_training = model.training

    report = diagnose_model_windows(
        model,
        {"ru": [windows]},
        gradient_probes=1,
        ablate=True,
    )

    assert report["model_parameters_unchanged"] is True
    assert report["parameter_digest_before"] == before
    assert report["parameter_digest_after"] == before
    assert model_parameter_digest(model) == before
    assert model.training is was_training
    assert report["holdout_accessed"] is False

    ru = report["languages"]["ru"]
    assert set(ru["scales"]) == {
        "span_1", "span_2", "span_4", "span_8", "span_9"
    }
    assert set(ru["per_scale_gradient_l2"]) == set(ru["scales"])
    assert ru["root_representation"]["samples"] == 4

    operator_stats = report["composer_activation_by_operator_level"]
    assert set(operator_stats) == {str(level) for level in range(7)}
    expected_terms = {
        "shared_left", "level_left",
        "shared_right", "level_right",
        "shared_cross", "level_cross",
        "shared_channel_bias", "level_channel_bias",
        "node_residual",
    }
    for stats in operator_stats.values():
        for key in (
            "preactivation_rms",
            "output_rms",
            "output_saturation_fraction_abs_ge_0_95",
            "tanh_slope_fraction_le_0_10",
            "channel_utilization_over_2pct_of_max_rms",
        ):
            assert math.isfinite(stats[key])
        assert stats["contribution_means_sum_to_preactivation_mean"] is True
        contribution_stats = stats["preactivation_contribution_by_term"]
        assert set(contribution_stats) == expected_terms
        assert math.isclose(
            sum(item["signed_mean"] for item in contribution_stats.values()),
            stats["preactivation_mean"],
            abs_tol=1e-5,
        )

    span_root_gradients = ru["per_scale_gradient_l2"]["span_9"]
    assert len(span_root_gradients["shared_base_rule_component_gradient_l2"]) == 4
    level_component_gradients = span_root_gradients[
        "operator_level_residual_component_gradient_l2"
    ]
    assert len(level_component_gradients) == model.config.total_levels
    assert all(len(row) == 4 for row in level_component_gradients)

    residuals = report["residual_parameter_summary"]
    assert residuals["base_rule_rms"] > 0
    assert len(residuals["context_node_residuals"]) == 4
    ablations = report["inference_ablations"]
    assert ablations["restoration_verified"] is True
    assert ablations["parameter_digest_before"] == before
    assert ablations["parameter_digest_after"] == before
    assert set(ablations) >= {
        "no_scale_residuals",
        "no_bit_node_residuals",
        "no_context_node_residuals",
        "no_all_residuals",
    }




def test_centered_composer_attribution_includes_centering_correction() -> None:
    from experiments.HEL_FRACTAL_01_DIAGNOSE import (
        _composer_forward_hook,
        _finish_composer_stats,
    )
    from hel.fractal_text import FractalComposer

    torch.manual_seed(4041)
    composer = FractalComposer(
        width=16,
        total_levels=1,
        center_shared_signal=True,
    )
    left = torch.randn(3, 5, 16)
    right = torch.randn(3, 5, 16)
    node_residual = torch.randn(1, 5, 16) * 0.02
    with torch.no_grad():
        composer.base_rule.copy_(torch.randn_like(composer.base_rule) * 0.2)
        composer.level_residual[0].copy_(
            torch.randn_like(composer.level_residual[0]) * 0.03
        )

    accumulator: dict[int, dict] = {}
    handle = composer.register_forward_hook(
        _composer_forward_hook(accumulator, width=16),
        with_kwargs=True,
    )
    try:
        actual = composer(
            left,
            right,
            level=0,
            node_residual=node_residual,
        )
    finally:
        handle.remove()

    left_view = torch.roll(left, shifts=1, dims=-1)
    right_view = torch.roll(right, shifts=3, dims=-1)
    cross_view = torch.roll(left * right, shifts=5, dims=-1)
    shared = (
        composer.base_rule[0] * left_view
        + composer.base_rule[1] * right_view
        + composer.base_rule[2] * cross_view
    )
    level = composer.level_residual[0]
    expected_preactivation = (
        shared
        - shared.mean(dim=-1, keepdim=True)
        + level[0] * left_view
        + level[1] * right_view
        + level[2] * cross_view
        + composer.base_rule[3]
        + level[3]
        + node_residual
    )
    assert torch.allclose(actual, torch.tanh(expected_preactivation), atol=1e-7, rtol=1e-7)

    stats = _finish_composer_stats(accumulator)["0"]
    contributions = stats["preactivation_contribution_by_term"]
    assert set(contributions) == {
        "shared_left",
        "shared_right",
        "shared_cross",
        "shared_signal_centering_correction",
        "level_left",
        "level_right",
        "level_cross",
        "shared_channel_bias",
        "level_channel_bias",
        "node_residual",
    }
    assert math.isclose(
        stats["preactivation_mean"],
        float(expected_preactivation.mean().detach()),
        abs_tol=1e-6,
    )
    assert math.isclose(
        stats["preactivation_rms"],
        float(expected_preactivation.square().mean().sqrt().detach()),
        abs_tol=1e-6,
    )
    assert stats["contribution_means_sum_to_preactivation_mean"] is True



def test_window_sampling_is_deterministic_without_replacement() -> None:
    stream = torch.arange(2048, dtype=torch.int64).remainder(256).to(torch.uint8)
    first = sample_fixed_windows(
        stream,
        context_bytes=8,
        sample_count=32,
        seed=17,
        device=torch.device("cpu"),
    )
    second = sample_fixed_windows(
        stream,
        context_bytes=8,
        sample_count=32,
        seed=17,
        device=torch.device("cpu"),
    )
    assert torch.equal(first, second)
    assert first.shape == (32, 9)
    assert len({tuple(row.tolist()) for row in first}) == 32


def test_checkpoint_diagnostic_rejects_reserved_test_before_io(tmp_path) -> None:
    from experiments.HEL_FRACTAL_01_DIAGNOSE import diagnose_checkpoint

    with pytest.raises(ValueError, match="train or validation only"):
        diagnose_checkpoint(
            tmp_path / "does-not-exist.rfs2",
            tmp_path / "does-not-exist-dataset",
            split="test",
            sample_count=8,
            batch_size=2,
            seed=1,
            device_name="cpu",
            gradient_probes=0,
            ablate=False,
        )
