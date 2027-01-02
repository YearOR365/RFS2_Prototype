from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from experiments.HEL_FRACTAL_01_MODEL import HELFractalConfig, HELFractalModel
from experiments.HEL_FRACTAL_01_TRAIN import FractalGraphFlow
from experiments.HEL_FRACTAL_01_ON_POLICY import build_on_policy_context, differentiable_next_byte_logits


def tiny_model() -> HELFractalModel:
    torch.manual_seed(7)
    return HELFractalModel(
        HELFractalConfig(context_bytes=8, width=8, center_shared_signal=True)
    )


def test_differentiable_logits_match_inference_for_power_of_two_context() -> None:
    model = tiny_model()
    context = torch.randint(0, 256, (3, 8), dtype=torch.uint8)
    expected = model.next_byte_logits(context)
    actual = differentiable_next_byte_logits(model, context)
    torch.testing.assert_close(actual, expected)
    assert actual.requires_grad


@pytest.mark.parametrize("context_length", [1, 3, 5, 7, 8])
def test_differentiable_logits_match_inference_for_ragged_context(context_length: int) -> None:
    model = tiny_model()
    context = torch.randint(0, 256, (2, context_length), dtype=torch.uint8)
    expected = model.next_byte_logits(context)
    actual = differentiable_next_byte_logits(model, context)
    torch.testing.assert_close(actual, expected)
    assert actual.shape == (2, 256)


def test_differentiable_logits_propagate_gradients_through_recursive_tree() -> None:
    model = tiny_model()
    context = torch.randint(0, 256, (4, 8), dtype=torch.uint8)
    target = torch.randint(0, 256, (4,), dtype=torch.long)
    loss = F.cross_entropy(differentiable_next_byte_logits(model, context), target)
    loss.backward()
    assert model.bit_atoms.grad is not None
    assert model.composer.base_rule.grad is not None
    assert model.query_gain.grad is not None
    assert torch.isfinite(model.bit_atoms.grad).all()
    assert torch.isfinite(model.composer.base_rule.grad).all()


def test_rollin_preserves_real_prefix_and_is_deterministic() -> None:
    model = tiny_model()
    windows = torch.randint(0, 256, (4, 9), dtype=torch.uint8)
    untouched = windows.clone()
    generator_a = torch.Generator(device="cpu").manual_seed(123)
    generator_b = torch.Generator(device="cpu").manual_seed(123)
    rolled_a = build_on_policy_context(
        model, windows, rollin_steps=3, temperature=0.9, top_k=16, generator=generator_a
    )
    rolled_b = build_on_policy_context(
        model, windows, rollin_steps=3, temperature=0.9, top_k=16, generator=generator_b
    )
    assert rolled_a.shape == (4, 8)
    assert rolled_a.dtype == torch.uint8
    assert torch.equal(rolled_a[:, :5], windows[:, :5])
    assert torch.equal(rolled_a, rolled_b)
    assert torch.equal(windows, untouched)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_rollin_zero_keeps_the_complete_real_context() -> None:
    model = tiny_model()
    windows = torch.randint(0, 256, (2, 9), dtype=torch.uint8)
    context = build_on_policy_context(model, windows, rollin_steps=0)
    assert torch.equal(context, windows[:, :-1])


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"rollin_steps": 8}, ValueError),
        ({"rollin_steps": -1}, ValueError),
        ({"rollin_steps": True}, TypeError),
        ({"rollin_steps": 1, "temperature": 0.0}, ValueError),
        ({"rollin_steps": 1, "top_k": 257}, ValueError),
    ],
)
def test_rollin_rejects_invalid_parameters(kwargs: dict, error: type[Exception]) -> None:
    model = tiny_model()
    windows = torch.randint(0, 256, (2, 9), dtype=torch.uint8)
    with pytest.raises(error):
        build_on_policy_context(model, windows, **kwargs)


def test_mixed_objective_performs_a_finite_fractal_graph_update() -> None:
    model = tiny_model()
    windows = torch.randint(0, 256, (4, 9), dtype=torch.uint8)
    initial_atoms = model.bit_atoms.detach().clone()

    model.zero_grad(set_to_none=True)
    teacher_loss, _ = model.training_loss(windows)
    mixed_context = build_on_policy_context(model, windows, rollin_steps=2, top_k=16)
    on_policy_logits = differentiable_next_byte_logits(model, mixed_context)
    on_policy_loss = F.cross_entropy(on_policy_logits, windows[:, -1].long())
    combined_loss = teacher_loss + 0.25 * on_policy_loss
    assert torch.isfinite(combined_loss)
    combined_loss.backward()

    flow = FractalGraphFlow(
        base_rule_lr_scale=0.5,
        residual_lr_scale=0.5,
        residual_l2=0.0005,
        scale_coupling=0.002,
        max_grad_norm=1.5,
    )
    grad_norm = flow.step(model, learning_rate=0.001)

    assert torch.isfinite(torch.tensor(grad_norm))
    assert not torch.equal(initial_atoms, model.bit_atoms.detach())
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
