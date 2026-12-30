from __future__ import annotations

from types import SimpleNamespace

import torch

from hel.byte_sampling import UTF8Constraint
from hel.fractal_context import build_training_aligned_context
from hel.fractal_instruct import BOS_ID, EOS_ID, PAD_ID
from hel.fractal_rollout import (
    build_self_conditioned_context,
    generate_answer_prefix,
)
from experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 import make_batch


class ConstantByteModel:
    """Tiny deterministic stand-in for the HEL prefill/advance interface."""

    def __init__(self, token_id: int = ord("a")) -> None:
        self.training = True
        self.token_id = int(token_id)
        self.prefill_contexts: list[list[int]] = []
        self.generated_count = 0

    def train(self, mode: bool = True):
        self.training = bool(mode)
        return self

    def eval(self):
        return self.train(False)

    def _logits(self) -> torch.Tensor:
        logits = torch.full((1, 259), -50.0)
        logits[0, self.token_id] = 50.0
        return logits

    def prefill(self, input_ids: torch.Tensor, *, cache_budget_bytes=None):
        self.prefill_contexts.append(
            [int(value) for value in input_ids[0].tolist()]
        )
        return self._logits(), {"position": int(input_ids.shape[1])}

    def advance(self, token_id: int, state):
        self.generated_count += 1
        return self._logits(), {"position": int(state["position"]) + 1}


class BoundaryByteModel(ConstantByteModel):
    """Emit one UTF-8 lead byte at the exact end of a synthetic window."""

    def _logits(self) -> torch.Tensor:
        logits = torch.full((1, 259), -50.0)
        token = 0xD0 if self.generated_count == 191 else ord("a")
        logits[0, token] = 50.0
        return logits


def make_dataset():
    prompt_bytes = ("Инструкция: " + "сохраняй исходный смысл. " * 16).encode("utf-8")
    answer_bytes = b"b" * 576
    answer_start = 1 + len(prompt_bytes)
    record = [BOS_ID, *prompt_bytes, *answer_bytes, EOS_ID]
    dataset = SimpleNamespace(
        tokens=torch.tensor(record, dtype=torch.int16),
        offsets=torch.tensor([0, len(record)], dtype=torch.long),
        answer_ranges=torch.tensor(
            [[answer_start, answer_start + len(answer_bytes) + 1]],
            dtype=torch.long,
        ),
        source_indices=torch.tensor([2], dtype=torch.int32),
    )
    return dataset, [BOS_ID, *prompt_bytes], answer_start


def check_utf8_constraint() -> None:
    constraint = UTF8Constraint()
    allowed = constraint.allowed_ids(torch.device("cpu"))
    assert bool(allowed[0xE2])
    constraint.accept(0xE2, 0)
    continuation = constraint.allowed_ids(torch.device("cpu"))
    assert int(continuation.sum().item()) == 64
    assert bool(continuation[0x80]) and bool(continuation[0xBF])
    constraint.accept(0x82, 1)
    constraint.accept(0xAC, 2)
    assert constraint.pending == 0


def check_partial_utf8_prefix_boundary() -> None:
    model = BoundaryByteModel()
    result = generate_answer_prefix(
        model,
        [BOS_ID, ord("x")],
        prefix_bytes=192,
        sequence_bytes=384,
        device=torch.device("cpu"),
        seed=17,
    )
    assert len(result.token_ids) == 192
    assert result.partial_utf8_boundary_accepted
    assert not result.utf8_complete
    assert result.token_ids[-1] == 0xD0
    assert model.training, "Rollout must restore the model's original training mode"


def check_training_aligned_rollout() -> None:
    dataset, prompt_ids, answer_start = make_dataset()
    sequence_bytes = 384
    window = (0, answer_start + 384, answer_start + 576)
    model = ConstantByteModel()

    context, rollout = build_self_conditioned_context(
        model,
        dataset,
        window,
        sequence_bytes=sequence_bytes,
        device=torch.device("cpu"),
        max_prefix_bytes=384,
        temperature=0.8,
        top_k=40,
        seed=20261230,
        amp_enabled=False,
    )
    assert context is not None, rollout
    assert rollout["used"] is True, rollout
    assert rollout["generated_bytes"] == 384
    assert rollout["context_resets"] == 1
    assert rollout["partial_utf8_boundary_accepted"] is False
    assert len(model.prefill_contexts) == 2, model.prefill_contexts
    assert model.training, "Rollout must restore the model's original training mode"
    assert context[0] == BOS_ID
    assert len(context) <= sequence_bytes - (window[2] - window[1]) + 1

    expected = build_training_aligned_context(
        prompt_ids,
        [ord("a")] * 384,
        sequence_bytes,
        target_length=window[2] - window[1],
    )
    assert context == expected
    assert PAD_ID in context
    assert context != build_training_aligned_context(
        prompt_ids,
        [ord("b")] * 384,
        sequence_bytes,
        target_length=window[2] - window[1],
    )

    sampler = torch.Generator(device="cpu").manual_seed(7)
    inputs, targets = make_batch(
        dataset,
        [window],
        sequence_bytes,
        sampler,
        torch.device("cpu"),
    )
    original_targets = targets.clone()
    original_inputs = inputs.clone()
    replacement = torch.tensor(context, dtype=torch.long)
    inputs[0, : len(context)].copy_(replacement)
    assert torch.equal(targets, original_targets), (
        "Self-conditioning must not replace or shift gold target bytes"
    )
    assert torch.equal(
        inputs[0, len(context) :],
        original_inputs[0, len(context) :],
    ), "Only the context prefix may be replaced"
    assert torch.equal(inputs[0, : len(context)], replacement)


def main() -> None:
    check_utf8_constraint()
    check_partial_utf8_prefix_boundary()
    check_training_aligned_rollout()
    print(
        "HEL SELF-CONDITION CPU SMOKE PASS | "
        "exact_prefix_bytes=384 context_resets=1 "
        "partial_utf8_boundary=preserved targets=gold-and-unchanged"
    )


if __name__ == "__main__":
    main()
