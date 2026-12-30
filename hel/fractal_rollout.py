from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from hel.byte_sampling import UTF8Constraint, sample_token
from hel.fractal_context import build_training_aligned_context
from hel.fractal_instruct import EOS_ID


@dataclass(frozen=True)
class ByteGenerationResult:
    token_ids: list[int]
    stopped_on_eos: bool
    utf8_complete: bool
    context_resets: int
    requested_bytes: int
    partial_utf8_boundary_accepted: bool

    @property
    def reached_limit(self) -> bool:
        return len(self.token_ids) >= self.requested_bytes and not self.stopped_on_eos


def generate_answer_bytes(
    model: Any,
    prompt_ids: Sequence[int],
    *,
    max_new_bytes: int,
    sequence_bytes: int,
    device: torch.device,
    temperature: float = 0.8,
    top_k: int = 40,
    greedy: bool = False,
    seed: int | None = None,
    amp_enabled: bool = False,
    cache_budget_bytes: int | None = None,
    preserve_incomplete_utf8: bool = False,
) -> ByteGenerationResult:
    """Generate with HEL's production context policy and window-reset semantics.

    A new Fractal/KV state is prefetched at each target stride. The emitted
    answer itself is never truncated by the context builder.
    """
    max_new_bytes = int(max_new_bytes)
    sequence_bytes = int(sequence_bytes)
    if max_new_bytes < 1:
        raise ValueError("max_new_bytes must be positive")
    if sequence_bytes < 4:
        raise ValueError("sequence_bytes must be at least 4")

    prompt = [int(value) for value in prompt_ids]
    stride = sequence_bytes - max(1, sequence_bytes // 2)
    if stride < 1:
        raise ValueError("sequence_bytes produced an invalid generation stride")

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))

    was_training = bool(model.training)
    model.eval()
    generated: list[int] = []
    constraint = UTF8Constraint()
    context_resets = 0
    autocast_dtype = (
        torch.float16 if device.type == "cuda" else torch.bfloat16
    )

    try:
        with torch.inference_mode():
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=bool(amp_enabled),
            ):
                initial_context = build_training_aligned_context(
                    prompt, [], sequence_bytes
                )
                input_ids = torch.tensor(
                    [initial_context],
                    dtype=torch.long,
                    device=device,
                )
                logits, state = model.prefill(
                    input_ids,
                    cache_budget_bytes=cache_budget_bytes,
                )

                stopped_on_eos = False
                for _ in range(max_new_bytes):
                    if generated and len(generated) % stride == 0:
                        # Match the trainer's target-window boundary exactly.
                        window_context = build_training_aligned_context(
                            prompt, generated, sequence_bytes
                        )
                        window_input = torch.tensor(
                            [window_context],
                            dtype=torch.long,
                            device=device,
                        )
                        logits, state = model.prefill(
                            window_input,
                            cache_budget_bytes=cache_budget_bytes,
                        )
                        context_resets += 1

                    token_id = sample_token(
                        logits[0],
                        constraint,
                        greedy=greedy,
                        temperature=temperature,
                        top_k=top_k,
                        generator=generator,
                    )
                    if token_id == EOS_ID:
                        stopped_on_eos = True
                        break

                    before = len(generated)
                    generated.append(token_id)
                    constraint.accept(token_id, before)
                    logits, state = model.advance(token_id, state)
    finally:
        model.train(was_training)

    utf8_complete = constraint.pending == 0
    if constraint.pending and not preserve_incomplete_utf8:
        del generated[constraint.pending_start :]

    return ByteGenerationResult(
        token_ids=generated,
        stopped_on_eos=stopped_on_eos,
        utf8_complete=utf8_complete,
        context_resets=context_resets,
        requested_bytes=max_new_bytes,
        partial_utf8_boundary_accepted=bool(
            constraint.pending and preserve_incomplete_utf8
        ),
    )


def generate_answer_prefix(
    model: Any,
    prompt_ids: Sequence[int],
    *,
    prefix_bytes: int,
    sequence_bytes: int,
    device: torch.device,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int | None = None,
    amp_enabled: bool = False,
) -> ByteGenerationResult:
    """Generate an exact byte-count prefix; a stride may end mid UTF-8 scalar.

    HEL trains on raw byte windows, so preserving the exact generated byte
    history is more faithful than trimming a partial scalar at a target boundary.
    The UTF-8 state machine remains live throughout the rollout.
    """
    prefix_bytes = int(prefix_bytes)
    result = generate_answer_bytes(
        model,
        prompt_ids,
        max_new_bytes=prefix_bytes,
        sequence_bytes=sequence_bytes,
        device=device,
        temperature=temperature,
        top_k=top_k,
        greedy=False,
        seed=seed,
        amp_enabled=amp_enabled,
        preserve_incomplete_utf8=True,
    )
    if result.stopped_on_eos:
        return result
    return result


def build_self_conditioned_context(
    model: Any,
    dataset: Any,
    window: Sequence[int],
    *,
    sequence_bytes: int,
    device: torch.device,
    max_prefix_bytes: int,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int | None = None,
    amp_enabled: bool = False,
) -> tuple[list[int] | None, dict[str, Any]]:
    """Replace gold answer history with a genuine HEL rollout for one target window.

    The rollout starts at the original instruction and follows the same
    stride-boundary re-prefill policy as production generation. Gold target
    bytes are not changed. Only an eligible context is returned to the trainer.
    """
    if len(window) != 3:
        raise ValueError("A target window must be (record_id, start, end)")
    record_id, target_start, target_end = map(int, window)
    if record_id < 0 or record_id >= int(dataset.offsets.numel() - 1):
        raise IndexError("record_id is outside the dataset")
    sequence_bytes = int(sequence_bytes)
    max_prefix_bytes = int(max_prefix_bytes)
    target_length = target_end - target_start
    base = int(dataset.offsets[record_id])
    record_end = int(dataset.offsets[record_id + 1])
    record_length = record_end - base
    answer_start = int(dataset.answer_ranges[record_id, 0])
    answer_end = int(dataset.answer_ranges[record_id, 1])
    if (
        answer_start < 1
        or answer_end > record_length
        or target_start < answer_start
        or target_end > answer_end
        or target_length <= 0
    ):
        raise ValueError("Target window does not lie inside the record's answer range")

    prefix_bytes = target_start - answer_start
    stride = sequence_bytes - max(1, sequence_bytes // 2)
    report: dict[str, Any] = {
        "record_id": record_id,
        "prefix_bytes": prefix_bytes,
        "target_bytes": target_length,
        "context_resets": 0,
        "used": False,
        "reason": None,
    }
    if prefix_bytes <= 0:
        report["reason"] = "first-answer-window"
        return None, report
    if prefix_bytes > max_prefix_bytes:
        report["reason"] = "prefix-over-rollout-budget"
        return None, report
    if prefix_bytes % stride != 0:
        report["reason"] = "target-not-on-generation-stride"
        return None, report

    prompt_ids = [
        int(value)
        for value in dataset.tokens[base : base + answer_start].tolist()
    ]
    rollout = generate_answer_prefix(
        model,
        prompt_ids,
        prefix_bytes=prefix_bytes,
        sequence_bytes=sequence_bytes,
        device=device,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        amp_enabled=amp_enabled,
    )
    report["context_resets"] = int(rollout.context_resets)
    report["generated_bytes"] = len(rollout.token_ids)
    report["stopped_on_eos"] = bool(rollout.stopped_on_eos)
    report["utf8_complete"] = bool(rollout.utf8_complete)

    if rollout.stopped_on_eos:
        report["reason"] = "model-predicted-eos-before-target"
        return None, report
    report["partial_utf8_boundary_accepted"] = bool(
        rollout.partial_utf8_boundary_accepted
    )
    if len(rollout.token_ids) != prefix_bytes:
        report["reason"] = "rollout-did-not-cover-full-prefix"
        return None, report

    context = build_training_aligned_context(
        prompt_ids,
        rollout.token_ids,
        sequence_bytes,
        target_length=target_length,
    )
    teacher_context = build_training_aligned_context(
        prompt_ids,
        [
            int(value)
            for value in dataset.tokens[
                base + answer_start : base + target_start
            ].tolist()
        ],
        sequence_bytes,
        target_length=target_length,
    )
    if context == teacher_context:
        report["reason"] = "answer-history-not-visible-in-context"
        return None, report
    if len(context) > sequence_bytes - target_length + 1:
        raise RuntimeError("Self-conditioned context exceeds the target-window budget")
    if not context or context[0] != prompt_ids[0]:
        raise RuntimeError("Self-conditioned context lost the BOS marker")

    report["context_bytes"] = len(context)
    report["used"] = True
    report["reason"] = "self-conditioned"
    return context, report
