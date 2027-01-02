from __future__ import annotations

import pytest
import torch

from experiments.HEL_FRACTAL_01_MODEL import HELFractalConfig, HELFractalModel
from experiments.HEL_FRACTAL_02_GENERATE import generate
from experiments.HEL_FRACTAL_02_LARGE_CORPUS_BENCH import append_rolling_context


def test_rolling_append_preserves_exact_context_length() -> None:
    context = bytes(range(128))
    for value in (0x20, 0xD0, 0xB0, 0xFF):
        context = append_rolling_context(context, value, 128)
        assert len(context) == 128
        assert context[-1] == value


def test_rolling_append_rejects_non_exact_context() -> None:
    with pytest.raises(ValueError):
        append_rolling_context(b"short", 0x20, 128)


def test_batch_and_stream_inference_match_at_trained_context_length() -> None:
    torch.manual_seed(7)
    model = HELFractalModel(
        HELFractalConfig(context_bytes=128, width=8, center_shared_signal=True)
    ).eval()
    context = torch.randint(0, 256, (1, 128), dtype=torch.uint8)
    batch_logits = model.next_byte_logits(context)

    state = model.new_stream_state()
    state.extend(bytes(context[0].tolist()))
    stream_logits = model.next_byte_logits_from_state(state)

    assert torch.allclose(batch_logits, stream_logits, atol=1e-6, rtol=1e-6)


def test_generator_refuses_untrained_short_context() -> None:
    model = HELFractalModel(
        HELFractalConfig(context_bytes=128, width=8, center_shared_signal=True)
    )
    with pytest.raises(ValueError, match="fixed 128-byte context"):
        generate(
            model,
            b"A" * 32,
            max_new_bytes=8,
            temperature=0.8,
            top_k=16,
            greedy=False,
            strict_utf8=True,
            seed=1,
        )


def test_generator_keeps_configured_context_and_emits_valid_utf8() -> None:
    torch.manual_seed(11)
    model = HELFractalModel(
        HELFractalConfig(context_bytes=128, width=8, center_shared_signal=True)
    )
    prompt = (b"A" * 127) + b"\n"
    generated = generate(
        model,
        prompt,
        max_new_bytes=8,
        temperature=0.8,
        top_k=16,
        greedy=False,
        strict_utf8=True,
        seed=3,
    )
    generated.decode("utf-8", errors="strict")
    assert len(generated) == 8
    assert model.config.context_bytes == 128
