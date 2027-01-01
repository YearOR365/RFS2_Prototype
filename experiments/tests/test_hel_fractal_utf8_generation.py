import pytest
import torch

from experiments.HEL_FRACTAL_01_GENERATE import (
    UTF8DecoderState,
    constrain_next_byte_logits,
)


def test_budget_does_not_start_a_code_point_that_cannot_finish():
    state = UTF8DecoderState()

    one_byte = state.allowed_next_bytes(1)
    assert one_byte == tuple(range(0x00, 0x80))

    two_bytes = state.allowed_next_bytes(2)
    assert 0xC2 in two_bytes
    assert 0xDF in two_bytes
    assert 0xE0 not in two_bytes
    assert 0xF0 not in two_bytes

    three_bytes = state.allowed_next_bytes(3)
    assert 0xE0 in three_bytes
    assert 0xEF in three_bytes
    assert 0xF0 not in three_bytes

    four_bytes = state.allowed_next_bytes(4)
    assert 0xF0 in four_bytes
    assert 0xF4 in four_bytes


@pytest.mark.parametrize(
    ("leading", "first_min", "first_max", "continuations"),
    [
        (0xC2, 0x80, 0xBF, 1),
        (0xDF, 0x80, 0xBF, 1),
        (0xE0, 0xA0, 0xBF, 2),
        (0xE1, 0x80, 0xBF, 2),
        (0xED, 0x80, 0x9F, 2),
        (0xEF, 0x80, 0xBF, 2),
        (0xF0, 0x90, 0xBF, 3),
        (0xF1, 0x80, 0xBF, 3),
        (0xF4, 0x80, 0x8F, 3),
    ],
)
def test_leading_bytes_set_the_exact_continuation_range(
    leading, first_min, first_max, continuations
):
    state = UTF8DecoderState()
    state.consume(leading)
    assert state.continuation_bytes_remaining == continuations
    assert state.allowed_next_bytes(continuations) == tuple(
        range(first_min, first_max + 1)
    )

    state.consume(first_min)
    if continuations > 1:
        assert state.allowed_next_bytes(continuations - 1) == tuple(
            range(0x80, 0xC0)
        )
        for _ in range(continuations - 1):
            state.consume(0x80)
    assert state.is_complete


@pytest.mark.parametrize("leading", [0x80, 0xBF, 0xC0, 0xC1, 0xF5, 0xFF])
def test_invalid_leading_bytes_are_rejected(leading):
    with pytest.raises(ValueError):
        UTF8DecoderState().consume(leading)


@pytest.mark.parametrize(
    ("leading", "invalid_continuation"),
    [
        (0xE0, 0x9F),  # Overlong three-byte encoding.
        (0xED, 0xA0),  # UTF-16 surrogate range.
        (0xF0, 0x8F),  # Overlong four-byte encoding.
        (0xF4, 0x90),  # Code points above U+10FFFF.
    ],
)
def test_overlong_surrogate_and_out_of_range_sequences_are_rejected(
    leading, invalid_continuation
):
    state = UTF8DecoderState()
    state.consume(leading)
    with pytest.raises(ValueError):
        state.consume(invalid_continuation)


def test_pending_sequence_is_rejected_when_budget_cannot_finish_it():
    state = UTF8DecoderState()
    state.consume(0xE0)
    assert state.allowed_next_bytes(1) == ()
    assert state.allowed_next_bytes(2) == tuple(range(0xA0, 0xC0))


def test_valid_unicode_boundary_values_complete_without_replacements():
    text = "A\x00я\u07FF€\u0800😀\U0010FFFF"
    encoded = text.encode("utf-8")
    state = UTF8DecoderState()

    for index, value in enumerate(encoded):
        assert value in state.allowed_next_bytes(len(encoded) - index)
        state.consume(value)

    assert state.is_complete
    assert encoded.decode("utf-8") == text


def test_logits_mask_invalid_bytes_before_sampling():
    logits = torch.arange(256, dtype=torch.float32)
    state = UTF8DecoderState()
    restricted = constrain_next_byte_logits(logits, state, remaining_budget=1)

    assert torch.equal(restricted[:0x80], logits[:0x80])
    assert torch.isneginf(restricted[0x80:]).all()

    state.consume(0xE0)
    restricted_continuation = constrain_next_byte_logits(
        logits, state, remaining_budget=2
    )
    assert torch.isneginf(restricted_continuation[:0xA0]).all()
    assert torch.equal(
        restricted_continuation[0xA0:0xC0], logits[0xA0:0xC0]
    )
    assert torch.isneginf(restricted_continuation[0xC0:]).all()
