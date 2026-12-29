from __future__ import annotations

import argparse
import copy
import types

import torch
import torch.nn.functional as F

from hel.fractal_instruct import (
    HELFractalInstructModel,
    FractalPrefixMemoryState,
    _canonical_prefix_cover,
    _build_fractal_events,
    _get_fractal_event_geometry,
)


def check_prefix_cover() -> None:
    for length in range(0, 2049):
        cover = _canonical_prefix_cover(length)
        cursor = 0
        reconstructed = 0
        seen_levels: set[int] = set()
        for start, level, node_index in cover:
            size = 1 << level
            assert start == cursor, (length, cover, cursor)
            assert start % size == 0, (length, cover)
            assert node_index == start // size, (length, cover)
            assert level not in seen_levels, (length, cover)
            seen_levels.add(level)
            cursor += size
            reconstructed += size
        assert cursor == length and reconstructed == length, (length, cover)


def build_model(device: torch.device) -> HELFractalInstructModel:
    model = HELFractalInstructModel(
        width=96,
        heads=6,
        ff_mult=2,
        block_ranks=[24, 24],
        dropout=0.0,
        attention_mode="fractal-prefix",
        fractal_local_window=8,
        fractal_query_tile=16,
    ).to(device)
    return model



def check_selected_event_geometry() -> None:
    """Check that new tokens-first KV indices preserve every FPM prefix and mask."""
    for local_window, query_tile, length in ((8, 16, 43), (64, 128, 384)):
        summary_count = max(0, ((length - 1) // query_tile) * query_tile - local_window)
        geometry = _get_fractal_event_geometry(
            length, summary_count, device=torch.device("cpu"),
            local_window=local_window, query_tile=query_tile, prefix_mode=True,
        )
        assert geometry.selected_events is not None
        assert geometry.event_to_kv is not None
        assert geometry.selected_summary_nodes is not None
        assert geometry.selected_summary_times is not None
        assert geometry.selected_summary_levels is not None

        assert torch.equal(
            geometry.event_to_kv.index_select(0, geometry.token_positions),
            torch.arange(length, dtype=torch.long),
        )
        assert geometry.selected_events.numel() == (
            length + len(geometry.selected_summary_nodes)
        )
        if (local_window, query_tile, length) == (64, 128, 384):
            # Trace-grounded production layout: 574 total events -> 387 consumed.
            assert geometry.order.numel() == 574
            assert len(geometry.selected_summary_nodes) == 3
            assert geometry.selected_events.numel() == 387

        summary_event_positions = []
        for summary_index, (level, node_index) in enumerate(geometry.selected_summary_nodes):
            event_position = geometry.event_positions_by_level[level][node_index]
            summary_event_positions.append(event_position)
            assert int(geometry.event_to_kv[event_position]) == length + summary_index
            assert int(geometry.selected_summary_times[summary_index]) == int(geometry.times[event_position])
            assert int(geometry.selected_summary_levels[summary_index]) == int(geometry.levels[event_position])
        expected_selected = torch.cat(
            (geometry.token_positions, torch.stack(summary_event_positions))
        ) if summary_event_positions else geometry.token_positions
        assert torch.equal(geometry.selected_events, expected_selected)

        for tile in geometry.tiles:
            cutoff = max(0, tile.query_start - local_window)
            cover = _canonical_prefix_cover(cutoff)
            prefix_event_positions = torch.stack([
                geometry.event_positions_by_level[level][node_index]
                for _start, level, node_index in cover
            ]) if cover else torch.empty((0,), dtype=torch.long)
            prefix_kv = geometry.event_to_kv.index_select(0, prefix_event_positions) if cover else torch.empty((0,), dtype=torch.long)
            raw_kv = torch.arange(cutoff, tile.query_end, dtype=torch.long)
            assert torch.equal(tile.key_indices, torch.cat((prefix_kv, raw_kv)))

            raw_positions = torch.arange(cutoff, tile.query_end, dtype=torch.long)
            query_positions = torch.arange(tile.query_start, tile.query_end, dtype=torch.long)
            prefix_allowed = torch.ones(
                (tile.query_end - tile.query_start, len(cover)), dtype=torch.bool,
            )
            raw_allowed = raw_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
            assert torch.equal(tile.allowed, torch.cat((prefix_allowed, raw_allowed), dim=1))


def _legacy_tiled_finish_selected(
    block,
    events: torch.Tensor,
    token_count: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    tile_layouts,
) -> torch.Tensor:
    """Reference path: finish each token tile independently on tokens-first events."""
    chunks = []
    for tile in tile_layouts:
        selected_key = key.index_select(2, tile.key_indices)
        selected_value = value.index_select(2, tile.key_indices)
        attended = F.scaled_dot_product_attention(
            query[:, :, tile.query_start : tile.query_end, :],
            selected_key,
            selected_value,
            attn_mask=tile.allowed.unsqueeze(0).unsqueeze(0),
            dropout_p=block.dropout.p if block.training else 0.0,
        )
        tile_events = events[:, tile.query_start : tile.query_end, :]
        chunks.append(block._finish(tile_events, attended))
    return torch.cat(chunks, dim=1)


def check_fused_finish_parity(
    model: HELFractalInstructModel,
    device: torch.device,
) -> None:
    """The fused block tail must preserve forward values and gradients."""
    fused_model = copy.deepcopy(model).eval()
    tiled_model = copy.deepcopy(model).eval()
    for block in tiled_model.blocks:
        block._fractal_prefix_attention_selected_events = types.MethodType(
            _legacy_tiled_finish_selected, block
        )

    inputs = torch.randint(0, 256, (2, 43), dtype=torch.long, device=device)
    targets = torch.randint(0, 256, (2, 43), dtype=torch.long, device=device)
    fused_logits = fused_model(inputs)
    tiled_logits = tiled_model(inputs)
    torch.testing.assert_close(
        fused_logits,
        tiled_logits,
        rtol=2e-5,
        atol=2e-5,
    )

    fused_loss = F.cross_entropy(
        fused_logits.float().reshape(-1, fused_logits.shape[-1]),
        targets.reshape(-1),
    )
    tiled_loss = F.cross_entropy(
        tiled_logits.float().reshape(-1, tiled_logits.shape[-1]),
        targets.reshape(-1),
    )
    torch.testing.assert_close(fused_loss, tiled_loss, rtol=2e-5, atol=2e-5)
    fused_loss.backward()
    tiled_loss.backward()

    fused_parameters = dict(fused_model.named_parameters())
    tiled_parameters = dict(tiled_model.named_parameters())
    assert fused_parameters.keys() == tiled_parameters.keys()
    for name in fused_parameters:
        fused_grad = fused_parameters[name].grad
        tiled_grad = tiled_parameters[name].grad
        assert (fused_grad is None) == (tiled_grad is None), name
        if fused_grad is not None and tiled_grad is not None:
            torch.testing.assert_close(
                fused_grad,
                tiled_grad,
                rtol=3e-4,
                atol=3e-5,
                msg=f"gradient mismatch for {name}",
            )

def _legacy_full_event_fpm_forward(
    block,
    tokens: torch.Tensor,
    *,
    return_state: bool = False,
    cache_budget_bytes: int | None = None,
) -> torch.Tensor:
    """Reference FPM execution using the original full, time-sorted event tensor."""
    if return_state:
        raise AssertionError("legacy parity reference is training/eval-only")
    tokens = block.input_projection(tokens)
    length = int(tokens.shape[1])
    summary_count = max(
        0,
        ((length - 1) // block.fractal_query_tile)
        * block.fractal_query_tile
        - block.fractal_local_window,
    )
    geometry = _get_fractal_event_geometry(
        length,
        summary_count,
        device=tokens.device,
        local_window=block.fractal_local_window,
        query_tile=block.fractal_query_tile,
        prefix_mode=True,
    )
    (
        events,
        times,
        levels,
        _values_by_level,
        token_positions,
        _event_positions_by_level,
    ) = _build_fractal_events(
        tokens,
        block.fractal,
        summary_length=summary_count,
        geometry=geometry,
        selected_only=False,
    )
    events = block._add_position(events, times, levels)
    query, key, value = block._project_qkv(
        events,
        token_positions,
        geometry.selected_events,
    )
    attended_chunks = []
    for tile in geometry.tiles:
        selected_key = key.index_select(2, tile.key_indices)
        selected_value = value.index_select(2, tile.key_indices)
        attended_chunks.append(
            F.scaled_dot_product_attention(
                query[:, :, tile.query_start : tile.query_end, :],
                selected_key,
                selected_value,
                attn_mask=tile.allowed.unsqueeze(0).unsqueeze(0),
                dropout_p=0.0,
            )
        )
    joined_attended = torch.cat(attended_chunks, dim=2)
    token_events = events.index_select(1, token_positions)
    return block._finish(token_events, joined_attended)


def check_selected_event_projection_parity(device: torch.device) -> None:
    """Compare selected-event execution with the full-event reference incl. gradients."""
    policies = (
        # The small policy exercises many tile boundaries and summary levels.
        (8, 16, 43),
        # Production GTX 1650 geometry: 384 raw bytes, 64-byte local tail, 128-byte tiles.
        (64, 128, 384),
    )
    for local_window, query_tile, sequence_length in policies:
        optimized = HELFractalInstructModel(
            width=96,
            heads=6,
            ff_mult=2,
            block_ranks=[24, 24],
            dropout=0.0,
            attention_mode="fractal-prefix",
            fractal_local_window=local_window,
            fractal_query_tile=query_tile,
        ).to(device).eval()
        reference = copy.deepcopy(optimized)
        for block in reference.blocks:
            block.forward = types.MethodType(_legacy_full_event_fpm_forward, block)

        inputs = torch.randint(
            0, 256, (2, sequence_length), dtype=torch.long, device=device
        )
        targets = torch.randint(
            0, 256, (2, sequence_length), dtype=torch.long, device=device
        )

        optimized_embedded = optimized.embedding(inputs)
        reference_embedded = reference.embedding(inputs)
        optimized_embedded.retain_grad()
        reference_embedded.retain_grad()

        optimized_hidden = optimized_embedded
        for block in optimized.blocks:
            optimized_hidden = block(optimized_hidden)
        optimized_logits = optimized.lm_head(optimized.final_norm(optimized_hidden))

        reference_hidden = reference_embedded
        for block in reference.blocks:
            reference_hidden = block(reference_hidden)
        reference_logits = reference.lm_head(reference.final_norm(reference_hidden))

        torch.testing.assert_close(
            optimized_logits,
            reference_logits,
            rtol=3e-5,
            atol=3e-5,
            msg=(
                "selected-event logits differ from full-event reference "
                f"for window={local_window}, tile={query_tile}, length={sequence_length}"
            ),
        )
        optimized_loss = F.cross_entropy(
            optimized_logits.float().reshape(-1, optimized_logits.shape[-1]),
            targets.reshape(-1),
        )
        reference_loss = F.cross_entropy(
            reference_logits.float().reshape(-1, reference_logits.shape[-1]),
            targets.reshape(-1),
        )
        torch.testing.assert_close(
            optimized_loss,
            reference_loss,
            rtol=3e-5,
            atol=3e-5,
            msg="selected-event loss differs from full-event reference",
        )
        optimized_loss.backward()
        reference_loss.backward()

        optimized_parameters = dict(optimized.named_parameters())
        reference_parameters = dict(reference.named_parameters())
        assert optimized_parameters.keys() == reference_parameters.keys()
        for name in optimized_parameters:
            actual = optimized_parameters[name].grad
            expected = reference_parameters[name].grad
            assert (actual is None) == (expected is None), name
            if actual is not None and expected is not None:
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=5e-4,
                    atol=5e-5,
                    msg=f"selected-event gradient mismatch for {name}",
                )
        torch.testing.assert_close(
            optimized_embedded.grad,
            reference_embedded.grad,
            rtol=5e-4,
            atol=5e-5,
            msg="selected-event input activation gradient mismatch",
        )


def check_forward_backward(model: HELFractalInstructModel, device: torch.device) -> None:
    model.train()
    inputs = torch.randint(0, 256, (2, 43), dtype=torch.long, device=device)
    targets = torch.randint(0, 256, (2, 43), dtype=torch.long, device=device)
    logits = model(inputs)
    assert tuple(logits.shape) == (2, 43, 259), tuple(logits.shape)
    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
    )
    assert torch.isfinite(loss), float(loss.detach().cpu())
    loss.backward()
    gradients = [
        parameter.grad for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    assert gradients, "no trainable parameter received a gradient"
    assert all(bool(torch.isfinite(grad).all()) for grad in gradients), (
        "non-finite gradient detected"
    )


@torch.no_grad()
def check_causality(model: HELFractalInstructModel, device: torch.device) -> None:
    model.eval()
    original = torch.randint(0, 256, (1, 47), dtype=torch.long, device=device)
    changed = original.clone()
    changed[:, 25:] = torch.randint(0, 256, (1, 22), dtype=torch.long, device=device)
    first = model(original)
    second = model(changed)
    torch.testing.assert_close(
        first[:, :25, :],
        second[:, :25, :],
        rtol=2e-5,
        atol=2e-5,
    )


@torch.no_grad()
def check_prefill_advance_parity(
    model: HELFractalInstructModel,
    device: torch.device,
) -> None:
    model.eval()
    sequence = torch.randint(0, 256, (1, 15), dtype=torch.long, device=device)
    full_logits = model(sequence)[:, -1, :]
    prefill_logits, state = model.prefill(sequence)
    torch.testing.assert_close(
        prefill_logits,
        full_logits,
        rtol=2e-5,
        atol=2e-5,
    )

    for position in range(15, 54):
        next_byte = (position * 37 + 11) % 256
        step_logits, state = model.advance(next_byte, state)
        appended = torch.tensor([[next_byte]], dtype=torch.long, device=device)
        sequence = torch.cat((sequence, appended), dim=1)
        reference_logits = model(sequence)[:, -1, :]
        torch.testing.assert_close(
            step_logits,
            reference_logits,
            rtol=5e-5,
            atol=5e-5,
        )
        for cache in state.caches:
            assert isinstance(cache, FractalPrefixMemoryState)
            assert len(cache.local) <= cache.local_window + cache.query_tile
            assert cache.prefix_length + len(cache.local) == state.position
            cache.check_budget()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministic CPU/CUDA smoke checks for HEL Fractal Prefix Memory."
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    check_prefix_cover()
    check_selected_event_geometry()
    check_selected_event_projection_parity(device)
    model = build_model(device)
    check_fused_finish_parity(model, device)
    check_forward_backward(model, device)
    model.zero_grad(set_to_none=True)
    check_causality(model, device)
    check_prefill_advance_parity(model, device)

    print(
        "HEL FRACTAL PREFIX MEMORY SMOKE PASS "
        f"| device={device.type} | parameters={model.parameter_count():,} "
        f"| local_window={model.fractal_local_window} "
        f"| query_tile={model.fractal_query_tile}",
        flush=True,
    )


if __name__ == "__main__":
    main()
