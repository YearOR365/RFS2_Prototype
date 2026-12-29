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



def _legacy_tiled_finish(
    block,
    events: torch.Tensor,
    token_positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    tile_layouts,
) -> torch.Tensor:
    """Reference path: run the block completion independently for every query tile."""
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
        tile_events = events.index_select(
            1, token_positions[tile.query_start : tile.query_end]
        )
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
        block._fractal_prefix_attention = types.MethodType(
            _legacy_tiled_finish, block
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
                msg=lambda message, name=name: f"{name}: {message}",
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
