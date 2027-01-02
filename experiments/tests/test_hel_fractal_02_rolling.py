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


def test_custom_rng_streams_roundtrip_through_official_rfs2(tmp_path) -> None:
    from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2
    from experiments.HEL_FRACTAL_01_TRAIN import save_checkpoint
    from rfs2.reader import RFS2Reader

    model = HELFractalModel(
        HELFractalConfig(context_bytes=8, width=8, center_shared_signal=True)
    )
    window_rng = torch.Generator(device="cpu").manual_seed(101)
    rollin_rng = torch.Generator(device="cpu").manual_seed(202)
    expected_window_state = window_rng.get_state().clone()
    expected_rollin_state = rollin_rng.get_state().clone()
    path = tmp_path / "rng-roundtrip.rfs2"

    save_checkpoint(
        path,
        model,
        step=0,
        best_validation_loss=1.0,
        bytes_seen=0,
        config={"model": model.config_dict(), "training": {"seed": 1}},
        dataset_metadata_sha256="manifest-sha",
        dataset_split_hashes={
            "ru": {"train": "train-sha", "validation": "validation-sha"}
        },
        optimizer_config={
            "base_rule_lr_scale": 0.5,
            "residual_lr_scale": 0.5,
            "residual_l2": 0.0005,
            "scale_coupling": 0.002,
            "max_grad_norm": 1.5,
        },
        device=torch.device("cpu"),
        runtime_state={
            "state.rng.cpu": torch.get_rng_state(),
            "state.rng.cpu.window": expected_window_state,
            "state.rng.cpu.rollin": expected_rollin_state,
        },
    )

    with RFS2Reader(path) as reader:
        reader.verify_all()
    restored, _, runtime = load_fractal_rfs2(path, device="cpu")
    assert restored.config == model.config
    assert torch.equal(runtime["state.rng.cpu.window"], expected_window_state)
    assert torch.equal(runtime["state.rng.cpu.rollin"], expected_rollin_state)


def test_batch_and_stream_inference_match_for_ragged_context_lengths() -> None:
    torch.manual_seed(19)
    model = HELFractalModel(
        HELFractalConfig(context_bytes=128, width=8, center_shared_signal=True)
    ).eval()
    data = torch.randint(0, 256, (128,), dtype=torch.uint8)
    state = model.new_stream_state()
    lengths = {1, 2, 3, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 127, 128}

    for length in range(1, 129):
        state.append(int(data[length - 1]))
        if length not in lengths:
            continue
        batch_logits = model.next_byte_logits(data[:length].unsqueeze(0))
        stream_logits = model.next_byte_logits_from_state(state)
        assert torch.allclose(
            batch_logits, stream_logits, atol=1e-6, rtol=1e-6
        ), f"batch/stream parity failed at context length {length}"


def test_positioned_bit_atoms_survive_topology_and_width_growth() -> None:
    torch.manual_seed(29)
    model = HELFractalModel(
        HELFractalConfig(
            context_bytes=8,
            width=8,
            center_shared_signal=True,
            positioned_bit_atoms=True,
        )
    )
    assert model.bit_position_offsets is not None
    assert model.bit_position_offsets.shape == (8, 2, 8)
    original_parameters = model.parameter_count()

    # Growing context must preserve the optional representation mode.
    model.next_byte_logits(
        torch.randint(0, 256, (1, 9), dtype=torch.uint8)
    )
    assert model.config.context_bytes == 16
    assert model.config.positioned_bit_atoms is True

    # Width growth must resize the positional atom tensor and keep it trainable.
    model.grow_width(16)
    assert model.config.width == 16
    assert model.config.positioned_bit_atoms is True
    assert model.bit_position_offsets is not None
    assert model.bit_position_offsets.shape == (8, 2, 16)
    assert model.parameter_count() > original_parameters
    logits = model.next_byte_logits(
        torch.randint(0, 256, (2, 16), dtype=torch.uint8)
    )
    assert logits.shape == (2, 256)
    assert torch.isfinite(logits).all()


def test_positioned_bit_atoms_rfs2_roundtrip(tmp_path) -> None:
    from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2
    from experiments.HEL_FRACTAL_01_TRAIN import save_checkpoint
    from rfs2.reader import RFS2Reader

    torch.manual_seed(31)
    model = HELFractalModel(
        HELFractalConfig(
            context_bytes=8,
            width=8,
            center_shared_signal=True,
            positioned_bit_atoms=True,
        )
    )
    path = tmp_path / "positioned-atoms.rfs2"
    save_checkpoint(
        path,
        model,
        step=3,
        best_validation_loss=1.0,
        bytes_seen=64,
        config={"model": model.config_dict(), "training": {"seed": 31}},
        dataset_metadata_sha256="manifest-sha",
        dataset_split_hashes={
            "ru": {"train": "train-sha", "validation": "validation-sha"}
        },
        optimizer_config={
            "base_rule_lr_scale": 0.5,
            "residual_lr_scale": 0.5,
            "residual_l2": 0.0005,
            "scale_coupling": 0.002,
            "max_grad_norm": 1.5,
        },
        device=torch.device("cpu"),
    )
    with RFS2Reader(path) as reader:
        reader.verify_all()
    restored, metadata, _ = load_fractal_rfs2(path, device="cpu")
    assert restored.config.positioned_bit_atoms is True
    assert restored.bit_position_offsets is not None
    assert torch.equal(
        restored.bit_position_offsets,
        model.bit_position_offsets,
    )
    assert restored.parameter_count() == model.parameter_count()


def test_positioned_bit_atom_offsets_receive_finite_gradients() -> None:
    torch.manual_seed(37)
    model = HELFractalModel(
        HELFractalConfig(
            context_bytes=8,
            width=8,
            center_shared_signal=True,
            positioned_bit_atoms=True,
        )
    )
    windows = torch.randint(0, 256, (4, 9), dtype=torch.uint8)
    loss, _ = model.training_loss(windows)
    loss.backward()
    assert model.bit_position_offsets is not None
    assert model.bit_position_offsets.grad is not None
    assert torch.isfinite(model.bit_position_offsets.grad).all()
    assert model.bit_position_offsets.grad.abs().sum().item() > 0


def test_byte_logit_bias_is_trainable_and_roundtrips_through_rfs2(tmp_path) -> None:
    from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2
    from experiments.HEL_FRACTAL_01_TRAIN import save_checkpoint
    from rfs2.reader import RFS2Reader

    torch.manual_seed(41)
    model = HELFractalModel(
        HELFractalConfig(
            context_bytes=8,
            width=8,
            center_shared_signal=True,
            byte_logit_bias=True,
        )
    )
    assert model.byte_logit_bias is not None
    assert model.byte_logit_bias.shape == (256,)

    windows = torch.randint(0, 256, (4, 9), dtype=torch.uint8)
    loss, _ = model.training_loss(windows)
    loss.backward()
    assert model.byte_logit_bias.grad is not None
    assert torch.isfinite(model.byte_logit_bias.grad).all()
    assert model.byte_logit_bias.grad.abs().sum().item() > 0

    model.next_byte_logits(torch.randint(0, 256, (1, 9), dtype=torch.uint8))
    assert model.config.byte_logit_bias is True
    expected_width_count = model.parameter_count_for_width(16)
    model.grow_width(16)
    assert model.config.byte_logit_bias is True
    assert model.parameter_count() == expected_width_count
    expected_bias = model.byte_logit_bias.detach().clone()

    path = tmp_path / "byte-logit-bias.rfs2"
    save_checkpoint(
        path,
        model,
        step=3,
        best_validation_loss=1.0,
        bytes_seen=64,
        config={"model": model.config_dict(), "training": {"seed": 41}},
        dataset_metadata_sha256="manifest-sha",
        dataset_split_hashes={
            "ru": {"train": "train-sha", "validation": "validation-sha"}
        },
        optimizer_config={
            "base_rule_lr_scale": 0.5,
            "residual_lr_scale": 0.5,
            "residual_l2": 0.0005,
            "scale_coupling": 0.002,
            "max_grad_norm": 1.5,
        },
        device=torch.device("cpu"),
    )
    with RFS2Reader(path) as reader:
        reader.verify_all()
    restored, _, _ = load_fractal_rfs2(path, device="cpu")
    assert restored.config.byte_logit_bias is True
    assert restored.byte_logit_bias is not None
    assert torch.equal(restored.byte_logit_bias, expected_bias)
