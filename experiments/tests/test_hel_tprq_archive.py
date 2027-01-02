from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.HEL_FRACTAL_01_MODEL import HELFractalConfig, HELFractalModel
from experiments.HEL_FRACTAL_01_TRAIN import save_checkpoint
from experiments.HEL_FRACTAL_02_TPRQ_RFS2 import convert_f32_checkpoint_to_tprq
from hel.fractal_text import load_fractal_rfs2
from rfs2.reader import RFS2Reader


FLOW_CONFIG = {
    "base_rule_lr_scale": 0.5,
    "residual_lr_scale": 0.5,
    "residual_l2": 0.0005,
    "scale_coupling": 0.002,
    "max_grad_norm": 1.5,
}


def _hierarchical_levels(*, width: int, leaf_rows: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    top_down = [rng.normal(0.0, 0.25, size=(1, width)).astype(np.float32)]
    while top_down[-1].shape[0] < leaf_rows:
        parent = top_down[-1]
        left_slope = rng.uniform(0.65, 1.05, size=(1, width)).astype(np.float32)
        right_slope = rng.uniform(-0.15, 0.45, size=(1, width)).astype(np.float32)
        left_bias = rng.normal(0.0, 0.03, size=(1, width)).astype(np.float32)
        right_bias = rng.normal(0.0, 0.03, size=(1, width)).astype(np.float32)
        left = parent * left_slope + left_bias + rng.normal(
            0.0, 0.001, size=parent.shape
        ).astype(np.float32)
        right = parent * right_slope + right_bias + rng.normal(
            0.0, 0.001, size=parent.shape
        ).astype(np.float32)
        children = np.empty((parent.shape[0] * 2, width), dtype=np.float32)
        children[0::2] = left
        children[1::2] = right
        top_down.append(children)
    return list(reversed(top_down))


def _make_source_checkpoint(path: Path) -> HELFractalModel:
    torch.manual_seed(2027)
    model = HELFractalModel(
        HELFractalConfig(
            context_bytes=128,
            width=128,
            center_shared_signal=True,
        )
    )
    context_levels = _hierarchical_levels(width=128, leaf_rows=64, seed=17)
    bit_levels = _hierarchical_levels(width=128, leaf_rows=4, seed=19)
    with torch.no_grad():
        for parameter, values in zip(model.context_node_residuals, context_levels):
            parameter.copy_(torch.from_numpy(values))
        for parameter, values in zip(model.bit_node_residuals, bit_levels):
            parameter.copy_(torch.from_numpy(values))

    save_checkpoint(
        path,
        model,
        step=100,
        best_validation_loss=3.0,
        bytes_seen=1_000_000,
        config={
            "model": model.config_dict(),
            "training": {
                "seed": 2027,
                "teacher_weight": 1.0,
                "root_focus_weight": 0.0,
                "on_policy_weight": 0.0,
            },
        },
        dataset_metadata_sha256="unit-test-manifest-sha",
        dataset_split_hashes={
            "ru": {
                "train": "unit-test-train-sha",
                "validation": "unit-test-validation-sha",
            }
        },
        optimizer_config=FLOW_CONFIG,
        device=torch.device("cpu"),
        runtime_state={"state.rng.cpu": torch.get_rng_state()},
    )
    return model


def test_tprq_archive_conversion_roundtrips_hel_model_and_rng(tmp_path: Path) -> None:
    source = tmp_path / "source-f32.rfs2"
    output = tmp_path / "quantized-tprq.rfs2"
    original_model = _make_source_checkpoint(source)
    _, _, source_runtime = load_fractal_rfs2(source, device="cpu")

    report = convert_f32_checkpoint_to_tprq(
        source,
        output,
        max_relative_rmse=0.15,
        outlier_percentile=99.5,
    )

    assert output.is_file()
    assert report["rfs2_verify_all"] == "passed"
    assert report["loader_roundtrip"] == "passed"
    assert report["runtime_state_names_preserved"] is True
    assert report["runtime_state_bit_exact"] is True
    assert report["codec_metadata"]["format"] == "TPRQ-0.1-RFS2-BUNDLE"
    assert report["codec_metadata"]["payload_tensor"] == "codec.tprq.payload"
    assert report["actual_parameter_tensor_payload_bytes"] < report["source_parameter_f32_bytes"]
    assert report["parameter_payload_compression_ratio"] > 1.0
    assert report["max_parameter_relative_l2_error"] <= 0.150001

    with RFS2Reader(output) as reader:
        verification = reader.verify_all()
        assert verification["tensor_count"] > 0
        metadata = reader.manifest["model"]
        assert metadata["parameter_codec"]["format"] == "TPRQ-0.1-RFS2-BUNDLE"
        assert reader.tensors["codec.tprq.payload"]["dtype"] == "U8"
        assert reader.tensors["param.logit_scale"]["shape"] == []

    restored, restored_metadata, restored_runtime = load_fractal_rfs2(
        output, device="cpu"
    )
    assert restored.config_dict() == original_model.config_dict()
    assert restored_metadata["training_state"]["step"] == 100
    assert set(restored_runtime) == {"state.rng.cpu"}
    assert torch.equal(
        source_runtime["state.rng.cpu"],
        restored_runtime["state.rng.cpu"],
    )
    assert restored.config.context_bytes == 128
    assert torch.equal(
        original_model.state_dict()["bit_atoms"],
        restored.state_dict()["bit_atoms"],
    )
    for name in original_model.state_dict():
        if not name.startswith(("context_node_residuals.", "bit_node_residuals.")):
            assert torch.equal(
                original_model.state_dict()[name],
                restored.state_dict()[name],
            )

    torch.manual_seed(90)
    contexts = torch.randint(0, 256, (8, 128), dtype=torch.uint8)
    with torch.inference_mode():
        baseline_logits = original_model.next_byte_logits(contexts)
        restored_logits = restored.next_byte_logits(contexts)
    assert torch.isfinite(restored_logits).all()
    assert baseline_logits.shape == restored_logits.shape == (8, 256)
    assert torch.isfinite(baseline_logits - restored_logits).all()


def test_tprq_archive_serializer_rejects_mismatched_live_model_schema(tmp_path: Path) -> None:
    source = tmp_path / "source-f32.rfs2"
    output = tmp_path / "quantized-tprq.rfs2"
    _make_source_checkpoint(source)
    convert_f32_checkpoint_to_tprq(
        source,
        output,
        max_relative_rmse=0.15,
    )
    model = HELFractalModel(
        HELFractalConfig(
            context_bytes=64,
            width=128,
            center_shared_signal=True,
        )
    )
    with RFS2Reader(output) as reader:
        reader.verify_all()
        metadata = reader.manifest["model"]
        codec = metadata["parameter_codec"]
        payload = reader.read_tensor(codec["payload_tensor"])
    from rfs2.tprq_archive import deserialize_hel_tprq_payload

    expected_shapes = {
        group: tuple(
            tuple(parameter.shape)
            for name, parameter in model.state_dict().items()
            if name.startswith(group + ".")
        )
        for group in codec["quantized_groups"]
    }
    with pytest.raises(ValueError, match="shape mismatch"):
        deserialize_hel_tprq_payload(
            codec,
            payload,
            expected_tree_shapes=expected_shapes,
        )


def test_legacy_f32_checkpoint_still_uses_original_loader_path(tmp_path: Path) -> None:
    source = tmp_path / "legacy-f32.rfs2"
    original_model = _make_source_checkpoint(source)
    with RFS2Reader(source) as reader:
        reader.verify_all()
        assert "parameter_codec" not in reader.manifest["model"]
    restored, metadata, runtime_state = load_fractal_rfs2(source, device="cpu")
    assert restored.config_dict() == original_model.config_dict()
    assert metadata.get("parameter_codec") is None
    assert set(runtime_state) == {"state.rng.cpu"}
    for name, parameter in original_model.state_dict().items():
        assert torch.equal(parameter, restored.state_dict()[name])
