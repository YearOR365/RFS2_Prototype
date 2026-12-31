from __future__ import annotations

import torch

from hel.fractal_text import HELFractalConfig, HELFractalModel, load_fractal_rfs2
from experiments.HEL_FRACTAL_01_TRAIN import save_checkpoint


def _small_model() -> HELFractalModel:
    return HELFractalModel(HELFractalConfig(context_bytes=8, width=16))


def test_model_is_recursive_byte_model_without_transformer_layers() -> None:
    model = _small_model()
    assert model.parameter_count() > 0
    assert not any("attention" in name.lower() for name, _ in model.named_modules())
    assert not any("transformer" in name.lower() for name, _ in model.named_modules())
    assert not any(isinstance(module, torch.nn.Linear) for module in model.modules())


def test_multiscale_byte_loss_has_all_scales_and_gradients() -> None:
    model = _small_model()
    windows = torch.randint(0, 256, (2, 9), dtype=torch.uint8)
    loss, reports = model.training_loss(windows)
    assert torch.isfinite(loss)
    assert set(reports) == {"span_1", "span_2", "span_4", "span_8"}
    loss.backward()
    assert model.composer.base_rule.grad is not None
    assert torch.isfinite(model.composer.base_rule.grad).all()


def test_next_byte_logits_are_256_way_categorical_scores() -> None:
    model = _small_model()
    context = torch.randint(0, 256, (3, 8), dtype=torch.uint8)
    logits = model.next_byte_logits(context)
    assert logits.shape == (3, 256)
    assert torch.isfinite(logits).all()


def test_rfs2_checkpoint_roundtrip(tmp_path) -> None:
    model = _small_model()
    path = tmp_path / "fractal.rfs2"
    save_checkpoint(
        path,
        model,
        step=7,
        best_validation_loss=1.25,
        bytes_seen=1024,
        config={"training": {}},
        dataset_metadata_sha256="0" * 64,
        dataset_split_hashes={},
        optimizer_config={},
        device=torch.device("cpu"),
    )
    restored, metadata, _ = load_fractal_rfs2(path)
    assert metadata["model_format"] == "HEL-FRACTAL-MODEL"
    assert metadata["training_state"]["step"] == 7
    for name, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])
