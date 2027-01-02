from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
import torch

from experiments.HEL_FRACTAL_02_LARGE_CORPUS_BENCH import (
    FLOW_CONFIG,
    build_utf8_on_policy_context,
    context_prediction_information,
    empirical_unigram_byte_metrics,
    initialize_train_unigram_byte_bias,
    sample_utf8_windows,
    train_variant,
    valid_utf8_window_starts,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_root_focused_rollin_variant_trains_and_writes_rfs2(tmp_path: Path) -> None:
    torch.manual_seed(919)
    train_bytes = bytes((index * 37 + 11) % 256 for index in range(4096))
    validation_bytes = bytes(
        10 if index % 17 == 0 else (index * 53 + 7) % 256
        for index in range(1024)
    )
    train = torch.tensor(list(train_bytes), dtype=torch.uint8)
    validation = torch.tensor(list(validation_bytes), dtype=torch.uint8)

    metadata = {
        "languages": {
            "ru": {
                "train": {"sha256": _sha(train_bytes)},
                "validation": {"sha256": _sha(validation_bytes)},
            }
        }
    }

    result = train_variant(
        name="rootfocus64_test",
        context_bytes=8,
        width=8,
        center_shared_signal=True,
        positioned_bit_atoms=False,
        byte_logit_bias=False,
        steps=2,
        batch_size=2,
        learning_rate=0.0005,
        teacher_weight=0.25,
        root_focus_weight=1.0,
        on_policy_weight=1.0,
        max_rollin_steps=4,
        rollin_warmup_steps=2,
        train=train,
        validation=validation,
        data_dir=tmp_path / "dataset",
        dataset_sha="test-manifest-sha",
        metadata=metadata,
        output_dir=tmp_path / "run",
        seed=920,
        initial_state=None,
        validation_samples=8,
        eval_interval=1,
    )

    assert result["parameter_count"] > 0
    assert result["model_config"]["context_bytes"] == 8
    assert result["final_validation"]["windows"] == 8
    assert result["objective_weights"] == {
        "teacher_weight": 0.25,
        "root_focus_weight": 1.0,
        "on_policy_weight": 1.0,
    }
    assert result["utf8_constrained_rollin"] is False
    final_metrics = result["final_validation"]
    expected_composite = (
        0.25 * final_metrics["teacher_forcing_ce"]
        + final_metrics["root_focus_ce"]
        + final_metrics["on_policy_ce"]
    )
    assert abs(final_metrics["composite"] - expected_composite) < 1e-6
    assert final_metrics["selection_weights"] == result["objective_weights"]
    expected_comparable = (
        final_metrics["teacher_forcing_ce"]
        + 0.20 * final_metrics["on_policy_ce"]
    )
    assert abs(final_metrics["comparable_composite"] - expected_comparable) < 1e-6
    assert final_metrics["comparable_metric"] == (
        "common_teacher_forcing_ce_plus_0.20_common_unconstrained_on_policy_ce"
    )
    assert result["best_checkpoint"]["rfs2_verify_all"] == "passed"
    assert result["output_diagnostics"]["root_validation_logits"]["cross_entropy"] > 0
    assert result["generation"]
    assert (tmp_path / "run" / "candidates" / "rootfocus64_test" / "checkpoints" / "best.rfs2").is_file()
    assert (tmp_path / "run" / "candidates" / "rootfocus64_test" / "checkpoints" / "latest.rfs2").is_file()


def test_joint_positioned_bytebias_parent_conversion_and_provenance(tmp_path: Path) -> None:
    from experiments.HEL_FRACTAL_01_MODEL import (
        HELFractalConfig,
        HELFractalModel,
        load_fractal_rfs2,
    )
    from experiments.HEL_FRACTAL_01_TRAIN import save_checkpoint
    from experiments.HEL_FRACTAL_02_LARGE_CORPUS_BENCH import (
        load_positioned_parent_state,
    )
    from rfs2.reader import RFS2Reader

    torch.manual_seed(931)
    parent_model = HELFractalModel(
        HELFractalConfig(
            context_bytes=8,
            width=8,
            center_shared_signal=True,
            positioned_bit_atoms=True,
            byte_logit_bias=False,
        )
    )
    parent_path = tmp_path / "positioned-parent.rfs2"
    save_checkpoint(
        parent_path,
        parent_model,
        step=2000,
        best_validation_loss=1.0,
        bytes_seen=4096,
        config={
            "model": parent_model.config_dict(),
            "training": {
                "teacher_weight": 0.25,
                "root_focus_weight": 1.0,
                "on_policy_weight": 1.0,
                "max_rollin_steps": 64,
                "rollin_warmup_steps": 1000,
            },
        },
        dataset_metadata_sha256="manifest-sha",
        dataset_split_hashes={
            "ru": {
                "train": "train-sha",
                "validation": "validation-sha",
            }
        },
        optimizer_config=FLOW_CONFIG,
        device=torch.device("cpu"),
        candidate_metadata={
            "kind": "HEL Fractal 0.2 multi-work corpus candidate",
            "variant": "positioned128_rootfocus64",
        },
    )
    with RFS2Reader(parent_path) as reader:
        reader.verify_all()

    (
        parent_state,
        parent_sha,
        parent_candidate,
        parent_step,
        parent_bytes_seen,
    ) = load_positioned_parent_state(
        parent_path,
        expected_dataset_sha256="manifest-sha",
        expected_train_sha256="train-sha",
        expected_validation_sha256="validation-sha",
        expected_context_bytes=8,
        expected_width=8,
    )
    assert parent_sha == _sha(parent_path.read_bytes())
    assert parent_candidate["variant"] == "positioned128_rootfocus64"
    assert parent_step == 2000
    assert parent_bytes_seen == 4096
    assert parent_state["byte_logit_bias"].shape == (256,)
    assert torch.equal(
        parent_state["byte_logit_bias"],
        torch.zeros(256, dtype=torch.float32),
    )
    assert "bit_position_offsets" in parent_state

    combined_model = HELFractalModel(
        HELFractalConfig(
            context_bytes=8,
            width=8,
            center_shared_signal=True,
            positioned_bit_atoms=True,
            byte_logit_bias=True,
        )
    )
    combined_model.load_state_dict(parent_state, strict=True)
    assert combined_model.config.byte_logit_bias is True
    assert torch.equal(
        combined_model.bit_position_offsets,
        parent_model.bit_position_offsets,
    )
    assert torch.equal(
        combined_model.byte_logit_bias,
        torch.zeros(256, dtype=torch.float32),
    )

    with pytest.raises(ValueError, match="different dataset manifest"):
        load_positioned_parent_state(
            parent_path,
            expected_dataset_sha256="wrong-manifest",
            expected_train_sha256="train-sha",
            expected_validation_sha256="validation-sha",
            expected_context_bytes=8,
            expected_width=8,
        )
    with pytest.raises(ValueError, match="validation split hash"):
        load_positioned_parent_state(
            parent_path,
            expected_dataset_sha256="manifest-sha",
            expected_train_sha256="train-sha",
            expected_validation_sha256="wrong-validation",
            expected_context_bytes=8,
            expected_width=8,
        )


def test_joint_fine_tune_preserves_parent_step_and_bytes_seen(tmp_path: Path) -> None:
    from experiments.HEL_FRACTAL_01_MODEL import (
        HELFractalConfig,
        HELFractalModel,
        load_fractal_rfs2,
    )
    from experiments.HEL_FRACTAL_01_TRAIN import save_checkpoint
    from experiments.HEL_FRACTAL_02_LARGE_CORPUS_BENCH import (
        load_positioned_parent_state,
    )
    from rfs2.reader import RFS2Reader

    torch.manual_seed(941)
    train_bytes = bytes((index * 37 + 11) % 256 for index in range(4096))
    validation_bytes = bytes(
        10 if index % 20 == 19 else (index * 53 + 7) % 256
        for index in range(2048)
    )
    train = torch.tensor(list(train_bytes), dtype=torch.uint8)
    validation = torch.tensor(list(validation_bytes), dtype=torch.uint8)

    dataset_sha = "joint-test-manifest"
    train_sha = _sha(train_bytes)
    validation_sha = _sha(validation_bytes)
    metadata = {
        "languages": {
            "ru": {
                "train": {"sha256": train_sha},
                "validation": {"sha256": validation_sha},
            }
        }
    }

    parent_model = HELFractalModel(
        HELFractalConfig(
            context_bytes=8,
            width=8,
            center_shared_signal=True,
            positioned_bit_atoms=True,
            byte_logit_bias=False,
        )
    )
    parent_path = tmp_path / "positioned-parent.rfs2"
    parent_step = 2000
    parent_bytes_seen = 2_048_000
    save_checkpoint(
        parent_path,
        parent_model,
        step=parent_step,
        best_validation_loss=1.0,
        bytes_seen=parent_bytes_seen,
        config={
            "model": parent_model.config_dict(),
            "training": {
                "teacher_weight": 0.25,
                "root_focus_weight": 1.0,
                "on_policy_weight": 1.0,
                "max_rollin_steps": 64,
                "rollin_warmup_steps": 1000,
            },
        },
        dataset_metadata_sha256=dataset_sha,
        dataset_split_hashes={
            "ru": {"train": train_sha, "validation": validation_sha}
        },
        optimizer_config=FLOW_CONFIG,
        device=torch.device("cpu"),
        candidate_metadata={
            "kind": "HEL Fractal 0.2 multi-work corpus candidate",
            "variant": "positioned128_rootfocus64",
        },
    )

    initial_state, initial_sha, initial_candidate, initial_step, initial_bytes = (
        load_positioned_parent_state(
            parent_path,
            expected_dataset_sha256=dataset_sha,
            expected_train_sha256=train_sha,
            expected_validation_sha256=validation_sha,
            expected_context_bytes=8,
            expected_width=8,
        )
    )
    assert initial_sha == _sha(parent_path.read_bytes())
    assert initial_step == parent_step
    assert initial_bytes == parent_bytes_seen

    result = train_variant(
        name="positioned_bytebias_joint_test",
        context_bytes=8,
        width=8,
        center_shared_signal=True,
        positioned_bit_atoms=True,
        byte_logit_bias=True,
        steps=2,
        batch_size=2,
        learning_rate=0.0005,
        teacher_weight=0.25,
        root_focus_weight=1.0,
        on_policy_weight=1.0,
        max_rollin_steps=2,
        rollin_warmup_steps=2,
        train=train,
        validation=validation,
        data_dir=tmp_path / "dataset",
        dataset_sha=dataset_sha,
        metadata=metadata,
        output_dir=tmp_path / "joint-run",
        seed=942,
        initial_state=initial_state,
        initial_checkpoint_sha256=initial_sha,
        initial_checkpoint_candidate=initial_candidate,
        initial_step=initial_step,
        initial_bytes_seen=initial_bytes,
        validation_samples=8,
        eval_interval=1,
    )

    assert result["model_config"]["positioned_bit_atoms"] is True
    assert result["model_config"]["byte_logit_bias"] is True
    assert result["start_step"] == parent_step
    assert result["final_step"] == parent_step + 2
    assert result["steps_run"] == 2
    assert result["initial_bytes_seen"] == parent_bytes_seen
    assert result["initial_checkpoint_sha256"] == initial_sha

    best_path = (
        tmp_path / "joint-run" / "candidates"
        / "positioned_bytebias_joint_test" / "checkpoints" / "best.rfs2"
    )
    latest_path = (
        tmp_path / "joint-run" / "candidates"
        / "positioned_bytebias_joint_test" / "checkpoints" / "latest.rfs2"
    )
    with RFS2Reader(latest_path) as reader:
        reader.verify_all()
    latest_model, latest_metadata, _ = load_fractal_rfs2(latest_path, device="cpu")
    assert latest_model.config.positioned_bit_atoms is True
    assert latest_model.config.byte_logit_bias is True
    assert latest_metadata["training_state"]["step"] == parent_step + 2
    assert latest_metadata["training_state"]["bytes_seen"] == (
        parent_bytes_seen + 2 * 2 * 8
    )
    assert latest_metadata["candidate"]["initial_checkpoint_sha256"] == initial_sha
    assert best_path.is_file()


def test_utf8_constrained_rollin_trains_and_persists_its_objective(tmp_path: Path) -> None:
    from experiments.HEL_FRACTAL_01_MODEL import (
        HELFractalConfig,
        HELFractalModel,
        load_fractal_rfs2,
    )
    from rfs2.reader import RFS2Reader

    train_text = ("Это обучающий русский текст. Проверяем границы UTF-8.\n" * 160)
    validation_text = ("Проверочная выборка содержит другие строки текста.\n" * 120)
    train_bytes = train_text.encode("utf-8")
    validation_bytes = validation_text.encode("utf-8")
    train = torch.tensor(list(train_bytes), dtype=torch.uint8)
    validation = torch.tensor(list(validation_bytes), dtype=torch.uint8)

    starts = valid_utf8_window_starts(train, context_bytes=8)
    assert starts.numel() > 8
    for start in starts[:32].tolist():
        first = int(train[start])
        target = int(train[start + 8])
        assert first < 0x80 or 0xC2 <= first <= 0xF4
        assert target < 0x80 or 0xC2 <= target <= 0xF4

    windows = sample_utf8_windows(
        train, batch_size=4, context_bytes=8,
        generator=torch.Generator().manual_seed(151),
        valid_starts=starts,
    )
    model = HELFractalModel(
        HELFractalConfig(context_bytes=8, width=8, center_shared_signal=True)
    )
    rolled = build_utf8_on_policy_context(
        model,
        windows,
        rollin_steps=4,
        temperature=1.0,
        top_k=32,
        generator=torch.Generator().manual_seed(152),
    )
    assert rolled.shape == (4, 8)
    for row in rolled.tolist():
        bytes(row).decode("utf-8", errors="strict")

    metadata = {
        "languages": {
            "ru": {
                "train": {"sha256": _sha(train_bytes)},
                "validation": {"sha256": _sha(validation_bytes)},
            }
        }
    }
    result = train_variant(
        name="utf8rootfocus64_test",
        context_bytes=8,
        width=8,
        center_shared_signal=True,
        positioned_bit_atoms=False,
        byte_logit_bias=False,
        utf8_constrained_rollin=True,
        steps=2,
        batch_size=2,
        learning_rate=0.0005,
        teacher_weight=0.25,
        root_focus_weight=1.0,
        on_policy_weight=1.0,
        max_rollin_steps=4,
        rollin_warmup_steps=2,
        train=train,
        validation=validation,
        data_dir=tmp_path / "dataset",
        dataset_sha="utf8-test-manifest-sha",
        metadata=metadata,
        output_dir=tmp_path / "utf8-run",
        seed=153,
        initial_state=None,
        validation_samples=8,
        eval_interval=1,
    )

    assert result["utf8_constrained_rollin"] is True
    assert result["final_validation"]["utf8_constrained_rollin"] is True
    assert result["final_validation"]["common_windows"] == 8
    assert result["final_validation"]["windows"] == 8
    best_path = (
        tmp_path / "utf8-run" / "candidates"
        / "utf8rootfocus64_test" / "checkpoints" / "best.rfs2"
    )
    with RFS2Reader(best_path) as reader:
        reader.verify_all()
    restored, checkpoint_metadata, _ = load_fractal_rfs2(
        best_path, device="cpu"
    )
    assert restored.config.context_bytes == 8
    persisted_training = checkpoint_metadata["training_state"]["training_config"]
    assert persisted_training["utf8_constrained_rollin"] is True


def test_train_unigram_byte_bias_initialization_calibrates_mean_logits() -> None:
    from hel.fractal_text import HELFractalConfig, HELFractalModel

    model = HELFractalModel(
        HELFractalConfig(
            context_bytes=8,
            width=8,
            center_shared_signal=True,
            byte_logit_bias=True,
        )
    )
    train = torch.tensor(
        list((b"aaaaaaaaaaaaaaaaaaaaaaaa" + b"bbbbbbbbbbbb" + b" cccccc") * 16),
        dtype=torch.uint8,
    )
    assert model.byte_logit_bias is not None
    with torch.no_grad():
        model.byte_logit_bias.zero_()

    result = initialize_train_unigram_byte_bias(
        model,
        train,
        seed=177,
        calibration_windows=64,
        smoothing=1.0,
    )

    assert result["mode"] == "train_unigram_log_prior_calibrated_to_mean_model_logits"
    assert result["calibration_windows"] == 64
    assert result["train_bytes"] == train.numel()
    assert result["train_unigram_entropy_nats"] > 0.0
    assert torch.isfinite(model.byte_logit_bias).all()
    assert float(model.byte_logit_bias.abs().max()) > 0.0
    assert result["max_mean_logit_calibration_error"] < 1e-10
    assert math.isfinite(result["calibration_root_ce_before"])
    assert math.isfinite(result["calibration_root_ce_after"])


def test_empirical_unigram_baseline_uses_train_counts_only() -> None:
    train = torch.tensor([97, 97, 97, 98], dtype=torch.uint8)
    heldout = torch.tensor([97, 98, 98], dtype=torch.uint8)
    result = empirical_unigram_byte_metrics(train, heldout, smoothing=1.0)

    expected = -(
        (1.0 / 3.0) * math.log(4.0 / 260.0)
        + (2.0 / 3.0) * math.log(2.0 / 260.0)
    )
    assert result["most_common_train_byte"] == 97
    assert result["most_common_train_byte_frequency"] == 0.75
    assert result["heldout_top1_accuracy"] == pytest.approx(1.0 / 3.0)
    assert result["heldout_cross_entropy"] == pytest.approx(expected)
    assert result["source"] == "train split empirical byte frequencies only"


def test_zero_position_offsets_preserve_prior_byte_logits_exactly() -> None:
    from hel.fractal_text import HELFractalConfig, HELFractalModel

    torch.manual_seed(20270121)
    baseline = HELFractalModel(
        HELFractalConfig(
            context_bytes=128,
            width=32,
            center_shared_signal=True,
            byte_logit_bias=True,
        )
    )
    positioned = HELFractalModel(
        HELFractalConfig(
            context_bytes=128,
            width=32,
            center_shared_signal=True,
            positioned_bit_atoms=True,
            byte_logit_bias=True,
        )
    )
    positioned_state = positioned.state_dict()
    for name, value in baseline.state_dict().items():
        positioned_state[name] = value.detach().clone()
    positioned_state["bit_position_offsets"].zero_()
    positioned.load_state_dict(positioned_state, strict=True)

    contexts = torch.randint(
        0, 256, (19, 128), dtype=torch.uint8,
        generator=torch.Generator().manual_seed(20270122),
    )
    baseline.eval()
    positioned.eval()
    with torch.inference_mode():
        baseline_logits = baseline.next_byte_logits(contexts)
        positioned_logits = positioned.next_byte_logits(contexts)
        baseline_prototypes = baseline.symbol_prototypes(torch.device("cpu"))
        positioned_prototypes = positioned.symbol_prototypes(torch.device("cpu"))

    assert torch.equal(baseline_logits, positioned_logits)
    assert torch.equal(baseline_prototypes, positioned_prototypes)


def test_context_prediction_information_detects_static_and_contextual_heads() -> None:
    static_logits = torch.zeros((12, 256), dtype=torch.float32)
    static_information = context_prediction_information(static_logits)
    assert static_information["context_byte_mutual_information_nats"] == pytest.approx(
        0.0, abs=1e-7
    )

    contextual_logits = torch.full((12, 256), -8.0, dtype=torch.float32)
    contextual_logits[:6, 97] = 8.0
    contextual_logits[6:, 98] = 8.0
    contextual_information = context_prediction_information(contextual_logits)
    assert contextual_information["context_byte_mutual_information_nats"] > 0.5
    assert contextual_information["marginal_byte_entropy_nats"] > (
        contextual_information["mean_conditional_byte_entropy_nats"]
    )
