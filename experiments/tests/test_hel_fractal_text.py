from __future__ import annotations

import math
import pytest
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


def test_non_power_of_two_context_has_ragged_multiscale_loss() -> None:
    model = HELFractalModel(HELFractalConfig(context_bytes=9, width=16))
    windows = torch.randint(0, 256, (2, 10), dtype=torch.uint8)
    loss, reports = model.training_loss(windows)
    assert torch.isfinite(loss)
    assert set(reports) == {"span_1", "span_2", "span_4", "span_8", "span_9"}
    loss.backward()
    assert model.context_node_residuals[3].grad is not None


def test_parameter_count_for_width_matches_actual_growth() -> None:
    model = _small_model()
    for target_width in (17, 24, 520):
        expected = model.parameter_count_for_width(target_width)
        candidate = __import__("copy").deepcopy(model)
        candidate.grow_width(target_width)
        assert candidate.parameter_count() == expected


def test_streaming_tree_matches_batch_tree_beyond_initial_capacity() -> None:
    model = _small_model()
    context = torch.randint(0, 256, (1, 37), dtype=torch.uint8)
    state = model.new_stream_state()
    state.extend(context[0].tolist())

    streamed = model.next_byte_logits_from_state(state)
    batched = model.next_byte_logits(context)
    assert model.config.context_bytes >= context.shape[1]
    assert streamed.shape == batched.shape == (1, 256)
    assert torch.allclose(streamed, batched, atol=1e-6, rtol=1e-6)


def test_width_can_grow_without_a_fixed_upper_bound() -> None:
    model = _small_model()
    old_width = model.config.width
    old_atoms = model.bit_atoms.detach().clone()
    old_count = model.parameter_count()

    model.grow_width(520)

    assert model.config.width == 520
    assert model.parameter_count() > old_count
    assert torch.equal(model.bit_atoms[:, :old_width], old_atoms)
    context = torch.randint(0, 256, (1, 8), dtype=torch.uint8)
    assert model.next_byte_logits(context).shape == (1, 256)


def test_context_growth_inside_inference_mode_remains_trainable() -> None:
    model = _small_model()
    state = model.new_stream_state()

    with torch.inference_mode():
        state.extend([7] * 37)

    assert model.config.context_bytes >= 37
    assert all(not torch.is_inference(parameter) for parameter in model.parameters())

    windows = torch.randint(0, 256, (2, 38), dtype=torch.uint8)
    loss, _ = model.training_loss(windows)
    loss.backward()
    assert model.context_node_residuals[0].grad is not None
    assert torch.isfinite(model.context_node_residuals[0].grad).all()


def test_automatic_width_proposal_has_no_fixed_global_ceiling() -> None:

    from experiments.HEL_FRACTAL_01_EVOLVE import propose_width

    assert propose_width(16, 1.25) == 20
    assert propose_width(128, 1.25) == 160
    assert propose_width(520, 1.25) == 650
    assert propose_width(4096, 1.5) == 6144
    with pytest.raises(ValueError):
        propose_width(16, 1.0)


def test_adaptive_growth_factor_responds_to_channel_pressure() -> None:
    from experiments.HEL_FRACTAL_01_EVOLVE import adaptive_growth_factor

    low = {
        "channel_utilization": 0.20,
        "active_gradient_fraction": 0.20,
        "saturation_fraction": 0.05,
    }
    medium = {
        "channel_utilization": 0.70,
        "active_gradient_fraction": 0.60,
        "saturation_fraction": 0.10,
    }
    high = {
        "channel_utilization": 0.95,
        "active_gradient_fraction": 0.90,
        "saturation_fraction": 0.70,
    }
    assert adaptive_growth_factor(low) == 1.05
    assert adaptive_growth_factor(medium) == 1.25
    assert adaptive_growth_factor(high) == 1.50


def test_channel_diagnostics_are_finite_and_do_not_update_weights() -> None:
    import copy

    from experiments.HEL_FRACTAL_01_EVOLVE import (
        collect_channel_diagnostics,
        model_digest,
    )

    model = _small_model()
    windows = torch.randint(0, 256, (2, 9), dtype=torch.uint8)
    batches = {language: [windows] for language in ("ru", "en", "zh")}
    before = model_digest(model)
    diagnostics = collect_channel_diagnostics(model, batches)

    assert diagnostics["width"] == 16.0
    for key in (
        "channel_utilization",
        "active_gradient_fraction",
        "saturation_fraction",
    ):
        assert 0.0 <= diagnostics[key] <= 1.0
    assert diagnostics["activation_rows"] > 0
    assert diagnostics["gradient_rows"] > 0
    assert math.isfinite(diagnostics["activation_rms_mean"])
    assert math.isfinite(diagnostics["gradient_rms_mean"])
    assert model_digest(model) == before


def test_validation_history_is_bounded_and_rejects_invalid_entries() -> None:
    from experiments.HEL_FRACTAL_01_TRAIN import normalize_validation_history

    records = [
        {
            "step": step,
            "ru": 1.0 / step,
            "en": 1.1 / step,
            "zh": 1.2 / step,
            "mean": 1.1 / step,
        }
        for step in range(1, 41)
    ]
    bounded = normalize_validation_history(records)
    assert len(bounded) == 32
    assert bounded[0]["step"] == 9
    assert bounded[-1]["step"] == 40

    with pytest.raises(ValueError, match="strictly increasing"):
        normalize_validation_history([records[0], records[0]])
    invalid = [dict(records[0], ru=float("nan"))]
    with pytest.raises(ValueError, match="finite and non-negative"):
        normalize_validation_history(invalid)


def test_validation_plateau_summary_and_growth_bias() -> None:
    from experiments.HEL_FRACTAL_01_EVOLVE import (
        adaptive_growth_factor,
        summarize_validation_plateau,
    )

    flat = [
        {"step": step, "ru": 1.0, "en": 1.0, "zh": 1.0, "mean": 1.0}
        for step in range(1, 5)
    ]
    plateau = summarize_validation_plateau(flat)
    assert plateau["status"] == "plateau"
    assert plateau["plateau_score"] == 1.0

    improving = [
        {
            "step": step,
            "ru": 1.0 if step <= 2 else 0.97,
            "en": 1.0 if step <= 2 else 0.97,
            "zh": 1.0 if step <= 2 else 0.97,
            "mean": 1.0 if step <= 2 else 0.97,
        }
        for step in range(1, 5)
    ]
    progress = summarize_validation_plateau(improving)
    assert progress["status"] == "improving"
    assert progress["plateau_score"] == 0.0

    regressing = [
        {
            "step": step,
            "ru": 1.0 if step <= 2 else 1.05,
            "en": 1.0,
            "zh": 1.0,
            "mean": (3.0 + (0.05 if step > 2 else 0.0)) / 3.0,
        }
        for step in range(1, 5)
    ]
    instability = summarize_validation_plateau(regressing)
    assert instability["status"] == "regressing"
    assert instability["plateau_score"] == 0.0

    moderate_channels = {
        "channel_utilization": 0.45,
        "active_gradient_fraction": 0.45,
        "saturation_fraction": 0.45,
    }
    assert adaptive_growth_factor(moderate_channels) == 1.10
    assert adaptive_growth_factor(moderate_channels, 1.0) == 1.25
    assert adaptive_growth_factor(moderate_channels, 0.0) == 1.10


def test_evolution_acceptance_gate_is_multilingual() -> None:
    from experiments.HEL_FRACTAL_01_EVOLVE import validation_gate, test_gate

    baseline = {"ru": 1.0, "en": 1.1, "zh": 1.2, "mean": 1.1}
    improved = {"ru": 0.98, "en": 1.07, "zh": 1.16, "mean": 1.07}
    assert validation_gate(
        baseline,
        improved,
        min_mean_improvement=0.01,
        max_language_regression=0.02,
    )["passed"]
    assert test_gate(
        baseline,
        improved,
        max_language_regression=0.02,
    )["passed"]

    regressed_ru = {"ru": 1.10, "en": 1.0, "zh": 1.0, "mean": 1.033}
    decision = validation_gate(
        baseline,
        regressed_ru,
        min_mean_improvement=0.0,
        max_language_regression=0.02,
    )
    assert not decision["passed"]
    assert "validation_ru_regression_exceeds_limit" in decision["reasons"]


def test_test_claim_prevents_reopening_same_holdout(tmp_path) -> None:

    from experiments.HEL_FRACTAL_01_EVOLVE import claim_untouched_test

    first = claim_untouched_test(tmp_path, "a" * 64, "b" * 64, "d" * 64, 32)
    assert first.is_file()
    # Different baseline and manifest SHA values still refer to the same corpus.
    with pytest.raises(RuntimeError, match="already been claimed"):
        claim_untouched_test(tmp_path, "c" * 64, "e" * 64, "d" * 64, 64)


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


def test_tiny_corpus_train_checkpoint_and_resume(tmp_path, monkeypatch) -> None:
    """Exercise the real document builder, trainer, RFS2 save/load and resume path."""
    import json
    import sys

    from experiments import HEL_FRACTAL_01_BUILD_DATA as build_data
    from experiments import HEL_FRACTAL_01_TRAIN as trainer

    raw_dir = tmp_path / "raw"
    for language in ("ru", "en", "zh"):
        language_dir = raw_dir / language
        language_dir.mkdir(parents=True)
        (language_dir / "a.txt").write_text(
            (f"{language} document alpha. " * 8), encoding="utf-8"
        )
        (language_dir / "b.txt").write_text(
            (f"{language} document beta. " * 8), encoding="utf-8"
        )
        (language_dir / "c.txt").write_text(
            (f"{language} document gamma. " * 8), encoding="utf-8"
        )

    dataset_dir = tmp_path / "dataset"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "HEL_FRACTAL_01_BUILD_DATA",
            "--raw-dir", str(raw_dir),
            "--out-dir", str(dataset_dir),
            "--val-fraction", "0.25",
            "--seed", "11",
        ],
    )
    build_data.main()
    assert (dataset_dir / "metadata.json").is_file()
    for language in ("ru", "en", "zh"):
        assert (dataset_dir / f"train_{language}.u8").stat().st_size >= 10
        assert (dataset_dir / f"val_{language}.u8").stat().st_size >= 10
        assert (dataset_dir / f"test_{language}.u8").stat().st_size >= 10
    dataset_metadata = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    assert dataset_metadata["format"] == "HEL-FRACTAL-BYTE-DATA-v2"
    for language in ("ru", "en", "zh"):
        split_sets = {
            split: {
                item["source"]
                for item in dataset_metadata["languages"][language][split]["source_files"]
            }
            for split in ("train", "validation", "test")
        }
        assert split_sets["train"].isdisjoint(split_sets["validation"])
        assert split_sets["train"].isdisjoint(split_sets["test"])
        assert split_sets["validation"].isdisjoint(split_sets["test"])

    config_path = tmp_path / "tiny-config.json"
    config_path.write_text(
        json.dumps(
            {
                "model": {"context_bytes": 8, "width": 16},
                "training": {
                    "device": "cpu",
                    "seed": 19,
                    "batch_size": 1,
                    "steps": 1,
                    "learning_rate": 0.001,
                    "eval_interval": 1,
                    "eval_batches": 1,
                    "save_interval": 1,
                    "progress_interval": 1,
                    "gpu_data_limit_mb": 0,
                    "output_dir": str(tmp_path / "checkpoints"),
                },
            }
        ),
        encoding="utf-8",
    )
    checkpoint_dir = tmp_path / "checkpoints"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "HEL_FRACTAL_01_TRAIN",
            "--config", str(config_path),
            "--data-dir", str(dataset_dir),
            "--steps", "1",
            "--output-dir", str(checkpoint_dir),
        ],
    )
    trainer.main()

    latest = checkpoint_dir / "latest.rfs2"
    best = checkpoint_dir / "best.rfs2"
    assert latest.is_file()
    assert best.is_file()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "HEL_FRACTAL_01_TRAIN",
            "--config", str(config_path),
            "--data-dir", str(dataset_dir),
            "--steps", "4",
            "--resume", str(latest),
            "--output-dir", str(checkpoint_dir),
        ],
    )
    trainer.main()

    restored, metadata, _ = load_fractal_rfs2(latest)
    assert metadata["training_state"]["step"] == 4
    history = metadata["training_state"]["validation_history"]
    assert [item["step"] for item in history] == [1, 2, 3, 4]
    assert all(
        set(item) == {"step", "ru", "en", "zh", "mean"}
        and all(math.isfinite(float(item[key])) for key in ("ru", "en", "zh", "mean"))
        for item in history
    )
    assert restored.config_dict() == {"context_bytes": 8, "width": 16}
    assert all(torch.isfinite(parameter).all() for parameter in restored.parameters())

    # One deliberately strict gate forces quarantine; this still exercises candidate-only
    # updates, RFS2 serialization and the guarantee that baseline bytes are untouched.
    import hashlib
    from experiments import HEL_FRACTAL_01_EVOLVE as evolve

    baseline_sha_before = hashlib.sha256(latest.read_bytes()).hexdigest()

    # A tiny explicit state budget must reject before any candidate deepcopy.
    with monkeypatch.context() as budget_patch:
        budget_patch.setattr(
            evolve.copy,
            "deepcopy",
            lambda *_args, **_kwargs: pytest.fail(
                "candidate allocation occurred before memory preflight"
            ),
        )
        budget_patch.setattr(
            sys,
            "argv",
            [
                "HEL_FRACTAL_01_EVOLVE",
                "--baseline-checkpoint", str(latest),
                "--data-dir", str(dataset_dir),
                "--output-dir", str(tmp_path / "over-budget"),
                "--width", "17",
                "--max-model-state-mib", "0.000001",
                "--device", "cpu",
            ],
        )
        with pytest.raises(MemoryError, match="over the"):
            evolve.main()

    candidate_dir = tmp_path / "candidate-run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "HEL_FRACTAL_01_EVOLVE",
            "--baseline-checkpoint", str(latest),
            "--data-dir", str(dataset_dir),
            "--output-dir", str(candidate_dir),
            "--width", "17",
            "--steps", "1",
            "--batch-size", "1",
            "--eval-batches", "1",
            "--learning-rate", "0.001",
            "--min-validation-improvement", "0.5",
            "--max-language-regression", "0.5",
            "--seed", "23",
            "--device", "cpu",
        ],
    )
    evolve.main()

    report = json.loads((candidate_dir / "evolution.json").read_text(encoding="utf-8"))
    assert report["accepted"] is False
    assert report["checkpoint"] == "quarantine.rfs2"
    assert report["test_claim"] is None
    assert report["test_decision"] is None
    assert not (dataset_dir / ".hel_fractal_test_claims").exists()
    assert hashlib.sha256(latest.read_bytes()).hexdigest() == baseline_sha_before

    quarantined, quarantine_metadata, _ = load_fractal_rfs2(
        candidate_dir / "quarantine.rfs2"
    )
    assert quarantined.config.width == 17
    assert quarantine_metadata["evolution"]["accepted"] is False
    assert quarantine_metadata["evolution"]["baseline_checkpoint_sha256"] == baseline_sha_before

    # Force a successful paired evaluation to exercise the one-time test path.

    baseline_metrics = {"ru": 1.0, "en": 1.1, "zh": 1.2, "mean": 1.1}
    improved_metrics = {"ru": 0.98, "en": 1.07, "zh": 1.16, "mean": 1.07}

    evaluation_index = {"value": 0}

    def deterministic_evaluation(model, batches):
        # Candidate evaluation order is baseline-validation, candidate-validation,
        # baseline-test, candidate-test; the next evolution round repeats validation.
        call_index = evaluation_index["value"]
        evaluation_index["value"] += 1
        return baseline_metrics if call_index in {0, 2, 4, 6} else improved_metrics

    monkeypatch.setattr(evolve, "evaluate_fixed_batches", deterministic_evaluation)
    accepted_dir = tmp_path / "candidate-accepted"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "HEL_FRACTAL_01_EVOLVE",
            "--baseline-checkpoint", str(latest),
            "--data-dir", str(dataset_dir),
            "--output-dir", str(accepted_dir),
            "--width", "17",
            "--steps", "1",
            "--batch-size", "1",
            "--eval-batches", "1",
            "--learning-rate", "0.001",
            "--min-validation-improvement", "0.01",
            "--max-language-regression", "0.02",
            "--seed", "29",
            "--device", "cpu",
        ],
    )
    evolve.main()

    accepted_report = json.loads(
        (accepted_dir / "evolution.json").read_text(encoding="utf-8")
    )
    assert accepted_report["accepted"] is True
    assert accepted_report["checkpoint"] == "accepted.rfs2"
    assert (accepted_dir / "accepted.rfs2").is_file()
    accepted_model, accepted_metadata, _ = load_fractal_rfs2(
        accepted_dir / "accepted.rfs2"
    )
    assert accepted_model.config.width == 17
    assert accepted_metadata["evolution"]["accepted"] is True
    accepted_history = accepted_metadata["training_state"]["validation_history"]
    assert len(accepted_history) == 5
    assert accepted_history[-1]["step"] == 5
    assert accepted_history[-1]["ru"] == accepted_report["candidate_validation"]["ru"]
    assert accepted_metadata["evolution"]["validation_history_points"] == 5
    assert accepted_metadata["evolution"]["validation_plateau"]["points"] == 4
    assert accepted_metadata["evolution"]["baseline_parameter_digest_before"] == (
        accepted_metadata["evolution"]["baseline_parameter_digest_after"]
    )
    assert hashlib.sha256(latest.read_bytes()).hexdigest() == baseline_sha_before

    dataset_sha = hashlib.sha256((dataset_dir / "metadata.json").read_bytes()).hexdigest()
    corpus_sha = evolve.dataset_corpus_fingerprint(dataset_metadata)
    claims = list((dataset_dir / ".hel_fractal_test_claims").glob("*.json"))
    assert len(claims) == 1
    assert claims[0].name == f"{corpus_sha}.json"

    # Reassigning the same documents to different splits changes the manifest,
    # but not corpus identity or the one-time test claim.
    reshuffled_metadata = json.loads(
        (dataset_dir / "metadata.json").read_text(encoding="utf-8")
    )
    for language in ("ru", "en", "zh"):
        train_split = reshuffled_metadata["languages"][language]["train"]
        test_split = reshuffled_metadata["languages"][language]["test"]
        reshuffled_metadata["languages"][language]["train"] = test_split
        reshuffled_metadata["languages"][language]["test"] = train_split
    assert evolve.dataset_corpus_fingerprint(reshuffled_metadata) == corpus_sha

    with pytest.raises(RuntimeError, match="already been claimed"):
        evolve.claim_untouched_test(
            dataset_dir,
            "f" * 64,
            "e" * 64,
            corpus_sha,
            24,
        )

    # A new generation can pass validation but must be quarantined because the
    # dataset-level holdout was consumed by the earlier accepted candidate.
    repeated_dir = tmp_path / "candidate-after-holdout"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "HEL_FRACTAL_01_EVOLVE",
            "--baseline-checkpoint", str(accepted_dir / "accepted.rfs2"),
            "--data-dir", str(dataset_dir),
            "--output-dir", str(repeated_dir),
            "--steps", "1",
            "--batch-size", "1",
            "--eval-batches", "1",
            "--learning-rate", "0.001",
            "--min-validation-improvement", "0.01",
            "--max-language-regression", "0.02",
            "--seed", "31",
            "--device", "cpu",
        ],
    )
    evolve.main()
    repeated_report = json.loads(
        (repeated_dir / "evolution.json").read_text(encoding="utf-8")
    )
    assert repeated_report["accepted"] is False
    assert repeated_report["checkpoint"] == "quarantine.rfs2"
    proposal = repeated_report["growth_proposal"]
    assert proposal["mode"] == "automatic_channel_diagnostics"
    assert proposal["factor"] in {1.05, 1.10, 1.25, 1.50}
    assert proposal["target_width"] == max(
        18,
        math.ceil(17 * proposal["factor"]),
    )
    assert proposal["channel_diagnostics"]["width"] == 17.0
    assert repeated_report["validation_plateau"]["points"] == 5
    assert repeated_report["candidate_config"]["width"] == proposal["target_width"]
    assert repeated_report["baseline_test"] is None
    assert repeated_report["candidate_test"] is None
    assert repeated_report["test_decision"]["test_opened"] is False
    assert repeated_report["test_claim"] is None
    assert hashlib.sha256(latest.read_bytes()).hexdigest() == baseline_sha_before

    # Manual factor override must work without collecting channel diagnostics.
    override_dir = tmp_path / "candidate-after-holdout-override"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "HEL_FRACTAL_01_EVOLVE",
            "--baseline-checkpoint", str(accepted_dir / "accepted.rfs2"),
            "--data-dir", str(dataset_dir),
            "--output-dir", str(override_dir),
            "--growth-factor", "1.25",
            "--steps", "1",
            "--batch-size", "1",
            "--eval-batches", "1",
            "--learning-rate", "0.001",
            "--min-validation-improvement", "0.01",
            "--max-language-regression", "0.02",
            "--seed", "37",
            "--device", "cpu",
        ],
    )
    evolve.main()
    override_report = json.loads(
        (override_dir / "evolution.json").read_text(encoding="utf-8")
    )
    assert override_report["accepted"] is False
    assert override_report["checkpoint"] == "quarantine.rfs2"
    assert override_report["growth_proposal"] == {
        "mode": "automatic_geometric_override",
        "factor": 1.25,
        "target_width": 22,
        "channel_diagnostics": None,
    }
    assert override_report["candidate_config"]["width"] == 22
    assert override_report["test_decision"]["test_opened"] is False
    assert override_report["baseline_test"] is None
    assert override_report["candidate_test"] is None
    assert hashlib.sha256(latest.read_bytes()).hexdigest() == baseline_sha_before




def test_rfs2_instruct_import_and_single_language_train_evolve(tmp_path, monkeypatch) -> None:
    """Import a legacy RFS2 corpus and exercise one-language train/evolution without fake streams."""
    import json
    import sys

    import numpy as np

    from rfs2.writer import RFS2Writer
    from experiments import (
        HEL_FRACTAL_01_IMPORT_RFS2_DATASET as importer,
        HEL_FRACTAL_01_TRAIN as trainer,
        HEL_FRACTAL_01_EVOLVE as evolve,
    )

    source_records = [
        ("### Инструкция:\nВопрос A?\n### Ответ:\nОтвет A.", 0),
        ("### Инструкция:\nВопрос B?\n### Ответ:\nОтвет B.", 0),
        ("### Инструкция:\nВопрос C?\n### Ответ:\nОтвет C.", 0),
        ("### Инструкция:\nВопрос A?\n### Ответ:\nОтвет A.", 1),
        ("### Instruction:\nСмешанный вопрос?\n### Ответ:\nОтвет HEL.", 1),
    ]

    token_parts = []
    offsets = [0]
    answer_ranges = []
    split_ids = []
    for text, split_id in source_records:
        payload = text.encode("utf-8")
        tokens = np.asarray([257, *payload, 256], dtype="<u2")
        token_parts.append(tokens)
        offsets.append(offsets[-1] + len(tokens))
        answer_ranges.append([1, len(tokens)])
        split_ids.append(split_id)

    all_tokens = np.concatenate(token_parts).astype("<u2", copy=False)
    source_archive = tmp_path / "source-instruct.rfs2"
    with RFS2Writer(
        source_archive,
        model_metadata={"dataset_format": "test-instruct-corpus"},
        max_chunk_bytes=64,
        deflate_level=1,
    ) as writer:
        writer.add_tensor(
            "dataset.record_offsets",
            np.asarray(offsets, dtype="<u8").tobytes(),
            dtype="U64",
            shape=[len(offsets)],
        )
        writer.add_tensor(
            "dataset.answer_ranges",
            np.asarray(answer_ranges, dtype="<u8").tobytes(),
            dtype="U64",
            shape=[len(answer_ranges), 2],
        )
        writer.add_tensor(
            "dataset.split",
            np.asarray(split_ids, dtype=np.uint8).tobytes(),
            dtype="U8",
            shape=[len(split_ids)],
        )
        writer.add_tensor(
            "dataset.tokens_u16",
            all_tokens.tobytes(),
            dtype="U16",
            shape=[len(all_tokens)],
        )
        writer.finalize()

    dataset_dir = tmp_path / "imported-dataset"
    importer.import_rfs2_dataset(
        source_archive,
        dataset_dir,
        test_fraction=0.25,
        seed=17,
    )
    metadata = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    assert set(metadata["languages"]) == {"ru"}
    assert metadata["source"]["source_split_counts"] == {
        "train": 3,
        "validation": 2,
    }
    assert metadata["source"]["cross_split_exact_duplicates_removed_from_train"] == 1
    assert metadata["languages"]["ru"]["train"]["documents"] == 1
    assert metadata["languages"]["ru"]["validation"]["documents"] == 2
    assert metadata["languages"]["ru"]["test"]["documents"] == 1
    assert metadata["languages"]["ru"]["script_profile"]["mixed"] >= 1

    train_digests = {
        row["source_sha256"]
        for row in metadata["languages"]["ru"]["train"]["source_files"]
    }
    validation_digests = {
        row["source_sha256"]
        for row in metadata["languages"]["ru"]["validation"]["source_files"]
    }
    test_digests = {
        row["source_sha256"]
        for row in metadata["languages"]["ru"]["test"]["source_files"]
    }
    assert train_digests.isdisjoint(validation_digests)
    assert train_digests.isdisjoint(test_digests)
    assert validation_digests.isdisjoint(test_digests)

    config_path = tmp_path / "ru-only-config.json"
    config_path.write_text(
        json.dumps(
            {
                "model": {"context_bytes": 8, "width": 16},
                "training": {
                    "device": "cpu",
                    "seed": 19,
                    "batch_size": 1,
                    "steps": 2,
                    "learning_rate": 0.001,
                    "eval_interval": 1,
                    "eval_batches": 1,
                    "save_interval": 1,
                    "progress_interval": 1,
                    "gpu_data_limit_mb": 0,
                    "output_dir": str(tmp_path / "ru-checkpoints"),
                },
            }
        ),
        encoding="utf-8",
    )
    checkpoint_dir = tmp_path / "ru-checkpoints"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "HEL_FRACTAL_01_TRAIN",
            "--config", str(config_path),
            "--data-dir", str(dataset_dir),
            "--steps", "2",
            "--output-dir", str(checkpoint_dir),
        ],
    )
    trainer.main()

    latest = checkpoint_dir / "latest.rfs2"
    best = checkpoint_dir / "best.rfs2"
    assert latest.is_file()
    assert best.is_file()
    _, checkpoint_metadata, _ = load_fractal_rfs2(latest)
    history = checkpoint_metadata["training_state"]["validation_history"]
    assert len(history) == 2
    assert all(set(item) == {"step", "ru", "mean"} for item in history)

    evaluation_index = {"value": 0}

    def deterministic_evaluation(model, batches):
        call_index = evaluation_index["value"]
        evaluation_index["value"] += 1
        return (
            {"ru": 1.0, "mean": 1.0}
            if call_index in {0, 2}
            else {"ru": 0.98, "mean": 0.98}
        )

    monkeypatch.setattr(evolve, "evaluate_fixed_batches", deterministic_evaluation)
    candidate_dir = tmp_path / "ru-candidate"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "HEL_FRACTAL_01_EVOLVE",
            "--baseline-checkpoint", str(best),
            "--data-dir", str(dataset_dir),
            "--output-dir", str(candidate_dir),
            "--width", "17",
            "--steps", "1",
            "--batch-size", "1",
            "--eval-batches", "1",
            "--learning-rate", "0.001",
            "--min-validation-improvement", "0.01",
            "--max-language-regression", "0.02",
            "--seed", "23",
            "--device", "cpu",
        ],
    )
    evolve.main()

    report = json.loads((candidate_dir / "evolution.json").read_text(encoding="utf-8"))
    assert report["accepted"] is True
    assert report["checkpoint"] == "accepted.rfs2"
    assert report["baseline_validation"] == {"ru": 1.0, "mean": 1.0}
    assert report["candidate_validation"] == {"ru": 0.98, "mean": 0.98}
    assert report["baseline_test"] == {"ru": 1.0, "mean": 1.0}
    assert report["candidate_test"] == {"ru": 0.98, "mean": 0.98}
    assert (candidate_dir / "accepted.rfs2").is_file()
