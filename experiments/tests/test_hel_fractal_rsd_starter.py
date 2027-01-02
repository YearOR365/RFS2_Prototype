from __future__ import annotations

import hashlib

import torch

from experiments.HEL_FRACTAL_01_MODEL import (
    HELFractalConfig,
    HELFractalModel,
    load_fractal_rfs2,
)
from experiments.HEL_FRACTAL_01_TRAIN import capture_runtime_state, save_checkpoint
from experiments.HEL_FRACTAL_01_BUILD_RSD_STARTER import (
    DOCUMENTS,
    EXPECTED_NORMALIZED_SHA256,
    SOURCE_COMMIT,
    SOURCE_REPOSITORY,
    normalize_document,
)


def test_pinned_rsd_inventory_is_complete_and_split_disjoint() -> None:
    train = set(DOCUMENTS["train"])
    validation = set(DOCUMENTS["validation"])
    assert len(train) == 8
    assert len(validation) == 3
    assert train.isdisjoint(validation)
    assert train | validation == set(EXPECTED_NORMALIZED_SHA256)
    assert len(EXPECTED_NORMALIZED_SHA256) == 11


def test_source_commit_is_immutable_and_public() -> None:
    assert SOURCE_COMMIT == "506c235531eaf8dc74303e36bed0f9448a509088"
    assert SOURCE_REPOSITORY == "https://github.com/nevmenandr/RSD"


def test_normalization_matches_expected_utf8_policy() -> None:
    text = "  первая строка\r\nвторая строка  "
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip().encode("utf-8")
    assert normalized == "первая строка\nвторая строка".encode("utf-8")
    assert hashlib.sha256(normalized).hexdigest() != EXPECTED_NORMALIZED_SHA256[
        "author/fiction/period/19-1/corpus/gogol_taras.txt"
    ]


def test_document_normalizer_rejects_non_utf8() -> None:
    try:
        normalize_document(
            b"\xff\xfe\xff",
            "author/fiction/period/19-1/corpus/gogol_taras.txt",
        )
    except ValueError as exc:
        assert "not UTF-8" in str(exc)
    else:
        raise AssertionError("Invalid UTF-8 must be rejected")


def test_normalized_document_hashes_are_full_sha256_inventory() -> None:
    assert all(len(value) == 64 for value in EXPECTED_NORMALIZED_SHA256.values())
    assert len(set(EXPECTED_NORMALIZED_SHA256.values())) == 11

from experiments.HEL_FRACTAL_01_TRAIN import compute_scheduled_learning_rate


def test_learning_rate_schedule_is_stable_across_resumed_segments() -> None:
    base = 0.02
    step_6000 = compute_scheduled_learning_rate(base, 6000, 20000)
    step_6001 = compute_scheduled_learning_rate(base, 6001, 20000)
    assert step_6001 < step_6000
    assert step_6000 > compute_scheduled_learning_rate(base, 6000, 6000)
    try:
        compute_scheduled_learning_rate(base, 6001, 6000)
    except ValueError:
        pass
    else:
        raise AssertionError("A step beyond the fixed schedule horizon must be rejected")


def test_named_rng_runtime_state_survives_rfs2_checkpoint_roundtrip(tmp_path) -> None:
    model = HELFractalModel(HELFractalConfig(context_bytes=8, width=16))
    global_cpu = torch.get_rng_state().clone()
    named_window = torch.arange(97, dtype=torch.uint8)
    path = tmp_path / "named-rng.rfs2"
    captured = capture_runtime_state(
        {"state.rng.cpu.window": named_window},
        torch.device("cpu"),
    )
    assert torch.equal(captured["state.rng.cpu.window"], named_window)
    assert torch.equal(captured["state.rng.cpu"], torch.get_rng_state())
    save_checkpoint(
        path,
        model,
        step=1,
        best_validation_loss=1.0,
        bytes_seen=0,
        config={"training": {"steps": 1, "schedule_total_steps": 1}},
        dataset_metadata_sha256="0" * 64,
        dataset_split_hashes={},
        optimizer_config={},
        device=torch.device("cpu"),
        runtime_state=captured,
    )
    restored, metadata, runtime = load_fractal_rfs2(path, device="cpu")
    assert restored.parameter_count() == model.parameter_count()
    assert metadata["training_state"]["step"] == 1
    assert torch.equal(runtime["state.rng.cpu"], global_cpu)
    assert torch.equal(runtime["state.rng.cpu.window"], named_window)


def test_invalid_named_rng_runtime_state_is_rejected(tmp_path) -> None:
    model = HELFractalModel(HELFractalConfig(context_bytes=8, width=16))
    path = tmp_path / "invalid-named-rng.rfs2"
    try:
        save_checkpoint(
            path,
            model,
            step=1,
            best_validation_loss=1.0,
            bytes_seen=0,
            config={"training": {"steps": 1, "schedule_total_steps": 1}},
            dataset_metadata_sha256="0" * 64,
            dataset_split_hashes={},
            optimizer_config={},
            device=torch.device("cpu"),
            runtime_state={
                "state.rng.cpu": torch.get_rng_state(),
                "state.rng.cpu.window": torch.ones(3, dtype=torch.float32),
            },
        )
    except ValueError as exc:
        assert "Invalid named RNG runtime-state tensor" in str(exc)
    else:
        raise AssertionError("Invalid named RNG tensors must not be silently dropped")
