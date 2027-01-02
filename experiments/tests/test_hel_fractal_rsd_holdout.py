from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import experiments.HEL_FRACTAL_01_BUILD_RSD_HOLDOUT as holdout_builder
import experiments.HEL_FRACTAL_01_REBIND_UNSEEN_HOLDOUT as holdout_rebind
from experiments.HEL_FRACTAL_01_MODEL import (
    HELFractalConfig,
    HELFractalModel,
    load_fractal_rfs2,
)
from experiments.HEL_FRACTAL_01_TRAIN import save_checkpoint
from rfs2.reader import RFS2Reader


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_base_dataset(root: Path) -> tuple[str, str, str]:
    root.mkdir()
    train = "Обучающий русский текст.\n".encode("utf-8")
    validation = "Проверочный русский текст.\n".encode("utf-8")
    (root / "train_ru.u8").write_bytes(train)
    (root / "val_ru.u8").write_bytes(validation)
    metadata = {
        "format": "HEL-FRACTAL-BYTE-DATA-v2",
        "languages": {
            "ru": {
                "train": {
                    "file": "train_ru.u8",
                    "bytes": len(train),
                    "sha256": _sha(train),
                    "documents": 1,
                    "source_files": [{
                        "source": "base/train_work.txt",
                        "source_sha256": _sha(train),
                    }],
                },
                "validation": {
                    "file": "val_ru.u8",
                    "bytes": len(validation),
                    "sha256": _sha(validation),
                    "documents": 1,
                    "source_files": [{
                        "source": "base/validation_work.txt",
                        "source_sha256": _sha(validation),
                    }],
                },
            }
        },
        "source": {"fixture": True},
    }
    manifest_path = root / "metadata.json"
    manifest_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return _sha(manifest_path.read_bytes()), _sha(train), _sha(validation)


def test_fresh_holdout_inventory_excludes_previously_consumed_test_works() -> None:
    assert set(holdout_builder.FRESH_TEST_DOCUMENTS).isdisjoint(
        holdout_builder.PREVIOUSLY_CONSUMED_TEST_DOCUMENTS
    )
    assert set(holdout_builder.FRESH_TEST_DOCUMENTS.values()).isdisjoint(
        holdout_builder.PREVIOUSLY_CONSUMED_TEST_DOCUMENTS.values()
    )
    assert len(holdout_builder.FRESH_TEST_DOCUMENTS) == 3


def test_git_blob_sha1_uses_git_blob_header() -> None:
    payload = b"hello world\n"
    assert holdout_builder.git_blob_sha1(payload) == (
        "3b18e512dba79e4c8300dd08aeb37f8e728b8dad"
    )


def test_holdout_build_and_rebind_preserve_weights_and_do_not_evaluate_test(
    tmp_path: Path, monkeypatch
) -> None:
    base_dir = tmp_path / "base_dataset"
    base_manifest_sha, train_sha, validation_sha = _write_base_dataset(base_dir)
    monkeypatch.setattr(holdout_builder, "EXPECTED_BASE_MANIFEST_SHA256", base_manifest_sha)
    monkeypatch.setattr(holdout_builder, "EXPECTED_BASE_TRAIN_SHA256", train_sha)
    monkeypatch.setattr(holdout_builder, "EXPECTED_BASE_VALIDATION_SHA256", validation_sha)

    fresh = {
        "fake/path/fresh_work_a.txt": "Новое произведение первое.\n".encode("utf-8"),
        "fake/path/fresh_work_b.txt": "Новое произведение второе.\n".encode("utf-8"),
    }
    fake_inventory = {
        path: ("0" if index == 0 else "1") * 40
        for index, path in enumerate(fresh)
    }
    monkeypatch.setattr(holdout_builder, "FRESH_TEST_DOCUMENTS", fake_inventory)

    def fake_fetch(path: str, expected_git_blob: str):
        payload = fresh[path]
        return payload, {
            "source": path,
            "source_git_blob_sha1": expected_git_blob,
            "source_sha256": _sha(payload),
            "source_bytes": len(payload),
            "normalized_sha256": _sha(payload),
            "utf8_bytes_in_stream": len(payload),
        }

    monkeypatch.setattr(holdout_builder, "fetch_fresh_test_document", fake_fetch)
    expanded_dir = tmp_path / "expanded_dataset"
    build_report = holdout_builder.build_dataset(base_dir, expanded_dir)
    assert build_report["test_model_evaluation_performed_during_build"] is False
    assert build_report["test_bytes_used_for_training_or_validation"] is False
    assert (expanded_dir / "test_ru.u8").is_file()

    baseline_checkpoint = tmp_path / "baseline.rfs2"
    rebound_checkpoint = tmp_path / "rebound.rfs2"
    model = HELFractalModel(HELFractalConfig(context_bytes=8, width=16))
    runtime = {
        "state.rng.cpu": torch.get_rng_state().clone(),
        "state.rng.cpu.window": torch.arange(17, dtype=torch.uint8),
    }
    save_checkpoint(
        baseline_checkpoint,
        model,
        step=3,
        best_validation_loss=1.5,
        bytes_seen=1234,
        config={
            "model": model.config_dict(),
            "training": {
                "steps": 40000,
                "schedule_total_steps": 40000,
                "learning_rate": 0.001,
            },
        },
        dataset_metadata_sha256=base_manifest_sha,
        dataset_split_hashes={
            "ru": {"train": train_sha, "validation": validation_sha}
        },
        optimizer_config={},
        device=torch.device("cpu"),
        runtime_state=runtime,
    )
    with RFS2Reader(baseline_checkpoint) as reader:
        reader.verify_all()
    before_model, _, _ = load_fractal_rfs2(baseline_checkpoint, device="cpu")
    before_digest = holdout_rebind.tensor_digest(before_model)

    monkeypatch.setattr(
        holdout_rebind, "EXPECTED_PARENT_MANIFEST_SHA256", base_manifest_sha
    )
    report = holdout_rebind.rebind_unseen_holdout(
        baseline_checkpoint,
        base_dir,
        expanded_dir,
        rebound_checkpoint,
        device="cpu",
    )
    assert report["model_weights_bit_exact"] is True
    assert report["test_stream_integrity_checked"] is True
    assert report["test_stream_read_for_integrity_only"] is True
    assert report["test_model_evaluation_performed"] is False
    assert report["test_bytes_used_for_training_or_validation"] is False

    with RFS2Reader(rebound_checkpoint) as reader:
        reader.verify_all()
    after_model, metadata, runtime_after = load_fractal_rfs2(
        rebound_checkpoint, device="cpu"
    )
    assert holdout_rebind.tensor_digest(after_model) == before_digest
    assert metadata["training_state"]["dataset_metadata_sha256"] == report[
        "expanded_manifest_sha256"
    ]
    assert metadata["training_state"]["dataset_split_hashes"]["ru"]["test"] == _sha(
        (expanded_dir / "test_ru.u8").read_bytes()
    )
    assert torch.equal(
        runtime_after["state.rng.cpu.window"], runtime["state.rng.cpu.window"]
    )
