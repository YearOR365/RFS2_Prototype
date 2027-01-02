from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
import pytest

from experiments.HEL_FRACTAL_01_MODEL import (
    HELFractalConfig,
    HELFractalModel,
    load_fractal_rfs2,
)
from experiments.HEL_FRACTAL_01_TRAIN import save_checkpoint
from experiments.HEL_FRACTAL_02_CONTINUE_TRAIN import main as continue_main
from rfs2.reader import RFS2Reader


FLOW_CONFIG = {
    "base_rule_lr_scale": 0.5,
    "residual_lr_scale": 0.5,
    "residual_l2": 0.0005,
    "scale_coupling": 0.002,
    "max_grad_norm": 1.5,
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_continue_trainer_runs_and_writes_verified_rfs2(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(505)
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    train_bytes = bytes((index * 37 + 11) % 256 for index in range(4096))
    validation_bytes = bytes((index * 53 + 7) % 256 for index in range(1024))
    (data_dir / "train_ru.u8").write_bytes(train_bytes)
    (data_dir / "validation_ru.u8").write_bytes(validation_bytes)

    manifest = {
        "format": "HEL-FRACTAL-BYTE-DATA-v3",
        "languages": {
            "ru": {
                "train": {
                    "file": "train_ru.u8",
                    "bytes": len(train_bytes),
                    "sha256": _sha(train_bytes),
                },
                "validation": {
                    "file": "validation_ru.u8",
                    "bytes": len(validation_bytes),
                    "sha256": _sha(validation_bytes),
                },
            }
        },
    }
    manifest_path = data_dir / "metadata.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    model = HELFractalModel(
        HELFractalConfig(
            context_bytes=8,
            width=8,
            center_shared_signal=True,
        )
    )
    window_rng = torch.Generator(device="cpu").manual_seed(606)
    rollin_rng = torch.Generator(device="cpu").manual_seed(707)
    parent = tmp_path / "parent.rfs2"
    save_checkpoint(
        parent,
        model,
        step=5,
        best_validation_loss=1.0,
        bytes_seen=1024,
        config={
            "model": model.config_dict(),
            "training": {"seed": 505},
        },
        dataset_metadata_sha256=manifest_sha,
        dataset_split_hashes={
            "ru": {
                "train": _sha(train_bytes),
                "validation": _sha(validation_bytes),
            }
        },
        optimizer_config=FLOW_CONFIG,
        device=torch.device("cpu"),
        candidate_metadata={"kind": "unit-test-parent"},
        validation_history=[],
        runtime_state={
            "state.rng.cpu": torch.get_rng_state(),
            "state.rng.cpu.window": window_rng.get_state(),
            "state.rng.cpu.rollin": rollin_rng.get_state(),
        },
    )

    output_dir = tmp_path / "continued"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "HEL_FRACTAL_02_CONTINUE_TRAIN",
            "--checkpoint",
            str(parent),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--learning-rate",
            "0.0005",
            "--on-policy-weight",
            "0.1",
            "--max-rollin-steps",
            "2",
            "--rollin-warmup-steps",
            "1",
            "--eval-interval",
            "1",
            "--validation-samples",
            "8",
            "--seed",
            "808",
            "--device",
            "cpu",
        ],
    )
    continue_main()

    report = json.loads((output_dir / "resume_report.json").read_text(encoding="utf-8"))
    assert report["start_step"] == 5
    assert report["final_step"] == 7
    assert report["context_bytes"] == 8
    assert report["parameter_count"] == model.parameter_count()
    assert report["test_split_read"] is False
    assert report["dataset_metadata_sha256"] == manifest_sha

    best_path = output_dir / "checkpoints" / "best.rfs2"
    latest_path = output_dir / "checkpoints" / "latest.rfs2"
    for checkpoint in (best_path, latest_path):
        assert checkpoint.is_file()
        with RFS2Reader(checkpoint) as reader:
            reader.verify_all()
        restored, _, runtime = load_fractal_rfs2(checkpoint, device="cpu")
        assert restored.config.context_bytes == 8
        assert torch.isfinite(
            torch.cat([tensor.reshape(-1) for tensor in restored.state_dict().values()])
        ).all()
        assert "state.rng.cpu.window" in runtime
        assert "state.rng.cpu.rollin" in runtime


def test_continue_can_explicitly_switch_to_new_verified_dataset(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(909)
    original_dir = tmp_path / "original"
    original_dir.mkdir()
    original_train = bytes((index * 17 + 3) % 256 for index in range(4096))
    original_val = bytes((index * 29 + 5) % 256 for index in range(1024))

    def write_dataset(
        root: Path,
        train_bytes: bytes,
        val_bytes: bytes,
        language: str = "ru",
    ) -> str:
        root.mkdir(parents=True, exist_ok=True)
        (root / f"train_{language}.u8").write_bytes(train_bytes)
        (root / f"validation_{language}.u8").write_bytes(val_bytes)
        manifest = {
            "format": "HEL-FRACTAL-BYTE-DATA-v3",
            "languages": {
                language: {
                    "train": {
                        "file": f"train_{language}.u8",
                        "bytes": len(train_bytes),
                        "sha256": _sha(train_bytes),
                    },
                    "validation": {
                        "file": f"validation_{language}.u8",
                        "bytes": len(val_bytes),
                        "sha256": _sha(val_bytes),
                    },
                }
            },
        }
        path = root / "metadata.json"
        path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return hashlib.sha256(path.read_bytes()).hexdigest()

    original_manifest_sha = write_dataset(
        original_dir, original_train, original_val
    )
    model = HELFractalModel(
        HELFractalConfig(context_bytes=8, width=8, center_shared_signal=True)
    )
    parent = tmp_path / "parent.rfs2"
    save_checkpoint(
        parent,
        model,
        step=12,
        best_validation_loss=1.0,
        bytes_seen=4096,
        config={
            "model": model.config_dict(),
            "training": {
                "seed": 909,
                "teacher_weight": 0.25,
                "root_focus_weight": 0.3,
                "on_policy_weight": 0.1,
                "max_rollin_steps": 2,
                "rollin_warmup_steps": 1,
            },
        },
        dataset_metadata_sha256=original_manifest_sha,
        dataset_split_hashes={
            "ru": {
                "train": _sha(original_train),
                "validation": _sha(original_val),
            }
        },
        optimizer_config=FLOW_CONFIG,
        device=torch.device("cpu"),
        candidate_metadata={"kind": "unit-test-parent"},
        validation_history=[],
    )

    new_dir = tmp_path / "new-corpus"
    new_train = bytes((index * 31 + 19) % 256 for index in range(4096))
    new_val = bytes((index * 43 + 23) % 256 for index in range(1024))
    new_manifest_sha = write_dataset(
        new_dir, new_train, new_val, language="en"
    )
    assert new_manifest_sha != original_manifest_sha

    common_argv = [
        "HEL_FRACTAL_02_CONTINUE_TRAIN",
        "--checkpoint", str(parent),
        "--data-dir", str(new_dir),
        "--language", "en",
        "--steps", "2",
        "--batch-size", "2",
        "--learning-rate", "0.0005",
        "--eval-interval", "1",
        "--validation-samples", "8",
        "--seed", "910",
        "--device", "cpu",
    ]

    strict_output = tmp_path / "strict-output"
    monkeypatch.setattr(
        sys, "argv",
        common_argv + ["--output-dir", str(strict_output)],
    )
    with pytest.raises(ValueError, match="manifest SHA-256 differs"):
        continue_main()

    new_output = tmp_path / "new-output"
    monkeypatch.setattr(
        sys, "argv",
        common_argv + [
            "--output-dir", str(new_output),
            "--allow-new-dataset",
        ],
    )
    continue_main()

    report = json.loads(
        (new_output / "resume_report.json").read_text(encoding="utf-8")
    )
    assert report["continued_on_new_dataset"] is True
    assert report["language"] == "en"
    assert report["parent_dataset_metadata_sha256"] == original_manifest_sha
    assert report["dataset_metadata_sha256"] == new_manifest_sha
    assert report["test_split_read"] is False
    assert report["objective_weights"] == {
        "teacher_weight": 0.25,
        "root_focus_weight": 0.3,
        "on_policy_weight": 0.1,
    }
    assert report["rollin_config"] == {
        "max_rollin_steps": 2,
        "rollin_warmup_steps": 1,
    }

    best_path = new_output / "checkpoints" / "best.rfs2"
    latest_path = new_output / "checkpoints" / "latest.rfs2"
    for checkpoint in (best_path, latest_path):
        with RFS2Reader(checkpoint) as reader:
            reader.verify_all()
        restored, metadata, _ = load_fractal_rfs2(checkpoint, device="cpu")
        assert restored.config.context_bytes == 8
        assert metadata["training_state"]["dataset_metadata_sha256"] == new_manifest_sha
        assert metadata["training_state"]["dataset_split_hashes"]["en"]["train"] == _sha(new_train)
        assert metadata["candidate"]["continued_on_new_dataset"] is True


def test_user_corpus_builder_creates_whole_document_byte_splits(tmp_path: Path) -> None:
    from experiments.HEL_FRACTAL_02_BUILD_USER_DATA import build_dataset

    source = tmp_path / "source"
    for split, label in (
        ("train", "training"),
        ("validation", "validation"),
        ("test", "test"),
    ):
        directory = source / split
        directory.mkdir(parents=True)
        (directory / f"{label}.txt").write_text(
            (f"{label} public domain text.\n" * 80),
            encoding="utf-8",
        )

    output = tmp_path / "prepared"
    report = build_dataset(
        source, output, language="ru", min_context_bytes=128
    )
    metadata = json.loads(
        (output / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["format"] == "HEL-FRACTAL-BYTE-DATA-v3"
    assert report["metadata_sha256"] == _sha(
        (output / "metadata.json").read_bytes()
    )
    for split in ("train", "validation", "test"):
        info = metadata["languages"]["ru"][split]
        payload = (output / info["file"]).read_bytes()
        assert len(payload) == info["bytes"] > 128
        assert _sha(payload) == info["sha256"]
        assert len(metadata["documents_by_split"][split]) == 1
        assert metadata["documents_by_split"][split][0]["source_copy"].startswith(
            f"source/{split}/"
        )


def test_user_corpus_builder_rejects_exact_document_leakage(tmp_path: Path) -> None:
    from experiments.HEL_FRACTAL_02_BUILD_USER_DATA import build_dataset

    source = tmp_path / "source"
    train_dir = source / "train"
    validation_dir = source / "validation"
    train_dir.mkdir(parents=True)
    validation_dir.mkdir(parents=True)
    shared_text = "identical source work.\n" * 80
    (train_dir / "work.txt").write_text(shared_text, encoding="utf-8")
    (validation_dir / "work.txt").write_text(shared_text, encoding="utf-8")

    with pytest.raises(ValueError, match="leaks across train and validation"):
        build_dataset(
            source,
            tmp_path / "prepared",
            language="ru",
            min_context_bytes=128,
        )
