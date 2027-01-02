from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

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
