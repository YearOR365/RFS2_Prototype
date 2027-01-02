from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from experiments.HEL_FRACTAL_02_LARGE_CORPUS_BENCH import (
    FLOW_CONFIG,
    train_variant,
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
        "teacher_forcing_ce_plus_0.20_on_policy_ce"
    )
    assert result["best_checkpoint"]["rfs2_verify_all"] == "passed"
    assert result["output_diagnostics"]["root_validation_logits"]["cross_entropy"] > 0
    assert result["generation"]
    assert (tmp_path / "run" / "candidates" / "rootfocus64_test" / "checkpoints" / "best.rfs2").is_file()
    assert (tmp_path / "run" / "candidates" / "rootfocus64_test" / "checkpoints" / "latest.rfs2").is_file()
