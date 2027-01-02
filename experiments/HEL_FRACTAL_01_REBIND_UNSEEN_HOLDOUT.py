from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2
from experiments.HEL_FRACTAL_01_TRAIN import save_checkpoint, sha256_file
from rfs2.reader import RFS2Reader

EXPECTED_PARENT_MANIFEST_SHA256 = "186de6fb788a1fff8c746b25b43f8d55e3cd7da2f613f996547232cdf52c65da"


def tensor_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        cpu = tensor.detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(cpu.shape)).encode("ascii"))
        digest.update(str(cpu.dtype).encode("ascii"))
        digest.update(cpu.numpy().tobytes(order="C"))
    return digest.hexdigest()


def rebind_unseen_holdout(
    baseline_checkpoint: Path,
    base_dataset: Path,
    expanded_dataset: Path,
    output_checkpoint: Path,
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    for path, label in (
        (baseline_checkpoint, "Baseline checkpoint"),
        (base_dataset, "Base dataset"),
        (expanded_dataset, "Expanded dataset"),
        (output_checkpoint, "Output checkpoint"),
    ):
        if path.is_symlink():
            raise ValueError(f"{label} path must not be a symlink")
    baseline_checkpoint = baseline_checkpoint.resolve(strict=True)
    base_dataset = base_dataset.resolve(strict=True)
    expanded_dataset = expanded_dataset.resolve(strict=True)
    output_checkpoint = output_checkpoint.expanduser().resolve()
    if output_checkpoint.exists():
        raise FileExistsError(f"Refusing to overwrite {output_checkpoint}")
    if output_checkpoint == baseline_checkpoint:
        raise ValueError("Output must not overwrite the baseline checkpoint")

    base_manifest = base_dataset / "metadata.json"
    expanded_manifest = expanded_dataset / "metadata.json"
    for path in (base_manifest, expanded_manifest):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Dataset manifest is missing or unsafe: {path}")
    base_manifest_sha = sha256_file(base_manifest)
    expanded_manifest_sha = sha256_file(expanded_manifest)
    if base_manifest_sha != EXPECTED_PARENT_MANIFEST_SHA256:
        raise ValueError("Base dataset manifest is not the pinned RSD starter")
    expanded_metadata = json.loads(expanded_manifest.read_text(encoding="utf-8"))
    extension = expanded_metadata.get("holdout_extension", {})
    if extension.get("format") != "HEL-FRACTAL-FRESH-UNSEEN-HOLDOUT-v1":
        raise ValueError("Expanded dataset is missing the new unseen-holdout attestation")
    if extension.get("parent_manifest_sha256") != base_manifest_sha:
        raise ValueError("Expanded holdout does not descend from the pinned base dataset")
    if extension.get("test_model_evaluation_performed_during_build") is not False:
        raise ValueError("Fresh test was evaluated during dataset building")
    if extension.get("test_bytes_used_for_training_or_validation") is not False:
        raise ValueError("Fresh test bytes were used for training or validation")

    with RFS2Reader(baseline_checkpoint) as reader:
        reader.verify_all()
    model, checkpoint_metadata, runtime_state = load_fractal_rfs2(
        baseline_checkpoint,
        device=device,
    )
    training_state = checkpoint_metadata.get("training_state", {})
    if training_state.get("dataset_metadata_sha256") != base_manifest_sha:
        raise ValueError("Parent checkpoint is not bound to the expected base manifest")
    baseline_split_hashes = training_state.get("dataset_split_hashes", {})
    ru = expanded_metadata.get("languages", {}).get("ru", {})
    if not isinstance(ru.get("test"), dict):
        raise ValueError("Expanded dataset does not contain a fresh test split")

    new_split_hashes: dict[str, dict[str, str]] = {}
    for split in ("train", "validation", "test"):
        info = ru[split]
        filename = str(info["file"])
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe {split} stream filename")
        path = (expanded_dataset / relative).resolve(strict=True)
        if expanded_dataset not in path.parents or path.is_symlink():
            raise ValueError(f"{split} stream is outside the expanded dataset")
        if path.stat().st_size != int(info["bytes"]) or sha256_file(path) != info["sha256"]:
            raise ValueError(f"{split} stream integrity check failed")
        new_split_hashes.setdefault("ru", {})[split] = info["sha256"]

    for split in ("train", "validation"):
        old_hash = baseline_split_hashes.get("ru", {}).get(split)
        new_hash = new_split_hashes["ru"][split]
        if old_hash != new_hash:
            raise ValueError(
                f"Expanded {split} bytes differ from the checkpoint's training provenance"
            )
    if baseline_split_hashes.get("ru", {}).get("test") is not None:
        raise ValueError("Parent checkpoint already records a test split; refusing a second rebind")

    # Verify source-document inventory as well as byte-stream equality.
    old_ru = json.loads(base_manifest.read_text(encoding="utf-8"))["languages"]["ru"]
    for split in ("train", "validation"):
        old_sources = {
            row["source_sha256"] for row in old_ru[split]["source_files"]
        }
        new_sources = {
            row["source_sha256"] for row in ru[split]["source_files"]
        }
        if old_sources != new_sources:
            raise ValueError(f"Expanded {split} source-document inventory changed")
    old_sources = {
        row["source_sha256"]
        for split in ("train", "validation")
        for row in old_ru[split]["source_files"]
    }
    test_sources = {row["source_sha256"] for row in ru["test"]["source_files"]}
    if old_sources & test_sources:
        raise ValueError("New test source documents overlap train or validation")

    before_digest = tensor_digest(model)
    original_candidate = checkpoint_metadata.get("candidate")
    provenance = dict(original_candidate) if isinstance(original_candidate, dict) else {}
    provenance.update({
        "kind": "baseline_with_fresh_unseen_test_extension",
        "parent_checkpoint_sha256": sha256_file(baseline_checkpoint),
        "parent_dataset_manifest_sha256": base_manifest_sha,
        "rebound_dataset_manifest_sha256": expanded_manifest_sha,
        "train_stream_unchanged": True,
        "validation_stream_unchanged": True,
        "test_documents_added_after_parent_training": extension["test_documents"],
        "test_stream_integrity_checked_before_candidate_evolution": True,
        "test_model_evaluation_performed_before_candidate_evolution": False,
        "test_bytes_used_for_training_or_validation": False,
        "model_parameter_digest_before": before_digest,
    })

    training_config = copy.deepcopy(training_state["training_config"])
    config = {"model": model.config_dict(), "training": training_config}
    optimizer_config = training_state.get("optimizer_config", {})
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        output_checkpoint,
        model,
        step=int(training_state["step"]),
        best_validation_loss=float(training_state["best_validation_loss"]),
        bytes_seen=int(training_state.get("bytes_seen", 0)),
        config=config,
        dataset_metadata_sha256=expanded_manifest_sha,
        dataset_split_hashes=new_split_hashes,
        optimizer_config=optimizer_config,
        device=torch.device(device),
        validation_history=training_state.get("validation_history", []),
        candidate_metadata=provenance,
        runtime_state=runtime_state,
    )
    with RFS2Reader(output_checkpoint) as reader:
        reader.verify_all()
    rebound_model, rebound_metadata, rebound_runtime = load_fractal_rfs2(
        output_checkpoint,
        device=device,
    )
    after_digest = tensor_digest(rebound_model)
    if after_digest != before_digest:
        raise RuntimeError("Model parameters changed during the metadata-only holdout rebind")
    if rebound_metadata["training_state"]["dataset_metadata_sha256"] != expanded_manifest_sha:
        raise RuntimeError("Rebound checkpoint manifest SHA-256 is incorrect")
    for name, tensor in runtime_state.items():
        restored = rebound_runtime.get(name)
        if restored is None or not torch.equal(restored.cpu(), tensor.cpu()):
            raise RuntimeError(f"RFS2 runtime tensor changed during rebind: {name}")

    return {
        "output_checkpoint": str(output_checkpoint.resolve()),
        "output_checkpoint_sha256": sha256_file(output_checkpoint),
        "parent_checkpoint_sha256": sha256_file(baseline_checkpoint),
        "parent_manifest_sha256": base_manifest_sha,
        "expanded_manifest_sha256": expanded_manifest_sha,
        "step": int(training_state["step"]),
        "parameters": rebound_model.parameter_count(),
        "parameter_digest_before": before_digest,
        "parameter_digest_after": after_digest,
        "model_weights_bit_exact": True,
        "train_validation_streams_unchanged": True,
        "new_test_documents": extension["test_documents"],
        "test_stream_integrity_checked": True,
        "test_stream_read_for_integrity_only": True,
        "test_model_evaluation_performed": False,
        "test_bytes_used_for_training_or_validation": False,
        "runtime_state_names_preserved": sorted(runtime_state),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebind a checkpoint to a fresh holdout manifest after integrity-only test hash verification; no test model evaluation is performed."
    )
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--base-dataset", type=Path, required=True)
    parser.add_argument("--expanded-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    result = rebind_unseen_holdout(
        args.baseline_checkpoint,
        args.base_dataset,
        args.expanded_dataset,
        args.output,
        device=args.device,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
