from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from experiments.HEL_FRACTAL_01_MODEL import (
    HELFractalConfig,
    HELFractalModel,
    load_fractal_rfs2,
)
from experiments.HEL_FRACTAL_01_TRAIN import save_checkpoint, sha256_file


def model_parameter_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        cpu = tensor.detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(cpu.shape)).encode("ascii"))
        digest.update(str(cpu.dtype).encode("ascii"))
        digest.update(cpu.numpy().tobytes(order="C"))
    return digest.hexdigest()


def initialize_center_shared_candidate(
    baseline_checkpoint: str | Path,
    output_checkpoint: str | Path,
    *,
    device: torch.device | str = "auto",
    config_output: str | Path | None = None,
) -> dict[str, Any]:
    """Create an isolated centered candidate from an unchanged baseline checkpoint.

    The model tensors are copied exactly. Candidate training counters and validation
    history are reset because the modified forward operator has not yet been evaluated.
    The original checkpoint's data provenance, optimizer settings and RNG tensors remain
    attached to the candidate initialization. No dataset split is opened by this tool.
    """
    baseline_path = Path(baseline_checkpoint).expanduser()
    output_path = Path(output_checkpoint).expanduser()

    def reject_symlink_components(path: Path, label: str) -> None:
        for component in (path, *path.parents):
            if component.is_symlink():
                raise ValueError(f"{label} path must not contain symlinks: {component}")

    reject_symlink_components(baseline_path, "Baseline checkpoint")
    reject_symlink_components(output_path, "Candidate output")
    baseline_path = baseline_path.resolve(strict=True)
    output_path = output_path.resolve()
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Baseline checkpoint does not exist: {baseline_path}")
    if baseline_path == output_path:
        raise ValueError("Candidate output must not overwrite the baseline checkpoint")
    if output_path.parent == baseline_path.parent:
        raise ValueError("Candidate output must use a separate directory from the baseline")
    if output_path.exists():
        raise FileExistsError(f"Candidate checkpoint already exists: {output_path}")

    if isinstance(device, str):
        requested_device = device
        if requested_device == "auto":
            target_device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            target_device = torch.device(requested_device)
    else:
        target_device = device
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    baseline_model, metadata, runtime_state = load_fractal_rfs2(
        baseline_path, device=target_device
    )
    if baseline_model.config.center_shared_signal:
        raise ValueError("The supplied checkpoint is already a centered candidate")

    training_state = metadata.get("training_state")
    if not isinstance(training_state, dict):
        raise ValueError("Baseline checkpoint has no training_state object")
    training_config = training_state.get("training_config")
    if not isinstance(training_config, dict):
        raise ValueError("Baseline checkpoint has no stored training_config")
    dataset_sha = training_state.get("dataset_metadata_sha256")
    if (
        not isinstance(dataset_sha, str)
        or len(dataset_sha) != 64
        or any(character not in "0123456789abcdef" for character in dataset_sha)
    ):
        raise ValueError("Baseline checkpoint has no valid dataset manifest SHA-256")
    split_hashes = training_state.get("dataset_split_hashes")
    if not isinstance(split_hashes, dict):
        raise ValueError("Baseline checkpoint has no dataset split provenance")
    optimizer_config = training_state.get("optimizer_config", {})
    if not isinstance(optimizer_config, dict):
        raise ValueError("Baseline checkpoint optimizer_config must be an object")

    baseline_digest = model_parameter_digest(baseline_model)
    candidate_config = HELFractalConfig(
        context_bytes=baseline_model.config.context_bytes,
        width=baseline_model.config.width,
        center_shared_signal=True,
    )
    candidate_model = HELFractalModel(candidate_config).to(target_device)
    candidate_model.load_state_dict(baseline_model.state_dict(), strict=True)
    candidate_digest = model_parameter_digest(candidate_model)
    if candidate_digest != baseline_digest:
        raise RuntimeError("Candidate initialization changed baseline parameter values")
    if candidate_model.parameter_count() != baseline_model.parameter_count():
        raise RuntimeError("Candidate initialization changed the parameter count")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = (
        Path(config_output).expanduser()
        if config_output is not None
        else output_path.with_suffix(".config.json")
    )
    reject_symlink_components(config_path, "Candidate config")
    config_path = config_path.resolve()
    if config_path in (baseline_path, output_path):
        raise ValueError("Candidate config path collides with a checkpoint path")
    if config_path.exists():
        raise FileExistsError(f"Candidate config already exists: {config_path}")

    candidate_training_config = dict(training_config)
    candidate_training_config["device"] = str(target_device)
    candidate_run_dir = output_path.parent / f"{output_path.stem}_run"
    candidate_training_config["output_dir"] = str(
        candidate_run_dir / "checkpoints"
    )
    config_document = {
        "model": candidate_model.config_dict(),
        "training": candidate_training_config,
    }

    baseline_step = int(training_state.get("step", 0))
    baseline_validation_loss = float(
        training_state.get("best_validation_loss", 0.0)
    )
    candidate_metadata = {
        "kind": "architecture_candidate_initialization",
        "variant": "center_shared_signal_v1",
        "initialization": "exact_baseline_parameter_state_copy",
        "baseline_checkpoint_sha256": sha256_file(baseline_path),
        "baseline_parameter_digest": baseline_digest,
        "initialized_parameter_digest": candidate_digest,
        "baseline_step": baseline_step,
        "baseline_best_validation_loss": baseline_validation_loss,
        "training_started": False,
        "candidate_steps_completed": 0,
        "test_split_accessed": False,
    }

    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(config_document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    try:
        save_checkpoint(
            output_path,
            candidate_model,
            step=0,
            best_validation_loss=1.0e30,
            bytes_seen=0,
            config={"training": candidate_training_config},
            dataset_metadata_sha256=dataset_sha,
            dataset_split_hashes=split_hashes,
            optimizer_config=optimizer_config,
            device=target_device,
            validation_history=[],
            candidate_metadata=candidate_metadata,
            runtime_state=runtime_state,
        )
    except Exception:
        config_path.unlink(missing_ok=True)
        raise

    return {
        "candidate_checkpoint": str(output_path.resolve()),
        "candidate_config": str(config_path.resolve()),
        "variant": "center_shared_signal_v1",
        "baseline_checkpoint_sha256": candidate_metadata["baseline_checkpoint_sha256"],
        "baseline_parameter_digest": baseline_digest,
        "initialized_parameter_digest": candidate_digest,
        "parameters": candidate_model.parameter_count(),
        "baseline_step": baseline_step,
        "candidate_training_step": 0,
        "test_split_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an isolated HEL Fractal centered-shared-signal candidate."
    )
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config-output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    result = initialize_center_shared_candidate(
        args.baseline_checkpoint,
        args.output,
        device=args.device,
        config_output=args.config_output,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
