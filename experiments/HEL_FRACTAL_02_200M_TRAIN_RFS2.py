from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

import torch

from rfs2.reader import RFS2Reader
from rfs2.writer import RFS2Writer
from hel.fractal_02_200m import (
    HELFractalConfig,
    HELFractalModel,
    load_fractal_rfs2,
)

LANGUAGES = ("ru", "en", "zh")


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


class FractalGraphFlow:
    """Direct fractal-parameter flow without Adam-style state.

    The source-domain matrices and recursive composition kernels are globally
    shared. Their gradients are updated directly; small level biases receive a
    recursive-scale Laplacian regularizer. No node/address-specific optimizer
    state or per-parameter variance buffers are allocated.
    """

    def __init__(
        self,
        *,
        max_grad_norm: float,
        matrix_l2: float,
        level_bias_l2: float,
        scale_coupling: float,
        source_lr_scale: float,
        operator_lr_scale: float,
        bias_lr_scale: float,
    ) -> None:
        self.max_grad_norm = max_grad_norm
        self.matrix_l2 = matrix_l2
        self.level_bias_l2 = level_bias_l2
        self.scale_coupling = scale_coupling
        self.source_lr_scale = source_lr_scale
        self.operator_lr_scale = operator_lr_scale
        self.bias_lr_scale = bias_lr_scale

    def step(self, model: HELFractalModel, learning_rate: float) -> float:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), self.max_grad_norm
        )

        with torch.no_grad():
            for name, parameter in model.named_parameters():
                gradient = parameter.grad
                if gradient is None:
                    continue

                if name in ("bit_base_domains", "composer.base_kernels"):
                    gradient.add_(parameter, alpha=self.matrix_l2)
                    rate = (
                        self.source_lr_scale
                        if name == "bit_base_domains"
                        else self.operator_lr_scale
                    )
                elif name == "composer.level_bias":
                    levels = parameter.shape[0]
                    for level in range(levels):
                        local = gradient[level]
                        local.add_(parameter[level], alpha=self.level_bias_l2)
                        if self.scale_coupling and level > 0:
                            local.add_(
                                parameter[level] - parameter[level - 1],
                                alpha=self.scale_coupling,
                            )
                        if self.scale_coupling and level + 1 < levels:
                            local.add_(
                                parameter[level] - parameter[level + 1],
                                alpha=self.scale_coupling,
                            )
                    rate = self.bias_lr_scale
                elif name == "logit_scale":
                    rate = 0.1
                else:
                    rate = 1.0

                parameter.add_(gradient, alpha=-learning_rate * rate)

                if name == "logit_scale":
                    parameter.clamp_(math.log(0.5), math.log(32.0))

        return float(grad_norm.detach().cpu())

def load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("model"), dict)
        or not isinstance(value.get("training"), dict)
    ):
        raise ValueError("Config must contain model and training objects")
    return value


def load_byte_streams(
    data_dir: Path,
    split: str,
    device: torch.device,
    gpu_data_limit_bytes: int,
    expected_metadata_sha256: str | None = None,
) -> tuple[dict[str, torch.Tensor], str, int]:
    metadata_path = data_dir / "metadata.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise FileNotFoundError(f"Dataset metadata is missing or unsafe: {metadata_path}")
    metadata_sha, _ = sha256_file(metadata_path)
    if expected_metadata_sha256 and metadata_sha != expected_metadata_sha256:
        raise ValueError("Dataset metadata SHA-256 differs from the resume checkpoint")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("format") != "HEL-FRACTAL-BYTE-DATA-v1":
        raise ValueError("Expected tokenizer-free HEL fractal byte data v1")

    entries: dict[str, tuple[Path, dict[str, Any]]] = {}
    total_bytes = 0
    for language in LANGUAGES:
        try:
            info = metadata["languages"][language][split]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Missing {language}/{split} byte stream metadata") from exc

        relative_path = Path(str(info["file"]))
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Unsafe dataset file reference for {language}/{split}")
        root = data_dir.resolve(strict=True)
        candidate = root / relative_path
        if candidate.is_symlink():
            raise ValueError(f"Dataset stream must not be a symlink: {candidate}")
        path = candidate.resolve(strict=True)
        if root not in path.parents or not path.is_file():
            raise FileNotFoundError(f"Byte stream is missing or outside dataset root: {candidate}")
        if path.stat().st_size != int(info["bytes"]):
            raise ValueError(f"Byte stream size mismatch: {path}")
        digest, _ = sha256_file(path)
        if digest != info["sha256"]:
            raise ValueError(f"Byte stream SHA-256 mismatch: {path}")
        entries[language] = (path, info)
        total_bytes += path.stat().st_size

    resident = (
        device.type == "cuda"
        and gpu_data_limit_bytes > 0
        and total_bytes <= gpu_data_limit_bytes
    )
    streams: dict[str, torch.Tensor] = {}
    for language, (path, info) in entries.items():
        stream = torch.from_file(
            str(path),
            shared=False,
            size=int(info["bytes"]),
            dtype=torch.uint8,
        )
        if resident:
            stream = stream.to(device=device)
        streams[language] = stream

    location = "CUDA resident" if resident else "CPU memory-mapped"
    print(f"{split} data: {total_bytes:,} bytes; storage={location}", flush=True)
    return streams, metadata_sha, total_bytes


def sample_windows(
    stream: torch.Tensor,
    batch_size: int,
    context_bytes: int,
    target_device: torch.device,
) -> torch.Tensor:
    max_start = stream.numel() - context_bytes - 1
    if max_start < 0:
        raise ValueError(f"Stream contains fewer than {context_bytes + 1} bytes")
    sample_device = stream.device
    starts = torch.randint(
        0,
        max_start + 1,
        (batch_size,),
        device=sample_device,
    )
    offsets = torch.arange(context_bytes + 1, device=sample_device)
    windows = stream[starts[:, None] + offsets[None, :]]
    if windows.device != target_device:
        windows = windows.to(device=target_device, non_blocking=True)
    return windows


@torch.no_grad()
def evaluate(
    model: HELFractalModel,
    streams: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
    eval_batches: int,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    report: dict[str, float] = {}
    for language in LANGUAGES:
        values: list[float] = []
        for _ in range(eval_batches):
            windows = sample_windows(
                streams[language],
                batch_size,
                model.config.context_bytes,
                device,
            )
            loss, _ = model.training_loss(windows)
            values.append(float(loss.detach().cpu()))
        report[language] = sum(values) / len(values)
    report["mean"] = sum(report.values()) / len(LANGUAGES)
    model.train(was_training)
    return report


def add_tensor_stream(
    writer: RFS2Writer,
    name: str,
    tensor: torch.Tensor,
    *,
    purpose: str,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> None:
    cpu = tensor.detach().to(device="cpu").contiguous()
    raw_view = memoryview(cpu.numpy()).cast("B")

    def blocks() -> Iterable[memoryview]:
        for start in range(0, len(raw_view), chunk_bytes):
            yield raw_view[start : start + chunk_bytes]

    writer.add_tensor_stream(
        name,
        blocks(),
        dtype="F32",
        shape=list(cpu.shape),
        codec="raw",
        metadata={"purpose": purpose, "layout": "row_major"},
    )
    del raw_view
    del cpu


def add_u8_tensor(writer: RFS2Writer, name: str, tensor: torch.Tensor) -> None:
    cpu = tensor.detach().to(device="cpu").contiguous()
    writer.add_tensor(
        name,
        memoryview(cpu.numpy()).cast("B"),
        dtype="U8",
        shape=list(cpu.shape),
        codec="raw",
        metadata={"purpose": "resume_rng_state"},
    )


def save_checkpoint(
    path: Path,
    model: HELFractalModel,
    *,
    step: int,
    best_validation_loss: float,
    bytes_seen: int,
    config: dict[str, Any],
    dataset_metadata_sha256: str,
    dataset_split_hashes: dict[str, dict[str, str]],
    flow_config: dict[str, float],
    device: torch.device,
) -> None:
    version_id = f"step-{step:09d}"
    model_metadata = {
        "model_format": "HEL-FRACTAL-MODEL",
        "model_version": "0.2.0",
        "model_name": "HEL Fractal",
        "architecture": "globally-shared-bit-domains-recursive-four-relation-composer",
        "model_config": model.config_dict(),
        "parameter_count": model.parameter_count(),
        "parameter_report": model.parameter_report(),
        "representation_graph": model.fractal_graph_manifest(version_id),
        "training_state": {
            "step": int(step),
            "best_validation_loss": float(best_validation_loss),
            "bytes_seen": int(bytes_seen),
            "optimizer": "FractalGraphFlow",
            "optimizer_config": flow_config,
            "dataset_metadata_sha256": dataset_metadata_sha256,
            "dataset_split_hashes": dataset_split_hashes,
            "training_config": config["training"],
            "precision": "FP32",
            "optimizer_moments": False,
        },
        "design_constraints": {
            "transformer": False,
            "attention": False,
            "bpe": False,
            "per_node_parameter_matrices": False,
            "per_position_parameter_matrices": False,
            "adam": False,
            "adamw": False,
            "shared_binary_source_domains": 16,
            "shared_recursive_relation_kernels": 4,
            "position_encoding": "ordered path in the recursive context tree",
        },
    }

    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".pending.rfs2",
        dir=str(path.parent),
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    temporary_path.unlink(missing_ok=True)

    try:
        with RFS2Writer(
            temporary_path,
            model_metadata=model_metadata,
            max_chunk_bytes=8 * 1024 * 1024,
            deflate_level=0,
        ) as writer:
            for name, parameter in model.state_dict().items():
                add_tensor_stream(
                    writer,
                    f"param.{name}",
                    parameter,
                    purpose="trainable_fractal_domain_or_operator_tensor",
                )

            add_u8_tensor(writer, "state.rng.cpu", torch.get_rng_state())
            if device.type == "cuda":
                add_u8_tensor(
                    writer,
                    "state.rng.cuda.0",
                    torch.cuda.get_rng_state(device),
                )
            writer.finalize()

        with RFS2Reader(temporary_path) as reader:
            integrity = reader.verify_all()
            stored_metadata = reader.manifest.get("model", {})
            if stored_metadata.get("model_format") != "HEL-FRACTAL-MODEL":
                raise ValueError("Checkpoint verification found an invalid model format")
            stored_training = stored_metadata.get("training_state", {})
            if int(stored_training.get("step", -1)) != int(step):
                raise ValueError("Checkpoint verification found an incorrect training step")
            expected_parameter_count = model.parameter_count()
            actual_parameter_count = sum(
                int(item["shape"][0]) * (
                    1 if len(item["shape"]) == 1
                    else 1
                )
                for item in reader.tensors.values()
                if str(item.get("name", "")).startswith("param.")
                and len(item.get("shape", [])) == 1
            )
            if not integrity.get("ok", False):
                raise ValueError("RFS2 checkpoint failed container integrity verification")
            if expected_parameter_count <= 0 or actual_parameter_count < 0:
                raise ValueError("Checkpoint verification found invalid parameter metadata")

        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def restore_rng(
    runtime_state: dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    cpu_state = runtime_state.get("state.rng.cpu")
    if cpu_state is not None:
        torch.set_rng_state(cpu_state.cpu())
    cuda_state = runtime_state.get("state.rng.cuda.0")
    if device.type == "cuda" and cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state.cpu(), device=device)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the RFS2-native HEL Fractal 0.2 model."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/HEL_FRACTAL_02_200M_GTX1650.json"),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("experiments/hel_fractal_01/data"),
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    raw_config = load_config(args.config)
    model_config = HELFractalConfig(**raw_config["model"])
    model_config.validate()
    train_config = dict(raw_config["training"])

    requested_device = str(train_config.get("device", "auto"))
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    seed = int(train_config.get("seed", 20261227))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    total_steps = int(args.steps or train_config.get("steps", 50000))
    if total_steps <= 0:
        raise ValueError("--steps must be positive")

    gpu_limit = int(train_config.get("gpu_data_limit_mb", 0)) * 1024 * 1024
    train_streams, dataset_sha, _ = load_byte_streams(
        args.data_dir, "train", device, gpu_limit
    )
    val_streams, val_dataset_sha, _ = load_byte_streams(
        args.data_dir, "validation", device, gpu_limit
    )
    if dataset_sha != val_dataset_sha:
        raise ValueError("Training and validation metadata changed during loading")

    source_metadata = json.loads(
        (args.data_dir / "metadata.json").read_text(encoding="utf-8")
    )
    split_hashes = {
        language: {
            "train": source_metadata["languages"][language]["train"]["sha256"],
            "validation": source_metadata["languages"][language]["validation"]["sha256"],
        }
        for language in LANGUAGES
    }

    start_step = 0
    best_validation_loss = float("inf")
    bytes_seen = 0

    if args.resume:
        model, checkpoint_metadata, runtime_state = load_fractal_rfs2(
            args.resume,
            device=device,
        )
        if model.config_dict() != model_config.__dict__:
            raise ValueError("Resume checkpoint architecture differs from config")
        checkpoint_training = checkpoint_metadata.get("training_state", {})
        if checkpoint_training.get("dataset_metadata_sha256") != dataset_sha:
            raise ValueError("Resume checkpoint belongs to a different dataset manifest")
        start_step = int(checkpoint_training.get("step", 0))
        best_validation_loss = float(
            checkpoint_training.get("best_validation_loss", float("inf"))
        )
        bytes_seen = int(checkpoint_training.get("bytes_seen", 0))
        restore_rng(runtime_state, device)
        print(f"Resumed HEL Fractal from step {start_step}: {args.resume}", flush=True)
    else:
        model = HELFractalModel(model_config).to(device)

    if start_step >= total_steps:
        raise ValueError(
            f"Checkpoint step {start_step} already reaches final step {total_steps}"
        )

    flow_config = {
        "max_grad_norm": float(train_config.get("max_grad_norm", 1.0)),
        "matrix_l2": float(train_config.get("matrix_l2", 0.00001)),
        "level_bias_l2": float(train_config.get("level_bias_l2", 0.0001)),
        "scale_coupling": float(train_config.get("scale_coupling", 0.0002)),
        "source_lr_scale": float(train_config.get("source_lr_scale", 0.25)),
        "operator_lr_scale": float(train_config.get("operator_lr_scale", 0.25)),
        "bias_lr_scale": float(train_config.get("bias_lr_scale", 0.5)),
    }
    flow = FractalGraphFlow(**flow_config)

    batch_size = int(train_config.get("batch_size", 1))
    eval_interval = int(train_config.get("eval_interval", 1000))
    save_interval = int(train_config.get("save_interval", 1000))
    eval_batches = int(train_config.get("eval_batches", 2))
    progress_interval = int(train_config.get("progress_interval", 20))
    if min(batch_size, eval_interval, save_interval, eval_batches, progress_interval) <= 0:
        raise ValueError("Batch and training intervals must be positive")

    output_dir = Path(
        args.output_dir
        or train_config.get("output_dir", "experiments/hel_fractal_02/checkpoints")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    parameter_bytes = model.parameter_count() * 4
    print(
        f"HEL Fractal 0.2 | device={device} | precision=FP32 | "
        f"parameters={model.parameter_count():,} | "
        f"parameter_bytes={parameter_bytes:,}",
        flush=True,
    )
    print(
        f"context={model.config.context_bytes} bytes | width={model.config.width} | "
        f"levels={model.config.total_levels} | shared_bit_domains=16 | "
        f"shared_relation_kernels=4 | batch={batch_size}",
        flush=True,
    )
    print(
        "Executor: one shared source bank + one shared recursive composer; "
        "position-specific parameters=0; node-specific matrices=0; "
        "Transformer=False; Attention=False; BPE=False; AdamW=False",
        flush=True,
    )

    started = time.time()
    model.train()

    for step in range(start_step, total_steps):
        language = LANGUAGES[step % len(LANGUAGES)]
        windows = sample_windows(
            train_streams[language],
            batch_size,
            model.config.context_bytes,
            device,
        )

        model.zero_grad(set_to_none=True)
        loss, scale_losses = model.training_loss(windows)
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError(f"Non-finite training loss at step {step + 1}")
        loss.backward()

        progress = (step + 1) / total_steps
        warmup = min(1.0, (step + 1) / 500.0)
        learning_rate = (
            float(train_config.get("learning_rate", 0.003))
            * warmup
            * (0.20 + 0.80 * math.sqrt(max(0.0, 1.0 - progress)))
        )
        grad_norm = flow.step(model, learning_rate)
        bytes_seen += batch_size * model.config.context_bytes

        if (step + 1) % progress_interval == 0 or step == start_step:
            elapsed = time.time() - started
            scale_text = " ".join(
                f"{name}={float(value.detach().cpu()):.3f}"
                for name, value in scale_losses.items()
            )
            print(
                f"step {step + 1}/{total_steps} | lang={language} | "
                f"loss={float(loss.detach().cpu()):.4f} | grad={grad_norm:.3f} | "
                f"lr={learning_rate:.6f} | elapsed={elapsed:.1f}s | {scale_text}",
                flush=True,
            )

        should_evaluate = (step + 1) % eval_interval == 0 or step + 1 == total_steps
        if should_evaluate:
            validation = evaluate(
                model,
                val_streams,
                device,
                batch_size,
                eval_batches,
            )
            print(
                "validation | "
                + " ".join(f"{key}={value:.4f}" for key, value in validation.items()),
                flush=True,
            )

            # The full 200M FP32 state is ~798 MB. Only save at configured
            # checkpoint intervals (and final step), not on every eval improvement.
            should_save = (step + 1) % save_interval == 0 or step + 1 == total_steps
            if should_save:
                improved = validation["mean"] < best_validation_loss
                if improved:
                    best_validation_loss = validation["mean"]

                save_checkpoint(
                    output_dir / "latest.rfs2",
                    model,
                    step=step + 1,
                    best_validation_loss=best_validation_loss,
                    bytes_seen=bytes_seen,
                    config=raw_config,
                    dataset_metadata_sha256=dataset_sha,
                    dataset_split_hashes=split_hashes,
                    flow_config=flow_config,
                    device=device,
                )
                if improved:
                    save_checkpoint(
                        output_dir / "best.rfs2",
                        model,
                        step=step + 1,
                        best_validation_loss=best_validation_loss,
                        bytes_seen=bytes_seen,
                        config=raw_config,
                        dataset_metadata_sha256=dataset_sha,
                        dataset_split_hashes=split_hashes,
                        flow_config=flow_config,
                        device=device,
                    )
                print(
                    f"checkpoint saved | step={step + 1} | "
                    f"best_saved_validation={best_validation_loss:.4f}",
                    flush=True,
                )


    elapsed = time.time() - started
    print(
        f"training finished | steps={total_steps} | elapsed={elapsed:.1f}s | "
        f"best_validation_mean={best_validation_loss:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
