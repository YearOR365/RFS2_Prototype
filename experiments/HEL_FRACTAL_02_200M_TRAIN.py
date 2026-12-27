from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from experiments.HEL_FRACTAL_01_TRAIN import (
    LANGUAGES,
    load_byte_streams,
    sample_windows,
)
from experiments.HEL_FRACTAL_02_200M_MODEL import (
    HELFractal200M,
    HELFractal200MConfig,
    load_fractal_200m_rfs2,
    save_fractal_200m_rfs2,
)


class FractalGraphFlow200M:
    """Direct cross-scale gradient flow; no optimizer moments or Adam state."""

    def __init__(
        self,
        *,
        base_operator_lr_scale: float,
        residual_lr_scale: float,
        residual_l2: float,
        scale_coupling: float,
        max_grad_rms: float,
    ) -> None:
        self.base_operator_lr_scale = base_operator_lr_scale
        self.residual_lr_scale = residual_lr_scale
        self.residual_l2 = residual_l2
        self.scale_coupling = scale_coupling
        self.max_grad_rms = max_grad_rms

    def step(self, model: HELFractal200M, learning_rate: float) -> float:
        with torch.no_grad():
            clipped_norms: list[torch.Tensor] = []
            for parameter in model.parameters():
                gradient = parameter.grad
                if gradient is None:
                    continue
                gradient_norm = torch.linalg.vector_norm(gradient)
                gradient_rms = gradient_norm / math.sqrt(gradient.numel())
                clip_scale = torch.clamp(
                    self.max_grad_rms / (gradient_rms + 1e-12),
                    max=1.0,
                )
                gradient.mul_(clip_scale)
                clipped_norms.append(gradient_norm * clip_scale)

            if not clipped_norms:
                raise RuntimeError("FractalGraphFlow200M received no gradients")
            grad_norm = torch.linalg.vector_norm(torch.stack(clipped_norms))

            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue

                gradient = parameter.grad
                if name == "context_base_operator":
                    parameter.add_(
                        gradient,
                        alpha=-learning_rate * self.base_operator_lr_scale,
                    )
                elif name == "context_level_operator_residuals":
                    residual = parameter
                    laplacian = torch.empty_like(residual)
                    laplacian[0] = residual[0] - residual[1]
                    laplacian[-1] = residual[-1] - residual[-2]
                    if residual.shape[0] > 2:
                        laplacian[1:-1] = (
                            2.0 * residual[1:-1]
                            - residual[:-2]
                            - residual[2:]
                        )
                    scaled_lr = learning_rate * self.residual_lr_scale
                    parameter.mul_(1.0 - scaled_lr * self.residual_l2)
                    parameter.add_(gradient, alpha=-scaled_lr)
                    parameter.add_(
                        laplacian,
                        alpha=-scaled_lr * self.scale_coupling,
                    )
                elif (
                    name.startswith("context_node_operator_residuals.")
                    or name.startswith("context_node_bias_residuals.")
                    or name == "field_interference"
                ):
                    scaled_lr = learning_rate * self.residual_lr_scale
                    parameter.mul_(1.0 - scaled_lr * self.residual_l2)
                    parameter.add_(gradient, alpha=-scaled_lr)
                elif name == "symbol_composer.base_rule":
                    parameter.add_(
                        gradient,
                        alpha=-learning_rate * self.base_operator_lr_scale,
                    )
                else:
                    parameter.add_(gradient, alpha=-learning_rate)

        return float(grad_norm.detach().cpu())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("model"), dict)
        or not isinstance(value.get("training"), dict)
    ):
        raise ValueError("Config must contain model and training objects")
    return value


@torch.no_grad()
def evaluate(
    model: HELFractal200M,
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train HEL Fractal 200M v0.2 with direct fractal graph flow."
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
    model_config = HELFractal200MConfig(**raw_config["model"])
    model_config.validate()
    train_config = dict(raw_config["training"])

    requested_device = str(train_config.get("device", "auto"))
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    seed = int(train_config.get("seed", 42))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    total_steps = int(args.steps or train_config.get("steps", 20000))
    if total_steps <= 0:
        raise ValueError("--steps must be positive")

    gpu_limit = int(train_config.get("gpu_data_limit_mb", 128)) * 1024 * 1024
    train_streams, dataset_sha, _ = load_byte_streams(
        args.data_dir,
        "train",
        device,
        gpu_limit,
    )
    validation_streams, validation_sha, _ = load_byte_streams(
        args.data_dir,
        "validation",
        device,
        gpu_limit,
    )
    if dataset_sha != validation_sha:
        raise ValueError("Training and validation manifest hashes differ")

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

    if args.resume is not None:
        model, checkpoint_metadata, runtime_state = load_fractal_200m_rfs2(
            args.resume,
            device=device,
        )
        if model.config_dict() != model_config.to_dict():
            raise ValueError("Resume checkpoint architecture differs from config")
        training_state = checkpoint_metadata.get("training_state", {})
        if training_state.get("dataset_metadata_sha256") != dataset_sha:
            raise ValueError(
                "Resume checkpoint belongs to a different dataset manifest"
            )
        start_step = int(training_state.get("step", 0))
        best_validation_loss = float(
            training_state.get("best_validation_loss", float("inf"))
        )
        bytes_seen = int(training_state.get("bytes_seen", 0))
        cpu_rng = runtime_state.get("state.rng.cpu")
        if cpu_rng is not None:
            torch.set_rng_state(cpu_rng.cpu())
        cuda_rng = runtime_state.get("state.rng.cuda.0")
        if device.type == "cuda" and cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng.cpu(), device=device)
        print(f"Resumed HEL Fractal 200M from step {start_step}", flush=True)
    else:
        model = HELFractal200M(model_config).to(device)

    actual_parameters = model.parameter_count()
    expected_parameters = model.expected_parameter_count()
    if actual_parameters != 200_059_935 or actual_parameters != expected_parameters:
        raise RuntimeError(
            f"Parameter calibration mismatch: actual={actual_parameters:,}; "
            f"expected={expected_parameters:,}"
        )

    if start_step >= total_steps:
        raise ValueError(
            f"Checkpoint step {start_step} already reaches final step {total_steps}"
        )

    flow_config = {
        "base_operator_lr_scale": float(
            train_config.get("base_operator_lr_scale", 0.25)
        ),
        "residual_lr_scale": float(train_config.get("residual_lr_scale", 0.25)),
        "residual_l2": float(train_config.get("residual_l2", 0.00001)),
        "scale_coupling": float(train_config.get("scale_coupling", 0.0005)),
        "max_grad_rms": float(train_config.get("max_grad_rms", 0.05)),
    }
    flow = FractalGraphFlow200M(**flow_config)

    batch_size = int(train_config.get("batch_size", 1))
    eval_interval = int(train_config.get("eval_interval", 2000))
    save_interval = int(train_config.get("save_interval", 5000))
    eval_batches = int(train_config.get("eval_batches", 2))
    progress_interval = int(train_config.get("progress_interval", 10))
    if min(batch_size, eval_interval, save_interval, eval_batches, progress_interval) <= 0:
        raise ValueError("Batch and training intervals must be positive")

    output_dir = Path(
        args.output_dir
        or train_config.get(
            "output_dir",
            "experiments/hel_fractal_02_200m/checkpoints_run01",
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"HEL Fractal 0.2 | parameters={actual_parameters:,} | "
        f"device={device} | precision=FP32 | batch={batch_size}",
        flush=True,
    )
    print(
        f"Context={model.config.context_bytes} bytes | width={model.config.width} | "
        f"fractal_fields={model.config.field_count} | "
        f"context_nodes={model.config.context_node_total}",
        flush=True,
    )
    print(
        f"Gradient control: per-parameter RMS clipping at {flow_config['max_grad_rms']:.4f}",
        flush=True,
    )
    print(
        "Architecture: shared recursive matrix operator + scale residuals + "
        "address-specific node residuals + coupled parallel fields; "
        "Transformer=False, Attention=False, BPE=False, AdamW=False",
        flush=True,
    )
    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
        total_memory = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        print(
            f"CUDA memory: allocated={allocated:.2f} GiB | "
            f"reserved={reserved:.2f} GiB | total={total_memory:.2f} GiB",
            flush=True,
        )

    started = time.time()
    languages_per_step = LANGUAGES
    model.train()

    for step in range(start_step, total_steps):
        language = languages_per_step[step % len(languages_per_step)]
        windows = sample_windows(
            train_streams[language],
            batch_size,
            model.config.context_bytes,
            device,
        )

        model.zero_grad(set_to_none=True)
        loss, scale_losses = model.training_loss(windows)
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError(f"Non-finite HEL Fractal 200M loss at step {step + 1}")
        loss.backward()

        progress = step / max(1, total_steps)
        warmup = min(1.0, (step + 1) / 250.0)
        learning_rate = (
            float(train_config.get("learning_rate", 0.002))
            * warmup
            * (0.25 + 0.75 * math.sqrt(max(0.0, 1.0 - progress)))
        )
        grad_norm = flow.step(model, learning_rate)
        bytes_seen += batch_size * model.config.context_bytes

        if (step + 1) % progress_interval == 0 or step == start_step:
            elapsed = time.time() - started
            scale_text = " ".join(
                f"{name}={float(value.detach().cpu()):.3f}"
                for name, value in scale_losses.items()
            )
            if device.type == "cuda":
                allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
                reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
                memory_text = f" | VRAM={allocated:.2f}/{reserved:.2f}GiB"
            else:
                memory_text = ""
            print(
                f"step {step + 1}/{total_steps} | lang={language} | "
                f"loss={float(loss.detach().cpu()):.4f} | grad={grad_norm:.3f} | "
                f"lr={learning_rate:.6f} | elapsed={elapsed:.1f}s | "
                f"{scale_text}{memory_text}",
                flush=True,
            )

        if (step + 1) % eval_interval == 0 or step + 1 == total_steps:
            validation = evaluate(
                model,
                validation_streams,
                device,
                batch_size,
                eval_batches,
            )
            print(
                "validation | "
                + " | ".join(
                    f"{lang}={validation[lang]:.4f}"
                    for lang in (*LANGUAGES, "mean")
                ),
                flush=True,
            )
            if validation["mean"] < best_validation_loss:
                best_validation_loss = validation["mean"]
                save_fractal_200m_rfs2(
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
                print("Saved best HEL Fractal 200M RFS2 model.", flush=True)

        if (step + 1) % save_interval == 0 or step + 1 == total_steps:
            save_fractal_200m_rfs2(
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
            print("Saved latest HEL Fractal 200M RFS2 model.", flush=True)

    print(f"HEL Fractal 200M training finished at step {total_steps}.", flush=True)
    print(f"RFS2 checkpoints: {output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
