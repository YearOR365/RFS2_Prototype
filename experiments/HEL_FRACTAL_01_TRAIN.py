from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from rfs2.writer import RFS2Writer
from experiments.HEL_FRACTAL_01_MODEL import (
    HELFractalConfig,
    HELFractalModel,
    load_fractal_rfs2,
)

SUPPORTED_LANGUAGES = ("ru", "en", "zh")
# Retained as the canonical language order for existing multilingual datasets.
LANGUAGES = SUPPORTED_LANGUAGES


def dataset_languages(metadata: dict[str, Any]) -> tuple[str, ...]:
    languages = metadata.get("languages")
    if not isinstance(languages, dict) or not languages:
        raise ValueError("Dataset metadata must contain at least one language stream")
    unknown = set(languages) - set(SUPPORTED_LANGUAGES)
    if unknown:
        raise ValueError(f"Unsupported dataset languages: {sorted(unknown)}")
    selected = tuple(language for language in SUPPORTED_LANGUAGES if language in languages)
    if not selected:
        raise ValueError("Dataset metadata contains no supported language streams")
    return selected


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_scheduled_learning_rate(
    base_learning_rate: float,
    completed_step: int,
    schedule_total_steps: int,
) -> float:
    """Return a deterministic LR indexed by the global step and fixed schedule horizon."""
    if not math.isfinite(base_learning_rate) or base_learning_rate <= 0:
        raise ValueError("base_learning_rate must be finite and positive")
    if type(completed_step) is not int or completed_step < 1:
        raise ValueError("completed_step must be a positive integer")
    if type(schedule_total_steps) is not int or schedule_total_steps < 1:
        raise ValueError("schedule_total_steps must be a positive integer")
    if completed_step > schedule_total_steps:
        raise ValueError("completed_step exceeds schedule_total_steps")
    progress = (completed_step - 1) / schedule_total_steps
    warmup = min(1.0, completed_step / 100.0)
    return (
        base_learning_rate
        * warmup
        * (0.25 + 0.75 * math.sqrt(max(0.0, 1.0 - progress)))
    )


class FractalGraphFlow:
    """Cross-scale gradient flow for a shared rule and its level residuals.

    No Adam, AdamW, momentum buffers or per-parameter variance estimates are used.
    Shared-rule parameters follow the aggregate autograd gradient. Scale residuals
    additionally receive a local energy penalty and a discrete scale-Laplacian term.
    """

    def __init__(
        self,
        *,
        base_rule_lr_scale: float,
        residual_lr_scale: float,
        residual_l2: float,
        scale_coupling: float,
        max_grad_norm: float,
    ) -> None:
        self.base_rule_lr_scale = base_rule_lr_scale
        self.residual_lr_scale = residual_lr_scale
        self.residual_l2 = residual_l2
        self.scale_coupling = scale_coupling
        self.max_grad_norm = max_grad_norm

    def step(self, model: HELFractalModel, learning_rate: float) -> float:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), self.max_grad_norm
        )

        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue

                gradient = parameter.grad
                if name == "composer.level_residual":
                    residual = parameter
                    if residual.shape[0] > 1:
                        laplacian = torch.empty_like(residual)
                        laplacian[0] = residual[0] - residual[1]
                        laplacian[-1] = residual[-1] - residual[-2]
                        if residual.shape[0] > 2:
                            laplacian[1:-1] = (
                                2.0 * residual[1:-1]
                                - residual[:-2]
                                - residual[2:]
                            )
                    else:
                        laplacian = torch.zeros_like(residual)

                    direction = (
                        gradient
                        + self.residual_l2 * residual
                        + self.scale_coupling * laplacian
                    )
                    parameter.add_(
                        direction,
                        alpha=-learning_rate * self.residual_lr_scale,
                    )
                elif name == "composer.base_rule":
                    parameter.add_(
                        gradient,
                        alpha=-learning_rate * self.base_rule_lr_scale,
                    )
                elif name.startswith(("bit_node_residuals.", "context_node_residuals.")):
                    direction = gradient + self.residual_l2 * parameter
                    parameter.add_(
                        direction,
                        alpha=-learning_rate * self.residual_lr_scale,
                    )
                elif name == "logit_scale":
                    parameter.add_(gradient, alpha=-learning_rate * 0.1)
                    parameter.clamp_(math.log(0.5), math.log(32.0))
                else:
                    parameter.add_(gradient, alpha=-learning_rate)

        return float(grad_norm.detach().cpu())


def load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("model"), dict) or not isinstance(value.get("training"), dict):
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
    metadata_sha = sha256_file(metadata_path)
    if expected_metadata_sha256 and metadata_sha != expected_metadata_sha256:
        raise ValueError("Dataset metadata SHA-256 differs from the resumed checkpoint")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("format") not in (
        "HEL-FRACTAL-BYTE-DATA-v1",
        "HEL-FRACTAL-BYTE-DATA-v2",
    ):
        raise ValueError("This trainer requires tokenizer-free HEL fractal byte data")

    languages = dataset_languages(metadata)
    files: dict[str, tuple[Path, dict[str, Any]]] = {}
    total_bytes = 0
    for language in languages:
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
        if sha256_file(path) != info["sha256"]:
            raise ValueError(f"Byte stream SHA-256 mismatch: {path}")
        total_bytes += path.stat().st_size
        files[language] = (path, info)

    resident = device.type == "cuda" and total_bytes <= gpu_data_limit_bytes
    streams: dict[str, torch.Tensor] = {}
    for language, (path, info) in files.items():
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
    if max_start <= 0:
        raise ValueError(
            f"Stream contains fewer than {context_bytes + 2} bytes"
        )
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
    languages = tuple(streams)
    if not languages:
        raise ValueError("Validation requires at least one language stream")
    for language in languages:
        values: list[float] = []
        for _ in range(eval_batches):
            windows = sample_windows(
                streams[language], batch_size, model.config.context_bytes, device
            )
            loss, _ = model.training_loss(windows)
            if not bool(torch.isfinite(loss.detach())):
                raise FloatingPointError(f"Non-finite validation loss for {language}")
            values.append(float(loss.detach().cpu()))
        report[language] = sum(values) / len(values)
    report["mean"] = sum(report.values()) / len(languages)
    model.train(was_training)
    return report


def add_tensor(
    writer: RFS2Writer,
    name: str,
    tensor: torch.Tensor,
    *,
    dtype: str,
    purpose: str,
) -> None:
    cpu = tensor.detach().to(device="cpu").contiguous()
    raw = cpu.numpy().tobytes(order="C")
    writer.add_tensor(
        name,
        raw,
        dtype=dtype,
        shape=list(cpu.shape),
        codec="deflate",
        metadata={"purpose": purpose},
    )


VALIDATION_HISTORY_LIMIT = 32


def normalize_validation_history(
    history: Any,
    languages: tuple[str, ...] | None = None,
) -> list[dict[str, int | float]]:
    """Validate a bounded history for the language streams present in this corpus."""
    if history is None:
        return []
    if not isinstance(history, list):
        raise ValueError("validation_history must be a list")
    if languages is None:
        if history:
            first = history[0]
            if not isinstance(first, dict):
                raise ValueError("validation_history[0] must be an object")
            languages = tuple(
                language for language in SUPPORTED_LANGUAGES if language in first
            )
        else:
            languages = LANGUAGES
    if not languages or any(language not in SUPPORTED_LANGUAGES for language in languages):
        raise ValueError("validation history must name one or more supported languages")

    normalized: list[dict[str, int | float]] = []
    previous_step = 0
    for index, item in enumerate(history):
        if not isinstance(item, dict):
            raise ValueError(f"validation_history[{index}] must be an object")
        step = item.get("step")
        if type(step) is not int or step <= previous_step:
            raise ValueError("validation history steps must be positive and strictly increasing")
        record: dict[str, int | float] = {"step": step}
        for language in (*languages, "mean"):
            value = item.get(language)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"validation_history[{index}].{language} must be a numeric loss"
                )
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0.0:
                raise ValueError(
                    f"validation_history[{index}].{language} must be finite and non-negative"
                )
            record[language] = numeric
        normalized.append(record)
        previous_step = step

    return normalized[-VALIDATION_HISTORY_LIMIT:]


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
    optimizer_config: dict[str, float],
    device: torch.device,
    evolution_metadata: dict[str, Any] | None = None,
    validation_history: list[dict[str, int | float]] | None = None,
    candidate_metadata: dict[str, Any] | None = None,
    runtime_state: dict[str, torch.Tensor] | None = None,
) -> None:
    model_metadata = {
        "model_format": "HEL-FRACTAL-MODEL",
        "model_version": "0.2.0",
        "architecture": "recursive-fractal-byte-composition-dynamic-context-streaming",
        "model_config": model.config_dict(),
        "representation_graph": model.fractal_graph_manifest(),
        "training_state": {
            "step": int(step),
            "best_validation_loss": float(best_validation_loss),
            "validation_history": normalize_validation_history(validation_history),
            "bytes_seen": int(bytes_seen),
            "optimizer": "FractalGraphFlow",
            "optimizer_config": optimizer_config,
            "dataset_metadata_sha256": dataset_metadata_sha256,
            "dataset_split_hashes": dataset_split_hashes,
            "training_config": config["training"],
            "precision": "FP32",
        },
        "design_constraints": {
            "transformer": False,
            "attention": False,
            "bpe": False,
            "dense_trainable_layers": False,
            "adamw": False,
            "weights_are": "shared_recursive_operator_plus_scale_and_addressed_node_residual_graph",
            "dynamic_context": True,
            "dynamic_width_growth": True,
            "streaming_state": "binary_carry_O_log_n",
        },
    }

    if evolution_metadata is not None:
        model_metadata["evolution"] = evolution_metadata
    if candidate_metadata is not None:
        model_metadata["candidate"] = candidate_metadata

    with RFS2Writer(
        path,
        model_metadata=model_metadata,
        max_chunk_bytes=1024 * 1024,
        deflate_level=1,
    ) as writer:
        for name, parameter in model.state_dict().items():
            add_tensor(
                writer,
                f"param.{name}",
                parameter,
                dtype="F32",
                purpose="trainable_fractal_model_parameter",
            )

        cpu_rng = (
            runtime_state.get("state.rng.cpu")
            if runtime_state is not None
            else None
        )
        if cpu_rng is None:
            cpu_rng = torch.get_rng_state()
        add_tensor(
            writer,
            "state.rng.cpu",
            cpu_rng,
            dtype="U8",
            purpose="resume_random_state",
        )

        cuda_rng = (
            runtime_state.get("state.rng.cuda.0")
            if runtime_state is not None
            else None
        )
        if cuda_rng is None and device.type == "cuda":
            cuda_rng = torch.cuda.get_rng_state(device)
        if cuda_rng is not None:
            add_tensor(
                writer,
                "state.rng.cuda.0",
                cuda_rng,
                dtype="U8",
                purpose="resume_cuda_random_state",
            )

        # Preserve named per-purpose generators (window sampling, roll-in,
        # curriculum sampling, etc.). Keeping only global CPU/CUDA RNG state
        # silently breaks an exact resume when a runtime provides named streams.
        if runtime_state is not None:
            for name, state_tensor in sorted(runtime_state.items()):
                if name in ("state.rng.cpu", "state.rng.cuda.0"):
                    continue
                if (
                    not isinstance(name, str)
                    or not name.startswith("state.rng.")
                    or not isinstance(state_tensor, torch.Tensor)
                    or state_tensor.dtype != torch.uint8
                    or state_tensor.ndim != 1
                ):
                    raise ValueError(
                        f"Invalid named RNG runtime-state tensor: {name}"
                    )
                add_tensor(
                    writer,
                    name,
                    state_tensor.detach().cpu().contiguous(),
                    dtype="U8",
                    purpose="resume_named_random_generator_state",
                )
        writer.finalize()


def restore_rng(runtime_state: dict[str, torch.Tensor], device: torch.device) -> None:
    cpu_state = runtime_state.get("state.rng.cpu")
    if cpu_state is not None:
        torch.set_rng_state(cpu_state.cpu())
    cuda_state = runtime_state.get("state.rng.cuda.0")
    if device.type == "cuda" and cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state.cpu(), device=device)


def capture_runtime_state(
    existing: dict[str, torch.Tensor] | None,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Capture live global RNGs while retaining any named per-purpose RNG streams."""
    captured: dict[str, torch.Tensor] = {}
    if existing is not None:
        for name, state in existing.items():
            if name in ("state.rng.cpu", "state.rng.cuda.0"):
                continue
            if (
                not isinstance(name, str)
                or not name.startswith("state.rng.")
                or not isinstance(state, torch.Tensor)
                or state.dtype != torch.uint8
                or state.ndim != 1
            ):
                raise ValueError(f"Invalid named RNG runtime-state tensor: {name}")
            captured[name] = state.detach().cpu().contiguous().clone()
    captured["state.rng.cpu"] = torch.get_rng_state().detach().cpu().clone()
    if device.type == "cuda":
        captured["state.rng.cuda.0"] = (
            torch.cuda.get_rng_state(device).detach().cpu().clone()
        )
    elif existing is not None and "state.rng.cuda.0" in existing:
        saved_cuda = existing["state.rng.cuda.0"]
        if (
            not isinstance(saved_cuda, torch.Tensor)
            or saved_cuda.dtype != torch.uint8
            or saved_cuda.ndim != 1
        ):
            raise ValueError("Invalid saved CUDA RNG runtime-state tensor")
        # Retain saved CUDA RNG when resuming on CPU so a later CUDA resume can
        # still restore it; CPU-only training never advances that stream.
        captured["state.rng.cuda.0"] = saved_cuda.detach().cpu().contiguous().clone()
    return captured


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the RFS2-native HEL recursive fractal model prototype."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/HEL_FRACTAL_01_GTX1650.json"),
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

    seed = int(train_config.get("seed", 42))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    total_steps = int(args.steps or train_config.get("steps", 20000))
    if total_steps <= 0:
        raise ValueError("--steps must be positive")
    schedule_total_steps = int(
        train_config.get("schedule_total_steps", train_config.get("steps", 20000))
    )
    if schedule_total_steps <= 0 or total_steps > schedule_total_steps:
        raise ValueError(
            "schedule_total_steps must be positive and cover the requested final step"
        )

    gpu_limit = int(train_config.get("gpu_data_limit_mb", 512)) * 1024 * 1024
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
    languages = dataset_languages(source_metadata)
    if tuple(train_streams) != languages or tuple(val_streams) != languages:
        raise ValueError("Training and validation language streams do not match dataset metadata")
    split_hashes: dict[str, dict[str, str]] = {}
    for language in languages:
        language_splits = source_metadata["languages"][language]
        hashes = {
            "train": language_splits["train"]["sha256"],
            "validation": language_splits["validation"]["sha256"],
        }
        # Record a new test inventory in provenance without opening its bytes.
        if isinstance(language_splits.get("test"), dict):
            hashes["test"] = language_splits["test"]["sha256"]
        split_hashes[language] = hashes

    model = HELFractalModel(model_config).to(device)
    start_step = 0
    best_validation_loss = float("inf")
    bytes_seen = 0
    validation_history: list[dict[str, int | float]] = []
    candidate_metadata: dict[str, Any] | None = None
    evolution_metadata: dict[str, Any] | None = None
    runtime_state: dict[str, torch.Tensor] = {}

    if args.resume:
        resumed_model, checkpoint_metadata, runtime_state = load_fractal_rfs2(
            args.resume, device=device
        )
        if resumed_model.config_dict() != model.config_dict():
            raise ValueError("Resume checkpoint model architecture differs from config")
        checkpoint_training = checkpoint_metadata.get("training_state", {})
        if checkpoint_training.get("dataset_metadata_sha256") != dataset_sha:
            raise ValueError(
                "Resume checkpoint belongs to a different dataset manifest. "
                "Refusing an implicit data change."
            )
        saved_training_config = checkpoint_training.get("training_config", {})
        saved_schedule_total_steps = saved_training_config.get(
            "schedule_total_steps", saved_training_config.get("steps")
        )
        if saved_schedule_total_steps != schedule_total_steps:
            raise ValueError(
                "Resume checkpoint learning-rate schedule horizon differs from config: "
                f"{saved_schedule_total_steps} != {schedule_total_steps}"
            )
        model = resumed_model
        saved_candidate_metadata = checkpoint_metadata.get("candidate")
        if saved_candidate_metadata is not None:
            if not isinstance(saved_candidate_metadata, dict):
                raise ValueError("Resume checkpoint candidate metadata must be an object")
            candidate_metadata = dict(saved_candidate_metadata)
        saved_evolution_metadata = checkpoint_metadata.get("evolution")
        if saved_evolution_metadata is not None:
            if not isinstance(saved_evolution_metadata, dict):
                raise ValueError("Resume checkpoint evolution metadata must be an object")
            evolution_metadata = dict(saved_evolution_metadata)
        saved_split_hashes = checkpoint_training.get("dataset_split_hashes", {})
        if saved_split_hashes != split_hashes:
            raise ValueError(
                "Resume checkpoint train/validation/test split hashes differ from the dataset manifest"
            )
        start_step = int(checkpoint_training.get("step", 0))
        best_validation_loss = float(
            checkpoint_training.get("best_validation_loss", float("inf"))
        )
        bytes_seen = int(checkpoint_training.get("bytes_seen", 0))
        validation_history = normalize_validation_history(
            checkpoint_training.get("validation_history", []),
            languages=languages,
        )
        restore_rng(runtime_state, device)
        print(f"Resumed fractal graph from step {start_step}: {args.resume}", flush=True)

    def candidate_metadata_for_step(completed_steps: int) -> dict[str, Any] | None:
        if candidate_metadata is None:
            return None
        return {
            **candidate_metadata,
            "training_started": True,
            "candidate_steps_completed": int(completed_steps),
        }

    if start_step >= total_steps:
        raise ValueError(
            f"Checkpoint step {start_step} already reaches requested final step {total_steps}"
        )

    optimizer_config = {
        "base_rule_lr_scale": float(train_config.get("base_rule_lr_scale", 0.5)),
        "residual_lr_scale": float(train_config.get("residual_lr_scale", 0.5)),
        "residual_l2": float(train_config.get("residual_l2", 0.0005)),
        "scale_coupling": float(train_config.get("scale_coupling", 0.002)),
        "max_grad_norm": float(train_config.get("max_grad_norm", 1.5)),
    }
    flow = FractalGraphFlow(**optimizer_config)
    batch_size = int(train_config.get("batch_size", 128))
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    eval_interval = int(train_config.get("eval_interval", 200))
    save_interval = int(train_config.get("save_interval", 200))
    eval_batches = int(train_config.get("eval_batches", 8))
    progress_interval = int(train_config.get("progress_interval", 20))
    if min(eval_interval, save_interval, eval_batches, progress_interval) <= 0:
        raise ValueError("Evaluation, save and progress intervals must be positive")

    output_dir = Path(
        args.output_dir or train_config.get(
            "output_dir", "experiments/hel_fractal_01/checkpoints"
        )
    ).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    # Store the actual destination, including a CLI override, in every checkpoint.
    # This keeps resume metadata and the physical checkpoint location consistent.
    train_config["output_dir"] = str(output_dir)
    raw_config = dict(raw_config)
    raw_config["training"] = train_config

    print(
        f"HEL Fractal 0.2 | device={device} | precision=FP32 | "
        f"parameters={model.parameter_count():,}",
        flush=True,
    )
    print(
        f"Context={model.config.context_bytes} bytes | width={model.config.width} | "
        f"recursive_levels={model.config.total_levels} | "
        f"center_shared_signal={model.config.center_shared_signal} | batch={batch_size}",
        flush=True,
    )
    print(
        "Architecture: recursive binary graph / shared operator / scale residuals; "
        "Transformer=False, Attention=False, BPE=False, AdamW=False",
        flush=True,
    )

    languages_per_step = languages
    started = time.time()
    model.train()

    for step in range(start_step, total_steps):
        language = languages_per_step[step % len(languages_per_step)]
        windows = sample_windows(
            train_streams[language], batch_size, model.config.context_bytes, device
        )
        model.zero_grad(set_to_none=True)
        loss, scale_losses = model.training_loss(windows)
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError(f"Non-finite fractal loss at step {step + 1}")
        loss.backward()

        learning_rate = compute_scheduled_learning_rate(
            float(train_config.get("learning_rate", 0.02)),
            step + 1,
            schedule_total_steps,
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
                f"lr={learning_rate:.5f} | elapsed={elapsed:.1f}s | {scale_text}",
                flush=True,
            )

        if (step + 1) % eval_interval == 0 or step + 1 == total_steps:
            validation = evaluate(
                model, val_streams, device, batch_size, eval_batches
            )
            print(
                "validation | "
                + " | ".join(
                    f"{language}={validation[language]:.4f}"
                    for language in (*languages, "mean")
                ),
                flush=True,
            )
            validation_history = normalize_validation_history(
                [
                    *validation_history,
                    {
                        "step": step + 1,
                        **{
                            language: float(validation[language])
                            for language in (*languages, "mean")
                        },
                    },
                ],
                languages=languages,
            )
            if validation["mean"] < best_validation_loss:
                best_validation_loss = validation["mean"]
                save_checkpoint(
                    output_dir / "best.rfs2",
                    model,
                    step=step + 1,
                    best_validation_loss=best_validation_loss,
                    bytes_seen=bytes_seen,
                    config=raw_config,
                    dataset_metadata_sha256=dataset_sha,
                    dataset_split_hashes=split_hashes,
                    optimizer_config=optimizer_config,
                    device=device,
                    validation_history=validation_history,
                    candidate_metadata=candidate_metadata_for_step(step + 1),
                    evolution_metadata=evolution_metadata,
                    runtime_state=capture_runtime_state(runtime_state, device),
                )
                print("Saved best fractal RFS2 model.", flush=True)

        if (step + 1) % save_interval == 0 or step + 1 == total_steps:
            save_checkpoint(
                output_dir / "latest.rfs2",
                model,
                step=step + 1,
                best_validation_loss=best_validation_loss,
                bytes_seen=bytes_seen,
                config=raw_config,
                dataset_metadata_sha256=dataset_sha,
                dataset_split_hashes=split_hashes,
                optimizer_config=optimizer_config,
                device=device,
                validation_history=validation_history,
                candidate_metadata=candidate_metadata_for_step(step + 1),
                evolution_metadata=evolution_metadata,
                runtime_state=capture_runtime_state(runtime_state, device),
            )
            print("Saved latest fractal RFS2 model.", flush=True)

    print(f"Fractal training finished at step {total_steps}.", flush=True)
    print(f"RFS2 checkpoints: {output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
