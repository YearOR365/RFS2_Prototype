from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from experiments.HEL_FRACTAL_01_MODEL import HELFractalConfig, HELFractalModel, load_fractal_rfs2
from experiments.HEL_FRACTAL_01_TRAIN import (
    FractalGraphFlow,
    dataset_languages,
    load_byte_streams,
    load_config,
    normalize_validation_history,
    restore_rng,
    sample_windows,
    save_checkpoint,
)


def build_on_policy_context(
    model: HELFractalModel,
    windows: torch.Tensor,
    *,
    rollin_steps: int,
    temperature: float = 1.0,
    top_k: int = 32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Replace a real window's suffix with model samples; never return pseudo-labels."""
    if windows.ndim != 2 or windows.shape[1] < 2:
        raise ValueError("windows must have shape [batch, context_bytes + 1]")
    context_bytes = windows.shape[1] - 1
    if context_bytes > model.config.context_bytes:
        raise ValueError("window context exceeds the model's configured capacity")
    if isinstance(rollin_steps, bool) or not isinstance(rollin_steps, int):
        raise TypeError("rollin_steps must be an integer")
    if rollin_steps < 0 or rollin_steps >= context_bytes:
        raise ValueError("rollin_steps must be in [0, context_bytes - 1]")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and greater than zero")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 0 <= top_k <= 256:
        raise ValueError("top_k must be an integer in [0, 256]")

    prefix_bytes = context_bytes - rollin_steps
    context = windows[:, :prefix_bytes].to(dtype=torch.uint8).clone()
    if rollin_steps == 0:
        return context

    with torch.no_grad():
        for _ in range(rollin_steps):
            logits = model.next_byte_logits(context).float() / temperature
            if top_k and top_k < logits.shape[-1]:
                top_values = torch.topk(logits, top_k, dim=-1).values
                cutoff = top_values[:, -1].unsqueeze(-1)
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            probabilities = torch.softmax(logits, dim=-1)
            if not bool(torch.isfinite(probabilities).all()):
                raise FloatingPointError("Non-finite probabilities during on-policy roll-in")
            next_bytes = torch.multinomial(
                probabilities, num_samples=1, generator=generator
            ).squeeze(-1).to(dtype=torch.uint8)
            context = torch.cat((context, next_bytes.unsqueeze(1)), dim=1)

    if context.shape[1] != context_bytes:
        raise RuntimeError("On-policy roll-in produced an incorrect context length")
    return context


def differentiable_next_byte_logits(
    model: HELFractalModel,
    context: torch.Tensor,
) -> torch.Tensor:
    """Differentiable counterpart of HELFractalModel.next_byte_logits."""
    if context.ndim != 2 or context.shape[1] < 1:
        raise ValueError("context must have shape [batch, context_bytes>=1]")
    if context.shape[1] > model.config.context_bytes:
        raise ValueError("context exceeds the model's configured capacity")
    if context.device != model.bit_atoms.device:
        raise ValueError("context and model parameters must be on the same device")

    nodes = model.encode_bytes(context.to(dtype=torch.uint8))
    scale = 0
    while nodes.shape[1] > 1:
        node_count = (nodes.shape[1] + 1) // 2
        if nodes.shape[1] % 2:
            nodes = torch.cat((nodes, torch.zeros_like(nodes[:, :1, :])), dim=1)
        if scale >= len(model.context_node_residuals):
            raise RuntimeError("Context tree exceeds configured residual topology")
        residual = model.context_node_residuals[scale][:node_count].unsqueeze(0)
        nodes = model.composer(
            nodes[:, 0::2, :],
            nodes[:, 1::2, :],
            level=model.config.bit_levels + scale,
            node_residual=residual,
        )
        scale += 1

    prototypes = model.symbol_prototypes(nodes.device)
    return model.score_nodes(nodes, prototypes)[:, 0, :]


def fixed_validation_windows(
    stream: torch.Tensor,
    *,
    context_bytes: int,
    sample_count: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Select unique validation windows with a fixed seed; test data is never read."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    max_start = stream.numel() - context_bytes - 1
    if max_start < 0:
        raise ValueError("validation stream is shorter than one context plus target")
    count = min(sample_count, max_start + 1)
    starts = random.Random(seed).sample(range(max_start + 1), count)
    start_indices = torch.tensor(starts, dtype=torch.long, device=stream.device)
    offsets = torch.arange(context_bytes + 1, dtype=torch.long, device=stream.device)
    windows = stream[start_indices[:, None] + offsets[None, :]]
    return windows.to(device=device, non_blocking=True)


@torch.no_grad()
def evaluate_paired(
    model: HELFractalModel,
    validation_streams: dict[str, torch.Tensor],
    *,
    device: torch.device,
    context_bytes: int,
    batch_size: int,
    sample_count: int,
    seed: int,
    rollin_steps: int,
    temperature: float,
    top_k: int,
    on_policy_weight: float,
) -> dict[str, Any]:
    """Evaluate teacher-forced and generated-context losses on identical fixed windows."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not math.isfinite(on_policy_weight) or on_policy_weight < 0.0:
        raise ValueError("on_policy_weight must be finite and non-negative")

    was_training = model.training
    model.eval()
    per_language: dict[str, dict[str, float]] = {}
    try:
        for language_index, (language, stream) in enumerate(validation_streams.items()):
            windows = fixed_validation_windows(
                stream,
                context_bytes=context_bytes,
                sample_count=sample_count,
                seed=seed + language_index * 1009,
                device=device,
            )
            generator = torch.Generator(device=device)
            generator.manual_seed(seed + language_index * 1009 + 17)
            teacher_total = 0.0
            on_policy_total = 0.0
            seen = 0
            for offset in range(0, windows.shape[0], batch_size):
                batch = windows[offset : offset + batch_size]
                teacher_loss, _ = model.training_loss(batch)
                mixed_context = build_on_policy_context(
                    model,
                    batch,
                    rollin_steps=min(rollin_steps, context_bytes - 1),
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                )
                logits = differentiable_next_byte_logits(model, mixed_context)
                on_policy_loss = F.cross_entropy(
                    logits, batch[:, -1].to(dtype=torch.long)
                )
                count = batch.shape[0]
                teacher_total += float(teacher_loss.detach().cpu()) * count
                on_policy_total += float(on_policy_loss.detach().cpu()) * count
                seen += count
            per_language[language] = {
                "teacher_forcing": teacher_total / seen,
                "on_policy": on_policy_total / seen,
            }
    finally:
        model.train(was_training)

    teacher_mean = sum(value["teacher_forcing"] for value in per_language.values()) / len(per_language)
    on_policy_mean = sum(value["on_policy"] for value in per_language.values()) / len(per_language)
    return {
        "languages": per_language,
        "teacher_forcing_mean": teacher_mean,
        "on_policy_mean": on_policy_mean,
        "composite": teacher_mean + on_policy_weight * on_policy_mean,
        "sample_count_per_language": sample_count,
        "rollin_steps": rollin_steps,
        "seed": seed,
    }


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Research-only mixed teacher-forcing / generated-suffix HEL training."
    )
    parser.add_argument("--config", type=Path, default=Path("experiments/HEL_FRACTAL_01_GTX1650.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("experiments/hel_fractal_01/data"))
    parser.add_argument("--resume", type=Path, required=True, help="Centered candidate RFS2 checkpoint.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New, separate checkpoint directory.")
    parser.add_argument("--steps", type=int, default=1000, help="Additional steps to execute.")
    parser.add_argument("--max-rollin-steps", type=int, default=16)
    parser.add_argument("--rollin-warmup-steps", type=int, default=800)
    parser.add_argument("--on-policy-weight", type=float, default=0.25)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--validation-rollin-steps", type=int, default=8)
    parser.add_argument("--validation-samples", type=int, default=512)
    parser.add_argument("--validation-seed", type=int, default=20270102)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--save-interval", type=int, default=200)
    args = parser.parse_args()

    if args.steps <= 0 or args.rollin_warmup_steps <= 0:
        raise ValueError("--steps and --rollin-warmup-steps must be positive")
    if not 0.0 < args.learning_rate or not math.isfinite(args.learning_rate):
        raise ValueError("--learning-rate must be finite and positive")
    if not math.isfinite(args.on_policy_weight) or args.on_policy_weight < 0.0:
        raise ValueError("--on-policy-weight must be finite and non-negative")
    if not math.isfinite(args.temperature) or args.temperature <= 0.0:
        raise ValueError("--temperature must be finite and positive")
    if not 0 <= args.top_k <= 256:
        raise ValueError("--top-k must be in [0, 256]")
    if args.eval_interval <= 0 or args.save_interval <= 0:
        raise ValueError("evaluation and save intervals must be positive")

    raw_config = load_config(args.config)
    configured_model = HELFractalConfig(**raw_config["model"])
    configured_model.validate()
    if not configured_model.center_shared_signal:
        raise ValueError("This experiment is restricted to center_shared_signal candidates")
    device = _resolve_device(str(raw_config["training"].get("device", "auto")))
    seed = int(raw_config["training"].get("seed", 42))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if args.max_rollin_steps < 1 or args.max_rollin_steps >= configured_model.context_bytes:
        raise ValueError("--max-rollin-steps must be in [1, context_bytes - 1]")
    if not 0 <= args.validation_rollin_steps < configured_model.context_bytes:
        raise ValueError("--validation-rollin-steps must be in [0, context_bytes - 1]")

    resume_path = args.resume.expanduser().resolve(strict=True)
    output_dir = args.output_dir.expanduser().resolve()
    if not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint is not a file: {resume_path}")
    if output_dir == resume_path.parent:
        raise ValueError("Output directory must differ from the resume checkpoint directory")
    for filename in ("best.rfs2", "latest.rfs2"):
        if (output_dir / filename).exists():
            raise FileExistsError(f"Refusing to overwrite an existing checkpoint: {output_dir / filename}")

    training_config = dict(raw_config["training"])
    gpu_limit = int(training_config.get("gpu_data_limit_mb", 512)) * 1024 * 1024
    train_streams, train_manifest_sha, _ = load_byte_streams(
        args.data_dir, "train", device, gpu_limit
    )
    validation_streams, validation_manifest_sha, _ = load_byte_streams(
        args.data_dir, "validation", device, gpu_limit
    )
    if train_manifest_sha != validation_manifest_sha:
        raise ValueError("Training and validation metadata changed during loading")

    source_metadata = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
    languages = dataset_languages(source_metadata)
    if tuple(train_streams) != languages or tuple(validation_streams) != languages:
        raise ValueError("Loaded language streams differ from dataset metadata")
    split_hashes = {
        language: {
            "train": source_metadata["languages"][language]["train"]["sha256"],
            "validation": source_metadata["languages"][language]["validation"]["sha256"],
        }
        for language in languages
    }

    model, checkpoint_metadata, runtime_state = load_fractal_rfs2(
        resume_path, device=device
    )
    expected_model_config = {
        "context_bytes": configured_model.context_bytes,
        "width": configured_model.width,
        "center_shared_signal": configured_model.center_shared_signal,
    }
    if model.config_dict() != expected_model_config:
        raise ValueError("Resume checkpoint architecture differs from the selected config")
    training_state = checkpoint_metadata.get("training_state", {})
    if training_state.get("dataset_metadata_sha256") != train_manifest_sha:
        raise ValueError("Resume checkpoint dataset manifest differs from supplied train/validation data")
    candidate_metadata = checkpoint_metadata.get("candidate")
    if not isinstance(candidate_metadata, dict):
        raise ValueError("Resume checkpoint is missing candidate provenance metadata")
    if candidate_metadata.get("variant") != "center_shared_signal_v1":
        raise ValueError("Resume checkpoint is not center_shared_signal_v1")
    if candidate_metadata.get("test_split_accessed") is True:
        raise ValueError("Candidate metadata indicates that the test split was accessed")

    start_step = int(training_state.get("step", 0))
    total_steps = start_step + args.steps
    bytes_seen = int(training_state.get("bytes_seen", 0))
    validation_history = normalize_validation_history(
        training_state.get("validation_history", []), languages=languages
    )
    restore_rng(runtime_state, device)

    saved_optimizer_config = training_state.get("optimizer_config", {})
    optimizer_config = {
        "base_rule_lr_scale": float(saved_optimizer_config.get("base_rule_lr_scale", 0.5)),
        "residual_lr_scale": float(saved_optimizer_config.get("residual_lr_scale", 0.5)),
        "residual_l2": float(saved_optimizer_config.get("residual_l2", 0.0005)),
        "scale_coupling": float(saved_optimizer_config.get("scale_coupling", 0.002)),
        "max_grad_norm": float(saved_optimizer_config.get("max_grad_norm", 1.5)),
    }
    flow = FractalGraphFlow(**optimizer_config)
    batch_size = int(training_config.get("batch_size", 32))
    if batch_size <= 0:
        raise ValueError("Configured batch_size must be positive")

    prior_strategy = candidate_metadata.get("on_policy_training", {})
    if not isinstance(prior_strategy, dict):
        raise ValueError("candidate.on_policy_training must be an object")
    best_composite = float(prior_strategy.get("best_composite_validation_loss", float("inf")))
    best_composite_step = int(prior_strategy.get("best_composite_step", 0))
    on_policy_history = list(prior_strategy.get("validation_history", []))[-32:]
    best_teacher_forcing = float(training_state.get("best_validation_loss", float("inf")))

    run_parameters = {
        "algorithm": "mixed_teacher_forcing_generated_suffix_rollin_v1",
        "max_rollin_steps": args.max_rollin_steps,
        "rollin_warmup_steps": args.rollin_warmup_steps,
        "on_policy_weight": args.on_policy_weight,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "learning_rate": args.learning_rate,
        "validation_rollin_steps": args.validation_rollin_steps,
        "validation_samples": args.validation_samples,
        "validation_seed": args.validation_seed,
        "test_split_accessed": False,
    }
    training_config.update({
        "device": str(device),
        "output_dir": str(output_dir),
        "training_method": run_parameters["algorithm"],
        "on_policy": run_parameters,
    })
    checkpoint_config = {"model": model.config_dict(), "training": training_config}
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"HEL Fractal 0.2 on-policy candidate | device={device} | "
        f"start_step={start_step} | target_step={total_steps} | "
        f"parameters={model.parameter_count():,}",
        flush=True,
    )

    model.train()
    last_validation: dict[str, Any] | None = None
    for local_step in range(1, args.steps + 1):
        absolute_step = start_step + local_step
        language = languages[(local_step - 1) % len(languages)]
        windows = sample_windows(
            train_streams[language], batch_size, model.config.context_bytes, device
        )
        rollin_fraction = min(1.0, local_step / args.rollin_warmup_steps)
        active_rollin_cap = max(1, math.ceil(args.max_rollin_steps * rollin_fraction))
        rollin_steps = int(torch.randint(1, active_rollin_cap + 1, ()).item())

        model.zero_grad(set_to_none=True)
        teacher_loss, _ = model.training_loss(windows)
        mixed_context = build_on_policy_context(
            model,
            windows,
            rollin_steps=rollin_steps,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        on_policy_logits = differentiable_next_byte_logits(model, mixed_context)
        on_policy_loss = F.cross_entropy(
            on_policy_logits, windows[:, -1].to(dtype=torch.long)
        )
        loss = teacher_loss + args.on_policy_weight * on_policy_loss
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError(f"Non-finite mixed objective at step {absolute_step}")
        loss.backward()

        progress = local_step / max(1, args.steps)
        warmup = min(1.0, local_step / 100.0)
        learning_rate = (
            args.learning_rate
            * warmup
            * (0.25 + 0.75 * math.sqrt(max(0.0, 1.0 - progress)))
        )
        grad_norm = flow.step(model, learning_rate)
        bytes_seen += batch_size * model.config.context_bytes

        if absolute_step % 20 == 0 or local_step == 1:
            print(
                f"step {absolute_step}/{total_steps} | lang={language} | "
                f"total={float(loss.detach().cpu()):.4f} | "
                f"teacher={float(teacher_loss.detach().cpu()):.4f} | "
                f"on_policy={float(on_policy_loss.detach().cpu()):.4f} | "
                f"rollin={rollin_steps} | grad={grad_norm:.3f} | lr={learning_rate:.6f}",
                flush=True,
            )

        if local_step % args.eval_interval == 0 or local_step == args.steps:
            last_validation = evaluate_paired(
                model,
                validation_streams,
                device=device,
                context_bytes=model.config.context_bytes,
                batch_size=batch_size,
                sample_count=args.validation_samples,
                seed=args.validation_seed,
                rollin_steps=args.validation_rollin_steps,
                temperature=args.temperature,
                top_k=args.top_k,
                on_policy_weight=args.on_policy_weight,
            )
            validation_history = normalize_validation_history(
                [
                    *validation_history,
                    {
                        "step": absolute_step,
                        **{
                            language_name: last_validation["languages"][language_name]["teacher_forcing"]
                            for language_name in languages
                        },
                        "mean": last_validation["teacher_forcing_mean"],
                    },
                ],
                languages=languages,
            )
            history_record = {
                "step": absolute_step,
                "teacher_forcing_mean": last_validation["teacher_forcing_mean"],
                "on_policy_mean": last_validation["on_policy_mean"],
                "composite": last_validation["composite"],
                "rollin_steps": args.validation_rollin_steps,
            }
            on_policy_history.append(history_record)
            on_policy_history = on_policy_history[-32:]
            best_teacher_forcing = min(best_teacher_forcing, last_validation["teacher_forcing_mean"])
            print(
                f"validation step={absolute_step} | "
                f"teacher={last_validation['teacher_forcing_mean']:.5f} | "
                f"on_policy={last_validation['on_policy_mean']:.5f} | "
                f"composite={last_validation['composite']:.5f}",
                flush=True,
            )

            if last_validation["composite"] < best_composite:
                best_composite = last_validation["composite"]
                best_composite_step = absolute_step
                candidate_metadata["on_policy_training"] = {
                    **run_parameters,
                    "best_composite_validation_loss": best_composite,
                    "best_composite_step": best_composite_step,
                    "validation_history": on_policy_history,
                }
                candidate_metadata["candidate_steps_completed"] = max(
                    int(candidate_metadata.get("candidate_steps_completed", 0)),
                    absolute_step,
                )
                candidate_metadata["training_started"] = True
                save_checkpoint(
                    output_dir / "best.rfs2",
                    model,
                    step=absolute_step,
                    best_validation_loss=last_validation["teacher_forcing_mean"],
                    bytes_seen=bytes_seen,
                    config=checkpoint_config,
                    dataset_metadata_sha256=train_manifest_sha,
                    dataset_split_hashes=split_hashes,
                    optimizer_config=optimizer_config,
                    device=device,
                    validation_history=validation_history,
                    candidate_metadata=dict(candidate_metadata),
                )
                print("Saved composite-best candidate checkpoint.", flush=True)

        if local_step % args.save_interval == 0 or local_step == args.steps:
            if last_validation is not None:
                candidate_metadata["on_policy_training"] = {
                    **run_parameters,
                    "best_composite_validation_loss": best_composite,
                    "best_composite_step": best_composite_step,
                    "latest_validation": last_validation,
                    "validation_history": on_policy_history,
                }
            candidate_metadata["candidate_steps_completed"] = max(
                int(candidate_metadata.get("candidate_steps_completed", 0)),
                absolute_step,
            )
            candidate_metadata["training_started"] = True
            save_checkpoint(
                output_dir / "latest.rfs2",
                model,
                step=absolute_step,
                best_validation_loss=best_teacher_forcing,
                bytes_seen=bytes_seen,
                config=checkpoint_config,
                dataset_metadata_sha256=train_manifest_sha,
                dataset_split_hashes=split_hashes,
                optimizer_config=optimizer_config,
                device=device,
                validation_history=validation_history,
                candidate_metadata=dict(candidate_metadata),
            )
            print("Saved latest on-policy candidate checkpoint.", flush=True)

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "start_step": start_step,
                "final_step": total_steps,
                "best_composite_validation_loss": best_composite,
                "best_composite_step": best_composite_step,
                "last_validation": last_validation,
                "test_split_accessed": False,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
