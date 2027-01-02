from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from experiments.HEL_FRACTAL_01_ON_POLICY import (
    build_on_policy_context,
    differentiable_next_byte_logits,
)
from experiments.HEL_FRACTAL_01_TRAIN import (
    FractalGraphFlow,
    normalize_validation_history,
    save_checkpoint,
)
from experiments.HEL_FRACTAL_02_LARGE_CORPUS_BENCH import (
    FLOW_CONFIG,
    evaluate_paired,
    load_split,
    sample_windows,
    sha256_file,
)
from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2
from rfs2.reader import RFS2Reader


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Continue HEL Fractal 0.2 training from a provenance-checked RFS2 checkpoint."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--teacher-weight", type=float)
    parser.add_argument("--root-focus-weight", type=float)
    parser.add_argument("--on-policy-weight", type=float)
    parser.add_argument("--max-rollin-steps", type=int)
    parser.add_argument("--rollin-warmup-steps", type=int)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--validation-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20270103)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--language", default="ru")
    parser.add_argument(
        "--allow-new-dataset",
        action="store_true",
        help="Explicitly allow a different verified dataset manifest; provenance is updated in the new checkpoint.",
    )
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.eval_interval < 1:
        raise ValueError("steps, batch-size and eval-interval must be positive")
    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive")
    for value, name in (
        (args.teacher_weight, "teacher-weight"),
        (args.root_focus_weight, "root-focus-weight"),
        (args.on_policy_weight, "on-policy-weight"),
    ):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and non-negative")
    for value, name in (
        (args.max_rollin_steps, "max-rollin-steps"),
        (args.rollin_warmup_steps, "rollin-warmup-steps"),
    ):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be positive")
    if args.checkpoint.is_symlink() or not args.checkpoint.is_file():
        raise FileNotFoundError(f"Unsafe or missing checkpoint: {args.checkpoint}")
    if args.data_dir.is_symlink() or not (args.data_dir / "metadata.json").is_file():
        raise FileNotFoundError("Dataset directory must contain metadata.json")

    if args.output_dir.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {args.output_dir}")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = args.data_dir / "metadata.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise FileNotFoundError("Dataset metadata must be a regular non-symlink file")
    dataset_sha = sha256_file(metadata_path)
    dataset_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    training_state = {}
    candidate_parent = {}
    requested_device = args.device
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    model, checkpoint_metadata, runtime_state = load_fractal_rfs2(
        args.checkpoint, device=device
    )
    training_state = checkpoint_metadata.get("training_state", {})
    candidate_parent = checkpoint_metadata.get("candidate", {})
    if not isinstance(training_state, dict):
        raise ValueError("Checkpoint has no valid training_state metadata")
    parent_training_config = training_state.get("training_config", {})
    if not isinstance(parent_training_config, dict):
        parent_training_config = {}

    teacher_weight = float(
        args.teacher_weight
        if args.teacher_weight is not None
        else parent_training_config.get("teacher_weight", 1.0)
    )
    root_focus_weight = float(
        args.root_focus_weight
        if args.root_focus_weight is not None
        else parent_training_config.get("root_focus_weight", 0.0)
    )
    on_policy_weight = float(
        args.on_policy_weight
        if args.on_policy_weight is not None
        else parent_training_config.get("on_policy_weight", 0.15)
    )
    max_rollin_steps = int(
        args.max_rollin_steps
        if args.max_rollin_steps is not None
        else parent_training_config.get("max_rollin_steps", 16)
    )
    rollin_warmup_steps = int(
        args.rollin_warmup_steps
        if args.rollin_warmup_steps is not None
        else parent_training_config.get("rollin_warmup_steps", 1000)
    )
    if not all(math.isfinite(value) and value >= 0 for value in (
        teacher_weight, root_focus_weight, on_policy_weight
    )):
        raise ValueError("Checkpoint objective weights must be finite and non-negative")
    if teacher_weight + root_focus_weight + on_policy_weight <= 0:
        raise ValueError("At least one training objective weight must be positive")
    if max_rollin_steps < 1 or rollin_warmup_steps < 1:
        raise ValueError("Checkpoint roll-in steps and warm-up must be positive")

    expected_dataset_sha = training_state.get("dataset_metadata_sha256")
    dataset_changed = expected_dataset_sha != dataset_sha
    if dataset_changed and not args.allow_new_dataset:
        raise ValueError(
            "Dataset manifest SHA-256 differs from checkpoint provenance. "
            "Use the original dataset, or pass --allow-new-dataset explicitly "
            "to continue on a different corpus and record its new provenance."
        )

    languages = dataset_metadata.get("languages", {})
    language_splits = languages.get(args.language, {})
    hashes = training_state.get("dataset_split_hashes", {}).get(args.language, {})
    if not isinstance(language_splits, dict):
        raise ValueError(f"Dataset has no language entry: {args.language}")
    for split in ("train", "validation"):
        split_info = language_splits.get(split)
        if not isinstance(split_info, dict):
            raise ValueError(
                f"Dataset is missing {args.language}/{split} metadata"
            )
        if not dataset_changed and hashes.get(split) != split_info.get("sha256"):
            raise ValueError(f"{split} split hash differs from checkpoint provenance")

    train = load_split(
        args.data_dir, dataset_metadata, "train", language=args.language
    )
    validation = load_split(
        args.data_dir, dataset_metadata, "validation", language=args.language
    )
    context_bytes = model.config.context_bytes
    if not model.config.center_shared_signal:
        raise ValueError("This continuation script expects center_shared_signal_v1")
    if train.numel() <= context_bytes + 1 or validation.numel() <= context_bytes + 1:
        raise ValueError("Train or validation stream is shorter than model context")

    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    flow_config = training_state.get("optimizer_config", FLOW_CONFIG)
    flow = FractalGraphFlow(**flow_config)
    window_rng = torch.Generator(device="cpu")
    saved_window_rng = runtime_state.get("state.rng.cpu.window")
    if saved_window_rng is not None and not dataset_changed:
        window_rng.set_state(saved_window_rng.cpu())
    else:
        window_rng.manual_seed(args.seed + 11)

    rollin_rng = torch.Generator(device=device)
    saved_rollin_key = "state.rng.cuda.rollin" if device.type == "cuda" else "state.rng.cpu.rollin"
    saved_rollin_rng = runtime_state.get(saved_rollin_key)
    if saved_rollin_rng is not None and not dataset_changed:
        rollin_rng.set_state(saved_rollin_rng.cpu())
    else:
        rollin_rng.manual_seed(args.seed + 23)

    start_step = int(training_state.get("step", 0))
    bytes_seen = int(training_state.get("bytes_seen", 0))
    history = training_state.get("validation_history", [])
    history = (
        []
        if dataset_changed
        else normalize_validation_history(history, languages=(args.language,))
    )
    initial = evaluate_paired(
        model, validation, sample_count=args.validation_samples,
        batch_size=args.batch_size, seed=args.seed + 500,
        teacher_weight=teacher_weight,
        root_focus_weight=root_focus_weight,
        on_policy_weight=on_policy_weight,
    )
    best_score = initial["composite"]
    best_teacher = initial["teacher_forcing_ce"]
    best_step = start_step

    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best.rfs2"
    latest_path = checkpoint_dir / "latest.rfs2"
    if not dataset_changed:
        shutil.copy2(args.checkpoint, best_path)

    training_config = {
        "device": str(device),
        "seed": args.seed,
        "additional_steps": args.steps,
        "context_bytes": context_bytes,
        "language": args.language,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "training_method": "resume_checkpoint_objective_with_optional_root_and_generated_suffix_rollin_v2",
        "teacher_weight": teacher_weight,
        "root_focus_weight": root_focus_weight,
        "on_policy_weight": on_policy_weight,
        "max_rollin_steps": max_rollin_steps,
        "rollin_warmup_steps": rollin_warmup_steps,
        "precision": "FP32",
        "update_rule": "FractalGraphFlow",
        "parent_checkpoint_sha256": sha256_file(args.checkpoint),
        "parent_dataset_metadata_sha256": expected_dataset_sha,
        "continued_on_new_dataset": dataset_changed,
    }
    split_hashes = {
        args.language: {
            "train": language_splits["train"]["sha256"],
            "validation": language_splits["validation"]["sha256"],
        }
    }
    if dataset_changed:
        initial_candidate = dict(candidate_parent)
        initial_candidate.update({
            "kind": "HEL Fractal 0.2 continued candidate",
            "continued_from_sha256": training_config["parent_checkpoint_sha256"],
            "parent_dataset_metadata_sha256": expected_dataset_sha,
            "continued_on_new_dataset": True,
            "best_composite_validation_loss": best_score,
            "best_composite_step": start_step,
            "test_split_accessed": False,
        })
        save_checkpoint(
            best_path,
            model,
            step=start_step,
            best_validation_loss=best_teacher,
            bytes_seen=bytes_seen,
            config={"model": model.config_dict(), "training": training_config},
            dataset_metadata_sha256=dataset_sha,
            dataset_split_hashes=split_hashes,
            optimizer_config=flow_config,
            device=device,
            candidate_metadata=initial_candidate,
            validation_history=[],
            runtime_state={
                "state.rng.cpu": torch.get_rng_state(),
                "state.rng.cpu.window": window_rng.get_state(),
                **(
                    {"state.rng.cuda.rollin": rollin_rng.get_state()}
                    if device.type == "cuda"
                    else {"state.rng.cpu.rollin": rollin_rng.get_state()}
                ),
                **(
                    {"state.rng.cuda.0": torch.cuda.get_rng_state(device)}
                    if device.type == "cuda" else {}
                ),
            },
        )
    started = time.time()
    model.train()
    for local_step in range(1, args.steps + 1):
        windows = sample_windows(
            train, args.batch_size, context_bytes, window_rng
        ).to(device=device, non_blocking=True)
        model.zero_grad(set_to_none=True)
        teacher, _ = model.training_loss(windows)
        root_loss = torch.zeros((), dtype=teacher.dtype, device=device)
        if root_focus_weight > 0:
            root_logits = differentiable_next_byte_logits(model, windows[:, :-1])
            root_loss = F.cross_entropy(root_logits, windows[:, -1].long())

        on_policy = torch.zeros((), dtype=teacher.dtype, device=device)
        if on_policy_weight > 0:
            cap = max(
                1,
                math.ceil(
                    max_rollin_steps
                    * min(1.0, local_step / rollin_warmup_steps)
                ),
            )
            rollin = int(torch.randint(
                1, cap + 1, (), device=device, generator=rollin_rng
            ).item())
            rolled = build_on_policy_context(
                model,
                windows,
                rollin_steps=rollin,
                temperature=1.0,
                top_k=32,
                generator=rollin_rng,
            )
            on_policy = F.cross_entropy(
                differentiable_next_byte_logits(model, rolled),
                windows[:, -1].long(),
            )
        else:
            rollin = 0

        objective = (
            teacher_weight * teacher
            + root_focus_weight * root_loss
            + on_policy_weight * on_policy
        )
        if not bool(torch.isfinite(objective)):
            raise FloatingPointError(f"Non-finite objective at local step {local_step}")
        objective.backward()
        progress = local_step / args.steps
        lr = args.learning_rate * min(1.0, local_step / 100.0) * (
            0.25 + 0.75 * math.sqrt(max(0.0, 1.0 - progress))
        )
        grad_norm = flow.step(model, lr)
        if not math.isfinite(grad_norm):
            raise FloatingPointError("Non-finite gradient norm")
        bytes_seen += args.batch_size * context_bytes

        if local_step == 1 or local_step % 250 == 0:
            print(
                f"resume step={start_step + local_step} teacher={float(teacher.detach()):.4f} "
                f"root={float(root_loss.detach()):.4f} "
                f"on_policy={float(on_policy.detach()):.4f} rollin={rollin} "
                f"grad={grad_norm:.4f} lr={lr:.6f}",
                flush=True,
            )

        if local_step % args.eval_interval == 0 or local_step == args.steps:
            current = evaluate_paired(
                model, validation, sample_count=args.validation_samples,
                batch_size=args.batch_size, seed=args.seed + 500,
                teacher_weight=teacher_weight,
                root_focus_weight=root_focus_weight,
                on_policy_weight=on_policy_weight,
            )
            history.append({
                "step": start_step + local_step,
                args.language: current["teacher_forcing_ce"],
                "mean": current["teacher_forcing_ce"],
            })
            if current["composite"] < best_score:
                best_score = current["composite"]
                best_teacher = current["teacher_forcing_ce"]
                best_step = start_step + local_step

                candidate_metadata = dict(candidate_parent)
                candidate_metadata.update({
                    "kind": "HEL Fractal 0.2 continued multi-work corpus candidate",
                    "continued_from_sha256": training_config["parent_checkpoint_sha256"],
                    "parent_dataset_metadata_sha256": expected_dataset_sha,
                    "continued_on_new_dataset": dataset_changed,
                    "best_composite_validation_loss": best_score,
                    "best_composite_step": best_step,
                    "test_split_accessed": False,
                })
                save_checkpoint(
                    best_path,
                    model,
                    step=start_step + local_step,
                    best_validation_loss=best_teacher,
                    bytes_seen=bytes_seen,
                    config={"model": model.config_dict(), "training": training_config},
                    dataset_metadata_sha256=dataset_sha,
                    dataset_split_hashes=split_hashes,
                    optimizer_config=flow_config,
                    device=device,
                    candidate_metadata=candidate_metadata,
                    validation_history=normalize_validation_history(history, languages=(args.language,)),
                    runtime_state={
                        "state.rng.cpu": torch.get_rng_state(),
                        "state.rng.cpu.window": window_rng.get_state(),
                        **(
                            {"state.rng.cuda.rollin": rollin_rng.get_state()}
                            if device.type == "cuda"
                            else {"state.rng.cpu.rollin": rollin_rng.get_state()}
                        ),
                        **(
                            {"state.rng.cuda.0": torch.cuda.get_rng_state(device)}
                            if device.type == "cuda" else {}
                        ),
                    },
                )
            print(
                f"resume validation step={start_step + local_step} "
                f"tf={current['teacher_forcing_ce']:.5f} "
                f"op={current['on_policy_ce']:.5f} "
                f"composite={current['composite']:.5f}",
                flush=True,
            )

    latest_candidate = dict(candidate_parent)
    latest_candidate.update({
        "kind": "HEL Fractal 0.2 continued multi-work corpus candidate",
        "continued_from_sha256": training_config["parent_checkpoint_sha256"],
        "parent_dataset_metadata_sha256": expected_dataset_sha,
        "continued_on_new_dataset": dataset_changed,
        "best_composite_validation_loss": best_score,
        "best_composite_step": best_step,
        "test_split_accessed": False,
    })
    final_step = start_step + args.steps
    save_checkpoint(
        latest_path,
        model,
        step=final_step,
        best_validation_loss=best_teacher,
        bytes_seen=bytes_seen,
        config={"model": model.config_dict(), "training": training_config},
        dataset_metadata_sha256=dataset_sha,
        dataset_split_hashes=split_hashes,
        optimizer_config=flow_config,
        device=device,
        candidate_metadata=latest_candidate,
        validation_history=normalize_validation_history(history, languages=(args.language,)),
        runtime_state={
            "state.rng.cpu": torch.get_rng_state(),
            "state.rng.cpu.window": window_rng.get_state(),
            **(
                {"state.rng.cuda.rollin": rollin_rng.get_state()}
                if device.type == "cuda"
                else {"state.rng.cpu.rollin": rollin_rng.get_state()}
            ),
            **(
                {"state.rng.cuda.0": torch.cuda.get_rng_state(device)}
                if device.type == "cuda" else {}
            ),
        },
    )

    with RFS2Reader(best_path) as reader:
        reader.verify_all()
    with RFS2Reader(latest_path) as reader:
        reader.verify_all()
    restored, restored_meta, _ = load_fractal_rfs2(best_path, device=device)
    if restored.config != model.config:
        raise RuntimeError("Saved best checkpoint has a different model configuration")
    if int(restored_meta.get("training_state", {}).get("step", -1)) < start_step:
        raise RuntimeError("Saved best checkpoint step regressed behind its parent")

    report: dict[str, Any] = {
        "experiment": "HEL Fractal 0.2 provenance-checked continuation",
        "parent_checkpoint": str(args.checkpoint),
        "parent_checkpoint_sha256": training_config["parent_checkpoint_sha256"],
        "dataset_metadata_sha256": dataset_sha,
        "parent_dataset_metadata_sha256": expected_dataset_sha,
        "continued_on_new_dataset": dataset_changed,
        "device": str(device),
        "context_bytes": context_bytes,
        "language": args.language,
        "parameter_count": model.parameter_count(),
        "objective_weights": {
            "teacher_weight": teacher_weight,
            "root_focus_weight": root_focus_weight,
            "on_policy_weight": on_policy_weight,
        },
        "rollin_config": {
            "max_rollin_steps": max_rollin_steps,
            "rollin_warmup_steps": rollin_warmup_steps,
        },
        "start_step": start_step,
        "final_step": final_step,
        "best_step": best_step,
        "initial_validation": initial,
        "final_validation": evaluate_paired(
            model, validation, sample_count=args.validation_samples,
            batch_size=args.batch_size, seed=args.seed + 500,
            teacher_weight=teacher_weight,
            root_focus_weight=root_focus_weight,
            on_policy_weight=on_policy_weight,
        ),
        "best_checkpoint": {
            "path": str(best_path),
            "bytes": best_path.stat().st_size,
            "sha256": sha256_file(best_path),
            "rfs2_verify_all": "passed",
        },
        "latest_checkpoint": {
            "path": str(latest_path),
            "bytes": latest_path.stat().st_size,
            "sha256": sha256_file(latest_path),
            "rfs2_verify_all": "passed",
        },
        "elapsed_seconds": time.time() - started,
        "test_split_read": False,
    }
    (output_dir / "resume_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
