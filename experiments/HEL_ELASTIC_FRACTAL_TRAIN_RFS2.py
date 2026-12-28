from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hel.elastic_fractal import (
    FractalExpert,
    FractalExpertBatchStreamState,
    FractalMomentum,
    HELDynamicFractalModel,
    available_host_memory_bytes,
    choose_expert_device,
    compact_rfs2_history,
    expert_parameter_count,
    load_elastic_rfs2,
    save_model_revision,
)

DATA_FORMAT = "HEL-FRACTAL-BYTE-DATA-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def available_ram_bytes() -> int | None:
    return available_host_memory_bytes()


def configure_resources(requested_device: str, requested_threads: int) -> tuple[torch.device, int, int | None]:
    cpu_count = max(1, os.cpu_count() or 1)
    threads = cpu_count if requested_threads <= 0 else min(cpu_count, requested_threads)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(4, threads)))
    except RuntimeError:
        pass

    if requested_device == "auto":
        use_cuda = False
        if torch.cuda.is_available():
            try:
                free_bytes, _ = torch.cuda.mem_get_info(0)
                use_cuda = free_bytes >= 768 * 1024 * 1024
            except Exception:
                use_cuda = True
        device = torch.device("cuda" if use_cuda else "cpu")
    else:
        device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but PyTorch cannot access a CUDA device")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    return device, threads, available_ram_bytes()


def choose_batch_size(configured: int, device: torch.device) -> int:
    if configured > 0:
        return configured
    if device.type == "cuda":
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            # Conservative headroom for autograd activations on 4 GiB cards.
            return max(1, min(8, int(free_bytes // (512 * 1024 * 1024))))
        except Exception:
            return 2
    return max(2, min(8, torch.get_num_threads()))


def ensure_candidate_host_budget(
    width: int,
    rank: int,
    candidate_device: torch.device,
) -> None:
    if candidate_device.type != "cpu":
        return
    available = available_ram_bytes()
    if available is None:
        return
    # Account for weights, gradients, momentum, fractal-tree activations and
    # optimizer temporaries. This is a per-run reserve, not a model-size cap.
    estimated_working_set = expert_parameter_count(width, rank) * 4 * 128
    safe_budget = int(available * 0.65)
    if estimated_working_set > safe_budget:
        raise MemoryError(
            "The next HEL fractal candidate is estimated to need "
            f"{estimated_working_set:,} bytes of working RAM, but the current "
            f"65% free-memory budget is {safe_budget:,} bytes. Free RAM or "
            "use a machine with more memory; existing RFS2 revisions are untouched."
        )


def load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("model"), dict) or not isinstance(value.get("training"), dict):
        raise ValueError("Config must contain model and training objects")
    return value


def load_byte_streams(data_dir: Path, split: str,
                      expected_metadata_sha: str | None = None
                      ) -> tuple[dict[str, torch.Tensor], str, dict[str, str]]:
    metadata_path = data_dir / "metadata.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise FileNotFoundError(f"Dataset metadata is missing or unsafe: {metadata_path}")
    metadata_sha = sha256_file(metadata_path)
    if expected_metadata_sha and metadata_sha != expected_metadata_sha:
        raise ValueError("Dataset metadata SHA-256 differs from the RFS2 checkpoint")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("format") != DATA_FORMAT:
        raise ValueError(f"Expected byte dataset format {DATA_FORMAT}")
    languages = metadata.get("languages")
    if not isinstance(languages, dict) or not languages:
        raise ValueError("Dataset metadata has no language streams")

    root = data_dir.resolve(strict=True)
    streams: dict[str, torch.Tensor] = {}
    hashes: dict[str, str] = {}
    for language in sorted(languages):
        info = languages[language].get(split)
        if not isinstance(info, dict):
            raise ValueError(f"Dataset split {language}/{split} is missing")
        relative = Path(str(info.get("file", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe dataset file reference for {language}/{split}")
        candidate = root / relative
        if candidate.is_symlink():
            raise ValueError(f"Dataset stream must not be a symlink: {candidate}")
        path = candidate.resolve(strict=True)
        if root not in path.parents or not path.is_file():
            raise FileNotFoundError(f"Dataset stream is missing or outside dataset root: {candidate}")
        expected_size = int(info.get("bytes", -1))
        if path.stat().st_size != expected_size:
            raise ValueError(f"Byte stream size mismatch: {path}")
        digest = sha256_file(path)
        if digest != str(info.get("sha256", "")):
            raise ValueError(f"Byte stream SHA-256 mismatch: {path}")
        if expected_size < 2:
            raise ValueError(f"Byte stream is too short for next-byte training: {path}")
        streams[language] = torch.from_file(
            str(path), shared=False, size=expected_size, dtype=torch.uint8
        )
        hashes[language] = digest
    return streams, metadata_sha, hashes


def context_sizes(stream_length: int, minimum: int, maximum: int) -> list[int]:
    upper = min(int(maximum), int(stream_length) - 1)
    lower = max(1, min(int(minimum), upper))
    if upper < 1:
        raise ValueError("A byte stream needs at least two bytes")
    sizes: list[int] = []
    current = 1 << max(0, int(math.ceil(math.log2(lower))))
    while current <= upper:
        sizes.append(current)
        current *= 2
    if not sizes:
        sizes = [upper]
    if sizes[-1] != upper and upper >= lower:
        sizes.append(upper)
    return sorted(set(sizes))


def sample_sequence_batch(
    stream: torch.Tensor,
    batch_size: int,
    context_length: int,
    prediction_steps: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample batched prefixes plus a contiguous teacher-forced target sequence."""
    target_length = min(int(prediction_steps), int(stream.numel()) - context_length)
    if target_length < 1:
        raise ValueError("The byte stream has no target after the chosen context")
    max_start = int(stream.numel()) - context_length - target_length
    starts = torch.randint(
        0, max_start + 1, (batch_size,), device="cpu", generator=generator
    )
    offsets = torch.arange(context_length + target_length, device="cpu")
    windows = stream[starts[:, None] + offsets[None, :]]
    context = windows[:, :context_length].contiguous()
    targets = windows[:, context_length:].contiguous()
    if device.type == "cuda":
        context = context.pin_memory()
        targets = targets.pin_memory()
    context = context.to(device=device, dtype=torch.long, non_blocking=True)
    targets = targets.to(device=device, dtype=torch.long, non_blocking=True)
    return context, targets


@torch.no_grad()
def evaluate(model: HELDynamicFractalModel,
             streams: dict[str, torch.Tensor],
             sizes: dict[str, list[int]],
             device: torch.device,
             batch_size: int,
             eval_batches: int,
             prediction_steps: int) -> dict[str, float]:
    was_training = model.training
    model.eval()
    report: dict[str, float] = {}
    validation_rng = torch.Generator(device="cpu").manual_seed(7319)

    for language, stream in streams.items():
        total_loss = 0.0
        total_tokens = 0
        local_sizes = sizes[language]
        selected_sizes = local_sizes if len(local_sizes) <= 3 else [
            local_sizes[0], local_sizes[len(local_sizes) // 2], local_sizes[-1]
        ]
        for context_length in selected_sizes:
            for _ in range(eval_batches):
                context, targets = sample_sequence_batch(
                    stream, batch_size, context_length, prediction_steps,
                    device, generator=validation_rng,
                )
                states: list[FractalExpertBatchStreamState] = []
                routed_indices = model.expert_indices_for_language(language)
                if not routed_indices:
                    raise RuntimeError(f"No fractal experts are routed for {language}")
                for expert_index in routed_indices:
                    expert = model.experts[expert_index]
                    expert_device = next(expert.parameters()).device
                    local_context = (
                        context if expert_device == device
                        else context.to(device=expert_device, non_blocking=False)
                    )
                    states.append(FractalExpertBatchStreamState(expert, local_context))

                for token_index in range(targets.shape[1]):
                    logits: torch.Tensor | None = None
                    for state in states:
                        contribution = state.logits()
                        if contribution.device != device:
                            contribution = contribution.to(device=device, non_blocking=True)
                        logits = contribution if logits is None else logits + contribution
                    if logits is None:
                        raise RuntimeError("Validation has no active fractal expert")
                    token_loss = F.cross_entropy(logits.float(), targets[:, token_index])
                    value = float(token_loss.detach().cpu())
                    if not math.isfinite(value):
                        raise FloatingPointError(
                            f"Non-finite held-out loss for {language}, context={context_length}"
                        )
                    total_loss += value * int(targets.shape[0])
                    total_tokens += int(targets.shape[0])

                    if token_index + 1 < targets.shape[1]:
                        next_bytes = targets[:, token_index]
                        for state in states:
                            state.append(next_bytes)

        if total_tokens <= 0:
            raise RuntimeError(f"No held-out target tokens were evaluated for {language}")
        report[language] = total_loss / total_tokens

    report["mean"] = sum(report.values()) / len(streams)
    model.train(was_training)
    return report

def learning_rate_at(base: float, step: int, total: int) -> float:
    warmup = min(100, max(10, total // 10))
    warmup_scale = min(1.0, float(step + 1) / float(warmup))
    progress = min(1.0, float(step + 1) / float(max(1, total)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base * warmup_scale * (0.20 + 0.80 * cosine)


def next_branch_id(catalog: list[dict[str, Any]]) -> str:
    maximum = 0
    for entry in catalog:
        branch_id = str(entry.get("branch_id", ""))
        if branch_id.startswith("branch-"):
            try:
                maximum = max(maximum, int(branch_id.split("-", 1)[1]))
            except ValueError:
                pass
    return f"branch-{maximum + 1:06d}"


def candidate_width(initial_width: int, accepted_count: int) -> int:
    # Each new branch owns its own width; later branches gradually specialize
    # at higher capacity. No global width or total-parameter ceiling is imposed.
    multiplier = 1.0 + 0.125 * max(0, accepted_count)
    return max(32, int(round((initial_width * multiplier) / 8.0) * 8))


def capture_training_rng(device: torch.device) -> dict[str, Any]:
    python_state = random.getstate()
    state: dict[str, Any] = {
        "python_rng_state": {
            "version": int(python_state[0]),
            "internal": list(python_state[1]),
            "gauss_next": python_state[2],
        },
        "torch_rng_cpu": torch.get_rng_state().tolist(),
    }
    if device.type == "cuda":
        state["torch_rng_cuda"] = torch.cuda.get_rng_state(device).tolist()
    return state


def restore_training_rng(training_state: dict[str, Any], device: torch.device) -> None:
    python_state = training_state.get("python_rng_state")
    if isinstance(python_state, dict):
        random.setstate((
            int(python_state["version"]),
            tuple(int(x) for x in python_state["internal"]),
            python_state.get("gauss_next"),
        ))
    cpu_rng = training_state.get("torch_rng_cpu")
    if isinstance(cpu_rng, list) and cpu_rng:
        torch.set_rng_state(torch.tensor(cpu_rng, dtype=torch.uint8, device="cpu"))
    cuda_rng = training_state.get("torch_rng_cuda")
    if device.type == "cuda" and isinstance(cuda_rng, list) and cuda_rng:
        torch.cuda.set_rng_state(
            torch.tensor(cuda_rng, dtype=torch.uint8, device="cpu"),
            device=device,
        )


def make_training_state(stage: str, branch_id: str | None, step_in_round: int,
                        steps_in_round: int, global_step: int, bytes_seen: int,
                        round_index: int, baseline: float,
                        best_validation: float, dataset_sha: str,
                        split_hashes: dict[str, dict[str, str]],
                        training_config: dict[str, Any],
                        resource_report: dict[str, Any],
                        parent_revision: str | None) -> dict[str, Any]:
    return {
        "stage": stage,
        "current_branch_id": branch_id,
        "step_in_round": int(step_in_round),
        "steps_in_round": int(steps_in_round),
        "global_step": int(global_step),
        "bytes_seen": int(bytes_seen),
        "round_index": int(round_index),
        "baseline_validation_loss": (
            float(baseline) if math.isfinite(float(baseline)) else None
        ),
        "best_validation_loss": (
            float(best_validation) if math.isfinite(float(best_validation)) else None
        ),
        "dataset_metadata_sha256": dataset_sha,
        "dataset_split_hashes": split_hashes,
        "training_config": training_config,
        "resources": resource_report,
        "parent_revision": parent_revision,
        **capture_training_rng(
            torch.device(str(resource_report.get("device", "cpu")))
        ),
    }


def train_candidate(model: HELDynamicFractalModel,
                    candidate_id: str,
                    catalog: list[dict[str, Any]],
                    momentum: FractalMomentum,
                    momentum_config: dict[str, float],
                    streams: dict[str, torch.Tensor],
                    sizes: dict[str, list[int]],
                    device: torch.device,
                    batch_size: int,
                    prediction_steps: int,
                    steps: int,
                    start_step: int,
                    global_step: int,
                    bytes_seen: int,
                    base_lr: float,
                    max_grad_norm: float,
                    progress_interval: int,
                    checkpoint_interval: int,
                    eval_baseline: float,
                    best_validation: float,
                    dataset_sha: str,
                    split_hashes: dict[str, dict[str, str]],
                    train_config: dict[str, Any],
                    resources: dict[str, Any],
                    output_dir: Path,
                    growth_history: list[dict[str, Any]],
                    parent_revision: str | None,
                    stage: str,
                    round_index: int) -> tuple[list[dict[str, Any]], int, int, int, str | None]:
    candidate = model.candidate
    if candidate is None:
        raise RuntimeError("Training checkpoint has no candidate expert")
    language_scope = model.expert_language_scopes[model.active_count]
    if language_scope is not None:
        if language_scope not in streams or language_scope not in sizes:
            raise ValueError(
                f"Candidate is scoped to {language_scope!r}, but that language is absent"
            )
        streams = {language_scope: streams[language_scope]}
        sizes = {language_scope: sizes[language_scope]}
    language_names = sorted(streams)
    candidate_device = next(candidate.parameters()).device
    effective_batch_size = batch_size
    if (
        candidate_device.type == "cpu"
        and int(train_config.get("batch_size", 0)) <= 0
    ):
        effective_batch_size = choose_batch_size(0, candidate_device)
    resources = dict(resources)
    resources["candidate_device"] = str(candidate_device)
    resources["candidate_batch_size"] = int(effective_batch_size)
    model.train()
    started = time.time()
    round_start_bytes = bytes_seen
    last_revision = parent_revision

    for local_step in range(start_step, steps):
        language = language_names[global_step % len(language_names)]
        context_length = random.choice(sizes[language])
        context, targets = sample_sequence_batch(
            streams[language], effective_batch_size, context_length,
            prediction_steps, candidate_device,
        )
        candidate.zero_grad(set_to_none=True)

        stream_states: list[tuple[int, FractalExpertBatchStreamState]] = []
        routed_indices = model.expert_indices_for_language(language)
        if model.active_count not in routed_indices:
            raise RuntimeError(
                f"Candidate branch is not routed for its training language {language!r}"
            )
        for expert_index in routed_indices:
            expert = model.experts[expert_index]
            expert_device = next(expert.parameters()).device
            local_context = (
                context if expert_device == candidate_device
                else context.to(device=expert_device, non_blocking=False)
            )
            if expert_index < model.active_count:
                with torch.no_grad():
                    state = FractalExpertBatchStreamState(expert, local_context)
            else:
                state = FractalExpertBatchStreamState(expert, local_context)
            stream_states.append((expert_index, state))

        token_losses: list[torch.Tensor] = []
        for token_index in range(targets.shape[1]):
            logits: torch.Tensor | None = None
            for expert_index, state in stream_states:
                if expert_index < model.active_count:
                    with torch.no_grad():
                        contribution = state.logits()
                else:
                    contribution = state.logits()
                if contribution.device != candidate_device:
                    contribution = contribution.to(
                        device=candidate_device, non_blocking=True
                    )
                logits = contribution if logits is None else logits + contribution

            if logits is None:
                raise RuntimeError("Training batch has no fractal expert logits")
            token_loss = F.cross_entropy(
                logits.float(), targets[:, token_index]
            )
            token_losses.append(token_loss)

            if token_index + 1 < targets.shape[1]:
                next_bytes = targets[:, token_index]
                for expert_index, state in stream_states:
                    if expert_index < model.active_count:
                        with torch.no_grad():
                            state.append(next_bytes)
                    else:
                        state.append(next_bytes)

        loss = torch.stack(token_losses).mean()
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError(f"Non-finite sequence loss at global step {global_step}")
        loss.backward()
        rate = learning_rate_at(base_lr, local_step, steps)
        grad_norm = momentum.step(candidate, rate, max_grad_norm)
        global_step += 1
        bytes_seen += effective_batch_size * (context_length + targets.shape[1])

        should_checkpoint = (
            (local_step + 1) % checkpoint_interval == 0
            or local_step + 1 == steps
        )
        if should_checkpoint:
            state = make_training_state(
                stage, candidate_id, local_step + 1, steps, global_step,
                bytes_seen, round_index, eval_baseline, best_validation,
                dataset_sha, split_hashes, train_config, resources, last_revision,
            )
            catalog, revision_id, _ = save_model_revision(
                output_dir, catalog, model, state, growth_history,
                candidate_id, momentum, momentum_config, update_best=False,
            )
            last_revision = revision_id
        if (local_step + 1) % progress_interval == 0 or local_step == start_step:
            elapsed = max(0.001, time.time() - started)
            round_bytes = bytes_seen - round_start_bytes
            rate_bps = (round_bytes / max(0.001, elapsed))
            print(
                f"round={round_index} step={local_step + 1}/{steps} "
                f"global={global_step} lang={language} context={context_length} "
                f"targets={targets.shape[1]} loss={float(loss.detach().cpu()):.4f} grad={grad_norm:.3f} "
                f"lr={rate:.5f} input_rate={rate_bps:,.0f} B/s "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    return catalog, global_step, bytes_seen, steps, last_revision


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and grow HEL Elastic Fractal; all durable model state is RFS2."
    )
    parser.add_argument("--config", type=Path,
                        default=Path("experiments/HEL_ELASTIC_FRACTAL_GTX1650.json"))
    parser.add_argument("--data-dir", type=Path,
                        default=Path("experiments/hel_fractal_01/data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument("--cpu-threads", type=int, default=None,
                        help="0 means use all logical CPU cores")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="0 means choose from currently available device memory")
    parser.add_argument("--steps", type=int, default=None,
                        help="Override base-branch steps for this run")
    parser.add_argument("--growth-steps", type=int, default=None)
    parser.add_argument("--growth-rounds", type=int, default=None,
                        help="Per-invocation budget; resume can grow the architecture further")
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--compact-history", action="store_true",
                        help="Explicitly prune old model-owned RFS2 revisions after training")
    parser.add_argument("--allow-dataset-revision", action="store_true",
                        help="Accept a new verified corpus revision only when no candidate is in progress")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from output-dir/latest.rfs2")
    args = parser.parse_args()

    raw_config = load_config(args.config)
    model_config = dict(raw_config["model"])
    train_config = dict(raw_config["training"])
    train_config["_model_config"] = dict(model_config)
    if args.device is not None:
        train_config["device"] = args.device
    if args.cpu_threads is not None:
        train_config["cpu_threads"] = args.cpu_threads
    if args.batch_size is not None:
        train_config["batch_size"] = args.batch_size

    device, cpu_threads, available_ram = configure_resources(
        str(train_config.get("device", "auto")),
        int(train_config.get("cpu_threads", 0)),
    )
    batch_size = choose_batch_size(int(train_config.get("batch_size", 0)), device)
    prediction_steps = int(train_config.get("prediction_steps", 8))
    seed = int(train_config.get("seed", 20261228))
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    data_dir = args.data_dir.expanduser().resolve(strict=True)
    train_streams, dataset_sha, train_hashes = load_byte_streams(data_dir, "train")
    validation_streams, validation_sha, validation_hashes = load_byte_streams(
        data_dir, "validation", dataset_sha
    )
    if dataset_sha != validation_sha:
        raise ValueError("Dataset metadata changed while loading the two splits")
    for language in train_streams:
        if train_hashes[language] == validation_hashes[language]:
            raise ValueError(
                f"Training and validation streams are identical for language {language}"
            )

    minimum_context = int(model_config.get("min_context_bytes", 32))
    maximum_context = int(model_config.get("max_context_bytes", 2048))
    train_sizes = {
        language: context_sizes(int(stream.numel()), minimum_context, maximum_context)
        for language, stream in train_streams.items()
    }
    validation_sizes = {
        language: context_sizes(int(stream.numel()), minimum_context, maximum_context)
        for language, stream in validation_streams.items()
    }
    if set(train_streams) != set(validation_streams):
        raise ValueError("Training and validation language sets differ")

    output_dir = Path(
        args.output_dir or train_config.get(
            "output_dir", "experiments/hel_elastic_fractal/checkpoints_rfs2"
        )
    ).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = output_dir / "latest.rfs2"

    if latest_path.exists() and not args.resume:
        raise FileExistsError(
            f"{latest_path} already exists. Use --resume or choose a new output directory."
        )
    if args.resume and not latest_path.is_file():
        raise FileNotFoundError("--resume was requested but latest.rfs2 does not exist")

    best_validation = float("inf")
    bytes_seen = 0
    global_step = 0
    round_index = 0
    parent_revision: str | None = None
    growth_history: list[dict[str, Any]] = []
    branch_catalog: list[dict[str, Any]] = []
    restored_momentum: dict[str, torch.Tensor] = {}
    stage = "idle"
    current_branch_id: str | None = None
    step_in_round = 0
    saved_steps_in_round = 0
    baseline_validation = float("inf")

    if args.resume:
        model, checkpoint_metadata, restored_momentum = load_elastic_rfs2(
            latest_path, device=device, include_candidate=True
        )
        architecture = checkpoint_metadata["architecture"]
        branch_catalog = [dict(x) for x in architecture["branch_catalog"]]
        growth_history = list(architecture.get("growth_history", []))
        training_state = checkpoint_metadata.get("training_state", {})
        stage = str(training_state.get("stage", "idle"))
        saved_training_config = training_state.get("training_config", {})
        saved_dataset_sha = training_state.get("dataset_metadata_sha256")
        saved_hashes = training_state.get("dataset_split_hashes", {})
        dataset_metadata_changed = saved_dataset_sha != dataset_sha
        split_hashes_changed = any(
            saved_hashes.get(language, {}).get("train") != train_hashes[language]
            or saved_hashes.get(language, {}).get("validation") != validation_hashes[language]
            for language in train_streams
        )
        dataset_revision_changed = dataset_metadata_changed or split_hashes_changed
        if dataset_revision_changed:
            if not args.allow_dataset_revision:
                raise ValueError(
                    "Resume model belongs to a different dataset revision. "
                    "Use --allow-dataset-revision only after the previous candidate "
                    "has completed and the new train/validation streams have been verified."
                )
            if stage != "idle":
                raise ValueError(
                    "A dataset revision cannot change while a candidate is in progress. "
                    "Resume the candidate with its original dataset first."
                )
            growth_history.append({
                "stage": "dataset_revision",
                "decision": "accepted",
                "from_dataset_metadata_sha256": saved_dataset_sha,
                "to_dataset_metadata_sha256": dataset_sha,
                "previous_split_hashes": saved_hashes,
                "new_split_hashes": {
                    language: {
                        "train": train_hashes[language],
                        "validation": validation_hashes[language],
                    }
                    for language in train_streams
                },
                "previous_languages": sorted(saved_hashes),
                "new_languages": sorted(train_streams),
                "global_step": int(training_state.get("global_step", 0)),
                "note": "Explicitly accepted at an idle training boundary; prior weights remain immutable RFS2 artifacts.",
            })
        if stage in {"train_base", "train_growth"}:
            if int(saved_training_config.get("prediction_steps", prediction_steps)) != prediction_steps:
                raise ValueError(
                    "Cannot change prediction_steps while resuming an in-progress candidate"
                )
            if saved_training_config.get("_model_config", model_config) != model_config:
                raise ValueError(
                    "Cannot change the model/context curriculum while resuming an in-progress candidate"
                )
            immutable_keys = (
                "learning_rate",
                "momentum",
                "weight_decay",
                "max_grad_norm",
                "eval_batches",
                "eval_batch_size",
                "min_growth_improvement",
                "min_base_improvement_vs_uniform",
                "max_language_regression",
            )
            changed = [
                key for key in immutable_keys
                if saved_training_config.get(key, train_config.get(key))
                != train_config.get(key)
            ]
            if changed:
                raise ValueError(
                    "Cannot change candidate training/validation settings while resuming: "
                    + ", ".join(changed)
                )
        current_branch_id = training_state.get("current_branch_id")
        step_in_round = int(training_state.get("step_in_round", 0))
        saved_steps_in_round = int(training_state.get("steps_in_round", 0))
        global_step = int(training_state.get("global_step", 0))
        bytes_seen = int(training_state.get("bytes_seen", 0))
        round_index = int(training_state.get("round_index", 0))
        saved_best = training_state.get("best_validation_loss")
        best_validation = (
            float(saved_best) if saved_best is not None else float("inf")
        )
        if dataset_revision_changed:
            # Validation scores from different corpus revisions are not
            # comparable. The next accepted candidate establishes a new best.
            best_validation = float("inf")
        saved_baseline = training_state.get("baseline_validation_loss")
        baseline_validation = (
            float(saved_baseline) if saved_baseline is not None else float("inf")
        )
        parent_revision = str(checkpoint_metadata.get("revision_id"))
        restore_training_rng(training_state, device)
        print(
            f"resume={latest_path} revision={parent_revision} stage={stage} "
            f"global_step={global_step} active_branches={model.active_count} "
            f"candidate={current_branch_id}",
            flush=True,
        )
        if stage != "idle":
            if model.candidate is None or not current_branch_id:
                raise ValueError("Training checkpoint says candidate is active but no candidate exists")
    else:
        model = HELDynamicFractalModel()

    free_gpu = None
    total_gpu = None
    if device.type == "cuda":
        free_gpu, total_gpu = torch.cuda.mem_get_info(device)
    resources = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_free_bytes_at_start": int(free_gpu) if free_gpu is not None else None,
        "gpu_total_bytes": int(total_gpu) if total_gpu is not None else None,
        "available_ram_bytes": available_ram,
        "logical_cpu_cores": os.cpu_count(),
        "torch_cpu_threads": cpu_threads,
        "batch_size": batch_size,
        "dataset_memory_mode": "CPU memory-mapped; batches are transferred on demand",
    }
    print(
        f"HEL Elastic Fractal | device={device} | CPU threads={cpu_threads} "
        f"| batch={batch_size} | active branches={model.active_count} "
        f"| parameters={model.parameter_count():,}",
        flush=True,
    )
    print(f"resources={json.dumps(resources, ensure_ascii=False)}", flush=True)
    print(
        f"data={sum(int(x.numel()) for x in train_streams.values()):,} train bytes "
        f"| languages={','.join(sorted(train_streams))} "
        f"| context sizes={minimum_context}..{maximum_context}",
        flush=True,
    )

    base_steps = int(args.steps or train_config.get("base_steps", 4000))
    growth_steps = int(args.growth_steps or train_config.get("growth_steps", 1500))
    growth_rounds = int(args.growth_rounds if args.growth_rounds is not None
                        else train_config.get("growth_rounds", 3))
    checkpoint_interval = int(
        args.checkpoint_interval or train_config.get("checkpoint_interval", 1000)
    )
    progress_interval = int(train_config.get("progress_interval", 50))
    eval_batches = int(train_config.get("eval_batches", 3))
    eval_batch_size = int(train_config.get("eval_batch_size", max(1, min(4, batch_size // 2))))
    base_width = int(model_config.get("initial_width", 256))
    base_rank = int(model_config.get("initial_rank", max(8, base_width // 4)))
    min_improvement = float(train_config.get("min_growth_improvement", 0.003))
    min_base_improvement = float(
        train_config.get("min_base_improvement_vs_uniform", 0.01)
    )
    max_language_regression = float(train_config.get("max_language_regression", 0.08))
    max_failed_growth = int(train_config.get("max_failed_growth", 2))
    base_lr = float(train_config.get("learning_rate", 0.035))
    max_grad_norm = float(train_config.get("max_grad_norm", 1.0))
    momentum_value = float(train_config.get("momentum", 0.85))
    weight_decay = float(train_config.get("weight_decay", 0.0001))
    momentum_config = {"momentum": momentum_value, "weight_decay": weight_decay}

    positive_values = {
        "learning_rate": base_lr,
        "max_grad_norm": max_grad_norm,
        "min_growth_improvement": min_improvement,
        "eval_batch_size": eval_batch_size,
    }
    for key, value in positive_values.items():
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if not math.isfinite(momentum_value) or not 0.0 <= momentum_value < 1.0:
        raise ValueError("momentum must be finite and in [0, 1)")
    if (
        not math.isfinite(max_language_regression)
        or max_language_regression < 0
    ):
        raise ValueError("max_language_regression must be finite and non-negative")

    if min(base_steps, growth_steps, checkpoint_interval, progress_interval,
           eval_batches, eval_batch_size, prediction_steps,
           growth_rounds if growth_rounds else 1) <= 0:
        raise ValueError("Training steps, intervals, batch sizes and growth rounds must be positive")
    if (
        not math.isfinite(min_base_improvement)
        or min_base_improvement < 0
        or min_base_improvement >= math.log(256)
    ):
        raise ValueError("min_base_improvement_vs_uniform must be finite and in [0, ln(256))")
    if (
        not math.isfinite(min_improvement)
        or min_improvement < 0
        or not math.isfinite(max_language_regression)
        or max_language_regression < 0
        or not math.isfinite(base_lr)
        or base_lr <= 0
        or not math.isfinite(max_grad_norm)
        or max_grad_norm <= 0
        or max_failed_growth < 0
    ):
        raise ValueError("Growth thresholds, learning rate, gradient norm and failure count are invalid")

    growth_attempts_this_run = 0
    failed_growth = 0

    def finish_candidate(candidate_stage: str, candidate_id: str,
                         baseline: float, current_round: int,
                         momentum: FractalMomentum) -> tuple[bool, float, str | None]:
        nonlocal model, branch_catalog, growth_history, best_validation, parent_revision
        nonlocal current_branch_id, stage, step_in_round
        candidate_device = next(model.candidate.parameters()).device
        # Run the final gate at the exact published F16 weight precision.
        # Checkpointed candidates remain F32 until they reach this gate.
        with torch.no_grad():
            for parameter in model.candidate.parameters():
                parameter.copy_(
                    parameter.to(dtype=torch.float16).to(dtype=torch.float32)
                )
        report = evaluate(
            model, validation_streams, validation_sizes, candidate_device,
            eval_batch_size, eval_batches, prediction_steps,
        )
        after = float(report["mean"])
        print(
            "validation | " + " ".join(f"{key}={value:.4f}" for key, value in report.items()),
            flush=True,
        )
        before_report = None
        if candidate_stage == "train_growth":
            before_report = evaluate(
                model_without_candidate(), validation_streams, validation_sizes,
                candidate_device, eval_batch_size, eval_batches, prediction_steps,
            )
        if candidate_stage == "train_base":
            uniform_byte_loss = math.log(256.0)
            required_base_loss = uniform_byte_loss - min_base_improvement
            accepted = (
                math.isfinite(after)
                and all(
                    report[language] <= required_base_loss
                    for language in validation_streams
                )
            )
        else:
            accepted = (
                math.isfinite(after)
                and math.isfinite(baseline)
                and baseline - after >= min_improvement
            )
        regression_report: dict[str, float] = {}
        if candidate_stage == "train_growth" and before_report is not None:
            for language in validation_streams:
                delta = report[language] - before_report[language]
                regression_report[language] = delta
                if delta > max_language_regression:
                    accepted = False
        if not math.isfinite(after):
            accepted = False

        event = {
            "branch_id": candidate_id,
            "round_index": current_round,
            "stage": candidate_stage,
            "language_scope": model.expert_language_scopes[model.active_count],
            "baseline_validation_loss": (
                float(baseline) if math.isfinite(float(baseline)) else None
            ),
            "candidate_validation": report,
            "mean_improvement": baseline - after if math.isfinite(baseline) else None,
            "per_language_regression": regression_report,
            "min_required_improvement": (
                min_base_improvement if candidate_stage == "train_base"
                else min_improvement
            ),
            "uniform_byte_loss": math.log(256.0),
            "max_allowed_language_regression": max_language_regression,
            "decision": "accepted" if accepted else "rejected",
            "global_step": global_step,
        }
        growth_history.append(event)
        catalog_index = next(i for i, x in enumerate(branch_catalog)
                             if x["branch_id"] == candidate_id)

        if accepted:
            branch_catalog[catalog_index]["status"] = "active"
            model.active_count += 1
            is_new_best = after < best_validation
            if is_new_best:
                best_validation = after
            final_state = make_training_state(
                "idle", None, 0, 0, global_step, bytes_seen, current_round,
                after, best_validation, dataset_sha,
                {lang: {"train": train_hashes[lang],
                        "validation": validation_hashes[lang]} for lang in train_streams},
                train_config, resources, parent_revision,
            )
            branch_catalog, revision_id, _ = save_model_revision(
                output_dir, branch_catalog, model, final_state, growth_history,
                candidate_id, None, None,
                update_best=is_new_best,
            )
            # Accepted branches are now immutable published experts. Keep them
            # in host RAM so only the next trainable candidate occupies VRAM.
            model.experts[-1].to(device=torch.device("cpu"))
            parent_revision = revision_id
            print(
                f"[GROWTH ACCEPTED] {candidate_id} | width={branch_catalog[catalog_index]['width']} "
                f"| active branches={model.active_count} "
                f"| parameters={model.active_parameter_count():,}",
                flush=True,
            )
        else:
            branch_catalog[catalog_index]["status"] = "rejected"
            # Retain the rejection metrics in growth_history, but remove the
            # rejected checkpoint pointer from the current architecture. The
            # bounded RFS2 history compactor will prune its orphan artifact
            # once no retained revision refers to it.
            branch_catalog[catalog_index]["artifact"] = None
            branch_catalog[catalog_index]["sha256"] = None
            branch_catalog[catalog_index]["artifact_history"] = []
            model.discard_candidate()
            final_state = make_training_state(
                "idle", None, 0, 0, global_step, bytes_seen, current_round,
                baseline, best_validation, dataset_sha,
                {lang: {"train": train_hashes[lang],
                        "validation": validation_hashes[lang]} for lang in train_streams},
                train_config, resources, parent_revision,
            )
            branch_catalog, revision_id, _ = save_model_revision(
                output_dir, branch_catalog, model, final_state, growth_history,
                None, None, momentum_config, update_best=False,
            )
            parent_revision = revision_id
            print(
                f"[GROWTH REJECTED] {candidate_id} | improvement="
                f"{(baseline - after):.5f} | active branches unchanged",
                flush=True,
            )

        current_branch_id = None
        stage = "idle"
        step_in_round = 0
        return accepted, after, parent_revision

    def model_without_candidate() -> HELDynamicFractalModel:
        # A shallow inference-only view with the exact currently published experts.
        view = HELDynamicFractalModel()
        for expert_index, expert in enumerate(list(model.experts)[:model.active_count]):
            view.add_expert(
                expert,
                active=True,
                language_scope=model.expert_language_scopes[expert_index],
            )
        return view

    # Complete a partially trained branch before starting another growth round.
    if stage in {"train_base", "train_growth"}:
        if model.candidate is None or not current_branch_id:
            raise ValueError("Resume checkpoint is missing its in-progress branch")
        steps_for_current = (
            saved_steps_in_round
            if saved_steps_in_round > 0
            else (base_steps if stage == "train_base" else growth_steps)
        )
        if step_in_round < 0 or step_in_round > steps_for_current:
            raise ValueError("Saved candidate step cursor is outside its training round")
        momentum = FractalMomentum(momentum_value, weight_decay)
        momentum.velocity = restored_momentum
        catalog_index = next(i for i, x in enumerate(branch_catalog)
                             if x["branch_id"] == current_branch_id)
        state = make_training_state(
            stage, current_branch_id, step_in_round, steps_for_current,
            global_step, bytes_seen, round_index, baseline_validation,
            best_validation, dataset_sha,
            {lang: {"train": train_hashes[lang],
                    "validation": validation_hashes[lang]} for lang in train_streams},
            train_config, resources, parent_revision,
        )
        branch_catalog, global_step, bytes_seen, _, parent_revision = train_candidate(
            model, current_branch_id, branch_catalog, momentum, momentum_config,
            train_streams, train_sizes, device, batch_size, prediction_steps,
            steps_for_current, step_in_round, global_step, bytes_seen,
            (base_lr if stage == "train_base" else base_lr * 0.7),
            max_grad_norm, progress_interval, checkpoint_interval,
            baseline_validation, best_validation, dataset_sha,
            {lang: {"train": train_hashes[lang],
                    "validation": validation_hashes[lang]} for lang in train_streams},
            train_config, resources, output_dir, growth_history,
            parent_revision, stage, round_index,
        )
        resumed_stage = stage
        accepted, _, parent_revision = finish_candidate(
            resumed_stage, current_branch_id, baseline_validation, round_index, momentum
        )
        if resumed_stage == "train_growth":
            growth_attempts_this_run += 1
            if not accepted:
                failed_growth += 1
        elif resumed_stage == "train_base" and not accepted:
            raise RuntimeError(
                "Resumed initial expert failed the held-out quality gate; "
                "no generator was published. Adjust the training schedule or data, then resume."
            )

    # Train the first generator from scratch when no published expert exists.
    if model.active_count == 0:
        branch_id = next_branch_id(branch_catalog)
        base_device = choose_expert_device(
            device, base_width, base_rank, training_candidate=True
        )
        ensure_candidate_host_budget(base_width, base_rank, base_device)
        expert = FractalExpert(base_width, base_rank, gain=1.0).to(base_device)
        model.add_expert(expert, active=False)
        branch_catalog.append({
            "branch_id": branch_id, "status": "candidate",
            "width": base_width, "rank": base_rank,
            "language_scope": None,
            "parameter_count": expert_parameter_count(base_width, base_rank),
            "artifact": None, "sha256": None, "artifact_history": [],
        })
        momentum = FractalMomentum(momentum_value, weight_decay)
        stage = "train_base"
        round_index += 1
        baseline_validation = float("inf")
        current_branch_id = branch_id
        branch_catalog, global_step, bytes_seen, _, parent_revision = train_candidate(
            model, branch_id, branch_catalog, momentum, momentum_config,
            train_streams, train_sizes, device, batch_size, prediction_steps,
            base_steps, 0, global_step, bytes_seen,
            base_lr, max_grad_norm, progress_interval, checkpoint_interval,
            baseline_validation, best_validation, dataset_sha,
            {lang: {"train": train_hashes[lang],
                    "validation": validation_hashes[lang]} for lang in train_streams},
            train_config, resources, output_dir, growth_history,
            parent_revision, stage, round_index,
        )
        accepted, _, parent_revision = finish_candidate(
            stage, branch_id, baseline_validation, round_index, momentum
        )
        if not accepted:
            raise RuntimeError(
                "Initial HEL Fractal expert did not beat uniform byte prediction "
                "on every held-out language; no generator was published. "
                "Continue training or review dataset language balance."
            )

    # Grow a variable number of branches per invocation. Resume with another
    # invocation to continue growth; there is no global architecture-size cap.
    while growth_attempts_this_run < growth_rounds and failed_growth < max_failed_growth:
        accepted_count = model.active_count
        branch_id = next_branch_id(branch_catalog)
        width = candidate_width(base_width, accepted_count)
        rank = max(8, width // 4)
        candidate_device = choose_expert_device(
            device, width, rank, training_candidate=True
        )
        ensure_candidate_host_budget(width, rank, candidate_device)
        baseline_report = evaluate(
            model, validation_streams, validation_sizes, candidate_device,
            eval_batch_size, eval_batches, prediction_steps,
        )
        baseline_validation = float(baseline_report["mean"])
        growth_language = max(
            sorted(validation_streams),
            key=lambda language: baseline_report[language],
        )
        expert = FractalExpert(width, rank, gain=0.10).to(candidate_device)
        model.add_expert(
            expert, active=False, language_scope=growth_language
        )
        branch_catalog.append({
            "branch_id": branch_id, "status": "candidate",
            "width": width, "rank": rank,
            "language_scope": growth_language,
            "parameter_count": expert_parameter_count(width, rank),
            "artifact": None, "sha256": None, "artifact_history": [],
        })
        momentum = FractalMomentum(momentum_value, weight_decay)
        round_index += 1
        stage = "train_growth"
        current_branch_id = branch_id
        step_in_round = 0
        print(
            f"[GROWTH PROPOSAL] {branch_id} | width={width} rank={rank} "
            f"| language_scope={growth_language} "
            f"| baseline_validation={baseline_validation:.4f}",
            flush=True,
        )
        branch_catalog, global_step, bytes_seen, _, parent_revision = train_candidate(
            model, branch_id, branch_catalog, momentum, momentum_config,
            train_streams, train_sizes, device, batch_size, prediction_steps,
            growth_steps, 0, global_step, bytes_seen,
            base_lr * 0.7, max_grad_norm, progress_interval, checkpoint_interval,
            baseline_validation, best_validation, dataset_sha,
            {lang: {"train": train_hashes[lang],
                    "validation": validation_hashes[lang]} for lang in train_streams},
            train_config, resources, output_dir, growth_history,
            parent_revision, stage, round_index,
        )
        accepted, _, parent_revision = finish_candidate(
            stage, branch_id, baseline_validation, round_index, momentum
        )
        growth_attempts_this_run += 1
        if not accepted:
            failed_growth += 1
        else:
            failed_growth = 0

    if not latest_path.is_file():
        raise RuntimeError("Training ended without an RFS2 latest checkpoint")
    print(
        f"HEL Elastic Fractal complete | global_step={global_step} "
        f"| active_branches={model.active_count} "
        f"| active_parameters={model.active_parameter_count():,} "
        f"| best_validation_loss={best_validation:.5f}",
        flush=True,
    )
    print(f"latest_rfs2={latest_path}", flush=True)
    print(f"best_rfs2={output_dir / 'best.rfs2'}", flush=True)
    if args.compact_history:
        compact_report = compact_rfs2_history(output_dir)
        print(f"history_compaction={json.dumps(compact_report, ensure_ascii=False)}", flush=True)
    else:
        print("history_compaction=skipped; previous immutable RFS2 files were retained", flush=True)


if __name__ == "__main__":
    main()
