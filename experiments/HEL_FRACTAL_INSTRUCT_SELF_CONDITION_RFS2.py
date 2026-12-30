from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hel.fractal_context import build_training_aligned_context
from hel.fractal_instruct import EOS_ID
from hel.fractal_instruct_storage import (
    DEFAULT_DATA_STORE,
    DEFAULT_MODEL_STORE,
    MODEL_FAMILY_ID,
    commit_model_revision,
    load_instruction_dataset,
    load_model_from_rfs2,
    restore_optimizer_state,
    restore_rng_state,
    resolve_model_revision,
)
from hel.fractal_rollout import (
    build_self_conditioned_context,
    generate_answer_bytes,
)
from rfs2.hel_native_store import RFS2HelStore
from experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 import (
    DEFAULT_CONFIG,
    build_target_windows,
    choose_device,
    evaluate,
    load_config,
    make_adamw,
    make_batch,
    restore_saved_training_curriculum,
)


_POLICY = "HEL-FRACTAL-SELF-CONDITIONED-CONTINUATION-v1"
_TOKEN_PATTERN = re.compile(r"#person\d+#|[\w]+(?:['’][\w]+)?", re.IGNORECASE | re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return [value.casefold() for value in _TOKEN_PATTERN.findall(text)]


def rouge_l_f1(reference: str, candidate: str) -> float:
    """Word-level ROUGE-L F1, used only as a fixed-sample comparison signal."""
    left = _tokenize(reference)
    right = _tokenize(candidate)
    if not left or not right:
        return 0.0
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[index - 1]))
        previous = current
    lcs = previous[-1]
    precision = lcs / len(right)
    recall = lcs / len(left)
    return 2.0 * precision * recall / max(1e-12, precision + recall)


def _answer_text(dataset: Any, record_id: int) -> tuple[list[int], str]:
    base = int(dataset.offsets[record_id])
    start, end = map(int, dataset.answer_ranges[record_id].tolist())
    values = [int(value) for value in dataset.tokens[base + start : base + end].tolist()]
    if values and values[-1] == EOS_ID:
        values.pop()
    return values, bytes(values).decode("utf-8", errors="strict")


def _dialogsum_validation_sample(
    dataset: Any,
    *,
    primary_source_index: int,
    count: int,
    seed: int,
) -> list[int]:
    if dataset.source_indices is None:
        raise RuntimeError("Self-conditioning requires source provenance in the RFS2 dataset")
    buckets: dict[str, list[int]] = {"short": [], "medium": [], "long": []}
    for record_id in dataset.validation_ids:
        if int(dataset.source_indices[record_id].item()) != int(primary_source_index):
            continue
        base = int(dataset.offsets[record_id])
        start, end = map(int, dataset.answer_ranges[record_id].tolist())
        answer_length = max(0, end - start - 1)
        bucket = (
            "short" if answer_length <= 128
            else "medium" if answer_length <= 384
            else "long"
        )
        buckets[bucket].append(record_id)
    if not any(buckets.values()):
        raise RuntimeError(
            f"No held-out DialogSum validation records for source index {primary_source_index}"
        )

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    shuffled: dict[str, list[int]] = {}
    for key in ("short", "medium", "long"):
        values = buckets[key]
        order = torch.randperm(len(values), generator=generator).tolist() if values else []
        shuffled[key] = [values[index] for index in order]

    selected: list[int] = []
    cursors = {key: 0 for key in shuffled}
    keys = ("short", "medium", "long")
    while len(selected) < min(int(count), sum(map(len, shuffled.values()))):
        progressed = False
        for key in keys:
            cursor = cursors[key]
            if cursor >= len(shuffled[key]):
                continue
            selected.append(shuffled[key][cursor])
            cursors[key] = cursor + 1
            progressed = True
            if len(selected) >= count:
                break
        if not progressed:
            break
    return selected


def evaluate_free_generation(
    model: Any,
    dataset: Any,
    record_ids: list[int],
    *,
    sequence_bytes: int,
    device: torch.device,
    amp_enabled: bool,
    max_new_bytes: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> dict[str, Any]:
    examples: list[dict[str, Any]] = []
    rouge_values: list[float] = []
    length_ratios: list[float] = []
    eos_count = 0

    for index, record_id in enumerate(record_ids):
        prompt_start = int(dataset.offsets[record_id])
        answer_start = int(dataset.answer_ranges[record_id, 0])
        prompt_ids = [
            int(value)
            for value in dataset.tokens[prompt_start : prompt_start + answer_start].tolist()
        ]
        reference_ids, reference_text = _answer_text(dataset, record_id)
        generation_limit = min(
            int(max_new_bytes),
            max(64, len(reference_ids) + 64),
        )
        result = generate_answer_bytes(
            model,
            prompt_ids,
            max_new_bytes=generation_limit,
            sequence_bytes=sequence_bytes,
            device=device,
            temperature=temperature,
            top_k=top_k,
            seed=int(seed) + index * 7919,
            amp_enabled=amp_enabled,
        )
        generated_text = bytes(result.token_ids).decode("utf-8", errors="strict")
        score = rouge_l_f1(reference_text, generated_text)
        ratio = len(result.token_ids) / max(1, len(reference_ids))
        rouge_values.append(score)
        length_ratios.append(ratio)
        eos_count += int(result.stopped_on_eos)
        examples.append(
            {
                "record_id": int(record_id),
                "reference_bytes": len(reference_ids),
                "generated_bytes": len(result.token_ids),
                "stopped_on_eos": bool(result.stopped_on_eos),
                "utf8_complete": bool(result.utf8_complete),
                "rouge_l_f1": score,
                "length_ratio": ratio,
                "reference": reference_text,
                "generated": generated_text,
            }
        )

    if not examples:
        raise RuntimeError("Free-generation evaluation received an empty fixed sample")
    return {
        "metric": "word-level ROUGE-L F1",
        "examples": len(examples),
        "mean_rouge_l_f1": sum(rouge_values) / len(rouge_values),
        "mean_length_ratio": sum(length_ratios) / len(length_ratios),
        "eos_rate": eos_count / len(examples),
        "records": examples,
    }


def _find_primary_source(dataset: Any, training_config: dict[str, Any]) -> int:
    mix = training_config.get("dataset_mix_policy")
    if isinstance(mix, dict) and "primary_source_index" in mix:
        index = int(mix["primary_source_index"])
    else:
        manifest = dataset.metadata.get("source_manifest")
        if not isinstance(manifest, list) or not manifest:
            raise RuntimeError("Dataset has no source manifest for safe DialogSum selection")
        matches = [
            position
            for position, item in enumerate(manifest)
            if "dialogsum" in str(item.get("source_id", "")).casefold()
        ]
        index = matches[-1] if matches else len(manifest) - 1
    if dataset.source_indices is None:
        raise RuntimeError("Dataset lacks record source indices")
    if index < 0 or index >= int(dataset.metadata.get("source_count", index + 1)):
        raise RuntimeError(f"Invalid primary source index {index}")
    return index


def _validation_regressions(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_mean_regression: float,
    max_stratum_regression: float,
) -> dict[str, Any]:
    baseline_mean = float(baseline["mean_loss"])
    candidate_mean = float(candidate["mean_loss"])
    mean_delta = candidate_mean - baseline_mean
    baseline_strata = baseline.get("strata", {})
    candidate_strata = candidate.get("strata", {})
    stratum_deltas: dict[str, float] = {}
    missing: list[str] = []
    for key, raw_value in baseline_strata.items():
        if key not in candidate_strata:
            missing.append(str(key))
            continue
        stratum_deltas[str(key)] = float(candidate_strata[key]) - float(raw_value)
    return {
        "mean_baseline": baseline_mean,
        "mean_candidate": candidate_mean,
        "mean_delta": mean_delta,
        "mean_non_regression_pass": mean_delta <= float(max_mean_regression),
        "max_mean_regression": float(max_mean_regression),
        "stratum_deltas": stratum_deltas,
        "missing_strata": missing,
        "stratum_non_regression_pass": (
            not missing
            and all(value <= float(max_stratum_regression) for value in stratum_deltas.values())
        ),
        "max_stratum_regression": float(max_stratum_regression),
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    if args.batch_size < 0:
        raise ValueError("--batch-size cannot be negative")
    if not 0.0 <= args.self_conditioning_start_probability <= 1.0:
        raise ValueError("self-conditioning start probability must be in [0, 1]")
    if not 0.0 <= args.self_conditioning_end_probability <= 1.0:
        raise ValueError("self-conditioning end probability must be in [0, 1]")
    if args.max_prefix_bytes < 1:
        raise ValueError("--max-prefix-bytes must be positive")
    if (
        not math.isfinite(args.learning_rate)
        or not math.isfinite(args.max_grad_norm)
        or not math.isfinite(args.temperature)
        or not math.isfinite(args.min_generation_improvement)
        or not math.isfinite(args.max_validation_regression)
    ):
        raise ValueError("Learning-rate, generation and validation thresholds must be finite")
    if args.generation_eval_examples < 3:
        raise ValueError("--generation-eval-examples must be at least 3")
    if args.generation_max_new_bytes < 1 or args.top_k < 0 or args.temperature < 0:
        raise ValueError("Generation byte limit, top-k and temperature are invalid")

    started = time.perf_counter()
    torch.set_num_threads(
        max(1, int(args.cpu_threads or os.cpu_count() or 1))
    )
    device = choose_device(args.device)
    model_store = RFS2HelStore(args.model_store_dir, MODEL_FAMILY_ID)
    parent_revision = model_store.latest_revision()
    resolved_revision = resolve_model_revision(args.model_store_dir, "latest")
    if resolved_revision != parent_revision:
        raise RuntimeError("The quality-approved latest revision changed during startup")
    parent_metadata = model_store.load_family_graph(parent_revision).metadata
    if parent_metadata.get("model_format") != "HEL-FRACTAL-INSTRUCT-CAUSAL-v1":
        raise RuntimeError("Latest RFS2 revision is not a supported HEL Fractal Instruct checkpoint")

    training_config = dict(parent_metadata.get("training_config", {}))
    dataset_revision = str(parent_metadata.get("dataset_revision", ""))
    dataset_sha256 = str(parent_metadata.get("dataset_sha256", ""))
    if not dataset_revision or not dataset_sha256:
        raise RuntimeError("Parent model checkpoint has no immutable dataset identity")
    dataset = load_instruction_dataset(args.data_store_dir, dataset_revision)
    if str(dataset.metadata.get("source_sha256", "")) != dataset_sha256:
        raise RuntimeError("Loaded dataset SHA-256 does not match the parent model checkpoint")

    sequence_bytes = int(training_config.get("sequence_bytes", 384))
    if sequence_bytes < 4:
        raise RuntimeError("Parent checkpoint contains an invalid sequence_bytes")
    amp_enabled = bool(training_config.get("amp", False))
    batch_size = int(args.batch_size or training_config.get("batch_size", 1))
    if batch_size < 1:
        raise RuntimeError("Could not resolve a positive batch size")
    primary_source_index = _find_primary_source(dataset, training_config)
    all_train_windows = build_target_windows(
        dataset, dataset.train_ids, sequence_bytes
    )
    train_windows, curriculum = restore_saved_training_curriculum(
        all_train_windows,
        dataset,
        training_config.get("dataset_mix_policy"),
        sequence_bytes=sequence_bytes,
        seed=(
            int(training_config.get("data_order_seed", 20261228 + 1_000_003))
            - 1_000_003
            + 2_000_003
        ),
    )
    del all_train_windows
    if not train_windows:
        raise RuntimeError("The saved RFS2 training curriculum is empty")

    validation_windows = build_target_windows(
        dataset, dataset.validation_ids, sequence_bytes
    )
    parent_validation = parent_metadata.get("validation_report", {})
    if not (
        isinstance(parent_validation, dict)
        and bool(parent_validation.get("full_split", False))
        and math.isfinite(float(parent_validation.get("mean_loss", float("nan"))))
        and all(
            math.isfinite(float(value))
            for value in parent_validation.get("strata", {}).values()
        )
    ):
        raise RuntimeError(
            "Latest checkpoint lacks a complete validation baseline; run the normal "
            "HEL trainer's full-validation resume gate before this experiment"
        )

    model, loaded_metadata = load_model_from_rfs2(
        args.model_store_dir, parent_revision, device
    )
    if int(loaded_metadata.get("global_step", -1)) != int(parent_metadata.get("global_step", -2)):
        raise RuntimeError("Loaded model metadata changed during startup")
    weight_decay = float(load_config(args.config).get("training", {}).get("weight_decay", 0.01))
    base_learning_rate = float(args.learning_rate)
    optimizer = make_adamw(
        model.parameters(),
        learning_rate=base_learning_rate,
        weight_decay=weight_decay,
        device=device,
    )
    restored_optimizer_tensors = restore_optimizer_state(
        args.model_store_dir,
        parent_revision,
        model,
        optimizer,
        int(parent_metadata.get("global_step", 0)),
    )
    if restored_optimizer_tensors < 1:
        raise RuntimeError(
            "Parent RFS2 revision contains no restorable AdamW moments; refusing to "
            "silently start a new optimizer lineage"
        )
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    saved_scaler = training_config.get("grad_scaler_state")
    if isinstance(saved_scaler, dict) and saved_scaler:
        scaler.load_state_dict(saved_scaler)

    # Continue the exact checkpoint RNG stream after model construction/loading.
    # Rollout sampling remains locally seeded, while dropout and batch sampling
    # now continue from the parent's durable RFS2 state.
    sampler = torch.Generator(device="cpu")
    restore_rng_state(
        args.model_store_dir,
        parent_revision,
        device,
        sampler,
    )

    validation_sample = _dialogsum_validation_sample(
        dataset,
        primary_source_index=primary_source_index,
        count=args.generation_eval_examples,
        seed=args.seed + 41,
    )
    baseline_generation = evaluate_free_generation(
        model,
        dataset,
        validation_sample,
        sequence_bytes=sequence_bytes,
        device=device,
        amp_enabled=amp_enabled,
        max_new_bytes=args.generation_max_new_bytes,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed + 101,
    )
    baseline_validation = dict(parent_validation)

    report: dict[str, Any] = {
        "policy": _POLICY,
        "status": "running",
        "parent_revision": parent_revision,
        "parent_global_step": int(parent_metadata.get("global_step", 0)),
        "dataset_revision": dataset_revision,
        "dataset_sha256": dataset_sha256,
        "sequence_bytes": sequence_bytes,
        "target_stride_bytes": sequence_bytes - max(1, sequence_bytes // 2),
        "attention_mode": parent_metadata.get("model_config", {}).get("attention_mode"),
        "active_blocks": parent_metadata.get("active_blocks"),
        "parameters": parent_metadata.get("parameter_count"),
        "amp_enabled_from_checkpoint": amp_enabled,
        "device": device.type,
        "batch_size": batch_size,
        "steps": args.steps,
        "learning_rate": base_learning_rate,
        "weight_decay": weight_decay,
        "restored_optimizer_tensors": restored_optimizer_tensors,
        "curriculum": curriculum,
        "primary_source_index": primary_source_index,
        "self_conditioning_start_probability": args.self_conditioning_start_probability,
        "self_conditioning_end_probability": args.self_conditioning_end_probability,
        "max_prefix_bytes": args.max_prefix_bytes,
        "generation_sample_record_ids": validation_sample,
        "baseline_full_validation": baseline_validation,
        "baseline_free_generation": baseline_generation,
        "training": {
            "rollout_attempts": 0,
            "rollout_used": 0,
            "rollout_generated_bytes": 0,
            "partial_utf8_boundaries": 0,
            "skip_reasons": {},
            "loss_first": None,
            "loss_last": None,
        },
    }

    print(
        f"[SELF-CONDITION BASELINE] parent={parent_revision} "
        f"val={float(baseline_validation['mean_loss']):.5f} "
        f"dialogsum_rougeL={baseline_generation['mean_rouge_l_f1']:.5f} "
        f"sample={len(validation_sample)}",
        flush=True,
    )

    order = torch.randperm(len(train_windows), generator=sampler)
    cursor = 0
    stride = sequence_bytes - max(1, sequence_bytes // 2)
    if args.max_prefix_bytes < stride:
        raise ValueError("--max-prefix-bytes must allow at least one full target stride")
    max_stratum_regression = float(
        args.max_stratum_regression
        if args.max_stratum_regression is not None
        else training_config.get("max_stratum_regression", 0.04)
    )
    if not math.isfinite(max_stratum_regression) or max_stratum_regression < 0:
        raise ValueError("Maximum stratum regression must be finite and non-negative")
    model.train()
    train_started = time.perf_counter()
    for local_step in range(1, args.steps + 1):
        batch_refs: list[tuple[int, int, int]] = []
        while len(batch_refs) < batch_size:
            if cursor >= len(order):
                order = torch.randperm(len(train_windows), generator=sampler)
                cursor = 0
            take = min(batch_size - len(batch_refs), len(order) - cursor)
            if take <= 0:
                raise RuntimeError("Self-conditioning sampler made no progress")
            batch_refs.extend(
                train_windows[index]
                for index in order[cursor : cursor + take].tolist()
            )
            cursor += take

        inputs, targets = make_batch(
            dataset,
            batch_refs,
            sequence_bytes,
            sampler,
            device,
        )
        progress = (local_step - 1) / max(1, args.steps - 1)
        rollout_probability = (
            args.self_conditioning_start_probability
            + (args.self_conditioning_end_probability - args.self_conditioning_start_probability)
            * progress
        )
        eligible_rows: list[int] = []
        for row, window in enumerate(batch_refs):
            record_id, target_start, _target_end = map(int, window)
            if int(dataset.source_indices[record_id].item()) != primary_source_index:
                continue
            answer_start = int(dataset.answer_ranges[record_id, 0])
            prefix_length = target_start - answer_start
            if (
                0 < prefix_length <= args.max_prefix_bytes
                and prefix_length % stride == 0
            ):
                eligible_rows.append(row)

        if (
            eligible_rows
            and float(torch.rand((), generator=sampler).item()) < rollout_probability
        ):
            row = eligible_rows[
                int(torch.randint(len(eligible_rows), (1,), generator=sampler).item())
            ]
            window = batch_refs[row]
            report["training"]["rollout_attempts"] += 1
            rollout_seed = int(
                torch.randint(0, 2**31 - 1, (1,), generator=sampler).item()
            )
            context, rollout_report = build_self_conditioned_context(
                model,
                dataset,
                window,
                sequence_bytes=sequence_bytes,
                device=device,
                max_prefix_bytes=args.max_prefix_bytes,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=rollout_seed,
                amp_enabled=amp_enabled,
            )
            reason = str(rollout_report.get("reason", "unknown"))
            if context is None:
                skips = report["training"]["skip_reasons"]
                skips[reason] = int(skips.get(reason, 0)) + 1
            else:
                record_id, target_start, target_end = map(int, window)
                base = int(dataset.offsets[record_id])
                answer_start = int(dataset.answer_ranges[record_id, 0])
                prompt_ids = [
                    int(value)
                    for value in dataset.tokens[base : base + answer_start].tolist()
                ]
                gold_history = [
                    int(value)
                    for value in dataset.tokens[
                        base + answer_start : base + target_start
                    ].tolist()
                ]
                expected_context = build_training_aligned_context(
                    prompt_ids,
                    gold_history,
                    sequence_bytes,
                    target_length=target_end - target_start,
                )
                if len(context) != len(expected_context):
                    raise RuntimeError(
                        "Self-conditioned context length differs from the trainer's "
                        "gold-history context; refusing to misalign target positions"
                    )
                context_tensor = torch.tensor(
                    context,
                    dtype=torch.long,
                    device=device,
                )
                inputs[row, : len(context)].copy_(context_tensor)
                report["training"]["rollout_used"] += 1
                report["training"]["rollout_generated_bytes"] += int(
                    rollout_report.get("generated_bytes", 0)
                )
                report["training"]["partial_utf8_boundaries"] += int(
                    bool(rollout_report.get("partial_utf8_boundary_accepted", False))
                )

        current_lr = base_learning_rate
        warmup = min(1.0, local_step / max(1, args.warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * (local_step - 1) / max(1, args.steps)))
        current_lr *= warmup * max(0.10, cosine)
        for group in optimizer.param_groups:
            group["lr"] = current_lr * float(group.get("lr_multiplier", 1.0))

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=amp_enabled,
        ):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError(
                f"Non-finite self-conditioning loss at local step {local_step}; "
                "candidate was not committed"
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            args.max_grad_norm,
        )
        if not bool(torch.isfinite(grad_norm).item()):
            raise RuntimeError(
                f"Non-finite gradient norm at local step {local_step}; "
                "candidate was not committed"
            )
        scaler.step(optimizer)
        scaler.update()

        loss_value = float(loss.detach().item())
        if report["training"]["loss_first"] is None:
            report["training"]["loss_first"] = loss_value
        report["training"]["loss_last"] = loss_value
        if local_step == 1 or local_step % args.log_every == 0 or local_step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = max(0.001, time.perf_counter() - train_started)
            print(
                f"[SELF-CONDITION TRAIN] step={local_step}/{args.steps} "
                f"loss={loss_value:.5f} lr={current_lr:.7g} "
                f"rollouts={report['training']['rollout_used']}/"
                f"{report['training']['rollout_attempts']} "
                f"rollout_bytes={report['training']['rollout_generated_bytes']} "
                f"steps_per_sec={local_step / elapsed:.3f}",
                flush=True,
            )

    final_validation, _scored = evaluate(
        model,
        dataset,
        validation_windows,
        batch_size=batch_size,
        sequence_bytes=sequence_bytes,
        device=device,
        sample_limit=0,
        seed=args.seed + 211,
        amp=amp_enabled,
    )
    if not bool(final_validation.get("full_split", False)):
        raise RuntimeError("Self-conditioning candidate validation did not cover the full held-out split")
    if (
        not math.isfinite(float(final_validation.get("mean_loss", float("nan"))))
        or not all(
            math.isfinite(float(value))
            for value in final_validation.get("strata", {}).values()
        )
    ):
        raise RuntimeError("Self-conditioning candidate produced non-finite held-out validation")
    candidate_generation = evaluate_free_generation(
        model,
        dataset,
        validation_sample,
        sequence_bytes=sequence_bytes,
        device=device,
        amp_enabled=amp_enabled,
        max_new_bytes=args.generation_max_new_bytes,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed + 101,
    )
    validation_gates = _validation_regressions(
        baseline_validation,
        final_validation,
        max_mean_regression=args.max_validation_regression,
        max_stratum_regression=max_stratum_regression,
    )
    generation_delta = (
        candidate_generation["mean_rouge_l_f1"]
        - baseline_generation["mean_rouge_l_f1"]
    )
    generation_gate = generation_delta >= args.min_generation_improvement
    rollout_count_gate = (
        int(report["training"]["rollout_used"]) >= args.minimum_used_rollouts
    )
    acceptance_gates = {
        "full_held_out_validation": bool(final_validation.get("full_split", False)),
        "global_validation_non_regression": bool(validation_gates["mean_non_regression_pass"]),
        "all_validation_strata_non_regression": bool(
            validation_gates["stratum_non_regression_pass"]
        ),
        "free_generation_improved": bool(generation_gate),
        "minimum_self_conditioned_rollouts": bool(rollout_count_gate),
    }
    accepted = all(acceptance_gates.values())
    rejection_reasons = [
        key for key, passed in acceptance_gates.items() if not passed
    ]

    current_best_revision = parent_metadata.get("best_revision")
    current_best_loss = float(
        parent_metadata.get("best_validation_loss")
        if parent_metadata.get("best_validation_loss") is not None
        else float("inf")
    )
    global_step = int(parent_metadata.get("global_step", 0))
    next_step = global_step + args.steps
    next_training_config = copy.deepcopy(training_config)
    history = list(next_training_config.get("self_conditioning_history", []))
    run_record = {
        "policy": _POLICY,
        "parent_revision": parent_revision,
        "accepted": accepted,
        "steps": args.steps,
        "batch_size": batch_size,
        "learning_rate": base_learning_rate,
        "weight_decay": weight_decay,
        "rollout_probability_start": args.self_conditioning_start_probability,
        "rollout_probability_end": args.self_conditioning_end_probability,
        "max_prefix_bytes": args.max_prefix_bytes,
        "rollout_report": report["training"],
        "baseline_dialogsum_rouge_l_f1": baseline_generation["mean_rouge_l_f1"],
        "candidate_dialogsum_rouge_l_f1": candidate_generation["mean_rouge_l_f1"],
        "generation_delta": generation_delta,
        "validation_gates": validation_gates,
        "acceptance_gates": acceptance_gates,
        "rejection_reasons": rejection_reasons,
    }
    history.append(run_record)
    next_training_config["self_conditioning_history"] = history[-16:]
    next_training_config["grad_scaler_state"] = scaler.state_dict()
    next_training_config["self_conditioning_policy"] = _POLICY
    next_training_config["self_conditioning_last_learning_rate"] = base_learning_rate
    if accepted:
        next_training_config["grad_scaler_state"] = scaler.state_dict()
        next_training_config["learning_rate"] = base_learning_rate
    else:
        # A rejected candidate keeps the parent's optimizer and scaler lineage.
        next_training_config["grad_scaler_state"] = training_config.get(
            "grad_scaler_state", {}
        )

    next_progress = copy.deepcopy(parent_metadata.get("training_progress", {}))
    next_progress["self_conditioning_last_run"] = {
        "policy": _POLICY,
        "accepted": accepted,
        "steps": args.steps,
        "parent_revision": parent_revision,
    }

    if model_store.latest_revision() != parent_revision:
        raise RuntimeError(
            "The RFS2 latest revision changed during this candidate run; "
            "no candidate was committed to avoid overwriting a concurrent lineage update"
        )

    commit_sampler = sampler
    if not accepted:
        # A rejected candidate is a true rollback: restore the parent's global
        # CPU/CUDA RNG and sampler state before writing the metadata-only revision.
        commit_sampler = torch.Generator(device="cpu")
        restore_rng_state(
            args.model_store_dir,
            parent_revision,
            device,
            commit_sampler,
        )

    reported_best_revision = current_best_revision
    if accepted:
        final_best_revision = current_best_revision
        final_best_loss = current_best_loss
        if (
            bool(final_validation.get("full_split", False))
            and float(final_validation["mean_loss"]) < current_best_loss
        ):
            final_best_revision = "__CURRENT__"
            final_best_loss = float(final_validation["mean_loss"])
        revision, _commit_result = commit_model_revision(
            args.model_store_dir,
            model,
            optimizer,
            global_step=next_step,
            parent_revision=parent_revision,
            best_revision=final_best_revision,
            best_validation_loss=final_best_loss,
            validation_report=final_validation,
            dataset_revision=dataset_revision,
            dataset_sha256=dataset_sha256,
            training_config=next_training_config,
            growth_history=list(parent_metadata.get("growth_history", [])),
            training_progress=next_progress,
            status=str(parent_metadata.get("training_status", "self-conditioning-accepted")),
            changed_parameter_names=None,
            sampler=commit_sampler,
            device=device,
        )
        checkpoint_validation = final_validation
        checkpoint_step = next_step
        reported_best_revision = (
            revision if final_best_revision == "__CURRENT__" else final_best_revision
        )
        report["status"] = "accepted"
    else:
        # Candidate tensors and its optimizer updates are deliberately discarded.
        # This metadata-only RFS2 revision inherits the exact parent weights/moments.
        revision, _commit_result = commit_model_revision(
            args.model_store_dir,
            model,
            None,
            global_step=global_step,
            parent_revision=parent_revision,
            best_revision=current_best_revision,
            best_validation_loss=current_best_loss,
            validation_report=baseline_validation,
            dataset_revision=dataset_revision,
            dataset_sha256=dataset_sha256,
            training_config=next_training_config,
            growth_history=list(parent_metadata.get("growth_history", [])),
            training_progress=next_progress,
            status=str(parent_metadata.get("training_status", "self-conditioning-rejected")),
            changed_parameter_names=set(),
            sampler=commit_sampler,
            device=device,
        )
        checkpoint_validation = baseline_validation
        checkpoint_step = global_step
        report["status"] = "rejected-weights-unchanged"

    report.update(
        {
            "candidate_full_validation": final_validation,
            "candidate_free_generation": candidate_generation,
            "validation_gates": validation_gates,
            "generation_delta_rouge_l_f1": generation_delta,
            "minimum_generation_improvement": args.min_generation_improvement,
            "acceptance_gates": acceptance_gates,
            "rejection_reasons": rejection_reasons,
            "accepted": accepted,
            "result_revision": revision,
            "result_global_step": checkpoint_step,
            "result_best_revision": reported_best_revision,
            "result_validation_report": checkpoint_validation,
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    output = Path(args.output) if args.output else (
        Path("reports")
        / f"hel_self_conditioning_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    _write_report(output, report)
    print(
        f"[SELF-CONDITION {'ACCEPTED' if accepted else 'REJECTED'}] "
        f"revision={revision} global_step={checkpoint_step} "
        f"ROUGE-L={baseline_generation['mean_rouge_l_f1']:.5f}"
        f"->{candidate_generation['mean_rouge_l_f1']:.5f} "
        f"delta={generation_delta:+.5f} "
        f"validation={baseline_validation['mean_loss']:.5f}"
        f"->{final_validation['mean_loss']:.5f}",
        flush=True,
    )
    print(f"[SELF-CONDITION REPORT] {output.resolve()}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Transactional HEL self-conditioned continuation. Uses the latest "
            "RFS2 checkpoint, preserves the byte/fractal/FPM architecture, and "
            "publishes weights only after held-out generation and validation gates."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-store-dir", type=Path, default=DEFAULT_DATA_STORE)
    parser.add_argument("--model-store-dir", type=Path, default=DEFAULT_MODEL_STORE)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--self-conditioning-start-probability", type=float, default=0.10)
    parser.add_argument("--self-conditioning-end-probability", type=float, default=0.35)
    parser.add_argument("--max-prefix-bytes", type=int, default=384)
    parser.add_argument("--generation-eval-examples", type=int, default=24)
    parser.add_argument("--generation-max-new-bytes", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--min-generation-improvement", type=float, default=0.005)
    parser.add_argument("--minimum-used-rollouts", type=int, default=8)
    parser.add_argument("--max-validation-regression", type=float, default=0.005)
    parser.add_argument("--max-stratum-regression", type=float)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()
    if args.warmup_steps < 0 or args.log_every < 1:
        raise ValueError("Warmup must be non-negative and log interval positive")
    if args.learning_rate <= 0 or args.max_grad_norm <= 0:
        raise ValueError("Learning rate and gradient norm must be positive")
    if (
        args.min_generation_improvement < 0
        or args.max_validation_regression < 0
        or args.minimum_used_rollouts < 1
    ):
        raise ValueError("Acceptance thresholds and minimum rollout count are invalid")
    run(args)


if __name__ == "__main__":
    main()
