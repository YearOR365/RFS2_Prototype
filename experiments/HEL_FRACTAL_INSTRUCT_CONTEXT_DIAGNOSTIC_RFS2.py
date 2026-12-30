from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hel.fractal_instruct import BOS_ID, EOS_ID, PAD_ID
from hel.fractal_context import build_training_aligned_context
from hel.fractal_instruct_storage import (
    DATA_FAMILY_ID,
    DEFAULT_DATA_STORE,
    DEFAULT_MODEL_STORE,
    MODEL_FAMILY_ID,
    load_instruction_dataset,
    load_model_from_rfs2,
)
from rfs2.hel_native_store import RFS2HelStore
from experiments.HEL_FRACTAL_INSTRUCT_GENERATE_RFS2 import (
    UTF8Constraint,
    sample_token,
)
from experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 import (
    _anchored_target_positions,
    make_batch,
)


def _decode(values: list[int]) -> str:
    data = bytearray()
    for value in values:
        value = int(value)
        if value == EOS_ID:
            break
        if 0 <= value <= 255:
            data.append(value)
    return data.decode("utf-8", errors="replace")


def _choose_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access it")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _model_hashes(store: RFS2HelStore, revision: str) -> dict[str, str | None]:
    return {
        str(item["name"]): item.get("sha256")
        for item in store.list_tensors(revision)
        if str(item["name"]).startswith("model.")
    }


def _revision_by_prefix(chain: list[str], prefix: str) -> str | None:
    return next((value for value in chain if value.startswith(prefix)), None)


def _dialogsum_examples(dataset: Any, count: int) -> list[dict[str, Any]]:
    if dataset.source_indices is None:
        raise RuntimeError("Dataset has no source provenance; cannot isolate DialogSum")
    candidates: list[dict[str, Any]] = []
    for record_id in dataset.validation_ids:
        if int(dataset.source_indices[record_id].item()) != 2:
            continue
        base = int(dataset.offsets[record_id])
        answer_start = int(dataset.answer_ranges[record_id, 0])
        answer_end = int(dataset.answer_ranges[record_id, 1])
        prompt = [int(x) for x in dataset.tokens[base + 1 : base + answer_start].tolist()]
        answer = [int(x) for x in dataset.tokens[base + answer_start : base + answer_end].tolist()]
        if not prompt or not answer:
            continue
        candidates.append({
            "record_id": int(record_id),
            "prompt_ids": [BOS_ID, *prompt],
            "answer_ids": answer,
            "prompt_bytes": len(prompt),
            "answer_bytes": len(answer),
            "prompt_text": bytes(prompt).decode("utf-8", errors="replace"),
            "reference_text": _decode(answer),
            "answer_start": answer_start,
        })
    if not candidates:
        raise RuntimeError("No DialogSum validation records found in source index 2")
    # Prefer records with a complete first 192-byte answer window, so the
    # segmented-generation comparison corresponds to the training stride.
    complete_first_windows = [
        item for item in candidates if item["answer_bytes"] >= 192
    ]
    selection_pool = (
        complete_first_windows
        if len(complete_first_windows) >= min(count, 3)
        else candidates
    )
    selection_pool.sort(key=lambda item: (item["prompt_bytes"], item["record_id"]))
    wanted = [
        selection_pool[0],
        selection_pool[len(selection_pool) // 2],
        selection_pool[-1],
    ]
    chosen: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in wanted:
        if item["record_id"] not in seen:
            chosen.append(item)
            seen.add(item["record_id"])
    if count < len(chosen):
        chosen = chosen[:count]
    return chosen


def _context_from_training_window(
    dataset: Any,
    example: dict[str, Any],
    sequence_bytes: int,
    target_length: int,
) -> list[int]:
    record_id = int(example["record_id"])
    base = int(dataset.offsets[record_id])
    target_start = int(dataset.answer_ranges[record_id, 0])
    target_end = target_start + int(target_length)
    positions = _anchored_target_positions(
        dataset,
        record_id,
        target_start,
        target_end,
        sequence_bytes,
    )
    context_positions = positions[:-target_length]
    context = [
        PAD_ID if position < 0 else int(dataset.tokens[position].item())
        for position in context_positions
    ]
    if not context or context[0] != BOS_ID:
        raise RuntimeError(
            f"Training-style context for record {record_id} does not begin with BOS"
        )
    return context


def _training_context_from_stream(
    prompt_ids: list[int],
    generated: list[int],
    sequence_bytes: int,
    target_length: int,
) -> list[int]:
    """Use the shared implementation of the trainer's prompt/history layout."""
    return build_training_aligned_context(
        prompt_ids,
        generated,
        sequence_bytes,
        target_length=target_length,
    )


def _validate_training_window_alignment(
    dataset: Any,
    example: dict[str, Any],
    sequence_bytes: int,
    max_windows: int = 3,
) -> dict[str, Any]:
    """Compare shared inference contexts/tensors with the actual trainer batch builder."""
    record_id = int(example["record_id"])
    base = int(dataset.offsets[record_id])
    answer_start = int(dataset.answer_ranges[record_id, 0])
    answer_end = int(dataset.answer_ranges[record_id, 1])
    prompt_ids = [
        int(value)
        for value in dataset.tokens[base : base + answer_start].tolist()
    ]
    stride = sequence_bytes - max(1, sequence_bytes // 2)
    checks: list[dict[str, Any]] = []
    cpu_rng = torch.Generator(device="cpu").manual_seed(9000 + record_id)

    for target_start in range(answer_start, answer_end, stride):
        if len(checks) >= max_windows:
            break
        target_end = min(answer_end, target_start + stride)
        target_length = target_end - target_start
        positions = _anchored_target_positions(
            dataset, record_id, target_start, target_end, sequence_bytes
        )
        actual_context = [
            PAD_ID if position < 0 else int(dataset.tokens[position].item())
            for position in positions[:-target_length]
        ]
        answer_history = [
            int(value)
            for value in dataset.tokens[base + answer_start : base + target_start].tolist()
        ]
        shared_context = build_training_aligned_context(
            prompt_ids,
            answer_history,
            sequence_bytes,
            target_length=target_length,
        )
        context_equal = actual_context == shared_context
        if not context_equal:
            raise AssertionError(
                f"Training/generation context mismatch for record={record_id}, "
                f"window=[{target_start},{target_end})"
            )

        target = [
            int(value)
            for value in dataset.tokens[base + target_start : base + target_end].tolist()
        ]
        inputs, targets = make_batch(
            dataset,
            [(record_id, target_start, target_end)],
            sequence_bytes,
            cpu_rng,
            torch.device("cpu"),
        )
        expected_inputs = (shared_context + target)[:sequence_bytes]
        expected_inputs.extend([PAD_ID] * (sequence_bytes - len(expected_inputs)))
        input_equal = torch.equal(
            inputs[0].cpu(),
            torch.tensor(expected_inputs, dtype=torch.long),
        )

        target_offset = len(shared_context) - 1
        observed_positions = torch.nonzero(
            targets[0] != -100, as_tuple=False
        ).reshape(-1).tolist()
        expected_positions = list(
            range(target_offset, target_offset + target_length)
        )
        target_mask_equal = (
            observed_positions == expected_positions
            and targets[0, target_offset : target_offset + target_length].tolist() == target
        )
        if not input_equal or not target_mask_equal:
            raise AssertionError(
                f"Training tensor alignment failed for record={record_id}, "
                f"window=[{target_start},{target_end}): "
                f"input_equal={input_equal}, target_mask_equal={target_mask_equal}"
            )

        checks.append({
            "target_start": target_start,
            "target_end": target_end,
            "target_bytes": target_length,
            "context_positions": len(shared_context),
            "context_byte_for_byte_equal": context_equal,
            "input_tensor_equal_to_make_batch": input_equal,
            "target_mask_exact": target_mask_equal,
            "pad_positions": [
                index for index, value in enumerate(shared_context) if value == PAD_ID
            ],
        })

    if not checks:
        raise RuntimeError(f"No training windows were checked for record {record_id}")
    return {
        "record_id": record_id,
        "windows_checked": len(checks),
        "all_contexts_match_training": all(
            item["context_byte_for_byte_equal"] for item in checks
        ),
        "all_training_inputs_match": all(
            item["input_tensor_equal_to_make_batch"] for item in checks
        ),
        "all_target_masks_exact": all(item["target_mask_exact"] for item in checks),
        "windows": checks,
    }

def _context_views(
    dataset: Any,
    example: dict[str, Any],
    sequence_bytes: int,
    target_length: int,
) -> dict[str, list[int]]:
    prompt = list(example["prompt_ids"])
    budget = sequence_bytes - target_length + 1
    return {
        "full_prompt": prompt,
        "prefix_budget": prompt[:budget],
        "tail_budget": prompt[-budget:],
        "training_anchored": _context_from_training_window(
            dataset, example, sequence_bytes, target_length
        ),
    }


@torch.inference_mode()
def _teacher_forced_loss(
    model: Any,
    context: list[int],
    target: list[int],
    device: torch.device,
) -> dict[str, Any]:
    if not context or not target:
        raise ValueError("Teacher-forced evaluation needs context and target bytes")
    inputs = context + target[:-1]
    input_ids = torch.tensor([inputs], dtype=torch.long, device=device)
    logits = model(input_ids)
    start = len(context) - 1
    prediction = logits[0, start : start + len(target), :].float()
    if prediction.shape[0] != len(target):
        raise RuntimeError("Teacher-forced prediction/target lengths disagree")
    labels = torch.tensor(target, dtype=torch.long, device=device)
    loss = F.cross_entropy(prediction, labels, reduction="mean")
    first = torch.softmax(prediction[0], dim=-1)
    top_values, top_ids = torch.topk(first, k=5)
    topk_ids = torch.topk(prediction, k=5, dim=-1).indices
    top1_correct = prediction.argmax(dim=-1).eq(labels)
    top5_correct = topk_ids.eq(labels.unsqueeze(1)).any(dim=1)
    segment_accuracy = []
    for segment_start in range(0, len(target), 32):
        segment_end = min(len(target), segment_start + 32)
        segment_accuracy.append({
            "target_byte_range": [segment_start, segment_end],
            "mean_nats_per_byte": float(
                F.cross_entropy(
                    prediction[segment_start:segment_end],
                    labels[segment_start:segment_end],
                    reduction="mean",
                ).item()
            ),
            "top1_accuracy": float(top1_correct[segment_start:segment_end].float().mean().item()),
            "top5_accuracy": float(top5_correct[segment_start:segment_end].float().mean().item()),
        })
    return {
        "context_positions": len(context),
        "model_input_positions": len(inputs),
        "target_bytes": len(target),
        "mean_nats_per_byte": float(loss.item()),
        "top1_byte_accuracy": float(top1_correct.float().mean().item()),
        "top5_byte_accuracy": float(top5_correct.float().mean().item()),
        "accuracy_by_target_segment": segment_accuracy,
        "first_byte_eos_probability": float(first[EOS_ID].item()),
        "first_byte_top5": [
            {"id": int(token_id), "probability": float(probability)}
            for token_id, probability in zip(top_ids.tolist(), top_values.tolist())
        ],
    }


@torch.inference_mode()
def _generate(
    model: Any,
    prompt_ids: list[int],
    initial_context: list[int],
    *,
    mode: str,
    sequence_bytes: int,
    max_new_bytes: int,
    seed: int,
    device: torch.device,
    temperature: float,
    top_k: int,
    amp_enabled: bool,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    constraint = UTF8Constraint()
    generated: list[int] = []
    context = list(initial_context)
    cache_budget = 768 * 1024 * 1024
    if device.type == "cuda":
        free_bytes, _total = torch.cuda.mem_get_info(device)
        cache_budget = max(64 * 1024 * 1024, min(cache_budget, int(free_bytes * 0.40)))

    started = time.perf_counter()
    use_amp = device.type == "cuda" and bool(amp_enabled)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
        enabled=use_amp,
    ):
        logits, state = model.prefill(
            torch.tensor([context], dtype=torch.long, device=device),
            cache_budget_bytes=cache_budget,
        )
        stopped_on_eos = False
        resets = 0
        for step in range(max_new_bytes):
            if mode == "anchored_segmented" and step > 0 and step % 192 == 0:
                context = _training_context_from_stream(
                    prompt_ids, generated, sequence_bytes, 192
                )
                logits, state = model.prefill(
                    torch.tensor([context], dtype=torch.long, device=device),
                    cache_budget_bytes=cache_budget,
                )
                resets += 1

            token_id = sample_token(
                logits[0],
                constraint,
                greedy=False,
                temperature=temperature,
                top_k=top_k,
            )
            if token_id == EOS_ID:
                stopped_on_eos = True
                break
            before = len(generated)
            generated.append(token_id)
            constraint.accept(token_id, before)
            logits, state = model.advance(token_id, state)

    if constraint.pending:
        del generated[constraint.pending_start :]
    elapsed = time.perf_counter() - started
    return {
        "mode": mode,
        "generated_bytes": len(generated),
        "stopped_on_eos": stopped_on_eos,
        "utf8_pending_at_stop": int(constraint.pending),
        "context_resets": resets,
        "precision_amp_enabled": use_amp,
        "elapsed_seconds": elapsed,
        "bytes_per_second": len(generated) / max(elapsed, 1e-9),
        "text": _decode(generated),
    }


@torch.inference_mode()
def _parity_check(
    model: Any,
    context: list[int],
    device: torch.device,
    steps: int,
) -> dict[str, Any]:
    sequence = torch.tensor([context], dtype=torch.long, device=device)
    logits, state = model.prefill(sequence)
    reference = model(sequence)[:, -1, :]
    errors = [
        float((logits.float() - reference.float()).abs().max().item())
    ]
    close = [
        bool(torch.allclose(logits.float(), reference.float(), rtol=5e-5, atol=5e-5))
    ]
    constraint = UTF8Constraint()
    checked = 0
    for _ in range(steps):
        token_id = sample_token(
            logits[0], constraint, greedy=True, temperature=0.0, top_k=0
        )
        if token_id == EOS_ID:
            break
        constraint.accept(token_id, checked)
        sequence = torch.cat(
            [sequence, torch.tensor([[token_id]], dtype=torch.long, device=device)],
            dim=1,
        )
        logits, state = model.advance(token_id, state)
        reference = model(sequence)[:, -1, :]
        errors.append(
            float((logits.float() - reference.float()).abs().max().item())
        )
        close.append(
            bool(torch.allclose(logits.float(), reference.float(), rtol=5e-5, atol=5e-5))
        )
        checked += 1
    return {
        "initial_prefill_close": close[0],
        "steps_checked": checked,
        "all_close": all(close),
        "max_abs_logit_error": max(errors) if errors else None,
        "position_max_abs_errors": errors,
        "all_positions": close,
    }


def _safe_call(fn):
    try:
        return fn()
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"error": f"CUDA out of memory: {exc}"}
    except RuntimeError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"error": str(exc)}


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    device = _choose_device(args.device)
    model_store = RFS2HelStore(args.model_store_dir, MODEL_FAMILY_ID)
    latest_revision = model_store.latest_revision()
    chain = model_store.revision_chain(latest_revision)
    latest_metadata = model_store.load_family_graph(latest_revision).metadata
    best_revision = latest_metadata.get("best_revision")
    rev63 = _revision_by_prefix(chain, "model-v000063-")
    rev64 = _revision_by_prefix(chain, "model-v000064-")
    revisions = [
        revision for revision in (rev63, rev64, latest_revision)
        if isinstance(revision, str)
    ]
    revisions = list(dict.fromkeys(revisions))
    if not revisions:
        raise RuntimeError("No model revisions found")

    dataset_revision = str(latest_metadata.get("dataset_revision", ""))
    if not dataset_revision:
        raise RuntimeError("Latest model metadata does not identify its dataset revision")
    dataset = load_instruction_dataset(args.data_store_dir, dataset_revision)

    sequence_bytes = int(
        latest_metadata.get("training_config", {}).get("sequence_bytes", 384)
    )
    if sequence_bytes < 4:
        raise RuntimeError(f"Invalid sequence_bytes in checkpoint metadata: {sequence_bytes}")

    examples = _dialogsum_examples(dataset, args.examples)
    report: dict[str, Any] = {
        "device": {
            "type": device.type,
            "name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "pytorch": torch.__version__,
            "cuda_build": torch.version.cuda,
        },
        "latest_revision": latest_revision,
        "best_revision": best_revision,
        "revision_chain_contains_v063": rev63 is not None,
        "revision_chain_contains_v064": rev64 is not None,
        "dataset_revision": dataset_revision,
        "dataset_records": dataset.record_count,
        "sequence_bytes": sequence_bytes,
        "examples": [],
        "checkpoints": [],
    }

    print("========== HEL CONTEXT / SEQUENCE-LENGTH DIAGNOSTIC ==========")
    print("Latest:", latest_revision, "| best:", best_revision)
    print("Dataset:", dataset_revision, "| records:", dataset.record_count)
    print("Device:", device.type, "| sequence_bytes:", sequence_bytes)
    print("Revisions:", revisions)

    hashes = {revision: _model_hashes(model_store, revision) for revision in revisions}
    hash_comparison = None
    if rev63 and rev64:
        left, right = hashes[rev63], hashes[rev64]
        changed = [
            name for name in sorted(set(left) | set(right))
            if left.get(name) != right.get(name)
        ]
        meta63 = model_store.load_family_graph(rev63).metadata
        meta64 = model_store.load_family_graph(rev64).metadata
        hash_values = list(left.values()) + list(right.values())
        hashes_complete = bool(hash_values) and all(
            isinstance(value, str) and len(value) == 64 for value in hash_values
        )
        hash_comparison = {
            "v063": rev63,
            "v064": rev64,
            "tensor_count_v063": len(left),
            "tensor_count_v064": len(right),
            "hashes_complete": hashes_complete,
            "identical_model_tensors": hashes_complete and not changed,
            "changed_tensor_count": len(changed),
            "changed_tensors": changed[:50],
            "identical_model_config": (
                meta63.get("model_config") == meta64.get("model_config")
            ),
        }
    report["v063_v064_weight_comparison"] = hash_comparison
    if hash_comparison:
        print(
            "v063 vs v064 identical weights:",
            hash_comparison["identical_model_tensors"],
            "| changed tensors:",
            hash_comparison["changed_tensor_count"],
        )

    for item in examples:
        report["examples"].append({
            "record_id": item["record_id"],
            "prompt_bytes": item["prompt_bytes"],
            "answer_bytes": item["answer_bytes"],
            "prompt": item["prompt_text"],
            "reference": item["reference_text"],
        })
        print(
            f"[EXAMPLE] record={item['record_id']} "
            f"prompt_bytes={item['prompt_bytes']} answer_bytes={item['answer_bytes']}"
        )

    # Identical immutable model tensors + config imply identical deterministic inference.
    unique_revisions: list[str] = []
    signatures: dict[str, str] = {}
    for revision in revisions:
        meta = model_store.load_family_graph(revision).metadata
        hash_values = list(hashes[revision].values())
        hashes_are_complete = bool(hash_values) and all(
            isinstance(value, str) and len(value) == 64 for value in hash_values
        )
        signature = (
            json.dumps({
                "hashes": hashes[revision],
                "config": meta.get("model_config"),
            }, sort_keys=True)
            if hashes_are_complete
            else f"unverified-hashes:{revision}"
        )
        if signature not in signatures:
            signatures[signature] = revision
            unique_revisions.append(revision)
        else:
            print(f"[SKIP DUPLICATE WEIGHTS] {revision} == {signatures[signature]}")
    report["unique_inference_revisions"] = unique_revisions

    for revision in unique_revisions:
        metadata = model_store.load_family_graph(revision).metadata
        print(f"\n[LOAD] {revision}")
        model, loaded_metadata = load_model_from_rfs2(
            args.model_store_dir, revision, device
        )
        checkpoint_result: dict[str, Any] = {
            "revision": revision,
            "global_step": loaded_metadata.get("global_step"),
            "parameter_count": loaded_metadata.get("parameter_count"),
            "active_blocks": loaded_metadata.get("active_blocks"),
            "attention_mode": loaded_metadata.get("model_config", {}).get("attention_mode"),
            "training_amp": bool(loaded_metadata.get("training_config", {}).get("amp", False)),
            "model_config": loaded_metadata.get("model_config"),
            "examples": [],
        }

        print(
            f"[ARCHITECTURE] attention_mode={checkpoint_result['attention_mode']} "
            f"blocks={checkpoint_result['active_blocks']} "
            f"parameters={checkpoint_result['parameter_count']} "
            f"training_amp={checkpoint_result['training_amp']}",
            flush=True,
        )

        for example in examples:
            alignment = _validate_training_window_alignment(
                dataset, example, sequence_bytes
            )
            print(
                f"[TRAINING ALIGNMENT] record={example['record_id']} "
                f"windows={alignment['windows_checked']} "
                f"context={alignment['all_contexts_match_training']} "
                f"inputs={alignment['all_training_inputs_match']} "
                f"targets={alignment['all_target_masks_exact']}",
                flush=True,
            )
            target_length = min(192, len(example["answer_ids"]))
            target = example["answer_ids"][:target_length]
            views = _context_views(
                dataset, example, sequence_bytes, target_length
            )
            example_result: dict[str, Any] = {
                "record_id": example["record_id"],
                "target_bytes_scored": target_length,
                "segmented_generation_matches_full_training_stride": target_length == 192,
                "training_window_alignment": alignment,
                "contexts": {},
                "generation": {}
            }

            for view_name, context in views.items():
                print(
                    f"[NLL] {revision} record={example['record_id']} "
                    f"view={view_name} context={len(context)}"
                )
                example_result["contexts"][view_name] = _safe_call(
                    lambda context=context: _teacher_forced_loss(
                        model, context, target, device
                    )
                )

            generation_contexts = {
                "full_onepass": views["full_prompt"],
                "anchored_onepass": _training_context_from_stream(
                    example["prompt_ids"], [], sequence_bytes, target_length
                ),
                "anchored_segmented": _training_context_from_stream(
                    example["prompt_ids"], [], sequence_bytes, target_length
                ),
            }
            for mode, context in generation_contexts.items():
                print(
                    f"[GENERATE] {revision} record={example['record_id']} "
                    f"mode={mode} initial_context={len(context)}",
                    flush=True,
                )
                result = _safe_call(
                    lambda mode=mode, context=context: _generate(
                        model,
                        example["prompt_ids"],
                        context,
                        mode=mode,
                        sequence_bytes=sequence_bytes,
                        max_new_bytes=args.max_new_bytes,
                        seed=args.seed,
                        device=device,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        amp_enabled=checkpoint_result["training_amp"],
                    )
                )
                example_result["generation"][mode] = result
                if isinstance(result, dict) and "text" in result:
                    print("  HEL:", result["text"])

            checkpoint_result["examples"].append(example_result)

        # Extended cached-vs-full parity on the longest DialogSum prompt,
        # tested both with the real full prompt and the exact first-window view.
        longest = max(examples, key=lambda item: item["prompt_bytes"])
        parity_contexts = {
            "full_prompt": longest["prompt_ids"],
            "training_anchored": _training_context_from_stream(
                longest["prompt_ids"], [], sequence_bytes, 192
            ),
        }
        checkpoint_result["extended_parity"] = {}
        for name, context in parity_contexts.items():
            print(f"[PARITY] {revision} {name} context={len(context)}", flush=True)
            parity_result = _safe_call(
                lambda context=context: _parity_check(
                    model, context, device, args.parity_steps
                )
            )
            checkpoint_result["extended_parity"][name] = parity_result
            if isinstance(parity_result, dict) and "all_close" in parity_result:
                print(
                    f"  PARITY RESULT: all_close={parity_result['all_close']} "
                    f"initial={parity_result['initial_prefill_close']} "
                    f"steps={parity_result['steps_checked']} "
                    f"max_abs={parity_result['max_abs_logit_error']:.8g} "
                    f"errors={parity_result['position_max_abs_errors']}",
                    flush=True,
                )
            else:
                print(f"  PARITY ERROR: {parity_result}", flush=True)

        report["checkpoints"].append(checkpoint_result)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report["elapsed_seconds"] = time.perf_counter() - started
    output = Path(args.output) if args.output else (
        Path("reports")
        / f"hel_context_diagnostic_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\nReport: {output.resolve()}")
    print(f"Elapsed: {report['elapsed_seconds']:.1f}s")

    print("\n========== NLL SUMMARY (lower is better) ==========")
    for checkpoint in report["checkpoints"]:
        for item in checkpoint["examples"]:
            values = item["contexts"]
            summary_parts = []
            for name, value in values.items():
                if isinstance(value, dict) and "mean_nats_per_byte" in value:
                    summary_parts.append(
                        f"{name}={value['mean_nats_per_byte']:.4f}"
                        f"/top1={value.get('top1_byte_accuracy', float('nan')):.1%}"
                        f"/top5={value.get('top5_byte_accuracy', float('nan')):.1%}"
                    )
                else:
                    summary_parts.append(f"{name}=ERROR:{value}")
            summary = " ".join(summary_parts)
            segment_details = []
            anchored = values.get("training_anchored")
            if isinstance(anchored, dict):
                for segment in anchored.get("accuracy_by_target_segment", []):
                    start, end = segment["target_byte_range"]
                    segment_details.append(
                        f"{start}-{end}:nll={segment['mean_nats_per_byte']:.3f}"
                        f"/top1={segment['top1_accuracy']:.1%}"
                        f"/top5={segment['top5_accuracy']:.1%}"
                    )
            detail_text = (
                " | anchored_target_segments=[" + ", ".join(segment_details) + "]"
                if segment_details else ""
            )
            print(
                f"{checkpoint['revision']} record={item['record_id']} "
                f"target={item['target_bytes_scored']} | {summary}{detail_text}"
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only HEL diagnostic: checkpoint weight identity, real DialogSum "
            "context views, teacher-forced loss, UTF-8 generation modes, and "
            "extended forward/prefill/advance parity."
        )
    )
    parser.add_argument("--model-store-dir", type=Path, default=DEFAULT_MODEL_STORE)
    parser.add_argument("--data-store-dir", type=Path, default=DEFAULT_DATA_STORE)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--max-new-bytes", type=int, default=256)
    parser.add_argument("--parity-steps", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()
    if not 1 <= args.examples <= 3:
        raise ValueError("--examples must be between 1 and 3")
    if args.max_new_bytes < 1:
        raise ValueError("--max-new-bytes must be positive")
    if args.parity_steps < 0 or args.parity_steps > 128:
        raise ValueError("--parity-steps must be in [0, 128]")
    if args.temperature < 0:
        raise ValueError("--temperature cannot be negative")
    if args.top_k < 0:
        raise ValueError("--top-k cannot be negative")
    run(args)


if __name__ == "__main__":
    main()
