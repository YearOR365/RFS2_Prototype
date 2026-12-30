from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from hel.fractal_instruct import BOS_ID, EOS_ID, PAD_ID
from hel.fractal_instruct_storage import (
    DATA_FAMILY_ID,
    MODEL_FAMILY_ID,
    load_instruction_dataset,
    load_model_from_rfs2,
)
from rfs2.hel_native_store import RFS2HelStore


def _text_from_bytes(values: list[int]) -> str:
    output = bytearray()
    for value in values:
        value = int(value)
        if value == EOS_ID:
            break
        if 0 <= value <= 255:
            output.append(value)
    return output.decode("utf-8", errors="replace")


def _make_prompts(dataset: Any, count: int, max_prompt_bytes: int) -> list[dict[str, Any]]:
    candidates: list[tuple[int, int, list[int], list[int]]] = []
    for record_id in dataset.validation_ids:
        base = int(dataset.offsets[record_id])
        prompt_end = int(dataset.answer_ranges[record_id, 0])
        answer_end = int(dataset.answer_ranges[record_id, 1])
        prompt_bytes = [
            int(value)
            for value in dataset.tokens[base + 1 : base + prompt_end].tolist()
        ]
        reference = [
            int(value)
            for value in dataset.tokens[base + prompt_end : base + answer_end].tolist()
        ]
        if 8 <= len(prompt_bytes) <= max_prompt_bytes and reference:
            candidates.append((len(prompt_bytes), int(record_id), prompt_bytes, reference))

    if not candidates:
        raise RuntimeError(
            f"No validation prompts fit the generation context budget ({max_prompt_bytes} bytes)"
        )

    candidates.sort(key=lambda item: (item[0], item[1]))
    count = min(max(1, count), len(candidates))
    if count == 1:
        indices = [len(candidates) // 2]
    else:
        indices = [
            round(i * (len(candidates) - 1) / (count - 1))
            for i in range(count)
        ]

    chosen = []
    seen = set()
    for index in indices:
        item = candidates[index]
        if item[1] in seen:
            continue
        seen.add(item[1])
        source_index = (
            int(dataset.source_indices[item[1]].item())
            if dataset.source_indices is not None else -1
        )
        chosen.append({
            "record_id": item[1],
            "source_index": source_index,
            "prompt_bytes": item[2],
            "reference_bytes": item[3],
            "prompt": _text_from_bytes(item[2]),
            "reference": _text_from_bytes(item[3]),
        })
    return chosen


def _greedy_token(logits: torch.Tensor) -> int:
    values = logits.float().clone()
    values[:, BOS_ID] = -torch.inf
    values[:, PAD_ID] = -torch.inf
    return int(torch.argmax(values, dim=-1).item())


@torch.inference_mode()
def _generation_parity(
    model: Any,
    prompt_bytes: list[int],
    parity_steps: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    device = model.embedding.weight.device
    sequence = torch.tensor(
        [[BOS_ID] + prompt_bytes], dtype=torch.long, device=device
    )
    cached_logits, state = model.prefill(sequence)
    full_logits = model(sequence)[:, -1, :]

    initial_abs = float((cached_logits.float() - full_logits.float()).abs().max().item())
    initial_close = bool(torch.allclose(
        cached_logits.float(), full_logits.float(), rtol=5e-5, atol=5e-5
    ))

    parity_rows = [{
        "position": int(sequence.shape[1]),
        "max_abs_logit_error": initial_abs,
        "close": initial_close,
    }]

    logits = cached_logits
    parity_ok = initial_close
    for _ in range(max(0, parity_steps)):
        token_id = _greedy_token(logits)
        if token_id == EOS_ID:
            break
        token = torch.tensor([[token_id]], dtype=torch.long, device=device)
        sequence = torch.cat((sequence, token), dim=1)
        logits, state = model.advance(token_id, state)
        reference_logits = model(sequence)[:, -1, :]
        max_abs = float(
            (logits.float() - reference_logits.float()).abs().max().item()
        )
        close = bool(torch.allclose(
            logits.float(), reference_logits.float(), rtol=5e-5, atol=5e-5
        ))
        parity_rows.append({
            "position": int(sequence.shape[1]),
            "max_abs_logit_error": max_abs,
            "close": close,
        })
        parity_ok = parity_ok and close

    # Fresh state for the actual cached autoregressive sample.
    sequence = torch.tensor(
        [[BOS_ID] + prompt_bytes], dtype=torch.long, device=device
    )
    logits, state = model.prefill(sequence)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        token_id = _greedy_token(logits)
        if token_id == EOS_ID:
            break
        generated.append(token_id)
        logits, state = model.advance(token_id, state)

    return {
        "prefill_matches_full_forward": initial_close,
        "incremental_matches_full_forward": parity_ok,
        "parity_steps_checked": max(0, len(parity_rows) - 1),
        "parity": parity_rows,
        "generated_ids": generated,
        "generated_text": _text_from_bytes(generated),
        "generated_bytes": len(generated),
    }


def _checkpoint_summary(revision: str, metadata: dict[str, Any]) -> dict[str, Any]:
    report = metadata.get("validation_report", {})
    progress = metadata.get("training_progress", {})
    train_cfg = metadata.get("training_config", {})
    return {
        "revision": revision,
        "global_step": int(metadata.get("global_step", 0)),
        "training_status": metadata.get("training_status"),
        "parameter_count": int(metadata.get("parameter_count", 0)),
        "active_blocks": int(metadata.get("active_blocks", 0)),
        "best_revision": metadata.get("best_revision"),
        "best_validation_loss": metadata.get("best_validation_loss"),
        "saved_validation": {
            "mean_loss": report.get("mean_loss"),
            "full_split": report.get("full_split"),
            "target_tokens": report.get("target_tokens"),
            "windows": report.get("windows"),
            "strata": report.get("strata"),
        } if isinstance(report, dict) else {},
        "training_progress": {
            key: progress.get(key)
            for key in (
                "stage", "stage_step", "stage_target_steps",
                "data_epoch", "data_cursor", "data_order_policy",
            )
        } if isinstance(progress, dict) else {},
        "training_config": {
            key: train_cfg.get(key)
            for key in (
                "sequence_bytes", "batch_size", "base_epochs",
                "steps_per_epoch", "learning_rate", "amp",
                "attention_mode", "fractal_local_window", "fractal_query_tile",
            )
        } if isinstance(train_cfg, dict) else {},
        "dataset_revision": metadata.get("dataset_revision"),
        "dataset_sha256": metadata.get("dataset_sha256"),
        "base_quality_gate_passed": bool(metadata.get("base_quality_gate_passed", False)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    model_store = RFS2HelStore(args.model_store_dir, MODEL_FAMILY_ID)
    latest_revision = model_store.latest_revision()
    latest_metadata = model_store.load_family_graph(latest_revision).metadata
    best_revision = latest_metadata.get("best_revision")
    if not isinstance(best_revision, str) or not best_revision:
        best_revision = latest_revision

    revisions = [latest_revision]
    if best_revision != latest_revision:
        revisions.append(best_revision)

    checkpoint_metadata = {
        revision: model_store.load_family_graph(revision).metadata
        for revision in revisions
    }
    dataset_revisions = {
        str(checkpoint_metadata[revision].get("dataset_revision", ""))
        for revision in revisions
    }
    dataset_hashes = {
        str(checkpoint_metadata[revision].get("dataset_sha256", ""))
        for revision in revisions
    }
    if "" in dataset_revisions or len(dataset_revisions) != 1:
        raise RuntimeError(
            "Latest and best checkpoints do not point to the same dataset revision; "
            "compare them in separate dataset contexts before interpreting generation."
        )
    if len(dataset_hashes) != 1:
        raise RuntimeError("Latest and best checkpoints record different dataset SHA-256 values")

    dataset_revision = next(iter(dataset_revisions))
    dataset_store = RFS2HelStore(args.data_store_dir, DATA_FAMILY_ID)
    dataset = load_instruction_dataset(args.data_store_dir, dataset_revision)
    expected_sha = next(iter(dataset_hashes))
    actual_sha = str(dataset.metadata.get("source_sha256", ""))
    if expected_sha and expected_sha != actual_sha:
        raise RuntimeError("Linked dataset SHA-256 does not match checkpoint lineage")

    latest_cfg = checkpoint_metadata[latest_revision].get("training_config", {})
    sequence_bytes = int(
        latest_cfg.get("sequence_bytes", 384)
        if isinstance(latest_cfg, dict) else 384
    )
    prompts = _make_prompts(dataset, args.prompts, min(sequence_bytes, args.max_prompt_bytes))

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device_info = {
        "type": device.type,
        "name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "pytorch": torch.__version__,
        "cuda_build": torch.version.cuda,
    }

    print("========== HEL LATEST vs BEST / GENERATION DIAGNOSTIC ==========")
    print("Latest:", latest_revision)
    print("Best:", best_revision)
    print("Linked dataset:", dataset_revision, "| records:", dataset.record_count)
    for revision in revisions:
        meta = checkpoint_metadata[revision]
        summary = _checkpoint_summary(revision, meta)
        print(
            f"\n[{revision}] step={summary['global_step']} "
            f"status={summary['training_status']} "
            f"saved_val={summary['saved_validation'].get('mean_loss')} "
            f"full={summary['saved_validation'].get('full_split')} "
            f"cursor={summary['training_progress'].get('data_epoch')}/"
            f"{summary['training_progress'].get('data_cursor')}"
        )

    result: dict[str, Any] = {
        "device": device_info,
        "dataset_revision": dataset_revision,
        "dataset_sha256": actual_sha,
        "checkpoints": [],
        "prompts": [
            {
                "record_id": item["record_id"],
                "source_index": item["source_index"],
                "prompt": item["prompt"],
                "reference": item["reference"],
            }
            for item in prompts
        ],
    }

    for revision in revisions:
        metadata = checkpoint_metadata[revision]
        summary = _checkpoint_summary(revision, metadata)
        print(f"\n[LOAD] {revision} on {device.type}", flush=True)
        model, loaded_metadata = load_model_from_rfs2(
            args.model_store_dir, revision, device
        )
        checkpoint_result = {
            **summary,
            "runtime_architecture": {
                "blocks": len(model.blocks),
                "width": model.width,
                "current_width": model.current_width,
                "block_widths": model.block_widths,
                "block_ranks": model.block_ranks,
                "attention_mode": model.attention_mode,
            },
            "generation": [],
        }

        for index, item in enumerate(prompts, 1):
            print(
                f"[GENERATE] checkpoint={revision} prompt={index}/{len(prompts)} "
                f"record={item['record_id']}",
                flush=True,
            )
            generated = _generation_parity(
                model,
                item["prompt_bytes"],
                args.parity_steps,
                args.max_new_tokens,
            )
            checkpoint_result["generation"].append({
                "record_id": item["record_id"],
                "source_index": item["source_index"],
                "prompt": item["prompt"],
                "reference": item["reference"],
                **generated,
            })
            print(
                f"  FPM parity={generated['incremental_matches_full_forward']} "
                f"checked={generated['parity_steps_checked']} "
                f"generated_bytes={generated['generated_bytes']}",
                flush=True,
            )
            print("  HEL:", generated["generated_text"])

        result["checkpoints"].append(checkpoint_result)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    result["elapsed_seconds"] = time.perf_counter() - started
    output = Path(args.output) if args.output else (
        Path("reports") / f"hel_latest_best_compare_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\nReport: {output.resolve()}")
    print(f"Elapsed: {result['elapsed_seconds']:.1f}s")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare latest/best HEL checkpoints and verify real FPM cached generation against full forward."
    )
    parser.add_argument("--model-store-dir", type=Path, default=Path("experiments/hel_fractal_instruct_rfs2/model_store"))
    parser.add_argument("--data-store-dir", type=Path, default=Path("experiments/hel_fractal_instruct_rfs2/data_store"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--prompts", type=int, default=3)
    parser.add_argument("--max-prompt-bytes", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--parity-steps", type=int, default=8)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()
    if args.prompts < 1 or args.prompts > 12:
        raise ValueError("--prompts must be in [1, 12]")
    if args.max_prompt_bytes < 8:
        raise ValueError("--max-prompt-bytes must be >=8")
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    if args.parity_steps < 0 or args.parity_steps > 32:
        raise ValueError("--parity-steps must be in [0, 32]")
    run(args)


if __name__ == "__main__":
    main()
