from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 import (
    build_target_windows,
    evaluate,
)
from hel.fractal_instruct import BOS_ID, EOS_ID, PAD_ID
from hel.fractal_instruct_storage import (
    DATA_FAMILY_ID,
    MODEL_FAMILY_ID,
    load_instruction_dataset,
    load_model_from_rfs2,
)
from rfs2.hel_native_store import RFS2HelStore

UNIFORM_BYTE_LOSS = math.log(256.0)


def _records_window_count(dataset: Any, record_ids: list[int], sequence_bytes: int) -> int:
    stride = sequence_bytes - max(1, sequence_bytes // 2)
    total = 0
    for record_id in record_ids:
        start = int(dataset.answer_ranges[record_id, 0])
        end = int(dataset.answer_ranges[record_id, 1])
        total += math.ceil((end - start) / stride)
    return total


def _safe_verify(store: RFS2HelStore, revision: str) -> dict[str, Any]:
    result = store.verify_revision(revision)
    archive = result.get("archive", {})
    return {
        "ok": bool(result.get("ok", False)),
        "revision": revision,
        "logical_tensor_count": int(result.get("logical_tensor_count", 0)),
        "archive_bytes": int(archive.get("file_size", archive.get("archive_bytes", 0)) or 0),
        "archive_verified": bool(archive.get("ok", archive.get("verified", True))),
    }


def _bytes_to_text(values: list[int]) -> str:
    clean = []
    for value in values:
        value = int(value)
        if value == EOS_ID:
            break
        if 0 <= value <= 255:
            clean.append(value)
    return bytes(clean).decode("utf-8", errors="replace")


def _generation_candidates(dataset: Any, validation_ids: list[int], max_prompt_bytes: int):
    by_source: dict[int, list[tuple[int, int]]] = {}
    for record_id in validation_ids:
        base = int(dataset.offsets[record_id])
        prompt_end = int(dataset.answer_ranges[record_id, 0])
        prompt_len = max(0, prompt_end - 1)
        if prompt_len < 8 or prompt_len + 1 > max_prompt_bytes:
            continue
        source = (
            int(dataset.source_indices[record_id].item())
            if dataset.source_indices is not None else -1
        )
        by_source.setdefault(source, []).append((prompt_len, record_id))

    selected: list[int] = []
    for source in sorted(by_source):
        by_source[source].sort()
        if by_source[source]:
            selected.append(by_source[source][0][1])

    if len(selected) < 3:
        remaining = sorted(
            (
                prompt_len,
                record_id,
            )
            for rows in by_source.values()
            for prompt_len, record_id in rows
            if record_id not in selected
        )
        for _prompt_len, record_id in remaining:
            selected.append(record_id)
            if len(selected) >= 3:
                break
    return selected[:3]


@torch.inference_mode()
def _generate_greedy(model: Any, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
    device = model.embedding.weight.device
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, state = model.prefill(input_ids, cache_budget_bytes=256 * 1024 * 1024)
    output: list[int] = []

    for _ in range(max_new_tokens):
        next_logits = logits.float().clone()
        next_logits[:, BOS_ID] = -torch.inf
        next_logits[:, PAD_ID] = -torch.inf
        token_id = int(torch.argmax(next_logits, dim=-1).item())
        if token_id == EOS_ID:
            break
        output.append(token_id)
        logits, state = model.advance(token_id, state)
    return output


def _weighted_strata(scores, dataset, sequence_bytes: int) -> tuple[dict[str, Any], dict[str, Any]]:
    length_totals: dict[str, list[float]] = {}
    source_totals: dict[str, list[float]] = {}
    manifest = dataset.metadata.get("source_manifest", [])
    source_names = {
        index: str(item.get("source_name", item.get("source_id", index)))
        for index, item in enumerate(manifest)
    } if isinstance(manifest, list) else {}

    for window, mean_loss in scores:
        record_id, start, end = map(int, window)
        target_count = end - start
        record_length = int(dataset.offsets[record_id + 1] - dataset.offsets[record_id])
        bucket = (
            "short" if record_length <= sequence_bytes
            else "medium" if record_length <= 4 * sequence_bytes
            else "long"
        )
        slot = length_totals.setdefault(bucket, [0.0, 0.0])
        slot[0] += float(mean_loss) * target_count
        slot[1] += target_count

        source_index = (
            int(dataset.source_indices[record_id].item())
            if dataset.source_indices is not None else -1
        )
        source_name = source_names.get(source_index, f"source_{source_index}")
        key = f"{source_name}/{bucket}"
        source_slot = source_totals.setdefault(key, [0.0, 0.0])
        source_slot[0] += float(mean_loss) * target_count
        source_slot[1] += target_count

    def finish(values):
        return {
            key: {
                "mean_loss_nats_per_byte": pair[0] / max(1.0, pair[1]),
                "target_bytes": int(pair[1]),
                "byte_perplexity": math.exp(min(20.0, pair[0] / max(1.0, pair[1]))),
            }
            for key, pair in sorted(values.items())
        }

    return finish(length_totals), finish(source_totals)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    model_store = RFS2HelStore(args.model_store_dir, MODEL_FAMILY_ID)
    data_store = RFS2HelStore(args.data_store_dir, DATA_FAMILY_ID)

    latest_model_revision = model_store.latest_revision()
    latest_model_graph = model_store.load_family_graph(latest_model_revision)
    latest_model_meta = latest_model_graph.metadata

    best_revision = latest_model_meta.get("best_revision")
    selected_revision = (
        str(best_revision)
        if isinstance(best_revision, str) and best_revision
        else latest_model_revision
    )
    selected_meta = model_store.load_family_graph(selected_revision).metadata

    linked_dataset_revision = str(selected_meta.get("dataset_revision", ""))
    if not linked_dataset_revision:
        raise RuntimeError("Selected RFS2 model revision does not record dataset_revision")

    latest_dataset_revision = data_store.latest_revision()
    print("[AUDIT] Verifying immutable model and dataset RFS2 revisions...", flush=True)

    latest_model_integrity = _safe_verify(model_store, latest_model_revision)
    selected_model_integrity = (
        latest_model_integrity
        if selected_revision == latest_model_revision
        else _safe_verify(model_store, selected_revision)
    )
    dataset_integrity = _safe_verify(data_store, linked_dataset_revision)

    device_name = None
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested but CUDA is unavailable")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(device)
        free_vram, total_vram = torch.cuda.mem_get_info(device)
    else:
        free_vram = total_vram = 0

    print(
        f"[AUDIT] Loading model={selected_revision} on {device.type}"
        + (f" ({device_name})" if device_name else ""),
        flush=True,
    )
    model, model_meta = load_model_from_rfs2(
        args.model_store_dir, selected_revision, device
    )
    dataset = load_instruction_dataset(args.data_store_dir, linked_dataset_revision)

    actual_dataset_sha = str(dataset.metadata.get("source_sha256", ""))
    linked_dataset_sha = str(model_meta.get("dataset_sha256", ""))
    if linked_dataset_sha and actual_dataset_sha != linked_dataset_sha:
        raise RuntimeError(
            "Model checkpoint dataset SHA-256 does not match the linked immutable dataset revision"
        )

    train_ids = dataset.train_ids
    validation_ids = dataset.validation_ids
    sequence_bytes = int(
        model_meta.get("training_config", {}).get("sequence_bytes", 384)
    )
    if sequence_bytes < 32:
        sequence_bytes = 384

    validation_windows = build_target_windows(dataset, validation_ids, sequence_bytes)
    train_window_count = _records_window_count(dataset, train_ids, sequence_bytes)

    descriptors = model_store.list_tensors(selected_revision)
    optimizer_moments = [
        item for item in descriptors
        if str(item.get("name", "")).startswith("optimizer.exp_avg.")
    ]
    optimizer_tensor_bytes = sum(
        int(item.get("nbytes", 0)) for item in descriptors
        if str(item.get("name", "")).startswith("optimizer.")
    )

    training_config = model_meta.get("training_config", {})
    progress = model_meta.get("training_progress", {})
    validation_saved = model_meta.get("validation_report", {})
    model_config = model_meta.get("model_config", {})
    source_manifest = dataset.metadata.get("source_manifest", [])
    information_profile = dataset.metadata.get("information_profile", {})

    print(
        f"[AUDIT] Full validation: {len(validation_windows):,} windows; batch={args.batch_size}",
        flush=True,
    )
    # Full validation, FP32, same immutable dataset revision used by this checkpoint.
    report, scores = evaluate(
        model,
        dataset,
        validation_windows,
        batch_size=args.batch_size,
        sequence_bytes=sequence_bytes,
        device=device,
        sample_limit=0,
        seed=int(training_config.get("eval_seed", 43117)),
        amp=False,
    )
    length_strata, source_strata = _weighted_strata(
        scores, dataset, sequence_bytes
    )

    generations = []
    generation_allowed = bool(model_meta.get("base_quality_gate_passed", False))
    if generation_allowed and args.max_new_tokens > 0:
        candidates = _generation_candidates(
            dataset, validation_ids, max_prompt_bytes=sequence_bytes
        )
        for record_id in candidates:
            base = int(dataset.offsets[record_id])
            prompt_end = int(dataset.answer_ranges[record_id, 0])
            answer_end = int(dataset.answer_ranges[record_id, 1])

            prompt_bytes = [
                int(value) for value in dataset.tokens[base + 1 : base + prompt_end].tolist()
            ]
            reference_ids = [
                int(value) for value in dataset.tokens[base + prompt_end : base + answer_end].tolist()
            ]
            generated_ids = _generate_greedy(
                model, [BOS_ID] + prompt_bytes, args.max_new_tokens
            )
            source_index = (
                int(dataset.source_indices[record_id].item())
                if dataset.source_indices is not None else -1
            )
            generations.append({
                "record_id": record_id,
                "source": (
                    str(source_manifest[source_index].get("source_name", source_index))
                    if isinstance(source_manifest, list)
                    and 0 <= source_index < len(source_manifest)
                    else str(source_index)
                ),
                "prompt": _bytes_to_text(prompt_bytes),
                "reference_answer": _bytes_to_text(reference_ids),
                "generated_answer": _bytes_to_text(generated_ids),
                "generated_bytes": len(generated_ids),
            })

    growth_history = model_meta.get("growth_history", [])
    growth_counts: dict[str, int] = {}
    if isinstance(growth_history, list):
        for item in growth_history:
            status = str(item.get("status", "unknown"))
            growth_counts[status] = growth_counts.get(status, 0) + 1

    report_out = {
        "device": {
            "type": device.type,
            "name": device_name,
            "cuda_available": torch.cuda.is_available(),
            "free_vram_bytes_at_start": int(free_vram),
            "total_vram_bytes": int(total_vram),
            "pytorch": torch.__version__,
            "cuda_build": torch.version.cuda,
        },
        "rfs2": {
            "latest_model_revision": latest_model_revision,
            "selected_model_revision": selected_revision,
            "latest_dataset_revision": latest_dataset_revision,
            "checkpoint_dataset_revision": linked_dataset_revision,
            "latest_model_integrity": latest_model_integrity,
            "selected_model_integrity": selected_model_integrity,
            "linked_dataset_integrity": dataset_integrity,
            "latest_dataset_matches_checkpoint": latest_dataset_revision == linked_dataset_revision,
        },
        "model": {
            "global_step": int(model_meta.get("global_step", 0)),
            "training_status": model_meta.get("training_status"),
            "parameter_count": int(model_meta.get("parameter_count", model.parameter_count())),
            "active_blocks": int(model_meta.get("active_blocks", len(model.blocks))),
            "model_config": model_config,
            "best_revision": model_meta.get("best_revision"),
            "best_validation_loss_saved": model_meta.get("best_validation_loss"),
            "base_quality_gate_passed": bool(model_meta.get("base_quality_gate_passed", False)),
            "training_progress": progress,
            "training_config": {
                key: training_config.get(key)
                for key in (
                    "sequence_bytes", "batch_size", "base_epochs", "steps_per_epoch",
                    "learning_rate", "amp", "growth_policy", "max_growth_rounds",
                    "data_order_policy", "min_quality_steps",
                )
            },
            "optimizer_parameter_states": len(optimizer_moments),
            "optimizer_tensor_bytes": optimizer_tensor_bytes,
            "growth_history_status_counts": growth_counts,
        },
        "dataset": {
            "revision": linked_dataset_revision,
            "sha256_matches_checkpoint": (
                not linked_dataset_sha or actual_dataset_sha == linked_dataset_sha
            ),
            "records": dataset.record_count,
            "train_records": len(train_ids),
            "validation_records": len(validation_ids),
            "train_target_windows": train_window_count,
            "validation_target_windows": len(validation_windows),
            "source_manifest": source_manifest,
            "information_profile": information_profile,
        },
        "validation_full": {
            **report,
            "byte_perplexity": math.exp(min(20.0, float(report["mean_loss"]))),
            "bits_per_byte": float(report["mean_loss"]) / math.log(2.0),
            "uniform_byte_loss": UNIFORM_BYTE_LOSS,
            "uniform_byte_perplexity": 256.0,
            "improvement_vs_uniform_nats": UNIFORM_BYTE_LOSS - float(report["mean_loss"]),
            "length_strata": length_strata,
            "source_length_strata": source_strata,
            "saved_checkpoint_validation": validation_saved,
        },
        "generation_allowed_by_checkpoint_gate": generation_allowed,
        "generation_samples": generations,
        "elapsed_seconds": time.perf_counter() - started,
    }

    output_path = Path(args.output).expanduser() if args.output else (
        Path("reports") / f"hel_rfs2_audit_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report_out, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n========== HEL RFS2 AUDIT SUMMARY ==========")
    print(f"Model: {selected_revision}")
    print(f"Latest model: {latest_model_revision}")
    print(f"Training: step={report_out['model']['global_step']} status={report_out['model']['training_status']}")
    print(f"Architecture: {len(model.blocks)} blocks, {model.parameter_count():,} parameters, mode={model.attention_mode}")
    print(f"Dataset: {linked_dataset_revision} | records={dataset.record_count} | train={len(train_ids)} | validation={len(validation_ids)}")
    print(f"Full validation: loss={report['mean_loss']:.6f} nats/byte | byte-PPL={report_out['validation_full']['byte_perplexity']:.3f} | bits/byte={report_out['validation_full']['bits_per_byte']:.3f}")
    print(f"Uniform baseline: {UNIFORM_BYTE_LOSS:.6f} nats/byte (256 byte-PPL)")
    print("Length strata:", json.dumps(length_strata, ensure_ascii=False))
    print("Source/length strata:", json.dumps(source_strata, ensure_ascii=False))
    print(f"Optimizer states: {len(optimizer_moments)} | tensor bytes={optimizer_tensor_bytes:,}")
    print(f"RFS2 integrity: model={selected_model_integrity['ok']} dataset={dataset_integrity['ok']}")
    print(f"Generation samples: {len(generations)} (gate={generation_allowed})")
    for index, sample in enumerate(generations, 1):
        print(f"\n--- GENERATION {index} | source={sample['source']} ---")
        print("PROMPT:", sample["prompt"])
        print("REFERENCE:", sample["reference_answer"])
        print("HEL:", sample["generated_answer"])
    print(f"\nFull JSON report: {output_path.resolve()}")
    print(f"Elapsed: {report_out['elapsed_seconds']:.1f}s")

    return report_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only audit of HEL RFS2 model/dataset, full held-out evaluation and byte-native generation."
    )
    parser.add_argument(
        "--model-store-dir",
        type=Path,
        default=Path("experiments/hel_fractal_instruct_rfs2/model_store"),
    )
    parser.add_argument(
        "--data-store-dir",
        type=Path,
        default=Path("experiments/hel_fractal_instruct_rfs2/data_store"),
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.max_new_tokens < 0:
        raise ValueError("--max-new-tokens cannot be negative")
    run(args)


if __name__ == "__main__":
    main()
