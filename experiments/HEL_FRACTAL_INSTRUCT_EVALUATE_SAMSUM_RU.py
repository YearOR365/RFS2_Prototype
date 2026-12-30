from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from hel.byte_sampling import UTF8Constraint, sample_token
from hel.fractal_context import build_training_aligned_context
from hel.fractal_instruct import BOS_ID, EOS_ID
from hel.fractal_instruct_storage import (
    DEFAULT_DATA_STORE,
    DEFAULT_MODEL_STORE,
    load_instruction_dataset,
    load_model_from_rfs2,
    resolve_model_revision,
)


DEFAULT_SOURCE_DIR = Path("datasets/raw/hel_samsum_ru")
DEFAULT_OUTPUT_DIR = Path("reports")
EXPECTED_DATASET_ID = "d0rj/samsum-ru"
PROMPT_HEADER = "### Инструкция:\n"
PROMPT_CONTEXT = "\n### Контекст:\nДиалог:\n"
PROMPT_ANSWER = "\n### Ответ:\n"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_external_test(source_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_path = source_dir / "samsum_ru_manifest.json"
    test_path = source_dir / "samsum_ru_test_external.jsonl"
    if not manifest_path.is_file() or not test_path.is_file():
        raise FileNotFoundError(
            "SAMSum-RU test export is missing. Run "
            "HEL_FRACTAL_INSTRUCT_DOWNLOAD_SAMSUM_RU.py first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("dataset_id") != EXPECTED_DATASET_ID:
        raise ValueError("Unexpected external test manifest")
    if manifest.get("license") != "CC-BY-NC-ND-4.0":
        raise ValueError("Unexpected SAMSum-RU license declaration")

    exported = manifest.get("exported_files")
    if not isinstance(exported, dict):
        raise ValueError("External test manifest has no exported_files metadata")
    test_info = exported.get("test_jsonl")
    if not isinstance(test_info, dict) or test_info.get("rfs2_training_allowed") is not False:
        raise ValueError("SAMSum-RU test manifest must explicitly prohibit RFS2 training")
    expected_sha = str(test_info.get("sha256") or "")
    observed_sha = sha256_file(test_path)
    if not expected_sha or expected_sha != observed_sha:
        raise ValueError(
            f"External test SHA-256 mismatch: expected {expected_sha!r}, got {observed_sha!r}"
        )

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with test_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"Invalid test row at line {line_number}")
            if str(item.get("_hel_split") or "").casefold() != "test":
                raise ValueError(
                    f"Test export row {line_number} is not marked _hel_split=test"
                )
            identifier = str(item.get("id") or "").strip()
            dialogue = item.get("dialogue")
            summary = item.get("summary")
            if not identifier or identifier in seen_ids:
                raise ValueError(f"Missing or duplicate test ID at line {line_number}")
            if not isinstance(dialogue, str) or not dialogue.strip():
                raise ValueError(f"Missing dialogue at test line {line_number}")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError(f"Missing summary at test line {line_number}")
            seen_ids.add(identifier)
            rows.append(
                {
                    "id": identifier,
                    "dialogue": dialogue.strip(),
                    "summary": summary.strip(),
                }
            )

    expected_rows = int(test_info.get("rows", -1))
    if len(rows) != expected_rows:
        raise ValueError(
            f"Test row-count mismatch: expected {expected_rows}, got {len(rows)}"
        )
    return rows, manifest


def serialized_prompt(instruction: str, dialogue: str) -> str:
    return (
        PROMPT_HEADER
        + instruction.strip()
        + PROMPT_CONTEXT
        + dialogue.strip()
        + PROMPT_ANSWER
    )


def ensure_no_prompt_leakage(
    rows: list[dict[str, Any]],
    dataset: Any,
    instruction: str,
) -> dict[str, int]:
    if dataset.source_indices is None or dataset.source_lines is None:
        raise ValueError("RFS2 dataset lacks source provenance; cannot audit test leakage")

    token_values = dataset.tokens.numpy()
    token_bytes = memoryview(token_values).cast("B")
    offsets = dataset.offsets.tolist()
    answer_ranges = dataset.answer_ranges.tolist()
    existing_prompts: set[bytes] = set()

    for record_id in range(len(offsets) - 1):
        base = int(offsets[record_id])
        answer_start = int(answer_ranges[record_id][0])
        start = (base + 1) * 2
        end = (base + answer_start) * 2
        existing_prompts.add(bytes(token_bytes[start:end:2]))

    collisions: list[str] = []
    for row in rows:
        prompt_bytes = serialized_prompt(instruction, row["dialogue"]).encode("utf-8")
        if prompt_bytes in existing_prompts:
            collisions.append(row["id"])
    if collisions:
        raise ValueError(
            "Official test prompt leakage detected against the selected RFS2 dataset. "
            f"Conflicting test IDs (first 20): {collisions[:20]}"
        )
    return {
        "rfs2_prompt_groups": len(existing_prompts),
        "test_prompt_groups_checked": len(rows),
        "test_prompt_collisions": 0,
    }


def tokens(text: str) -> list[str]:
    return re.findall(r"[0-9a-zа-яё]+", text.casefold(), flags=re.IGNORECASE)


def ngram_counts(values: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(values[index : index + n]) for index in range(max(0, len(values) - n + 1)))


def f1_score(overlap: int, predicted: int, reference: int) -> float:
    if predicted <= 0 or reference <= 0 or overlap <= 0:
        return 0.0
    precision = overlap / predicted
    recall = overlap / reference
    return 2.0 * precision * recall / (precision + recall)


def rouge_n(prediction: list[str], reference: list[str], n: int) -> float:
    predicted_counts = ngram_counts(prediction, n)
    reference_counts = ngram_counts(reference, n)
    overlap = sum((predicted_counts & reference_counts).values())
    return f1_score(overlap, sum(predicted_counts.values()), sum(reference_counts.values()))


def rouge_l(prediction: list[str], reference: list[str]) -> float:
    if not prediction or not reference:
        return 0.0
    # Memory-efficient longest-common-subsequence dynamic programming.
    previous = [0] * (len(reference) + 1)
    for predicted_token in prediction:
        current = [0]
        for index, reference_token in enumerate(reference, 1):
            if predicted_token == reference_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return f1_score(previous[-1], len(prediction), len(reference))


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access it")
        return torch.device("cuda")
    if torch.cuda.is_available():
        free_bytes, _total = torch.cuda.mem_get_info()
        if free_bytes >= 768 * 1024 * 1024:
            return torch.device("cuda")
    return torch.device("cpu")


@torch.inference_mode()
def generate_summary(
    model: torch.nn.Module,
    metadata: dict[str, Any],
    instruction: str,
    dialogue: str,
    *,
    device: torch.device,
    max_new_bytes: int,
    cache_budget_bytes: int,
    greedy: bool,
    temperature: float,
    top_k: int,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    saved_training_config = metadata.get("training_config", {})
    if not isinstance(saved_training_config, dict):
        saved_training_config = {}
    sequence_bytes = int(saved_training_config.get("sequence_bytes", 384))
    use_amp = bool(saved_training_config.get("amp", False)) and device.type == "cuda"
    stride = sequence_bytes - max(1, sequence_bytes // 2)

    prompt = serialized_prompt(instruction, dialogue)
    prompt_ids = [BOS_ID, *prompt.encode("utf-8")]
    context = build_training_aligned_context(prompt_ids, [], sequence_bytes)
    input_ids = torch.tensor([context], dtype=torch.long, device=device)
    generated = bytearray()
    utf8_constraint = UTF8Constraint()
    resets = 0
    stopped_on_eos = False

    autocast = torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
        enabled=use_amp,
    )
    with autocast:
        logits, state = model.prefill(
            input_ids,
            cache_budget_bytes=cache_budget_bytes,
        )
        for _ in range(max_new_bytes):
            if generated and len(generated) % stride == 0:
                context = build_training_aligned_context(
                    prompt_ids, list(generated), sequence_bytes
                )
                input_ids = torch.tensor([context], dtype=torch.long, device=device)
                logits, state = model.prefill(
                    input_ids,
                    cache_budget_bytes=cache_budget_bytes,
                )
                resets += 1

            token_id = sample_token(
                logits[0],
                utf8_constraint,
                greedy=greedy,
                temperature=temperature,
                top_k=top_k,
            )
            if token_id == EOS_ID:
                stopped_on_eos = True
                break
            before = len(generated)
            generated.append(token_id)
            utf8_constraint.accept(token_id, before)
            logits, state = model.advance(token_id, state)

    if utf8_constraint.pending:
        del generated[utf8_constraint.pending_start :]
    output = bytes(generated).decode("utf-8", errors="strict")
    return {
        "prediction": output,
        "generated_bytes": len(generated),
        "stopped_on_eos": stopped_on_eos,
        "context_resets": resets,
        "prompt_bytes": len(prompt.encode("utf-8")),
        "sequence_bytes": sequence_bytes,
        "generation_stride_bytes": stride,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate HEL summarization on the external official SAMSum-RU test split. "
            "The test split is hash-verified and never imported into RFS2."
        )
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--data-store-dir", type=Path, default=DEFAULT_DATA_STORE)
    parser.add_argument("--dataset-revision", default="latest")
    parser.add_argument("--model-store-dir", type=Path, default=DEFAULT_MODEL_STORE)
    parser.add_argument("--revision", default="latest")
    parser.add_argument("--max-examples", type=int, default=64)
    parser.add_argument("--max-new-bytes", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--cache-budget-mib", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if args.max_examples < 0:
        raise ValueError("--max-examples must be 0 (all test records) or positive")
    if args.max_new_bytes < 1:
        raise ValueError("--max-new-bytes must be positive")
    if args.temperature < 0 or args.top_k < 0:
        raise ValueError("temperature and top-k cannot be negative")
    if args.cache_budget_mib < 0:
        raise ValueError("--cache-budget-mib cannot be negative")

    threads = args.cpu_threads if args.cpu_threads > 0 else (torch.get_num_threads() or 1)
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(max(1, min(4, threads)))
    except RuntimeError:
        pass

    rows, source_manifest = load_external_test(args.source_dir)
    dataset_revision = args.dataset_revision
    if dataset_revision == "latest":
        from rfs2.hel_native_store import RFS2HelStore
        dataset_revision = RFS2HelStore(
            args.data_store_dir, "hel.fractal-instruct.dataset"
        ).latest_revision()
    dataset = load_instruction_dataset(args.data_store_dir, dataset_revision)
    dataset_metadata = dataset.metadata
    source_manifest_entries = dataset_metadata.get("source_manifest")
    if not isinstance(source_manifest_entries, list) or not any(
        "samsum_ru" in str(item.get("source_id", "")).casefold()
        for item in source_manifest_entries
        if isinstance(item, dict)
    ):
        raise ValueError(
            "The selected RFS2 dataset does not contain the appended SAMSum-RU training source"
        )

    instruction = str(dataset_metadata.get("samsum_ru_instruction") or "").strip()
    if not instruction:
        raise ValueError("RFS2 dataset metadata does not contain the SAMSum-RU task instruction")
    leakage = ensure_no_prompt_leakage(rows, dataset, instruction)

    if args.max_examples > 0 and len(rows) > args.max_examples:
        rows = sorted(
            rows,
            key=lambda row: hashlib.sha256(row["id"].encode("utf-8")).hexdigest(),
        )[: args.max_examples]
    rows.sort(key=lambda row: row["id"])

    device = choose_device(args.device)
    revision = resolve_model_revision(args.model_store_dir, args.revision)
    model, model_metadata = load_model_from_rfs2(
        args.model_store_dir, revision, device
    )
    model.eval()
    if args.cache_budget_mib:
        cache_budget_bytes = args.cache_budget_mib * 1024 * 1024
    elif device.type == "cuda":
        free_bytes, _total = torch.cuda.mem_get_info(device)
        cache_budget_bytes = min(1536 * 1024 * 1024, int(free_bytes * 0.50))
    else:
        cache_budget_bytes = 1024 * 1024 * 1024

    predictions: list[dict[str, Any]] = []
    rouge1_values: list[float] = []
    rouge2_values: list[float] = []
    rougel_values: list[float] = []
    eos_count = 0
    generated_bytes_total = 0
    started = time.perf_counter()

    for index, row in enumerate(rows, 1):
        generated = generate_summary(
            model,
            model_metadata,
            instruction,
            row["dialogue"],
            device=device,
            max_new_bytes=args.max_new_bytes,
            cache_budget_bytes=cache_budget_bytes,
            greedy=args.greedy or args.temperature == 0.0,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed + index,
        )
        prediction_tokens = tokens(generated["prediction"])
        reference_tokens = tokens(row["summary"])
        r1 = rouge_n(prediction_tokens, reference_tokens, 1)
        r2 = rouge_n(prediction_tokens, reference_tokens, 2)
        rl = rouge_l(prediction_tokens, reference_tokens)
        rouge1_values.append(r1)
        rouge2_values.append(r2)
        rougel_values.append(rl)
        eos_count += int(generated["stopped_on_eos"])
        generated_bytes_total += int(generated["generated_bytes"])
        predictions.append(
            {
                "id": row["id"],
                "dialogue": row["dialogue"],
                "reference": row["summary"],
                **generated,
                "rouge1_f1": r1,
                "rouge2_f1": r2,
                "rougeL_f1": rl,
            }
        )
        print(
            f"[EVAL] {index}/{len(rows)} id={row['id']} "
            f"rouge1={r1:.4f} rouge2={r2:.4f} rougeL={rl:.4f} "
            f"bytes={generated['generated_bytes']} eos={generated['stopped_on_eos']}",
            flush=True,
        )

    count = max(1, len(predictions))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / f"samsum_ru_test_predictions_{timestamp}.jsonl"
    report_path = args.output_dir / f"samsum_ru_test_report_{timestamp}.json"

    with predictions_path.open("w", encoding="utf-8", newline="\n") as stream:
        for item in predictions:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {
        "status": "complete",
        "dataset_id": EXPECTED_DATASET_ID,
        "dataset_snapshot_revision": source_manifest.get("revision"),
        "license": source_manifest.get("license"),
        "official_test_rows": len(load_external_test(args.source_dir)[0]),
        "evaluated_rows": len(predictions),
        "test_sha256": source_manifest["exported_files"]["test_jsonl"]["sha256"],
        "test_prompt_leakage_audit": leakage,
        "dataset_revision": dataset_revision,
        "model_revision": revision,
        "global_step": model_metadata.get("global_step"),
        "parameters": model_metadata.get("parameter_count"),
        "active_blocks": model_metadata.get("active_blocks"),
        "device": device.type,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision_amp_enabled": bool(
            isinstance(model_metadata.get("training_config"), dict)
            and model_metadata["training_config"].get("amp", False)
            and device.type == "cuda"
        ),
        "task_instruction": instruction,
        "generation": {
            "greedy": args.greedy or args.temperature == 0.0,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "max_new_bytes": args.max_new_bytes,
            "seed": args.seed,
            "max_examples": args.max_examples,
        },
        "metrics": {
            "rouge1_f1": sum(rouge1_values) / count,
            "rouge2_f1": sum(rouge2_values) / count,
            "rougeL_f1": sum(rougel_values) / count,
            "eos_rate": eos_count / count,
            "mean_generated_bytes": generated_bytes_total / count,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "predictions_file": str(predictions_path),
        "report_file": str(report_path),
        "metric_note": (
            "Whitespace/punctuation-normalized word-level ROUGE F1, implemented "
            "locally for deterministic baseline comparison; not a human quality rating."
        ),
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
