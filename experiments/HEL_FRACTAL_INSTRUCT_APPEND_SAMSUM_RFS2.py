from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Iterable

from hel.fractal_instruct import BOS_ID, EOS_ID
from hel.fractal_instruct_storage import (
    DATA_FAMILY_ID,
    DEFAULT_DATA_STORE,
    load_instruction_dataset,
)
from rfs2.hel_native_store import RFS2HelStore, TensorPayload


DATA_FORMAT = "HEL-FRACTAL-INSTRUCT-RFS2-DATA-v1"
DEFAULT_SOURCE = Path("datasets/raw/hel_samsum_ru/samsum_ru_train_validation.jsonl")
DEFAULT_MANIFEST = Path("datasets/raw/hel_samsum_ru/samsum_ru_manifest.json")
DEFAULT_INSTRUCTION = (
    "Составь краткое содержание диалога, сохраняя ключевые факты, "
    "участников, договорённости и результат. Не добавляй сведений, "
    "отсутствующих в диалоге."
)
PROMPT_HEADER = "### Инструкция:\n"
PROMPT_CONTEXT = "\n### Контекст:\nДиалог:\n"
PROMPT_ANSWER = "\n### Ответ:\n"
PROFILE_TRIGRAM_BITS = 8192
CHUNK_BYTES = 4 * 1024 * 1024


def _blocks(view: memoryview):
    for start in range(0, len(view), CHUNK_BYTES):
        yield view[start : start + CHUNK_BYTES]


def _combined_blocks(*views: memoryview):
    for view in views:
        yield from _blocks(view)


def _revision_number(revision: str) -> int:
    try:
        return int(revision.rsplit("v", 1)[1])
    except (IndexError, ValueError):
        return 0


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_entropy(counts: dict[str, int | float]) -> float:
    values = [float(value) for value in counts.values() if float(value) > 0]
    if len(values) <= 1:
        return 0.0
    total = sum(values)
    entropy = -sum((value / total) * math.log2(value / total) for value in values)
    return max(0.0, min(1.0, entropy / math.log2(len(values))))


def _byte_entropy(histogram: list[int]) -> float:
    total = sum(histogram)
    if total <= 0:
        return 0.0
    values = [value for value in histogram if value > 0]
    if len(values) <= 1:
        return 0.0
    entropy = -sum((value / total) * math.log2(value / total) for value in values)
    return max(0.0, min(1.0, entropy / 8.0))


def _load_manifest(path: Path, source_path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("SAMSum-RU manifest must be a JSON object")
    if value.get("dataset_id") != "d0rj/samsum-ru":
        raise ValueError("Source manifest is not for d0rj/samsum-ru")
    if value.get("license") != "CC-BY-NC-ND-4.0":
        raise ValueError("Unexpected SAMSum-RU license declaration")
    if not isinstance(value.get("official_splits"), dict):
        raise ValueError("SAMSum-RU manifest is missing official split metadata")

    exported = value.get("exported_files")
    if not isinstance(exported, dict) or not isinstance(exported.get("train_validation_jsonl"), dict):
        raise ValueError("SAMSum-RU manifest is missing train/validation export metadata")
    expected = exported["train_validation_jsonl"]
    expected_sha = str(expected.get("sha256") or "")
    observed_sha = _file_sha256(source_path)
    if not expected_sha or observed_sha != expected_sha:
        raise ValueError(
            "SAMSum-RU JSONL does not match its manifest SHA-256: "
            f"expected {expected_sha!r}, got {observed_sha!r}"
        )
    split_names = expected.get("contains_splits")
    if split_names != ["train", "validation"]:
        raise ValueError("Only official train/validation JSONL may be appended to RFS2")
    if bool(exported.get("test_jsonl", {}).get("rfs2_training_allowed", False)):
        raise ValueError("Manifest unexpectedly allows the official test split into RFS2")
    return value


def _instruction_from_parent(
    dataset: Any,
    offsets: list[int],
    answer_ranges: list[list[int]],
    source_indices: list[int],
    source_manifest: list[dict[str, Any]],
    token_bytes: memoryview,
) -> tuple[str, str]:
    dialogsum_indices = {
        index
        for index, item in enumerate(source_manifest)
        if "dialogsum" in str(item.get("source_name", "")).casefold()
        or "dialogsum" in str(item.get("source_id", "")).casefold()
    }
    candidate_indices = dialogsum_indices or set(range(len(source_manifest)))
    summary_keywords = (
        "суммар", "суммир", "кратк", "содержан", "итог", "пересказ", "summary", "summar"
    )
    topic_keywords = ("тема", "topic", "one-liner", "one liner")

    for record_id, source_index in enumerate(source_indices):
        if source_index not in candidate_indices:
            continue
        base = int(offsets[record_id])
        answer_start = int(answer_ranges[record_id][0])
        prompt_start = (base + 1) * 2
        prompt_end = (base + answer_start) * 2
        try:
            prompt = bytes(token_bytes[prompt_start:prompt_end:2]).decode("utf-8")
        except UnicodeDecodeError:
            continue
        if not prompt.startswith(PROMPT_HEADER) or not prompt.endswith(PROMPT_ANSWER):
            continue
        marker = prompt.find(PROMPT_CONTEXT, len(PROMPT_HEADER))
        if marker < 0:
            continue
        instruction = prompt[len(PROMPT_HEADER) : marker].strip()
        folded = instruction.casefold()
        if not any(word in folded for word in summary_keywords):
            continue
        if any(word in folded for word in topic_keywords):
            continue
        source_name = str(source_manifest[source_index].get("source_name", source_index))
        if not instruction:
            continue
        return instruction, source_name

    return DEFAULT_INSTRUCTION, "built-in-safe-default"


def _read_new_rows(
    source_path: Path,
    instruction: str,
) -> tuple[list[dict[str, Any]], int, int]:
    rows: list[dict[str, Any]] = []
    nonempty = 0
    skipped = 0
    prefix = (PROMPT_HEADER + instruction + PROMPT_CONTEXT).encode("utf-8")
    suffix = PROMPT_ANSWER.encode("utf-8")

    with source_path.open("rb") as stream:
        for line_number, raw_line in enumerate(stream, 1):
            if not raw_line.strip():
                continue
            nonempty += 1
            try:
                item = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
            if not isinstance(item, dict):
                skipped += 1
                continue

            split_name = str(item.get("_hel_split") or "").strip().casefold()
            if split_name in {"train", "training"}:
                split_id = 0
            elif split_name in {"validation", "valid", "val"}:
                split_id = 1
            elif split_name == "test":
                raise ValueError(
                    "The source contains _hel_split='test'. The official SAMSum-RU "
                    "test file must remain external and must never be appended to RFS2."
                )
            else:
                raise ValueError(
                    f"Unsupported or missing _hel_split at line {line_number}: {split_name!r}"
                )

            dialogue = item.get("dialogue")
            summary = item.get("summary")
            if not isinstance(dialogue, str) or not dialogue.strip():
                skipped += 1
                continue
            if not isinstance(summary, str) or not summary.strip():
                skipped += 1
                continue

            dialogue_bytes = dialogue.strip().encode("utf-8")
            answer_bytes = summary.strip().encode("utf-8")
            prompt_bytes = prefix + dialogue_bytes + suffix
            prompt_hash = hashlib.sha256(prompt_bytes).digest()
            pair_hash = hashlib.sha256(prompt_bytes + b"\x00" + answer_bytes).digest()
            rows.append(
                {
                    "record_id": str(item.get("id") or line_number),
                    "line_number": line_number,
                    "split_id": split_id,
                    "prompt_bytes": prompt_bytes,
                    "answer_bytes": answer_bytes,
                    "prompt_hash": prompt_hash,
                    "pair_hash": pair_hash,
                }
            )

    if not rows:
        raise ValueError("No usable SAMSum-RU records were found in the source JSONL")
    if skipped / max(1, nonempty) > 0.20:
        raise ValueError(
            f"Too many malformed SAMSum-RU rows: {skipped}/{nonempty}; refusing to append"
        )
    return rows, nonempty, skipped


def append_samsum_source(
    source_path: Path,
    manifest_path: Path,
    store_root: Path,
    revision: str,
    instruction_override: str | None,
) -> str:
    source_path = source_path.expanduser().resolve(strict=True)
    manifest_path = manifest_path.expanduser().resolve(strict=True)
    store_root = store_root.expanduser()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    source_manifest_file = _load_manifest(manifest_path, source_path)
    source_sha = _file_sha256(source_path)
    started = time.perf_counter()
    store = RFS2HelStore(store_root, DATA_FAMILY_ID)
    parent_revision = store.latest_revision() if revision == "latest" else revision
    dataset = load_instruction_dataset(store_root, parent_revision)
    dataset_meta = dict(dataset.metadata)

    if dataset_meta.get("format") != DATA_FORMAT:
        raise ValueError(
            f"Parent {parent_revision!r} is not a compatible HEL instruction dataset"
        )
    source_manifest = dataset_meta.get("source_manifest")
    if not isinstance(source_manifest, list) or not source_manifest:
        raise ValueError(
            "Parent RFS2 dataset has no source manifest. Refusing an append that could "
            "erase source provenance; reprepare the parent with the composite preparer."
        )
    if any(
        str(item.get("source_sha256", "")) == source_sha
        for item in source_manifest
        if isinstance(item, dict)
    ):
        print(
            json.dumps(
                {
                    "status": "already_present",
                    "parent_revision": parent_revision,
                    "source_sha256": source_sha,
                    "message": "SAMSum-RU source is already represented in this RFS2 dataset.",
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return parent_revision

    if sys.byteorder != "little":
        raise RuntimeError("The HEL RFS2 U16 byte-token archive currently requires little-endian")
    if array.array("H").itemsize != 2 or array.array("Q").itemsize != 8:
        raise RuntimeError("This platform does not provide the required U16/U64 array widths")

    record_count = int(dataset.offsets.numel()) - 1
    offsets = [int(value) for value in dataset.offsets.tolist()]
    answer_ranges = [
        [int(pair[0]), int(pair[1])]
        for pair in dataset.answer_ranges.tolist()
    ]
    split_values = [int(value) for value in dataset.split_ids.tolist()]
    if dataset.source_indices is None or dataset.source_lines is None:
        raise ValueError(
            "Parent RFS2 dataset lacks record-level source provenance tensors. "
            "Refusing to append without preserving those mappings."
        )
    source_values = [int(value) for value in dataset.source_indices.tolist()]
    source_line_values = [int(value) for value in dataset.source_lines.tolist()]
    if not (
        len(offsets) == record_count + 1
        and len(answer_ranges) == record_count
        and len(split_values) == record_count
        and len(source_values) == record_count
        and len(source_line_values) == record_count
    ):
        raise ValueError("Parent RFS2 record descriptors have inconsistent lengths")

    token_numpy = dataset.tokens.numpy()
    token_bytes = memoryview(token_numpy).cast("B")
    old_train_prompts: set[bytes] = set()
    old_validation_prompts: set[bytes] = set()
    old_prompt_hashes: set[bytes] = set()
    old_pair_hashes: set[bytes] = set()
    old_answer_length_sum = 0
    old_answer_length_sq_sum = 0
    byte_histogram = [0] * 256

    print(
        f"[PARENT] revision={parent_revision} records={record_count:,} "
        f"tokens={int(dataset.tokens.numel()):,} sources={len(source_manifest)}",
        flush=True,
    )
    for record_id in range(record_count):
        base = offsets[record_id]
        answer_start, answer_end = answer_ranges[record_id]
        if answer_start < 1 or answer_end <= answer_start + 1:
            raise ValueError(f"Invalid parent answer range for record {record_id}")
        prompt_start = (base + 1) * 2
        prompt_end = (base + answer_start) * 2
        answer_byte_start = (base + answer_start) * 2
        answer_byte_end = (base + answer_end - 1) * 2
        prompt_bytes = bytes(token_bytes[prompt_start:prompt_end:2])
        answer_bytes = bytes(token_bytes[answer_byte_start:answer_byte_end:2])
        prompt_hash = hashlib.sha256(prompt_bytes).digest()
        pair_hash = hashlib.sha256(prompt_bytes + b"\x00" + answer_bytes).digest()
        split_id = split_values[record_id]
        if split_id == 0:
            old_train_prompts.add(prompt_hash)
        elif split_id == 1:
            old_validation_prompts.add(prompt_hash)
        else:
            raise ValueError("Parent RFS2 contains an unknown split value")
        old_prompt_hashes.add(prompt_hash)
        old_pair_hashes.add(pair_hash)
        answer_length = len(answer_bytes)
        old_answer_length_sum += answer_length
        old_answer_length_sq_sum += answer_length * answer_length
        for byte_value in answer_bytes:
            byte_histogram[byte_value] += 1

    conflicting_old_prompts = old_train_prompts.intersection(old_validation_prompts)
    if conflicting_old_prompts:
        raise ValueError(
            "Parent RFS2 already contains prompt groups shared by train and validation. "
            "Refusing to extend a dataset with known leakage."
        )

    instruction, instruction_source = (
        (instruction_override.strip(), "command-line")
        if instruction_override and instruction_override.strip()
        else _instruction_from_parent(
            dataset,
            offsets,
            answer_ranges,
            source_values,
            source_manifest,
            token_bytes,
        )
    )
    if not instruction:
        raise ValueError("The summary instruction cannot be empty")
    print(
        f"[PROMPT TEMPLATE] instruction_source={instruction_source}; "
        f"instruction={instruction}",
        flush=True,
    )

    new_rows, source_nonempty, source_skipped = _read_new_rows(source_path, instruction)
    new_validation_prompts = {
        row["prompt_hash"] for row in new_rows if row["split_id"] == 1
    }

    new_tokens = array.array("H")
    added_ranges: list[tuple[int, int]] = []
    added_splits = bytearray()
    added_source_lines: list[int] = []
    accepted_prompt_hashes: set[bytes] = set()
    seen_new_pairs: set[bytes] = set()

    overlap_train_removed = 0
    overlap_validation_removed = 0
    duplicates_removed = 0
    added_train = 0
    added_validation = 0
    new_target_bytes = 0
    new_answer_length_sum = 0
    new_answer_length_sq_sum = 0
    new_histogram = [0] * 256
    trigram_sketch = bytearray((PROFILE_TRIGRAM_BITS + 7) // 8)
    trigram_samples = 0

    old_token_count = int(dataset.tokens.numel())
    next_source_index = len(source_manifest)
    if next_source_index > 65535:
        raise ValueError("RFS2 U16 source index capacity would be exceeded")

    for row in new_rows:
        prompt_hash = row["prompt_hash"]
        pair_hash = row["pair_hash"]
        split_id = int(row["split_id"])

        # Avoid reintroducing an identical serialized prompt from any parent
        # source, even when both copies are on the same side of the split. This
        # keeps the new source useful as genuinely different training signal.
        if prompt_hash in old_prompt_hashes:
            if split_id == 0:
                overlap_train_removed += 1
            else:
                overlap_validation_removed += 1
            continue
        if split_id == 0 and prompt_hash in new_validation_prompts:
            overlap_train_removed += 1
            continue
        if pair_hash in old_pair_hashes or pair_hash in seen_new_pairs:
            duplicates_removed += 1
            continue

        prompt_bytes = row["prompt_bytes"]
        answer_bytes = row["answer_bytes"]
        target_start = 1 + len(prompt_bytes)
        target_end = target_start + len(answer_bytes) + 1
        new_tokens.append(BOS_ID)
        new_tokens.extend(prompt_bytes)
        new_tokens.extend(answer_bytes)
        new_tokens.append(EOS_ID)
        added_ranges.append((target_start, target_end))
        added_splits.append(split_id)
        added_source_lines.append(int(row["line_number"]))
        accepted_prompt_hashes.add(prompt_hash)
        seen_new_pairs.add(pair_hash)
        new_target_bytes += len(answer_bytes) + 1
        new_answer_length_sum += len(answer_bytes)
        new_answer_length_sq_sum += len(answer_bytes) * len(answer_bytes)
        for byte_value in answer_bytes:
            new_histogram[byte_value] += 1

        if len(answer_bytes) >= 3:
            stride = max(1, len(answer_bytes) // 64)
            for position in range(0, len(answer_bytes) - 2, stride):
                slot = zlib.crc32(answer_bytes[position : position + 3]) % PROFILE_TRIGRAM_BITS
                trigram_sketch[slot >> 3] |= 1 << (slot & 7)
                trigram_samples += 1

        if split_id == 0:
            added_train += 1
        else:
            added_validation += 1

    if added_train <= 0 or added_validation <= 0:
        raise ValueError(
            "SAMSum-RU append must retain non-empty train and validation partitions; "
            f"retained train={added_train}, validation={added_validation}"
        )

    offsets_array = array.array("Q", offsets)
    answer_ranges_array = array.array("Q")
    for start, end in answer_ranges:
        answer_ranges_array.extend((start, end))
    split_bytes = bytearray(split_values)

    current_token_count = old_token_count
    for start, end in added_ranges:
        # end is the record-relative exclusive answer boundary; because the
        # record starts with BOS and ends with EOS, it is also the full record length.
        current_token_count += end
        offsets_array.append(current_token_count)
        answer_ranges_array.extend((start, end))

    split_bytes.extend(added_splits)
    source_indices_array = array.array("H", source_values)
    source_indices_array.extend([next_source_index] * len(added_ranges))
    source_lines_array = array.array("Q", source_line_values)
    source_lines_array.extend(added_source_lines)

    if len(offsets_array) != record_count + len(added_ranges) + 1:
        raise RuntimeError("Appended RFS2 offset count is inconsistent")
    if offsets_array[-1] != old_token_count + len(new_tokens):
        raise RuntimeError("Appended RFS2 token offsets do not cover the new token buffer")
    if len(answer_ranges_array) != 2 * (record_count + len(added_ranges)):
        raise RuntimeError("Appended RFS2 answer ranges are inconsistent")

    manifest_sha = source_sha
    external_provenance = dict(source_manifest_file)
    external_provenance.update(
        {
            "task_instruction": instruction,
            "task_instruction_source": instruction_source,
            "appended_source_sha256": source_sha,
            "appended_source_rows": len(new_rows),
            "prompt_overlap_train_rows_removed": overlap_train_removed,
            "prompt_overlap_validation_rows_removed": overlap_validation_removed,
            "exact_pair_duplicates_removed": duplicates_removed,
            "retained_train_rows": added_train,
            "retained_validation_rows": added_validation,
            "source_answer_trigram_occupancy": (
                sum(value.bit_count() for value in trigram_sketch) / PROFILE_TRIGRAM_BITS
            ),
            "source_answer_trigram_sample_count": trigram_samples,
        }
    )
    new_source_entry = {
        "source_id": f"{next_source_index + 1}:samsum_ru",
        "source_index": next_source_index,
        "source_name": source_path.name,
        "source_bytes": source_path.stat().st_size,
        "source_sha256": manifest_sha,
        "nonempty_records": source_nonempty,
        "parsed_unique_records": len(added_ranges),
        "unique_records": len(added_ranges),
        "duplicates_removed": duplicates_removed,
        "unsupported_records": source_skipped,
        "train_records": added_train,
        "validation_records": added_validation,
        "assistant_target_bytes": new_target_bytes,
        "prompt_overlap_train_rows_removed": overlap_train_removed,
        "prompt_overlap_validation_rows_removed": overlap_validation_removed,
        "external_provenance": external_provenance,
    }
    updated_source_manifest = [dict(item) for item in source_manifest] + [new_source_entry]
    manifest_bytes = json.dumps(
        [
            {
                key: item[key]
                for key in ("source_id", "source_name", "source_sha256", "source_bytes")
            }
            for item in updated_source_manifest
        ],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    composite_source_sha = hashlib.sha256(manifest_bytes).hexdigest()

    old_profile = dataset_meta.get("information_profile")
    profile = dict(old_profile) if isinstance(old_profile, dict) else {}
    records_total = record_count + len(added_ranges)
    target_bytes_total = int(dataset_meta.get("assistant_target_bytes", 0)) + new_target_bytes
    total_answer_length_sum = old_answer_length_sum + new_answer_length_sum
    total_answer_length_sq_sum = old_answer_length_sq_sum + new_answer_length_sq_sum
    answer_count = records_total
    mean_answer_length = total_answer_length_sum / max(1, answer_count)
    answer_variance = max(
        0.0,
        total_answer_length_sq_sum / max(1, answer_count) - mean_answer_length * mean_answer_length,
    )
    answer_cv = math.sqrt(answer_variance) / max(1.0, mean_answer_length)

    for index, count in enumerate(new_histogram):
        byte_histogram[index] += count
    source_balance = {
        str(item.get("source_id", index)): int(item.get("unique_records", 0))
        for index, item in enumerate(updated_source_manifest)
    }
    old_domain_counts = profile.get("domain_counts")
    domain_counts = dict(old_domain_counts) if isinstance(old_domain_counts, dict) else {}
    domain_counts["dialogue_summarization"] = (
        float(domain_counts.get("dialogue_summarization", 0.0)) + len(added_ranges)
    )

    previous_nonempty = int(dataset_meta.get("nonempty_source_records", 0))
    previous_parse_ratio = float(dataset_meta.get("parse_ratio", 1.0))
    total_nonempty = previous_nonempty + source_nonempty
    parse_ratio = (
        previous_parse_ratio * previous_nonempty + len(new_rows)
    ) / max(1, total_nonempty)

    profile.update(
        {
            # Trigram occupancy is source-specific in external_provenance above.
            # The prior RFS2 profile stores only a scalar, not its bit sketch, so
            # an exact cross-source union cannot be reconstructed honestly.
            # Mark this composite profile partial to keep adaptive growth closed
            # until a complete information-profile rebuild is performed.
            "profile_version": "HEL-DATASET-INFORMATION-PROFILE-v1-APPEND-PARTIAL",
            "unique_prompt_groups": len(old_prompt_hashes.union(accepted_prompt_hashes)),
            "assistant_target_bytes": target_bytes_total,
            "assistant_byte_histogram": byte_histogram,
            "answer_byte_entropy_normalized": _byte_entropy(byte_histogram),
            "answer_length_mean_bytes": mean_answer_length,
            "answer_length_cv": answer_cv,
            "answer_trigram_occupancy": None,
            "source_count": len(updated_source_manifest),
            "source_entropy_normalized": _normalized_entropy(source_balance),
            "domain_counts": domain_counts,
            "domain_entropy_normalized": _normalized_entropy(domain_counts),
            "notes": (
                "Byte entropy and answer-length statistics are recomputed exactly. "
                "The old RFS2 archive stores no trigram bit sketch, so global trigram "
                "occupancy is intentionally unavailable after append; the new source's "
                "occupancy is stored in its external provenance. Adaptive growth must "
                "remain disabled until a complete information-profile rebuild."
            ),
        }
    )

    old_train_records = int(dataset_meta.get("train_records", sum(v == 0 for v in split_values)))
    old_validation_records = int(
        dataset_meta.get("validation_records", sum(v == 1 for v in split_values))
    )
    old_duplicate_count = int(dataset_meta.get("duplicates_removed", 0))
    old_unsupported = int(dataset_meta.get("unsupported_records", 0))
    new_metadata = dict(dataset_meta)
    new_metadata.update(
        {
            "format": DATA_FORMAT,
            "source_name": None,
            "source_names": [str(item.get("source_name", "")) for item in updated_source_manifest],
            "source_manifest": updated_source_manifest,
            "source_count": len(updated_source_manifest),
            "record_provenance_tensors": {
                "source_index": "dataset.record_source_index",
                "source_line": "dataset.record_source_line",
            },
            "source_bytes": sum(int(item.get("source_bytes", 0)) for item in updated_source_manifest),
            "source_sha256": composite_source_sha,
            "parser": "HEL-SAMSUM-RU-RFS2-APPENDER-v1",
            "records": records_total,
            "nonempty_source_records": total_nonempty,
            "parse_ratio": max(0.0, min(1.0, parse_ratio)),
            "train_records": old_train_records + added_train,
            "validation_records": old_validation_records + added_validation,
            "duplicates_removed": old_duplicate_count + duplicates_removed,
            "unsupported_records": old_unsupported + source_skipped,
            "token_count": old_token_count + len(new_tokens),
            "assistant_target_bytes": target_bytes_total,
            "information_profile": profile,
            "split_policy": (
                "parent-splits-preserved; SAMSum-RU official train/validation honoured; "
                "new training prompts overlapping any parent validation or new validation "
                "prompt group are removed; new validation prompts overlapping parent training "
                "are removed; official test remains external"
            ),
            "parent_dataset_revision": parent_revision,
            "samsum_ru_instruction": instruction,
        }
    )

    if array.array("H").itemsize != 2:
        raise RuntimeError("U16 item size changed unexpectedly")
    token_view_new = memoryview(new_tokens).cast("B")
    offsets_view = memoryview(offsets_array).cast("B")
    ranges_view = memoryview(answer_ranges_array).cast("B")
    split_view = memoryview(split_bytes)
    source_view = memoryview(source_indices_array).cast("B")
    source_line_view = memoryview(source_lines_array).cast("B")

    payloads = [
        TensorPayload(
            "dataset.tokens_u16",
            "U16",
            (old_token_count + len(new_tokens),),
            _combined_blocks(token_bytes, token_view_new),
            metadata={
                "semantic_type": "utf8-byte-token-stream",
                "special_ids": {"eos": EOS_ID, "bos": BOS_ID},
            },
        ),
        TensorPayload(
            "dataset.record_offsets",
            "U64",
            (len(offsets_array),),
            _blocks(offsets_view),
            metadata={"semantic_type": "record-boundaries", "unit": "token-id"},
        ),
        TensorPayload(
            "dataset.answer_ranges",
            "U64",
            (records_total, 2),
            _blocks(ranges_view),
            metadata={
                "semantic_type": "assistant-target-ranges",
                "unit": "record-relative-token-index",
            },
        ),
        TensorPayload(
            "dataset.split",
            "U8",
            (records_total,),
            _blocks(split_view),
            metadata={"semantic_type": "split-id", "values": {"train": 0, "validation": 1}},
        ),
        TensorPayload(
            "dataset.record_source_index",
            "U16",
            (records_total,),
            _blocks(source_view),
            metadata={"semantic_type": "source-manifest-index", "index_base": 0},
        ),
        TensorPayload(
            "dataset.record_source_line",
            "U64",
            (records_total,),
            _blocks(source_line_view),
            metadata={"semantic_type": "source-original-line-number", "index_base": 1},
        ),
    ]

    new_revision = f"dataset-v{_revision_number(parent_revision) + 1:06d}"
    result = store.commit(
        new_revision,
        payloads,
        parent_revision=parent_revision,
        metadata={"dataset": new_metadata},
        executor_id="hel.fractal-instruct.samsum-rfs2-append-v1",
        inherit_existing=False,
    )

    print(
        json.dumps(
            {
                "status": "appended",
                "parent_revision": parent_revision,
                "revision": new_revision,
                "archive": result.get("path"),
                "records_before": record_count,
                "records_after": records_total,
                "train_added": added_train,
                "validation_added": added_validation,
                "prior_source_replay_candidate": added_train,
                "train_prompt_overlap_removed": overlap_train_removed,
                "validation_prompt_overlap_removed": overlap_validation_removed,
                "exact_pair_duplicates_removed": duplicates_removed,
                "unsupported_rows": source_skipped,
                "source_index": next_source_index,
                "task_instruction": instruction,
                "official_test_in_rfs2": False,
                "adaptive_growth_profile": "partial; growth must stay disabled",
                "new_source_sha256": source_sha,
                "composite_dataset_sha256": composite_source_sha,
                "elapsed_seconds": round(time.perf_counter() - started, 2),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return new_revision


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Append SAMSum-RU train/validation to an existing HEL RFS2 dataset. "
            "Prior records, source indices, source lines and byte tensors are preserved."
        )
    )
    parser.add_argument("--source-jsonl", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-store-dir", type=Path, default=DEFAULT_DATA_STORE)
    parser.add_argument("--parent-revision", default="latest")
    parser.add_argument(
        "--instruction",
        help="Optional explicit instruction; by default inferred from an existing DialogSum source",
    )
    args = parser.parse_args()
    append_samsum_source(
        args.source_jsonl,
        args.source_manifest,
        args.data_store_dir,
        args.parent_revision,
        args.instruction,
    )


if __name__ == "__main__":
    main()
