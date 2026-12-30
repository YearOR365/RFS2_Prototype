from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from rfs2.hel_native_store import RFS2HelStore, TensorPayload
from experiments.HEL_FRACTAL_INSTRUCT_PREPARE_RFS2 import (
    BOS_ID,
    EOS_ID,
    DATA_FAMILY_ID,
    DATA_FORMAT,
    extract_instruction_pair,
)

DEFAULT_SOURCE = Path("datasets/raw/russian_instructions_2_cleaned.jsonl")
DEFAULT_STORE = Path("experiments/hel_fractal_instruct_rfs2/data_store")
PROFILE_VERSION = "HEL-DATASET-INFORMATION-PROFILE-v1"
TRIGRAM_BITS = 8192
CHUNK_BYTES = 4 * 1024 * 1024


def _blocks(view: memoryview):
    for start in range(0, len(view), CHUNK_BYTES):
        yield view[start : start + CHUNK_BYTES]


def _revision_number(revision: str) -> int:
    try:
        return int(revision.rsplit("v", 1)[1])
    except (IndexError, ValueError):
        return 0


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := _text(item)))
    if isinstance(value, Mapping):
        for key in ("content", "text", "value", "answer", "output"):
            if key in value:
                result = _text(value[key])
                if result:
                    return result
    return ""


def _domain_labels(item: Mapping[str, Any]) -> list[str]:
    labels: set[str] = set()
    for container in (item, item.get("metadata"), item.get("meta")):
        if not isinstance(container, Mapping):
            continue
        for key in ("domain", "topic", "category", "subject", "skill", "area"):
            raw = container.get(key)
            values = raw if isinstance(raw, list) else [raw]
            for value in values:
                label = _text(value).lower()[:96]
                if label:
                    labels.add(label)
    return sorted(labels)[:8]


def _entropy(counts: Mapping[str, float]) -> float:
    values = [float(value) for value in counts.values() if float(value) > 0]
    if len(values) <= 1:
        return 0.0
    total = sum(values)
    value = -sum((item / total) * math.log2(item / total) for item in values)
    return max(0.0, min(1.0, value / math.log2(len(values))))


def record_split_id(item: Mapping[str, Any], prompt_bytes: bytes) -> int:
    """Return 0=train or 1=validation, honoring an explicit upstream partition."""
    if "_hel_split" not in item:
        digest = hashlib.sha256(prompt_bytes).digest()
        return int(int.from_bytes(digest[:8], "little") % 100 < 10)
    split = _text(item.get("_hel_split")).casefold()
    if split in {"train", "training"}:
        return 0
    if split in {"validation", "valid", "val"}:
        return 1
    raise ValueError(
        "Unsupported explicit _hel_split=%r; only train/validation records "
        "can be committed to the HEL training dataset" % split
    )


def prepare_sources(
    sources: Sequence[Path],
    store_root: Path,
    max_records: int | None = None,
    source_metadata: Sequence[Mapping[str, Any] | None] | None = None,
) -> str:
    """Merge JSONL sources into one immutable, provenance-preserving RFS2 dataset.

    Exact prompt-answer duplicates are removed globally. Explicit upstream
    train/validation splits are honored; other records use stable prompt hashes.
    Prompt groups may never cross train/validation, including across sources.
    The information profile stores measurable corpus descriptors, not claims
    about semantic understanding. Temporary Python arrays are staging RAM only;
    the sole durable dataset artifact is the RFS2 archive.
    """
    if not sources:
        raise ValueError("At least one JSONL source is required")
    paths = [Path(source).expanduser().resolve(strict=True) for source in sources]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("Every source must be a regular file")
    if len({str(path) for path in paths}) != len(paths):
        raise ValueError("Duplicate source path supplied")
    if len(paths) > 65535:
        raise ValueError("At most 65535 source files can be indexed in one dataset")
    if source_metadata is not None and len(source_metadata) != len(paths):
        raise ValueError("source_metadata must align one-to-one with the source file list")

    tokens = array.array("H")
    offsets = array.array("Q", [0])
    answer_ranges = array.array("Q")
    split_ids = bytearray()
    source_indices = array.array("H")
    source_lines = array.array("Q")
    seen_pairs: set[bytes] = set()
    prompt_groups: set[bytes] = set()
    prompt_split_assignments: dict[bytes, int] = {}
    byte_histogram = [0] * 256
    trigram_sketch = bytearray((TRIGRAM_BITS + 7) // 8)
    domain_counts: Counter[str] = Counter()
    source_manifest: list[dict[str, Any]] = []

    records = duplicates = skipped = examined = 0
    train_records = validation_records = target_bytes = 0
    answer_len_sum = answer_len_sq_sum = 0
    answer_count = trigram_samples = 0
    started = time.perf_counter()

    for source_index, path in enumerate(paths):
        digest = hashlib.sha256()
        entry: dict[str, Any] = {
            "source_id": "%d:%s" % (source_index + 1, path.stem[:64]),
            "source_index": source_index,
            "source_name": path.name,
            "source_bytes": path.stat().st_size,
            "nonempty_records": 0,
            "parsed_unique_records": 0,
            "unique_records": 0,
            "duplicates_removed": 0,
            "unsupported_records": 0,
            "train_records": 0,
            "validation_records": 0,
            "assistant_target_bytes": 0,
        }
        if source_metadata is not None and source_metadata[source_index] is not None:
            external = dict(source_metadata[source_index] or {})
            if external:
                entry["external_provenance"] = external
        with path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, 1):
                digest.update(raw_line)
                if not raw_line.strip():
                    continue
                entry["nonempty_records"] += 1
                if max_records is not None and records >= max_records:
                    continue
                examined += 1
                try:
                    decoded = raw_line.decode("utf-8-sig" if line_number == 1 else "utf-8")
                    item = json.loads(decoded)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        "Invalid JSONL %s:%d: %s" % (path.name, line_number, exc)
                    ) from exc
                if not isinstance(item, dict):
                    skipped += 1
                    entry["unsupported_records"] += 1
                    continue
                pair = extract_instruction_pair(item)
                if pair is None or not pair[1]:
                    skipped += 1
                    entry["unsupported_records"] += 1
                    continue

                prompt, answer = pair
                prompt_bytes = prompt.encode("utf-8")
                answer_bytes = answer.encode("utf-8")
                prompt_hash = hashlib.sha256(prompt_bytes).digest()
                split_id = record_split_id(item, prompt_bytes)
                previous_split = prompt_split_assignments.get(prompt_hash)
                if previous_split is not None and previous_split != split_id:
                    raise ValueError(
                        "Prompt-group leakage across train/validation detected in "
                        "%s:%d" % (path.name, line_number)
                    )
                prompt_split_assignments[prompt_hash] = split_id
                pair_hash = hashlib.sha256(prompt_bytes + b"\x00" + answer_bytes).digest()
                if pair_hash in seen_pairs:
                    duplicates += 1
                    entry["duplicates_removed"] += 1
                    continue
                seen_pairs.add(pair_hash)

                record = array.array("H", [BOS_ID])
                record.extend(prompt_bytes)
                record.extend(answer_bytes)
                record.append(EOS_ID)
                tokens.extend(record)
                offsets.append(len(tokens))
                answer_start = 1 + len(prompt_bytes)
                answer_ranges.extend((answer_start, answer_start + len(answer_bytes) + 1))

                prompt_groups.add(prompt_hash)
                split_ids.append(split_id)
                source_indices.append(source_index)
                source_lines.append(line_number)
                if split_id == 1:
                    validation_records += 1
                    entry["validation_records"] += 1
                else:
                    train_records += 1
                    entry["train_records"] += 1

                records += 1
                entry["parsed_unique_records"] += 1
                entry["unique_records"] += 1
                target_bytes += len(answer_bytes) + 1
                entry["assistant_target_bytes"] += len(answer_bytes) + 1
                answer_count += 1
                answer_len_sum += len(answer_bytes)
                answer_len_sq_sum += len(answer_bytes) ** 2

                for byte_value in answer_bytes:
                    byte_histogram[byte_value] += 1
                if len(answer_bytes) >= 3:
                    stride = max(1, len(answer_bytes) // 64)
                    for pos in range(0, len(answer_bytes) - 2, stride):
                        slot = zlib.crc32(answer_bytes[pos : pos + 3]) % TRIGRAM_BITS
                        trigram_sketch[slot >> 3] |= 1 << (slot & 7)
                        trigram_samples += 1
                labels = _domain_labels(item)
                if labels:
                    for label in labels:
                        domain_counts[label] += 1.0 / len(labels)
                if records % 5000 == 0:
                    rate = records / max(0.001, time.perf_counter() - started)
                    print(
                        "multi-prepare records=%s tokens=%s rate=%.0f records/s"
                        % (format(records, ","), format(len(tokens), ","), rate),
                        flush=True,
                    )

        entry["source_sha256"] = digest.hexdigest()
        source_manifest.append(entry)

    if records < 2 or not train_records or not validation_records:
        raise ValueError(
            "Composite data needs at least two records and non-empty train/validation splits"
        )
    parse_ratio = (records + duplicates) / max(1, examined)
    if parse_ratio < 0.80:
        raise ValueError(
            "Only %.1f%% of inspected rows matched supported schemas; refusing RFS2 commit"
            % (100.0 * parse_ratio)
        )

    if len(source_manifest) == 1:
        source_sha = str(source_manifest[0]["source_sha256"])
    else:
        manifest_bytes = json.dumps(
            [
                {
                    key: entry[key]
                    for key in ("source_id", "source_name", "source_sha256", "source_bytes")
                }
                for entry in source_manifest
            ],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        source_sha = hashlib.sha256(manifest_bytes).hexdigest()

    source_balance = {
        entry["source_id"]: entry["unique_records"]
        for entry in source_manifest
        if entry["unique_records"]
    }
    byte_total = sum(byte_histogram)
    byte_entropy = 0.0
    if byte_total:
        nonzero = [count for count in byte_histogram if count]
        if len(nonzero) > 1:
            h = -sum(
                (count / byte_total) * math.log2(count / byte_total)
                for count in nonzero
            )
            byte_entropy = max(0.0, min(1.0, h / 8.0))

    mean_answer = answer_len_sum / max(1, answer_count)
    variance = max(0.0, answer_len_sq_sum / max(1, answer_count) - mean_answer ** 2)
    trigram_occupancy = sum(value.bit_count() for value in trigram_sketch) / TRIGRAM_BITS
    information_profile = {
        "profile_version": PROFILE_VERSION,
        "unique_prompt_groups": len(prompt_groups),
        "assistant_target_bytes": target_bytes,
        "assistant_byte_histogram": byte_histogram,
        "answer_byte_entropy_normalized": byte_entropy,
        "answer_length_mean_bytes": mean_answer,
        "answer_length_cv": math.sqrt(variance) / max(1.0, mean_answer),
        "answer_trigram_occupancy": trigram_occupancy,
        "answer_trigram_sample_count": trigram_samples,
        "source_count": len(paths),
        "source_entropy_normalized": _entropy(source_balance),
        "domain_counts": dict(sorted(domain_counts.items())),
        "domain_entropy_normalized": _entropy(domain_counts) if domain_counts else None,
        "notes": "Diversity descriptors are measurable proxies, not semantic-comprehension measurements.",
    }

    if sys.byteorder != "little":
        for value in (tokens, offsets, answer_ranges, source_indices, source_lines):
            value.byteswap()

    payloads = [
        TensorPayload(
            "dataset.tokens_u16", "U16", (len(tokens),),
            _blocks(memoryview(tokens).cast("B")),
            metadata={"semantic_type": "utf8-byte-token-stream", "special_ids": {"eos": EOS_ID, "bos": BOS_ID}},
        ),
        TensorPayload(
            "dataset.record_offsets", "U64", (len(offsets),),
            _blocks(memoryview(offsets).cast("B")),
            metadata={"semantic_type": "record-boundaries", "unit": "token-id"},
        ),
        TensorPayload(
            "dataset.answer_ranges", "U64", (records, 2),
            _blocks(memoryview(answer_ranges).cast("B")),
            metadata={"semantic_type": "assistant-target-ranges", "unit": "record-relative-token-index"},
        ),
        TensorPayload(
            "dataset.split", "U8", (records,),
            _blocks(memoryview(split_ids)),
            metadata={"semantic_type": "split-id", "values": {"train": 0, "validation": 1}},
        ),
        TensorPayload(
            "dataset.record_source_index", "U16", (records,),
            _blocks(memoryview(source_indices).cast("B")),
            metadata={"semantic_type": "source-manifest-index", "index_base": 0},
        ),
        TensorPayload(
            "dataset.record_source_line", "U64", (records,),
            _blocks(memoryview(source_lines).cast("B")),
            metadata={"semantic_type": "source-original-line-number", "index_base": 1},
        ),
    ]

    store = RFS2HelStore(store_root, DATA_FAMILY_ID)
    parent = None
    revision_number = 1
    try:
        parent = store.latest_revision()
        previous = store.load_family_graph(parent).metadata.get("dataset", {})
        if previous.get("source_sha256") == source_sha and previous.get("format") == DATA_FORMAT:
            print("Composite dataset already prepared: %s; no new archive written." % parent)
            return parent
        revision_number = _revision_number(parent) + 1
    except FileNotFoundError:
        pass

    revision = "dataset-v%06d" % revision_number
    dataset_meta = {
        "format": DATA_FORMAT,
        "source_name": source_manifest[0]["source_name"] if len(source_manifest) == 1 else None,
        "source_names": [item["source_name"] for item in source_manifest],
        "source_manifest": source_manifest,
        "source_count": len(source_manifest),
        "record_provenance_tensors": {
            "source_index": "dataset.record_source_index",
            "source_line": "dataset.record_source_line",
        },
        "source_bytes": sum(int(item["source_bytes"]) for item in source_manifest),
        "source_sha256": source_sha,
        "parser": "HEL-INSTRUCTION-JSONL-PARSER-v2-COMPOSITE",
        "tokenizer": "UTF8-BYTE-ALPHABET-v1",
        "vocab_size": 259,
        "special_ids": {"eos": EOS_ID, "bos": BOS_ID, "pad": 258},
        "records": records,
        "nonempty_source_records": examined,
        "total_nonempty_source_records": sum(item["nonempty_records"] for item in source_manifest),
        "parse_ratio": parse_ratio,
        "train_records": train_records,
        "validation_records": validation_records,
        "duplicates_removed": duplicates,
        "unsupported_records": skipped,
        "token_count": len(tokens),
        "assistant_target_bytes": target_bytes,
        "information_profile": information_profile,
        "split_policy": "explicit-_hel_split-if-present; otherwise sha256-prompt-group-mod-100; prompt-group-leakage-rejected; global-exact-pair-dedup-across-sources",
        "max_records": max_records,
    }
    result = store.commit(
        revision,
        payloads,
        parent_revision=parent,
        metadata={"dataset": dataset_meta},
        executor_id="hel.fractal-instruct.composite-dataset-preparer",
        inherit_existing=False,
    )
    print(
        json.dumps(
            {
                "status": "prepared",
                "revision": revision,
                "archive": result.get("path"),
                "records": records,
                "train_records": train_records,
                "validation_records": validation_records,
                "tokens": len(tokens),
                "assistant_target_bytes": target_bytes,
                "source_sha256": source_sha,
                "sources": source_manifest,
                "information_profile": information_profile,
                "elapsed_seconds": round(time.perf_counter() - started, 2),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return revision


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build one provenance-preserving RFS2 dataset from multiple JSONL sources."
    )
    parser.add_argument(
        "--source", type=Path, action="append", default=None,
        help="Repeat for each input JSONL file",
    )
    parser.add_argument("--store-dir", type=Path, default=DEFAULT_STORE)
    parser.add_argument(
        "--max-records", type=int,
        help="Global unique-record cap across all sources",
    )
    args = parser.parse_args()
    if args.max_records is not None and args.max_records < 2:
        raise ValueError("--max-records must be at least 2")
    prepare_sources(args.source or [DEFAULT_SOURCE], args.store_dir, args.max_records)


if __name__ == "__main__":
    main()
