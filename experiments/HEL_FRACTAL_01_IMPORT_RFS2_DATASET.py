from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from rfs2.reader import RFS2Reader

BOS_ID = 257
EOS_ID = 256
SPLIT_TRAIN = 0
SPLIT_VALIDATION = 1
SUPPORTED_SCRIPT_LABELS = ("russian", "latin", "cjk", "mixed", "other")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def classify_scripts(text: str) -> str:
    has_cyrillic = False
    has_latin = False
    has_cjk = False
    for char in text:
        code = ord(char)
        if 0x0400 <= code <= 0x052F:
            has_cyrillic = True
        elif (
            0x0041 <= code <= 0x005A
            or 0x0061 <= code <= 0x007A
            or 0x00C0 <= code <= 0x024F
        ):
            has_latin = True
        elif 0x3400 <= code <= 0x9FFF:
            has_cjk = True

    active = sum((has_cyrillic, has_latin, has_cjk))
    if active > 1:
        return "mixed"
    if has_cyrillic:
        return "russian"
    if has_latin:
        return "latin"
    if has_cjk:
        return "cjk"
    return "other"


def _validated_records(archive: RFS2Reader, spool_path: Path) -> list[dict[str, Any]]:
    offsets_raw = archive.read_tensor("dataset.record_offsets")
    answers_raw = archive.read_tensor("dataset.answer_ranges")
    splits_raw = archive.read_tensor("dataset.split")

    offsets = np.frombuffer(offsets_raw, dtype="<u8")
    answers = np.frombuffer(answers_raw, dtype="<u8")
    splits = np.frombuffer(splits_raw, dtype=np.uint8)

    if answers.size != len(splits) * 2:
        raise ValueError("answer_ranges count does not match record count")
    answers = answers.reshape(-1, 2)
    if len(offsets) != len(splits) + 1:
        raise ValueError("record_offsets must contain record_count + 1 entries")
    if len(splits) == 0:
        raise ValueError("Source dataset contains no records")
    if offsets[0] != 0 or np.any(offsets[1:] <= offsets[:-1]):
        raise ValueError("record_offsets must be strictly increasing from zero")
    if not set(int(value) for value in np.unique(splits)).issubset(
        {SPLIT_TRAIN, SPLIT_VALIDATION}
    ):
        raise ValueError("Only source train=0 and validation=1 splits are supported")

    token_meta = archive.tensors.get("dataset.tokens_u16")
    if not isinstance(token_meta, dict):
        raise ValueError("dataset.tokens_u16 tensor metadata is missing")
    shape = token_meta.get("shape")
    if not isinstance(shape, list) or len(shape) != 1:
        raise ValueError("dataset.tokens_u16 must be a one-dimensional tensor")
    token_count = int(shape[0])
    if int(offsets[-1]) != token_count:
        raise ValueError("Final record offset differs from token tensor length")

    records: list[dict[str, Any]] = []
    record_index = 0
    token_cursor = 0
    pieces: list[np.ndarray] = []

    with spool_path.open("wb") as spool:
        for raw_chunk in archive.iter_tensor_chunks("dataset.tokens_u16"):
            values = np.frombuffer(raw_chunk, dtype="<u2")
            local_cursor = 0

            while local_cursor < len(values):
                if record_index >= len(splits):
                    raise ValueError("Token tensor contains data beyond the final record")
                record_end = int(offsets[record_index + 1])
                take = min(record_end - token_cursor, len(values) - local_cursor)
                if take <= 0:
                    raise ValueError("Encountered an empty or invalid record boundary")

                pieces.append(values[local_cursor : local_cursor + take].copy())
                local_cursor += take
                token_cursor += take

                if token_cursor == record_end:
                    tokens = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
                    pieces = []
                    if tokens.size < 2 or int(tokens[0]) != BOS_ID or int(tokens[-1]) != EOS_ID:
                        raise ValueError(
                            f"Record {record_index} does not have the expected BOS/EOS boundaries"
                        )

                    body = tokens[1:-1]
                    if np.any(body > 255):
                        raise ValueError(
                            f"Record {record_index} contains unsupported non-byte token IDs"
                        )

                    answer_start, answer_end = (int(value) for value in answers[record_index])
                    if not 0 <= answer_start <= answer_end <= int(tokens.size):
                        raise ValueError(
                            f"Record {record_index} has an invalid answer range"
                        )

                    payload = body.astype(np.uint8, copy=False).tobytes()
                    try:
                        decoded = payload.decode("utf-8", errors="strict")
                    except UnicodeDecodeError as exc:
                        raise ValueError(
                            f"Record {record_index} is not valid UTF-8"
                        ) from exc
                    if not payload.strip():
                        raise ValueError(f"Record {record_index} is empty after BOS/EOS removal")

                    start = spool.tell()
                    spool.write(payload)
                    end = spool.tell()
                    records.append(
                        {
                            "index": record_index,
                            "source_split": int(splits[record_index]),
                            "spool_start": start,
                            "spool_end": end,
                            "sha256": hashlib.sha256(payload).hexdigest(),
                            "script": classify_scripts(decoded),
                            "answer_range_valid": True,
                        }
                    )
                    record_index += 1

        if record_index != len(splits) or token_cursor != token_count or pieces:
            raise ValueError("Token tensor ended before every declared record was recovered")

    return records


def _write_stream(
    spool_path: Path,
    staging_dir: Path,
    language: str,
    split_name: str,
    selected_records: list[dict[str, Any]],
) -> dict[str, Any]:
    filename = {
        "train": f"train_{language}.u8",
        "validation": f"val_{language}.u8",
        "test": f"test_{language}.u8",
    }[split_name]
    output_path = staging_dir / filename
    source_rows: list[dict[str, Any]] = []
    total_bytes = 0

    with spool_path.open("rb") as source, output_path.open("xb") as target:
        for index, record in enumerate(selected_records):
            if index:
                target.write(b"\n\n")
                total_bytes += 2
            source.seek(int(record["spool_start"]))
            payload_size = int(record["spool_end"]) - int(record["spool_start"])
            payload = source.read(payload_size)
            if len(payload) != payload_size:
                raise IOError(f"Could not read complete source record {record['index']}")
            target.write(payload)
            total_bytes += len(payload)
            source_rows.append(
                {
                    "source": f"rfs2-record-{int(record['index']):09d}",
                    "source_sha256": record["sha256"],
                    "source_bytes": payload_size,
                    "utf8_bytes_in_stream": payload_size,
                    "source_record_index": int(record["index"]),
                    "script_profile": record["script"],
                }
            )

    if not selected_records or total_bytes < 2:
        raise ValueError(f"Refusing to create an empty {split_name} stream")

    return {
        "file": filename,
        "bytes": output_path.stat().st_size,
        "sha256": sha256_file(output_path),
        "documents": len(source_rows),
        "source_files": source_rows,
    }


def import_rfs2_dataset(
    archive_path: Path,
    output_dir: Path,
    *,
    test_fraction: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    archive_input = archive_path.expanduser()
    if archive_input.is_symlink():
        raise ValueError("Source RFS2 archive must not be a symlink")
    source_path = archive_input.resolve(strict=True)
    if not source_path.is_file():
        raise ValueError("Source RFS2 archive must be a regular file")

    output_input = output_dir.expanduser()
    if output_input.is_symlink() or output_input.exists():
        raise FileExistsError(
            f"Output directory already exists or is unsafe: {output_input}"
        )
    output_path = output_input.resolve()
    if output_path == source_path or output_path in source_path.parents:
        raise ValueError("Output directory must not contain or replace the source archive")
    if not 0.01 <= test_fraction <= 0.25:
        raise ValueError("--test-fraction must be between 0.01 and 0.25")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_path.name}.import-", dir=output_path.parent)
    )
    spool_path = staging_dir / ".records.spool"

    try:
        with RFS2Reader(source_path) as archive:
            archive.verify_integrity()
            records = _validated_records(archive, spool_path)

        original_train = [item for item in records if item["source_split"] == SPLIT_TRAIN]
        original_validation = [
            item for item in records if item["source_split"] == SPLIT_VALIDATION
        ]
        if not original_train or not original_validation:
            raise ValueError("Both original train and validation splits must be non-empty")

        validation_hashes = {item["sha256"] for item in original_validation}
        overlapping_train = [
            item for item in original_train if item["sha256"] in validation_hashes
        ]
        clean_train = [
            item for item in original_train if item["sha256"] not in validation_hashes
        ]

        groups: dict[str, list[dict[str, Any]]] = {}
        for item in clean_train:
            groups.setdefault(item["sha256"], []).append(item)
        if len(groups) < 2:
            raise ValueError(
                "At least two unique train records must remain after removing "
                "exact duplicates of validation records"
            )

        group_digests = sorted(groups)
        random.Random(seed).shuffle(group_digests)
        test_group_count = max(1, int(round(len(group_digests) * test_fraction)))
        test_group_count = min(test_group_count, len(group_digests) - 1)
        test_digests = set(group_digests[:test_group_count])
        train_digests = set(group_digests[test_group_count:])

        train_records = sorted(
            (item for item in clean_train if item["sha256"] in train_digests),
            key=lambda item: int(item["index"]),
        )
        validation_records = sorted(original_validation, key=lambda item: int(item["index"]))
        test_records = sorted(
            (item for item in clean_train if item["sha256"] in test_digests),
            key=lambda item: int(item["index"]),
        )

        all_digests_by_split = {
            "train": {item["sha256"] for item in train_records},
            "validation": {item["sha256"] for item in validation_records},
            "test": {item["sha256"] for item in test_records},
        }
        if (
            all_digests_by_split["train"] & all_digests_by_split["validation"]
            or all_digests_by_split["train"] & all_digests_by_split["test"]
            or all_digests_by_split["validation"] & all_digests_by_split["test"]
        ):
            raise RuntimeError("Exact duplicate source records crossed a split boundary")

        split_info = {
            split_name: _write_stream(
                spool_path,
                staging_dir,
                "ru",
                split_name,
                selected,
            )
            for split_name, selected in (
                ("train", train_records),
                ("validation", validation_records),
                ("test", test_records),
            )
        }

        script_counts = {label: 0 for label in SUPPORTED_SCRIPT_LABELS}
        for item in records:
            script_counts[item["script"]] += 1

        metadata: dict[str, Any] = {
            "format": "HEL-FRACTAL-BYTE-DATA-v2",
            "encoding": "UTF-8 raw bytes; no tokenizer; no BPE; no vocabulary",
            "split_policy": (
                "Source validation is preserved as validation. The new test is selected "
                "only from source train by deterministic exact-content groups. Exact "
                "duplicates of validation records are excluded from source train; "
                "identical records remain in one split."
            ),
            "seed": int(seed),
            "validation_fraction": len(validation_records) / len(records),
            "test_fraction": float(test_fraction),
            "languages": {
                "ru": {
                    "train": split_info["train"],
                    "validation": split_info["validation"],
                    "test": split_info["test"],
                    "language_scope": (
                        "RU-dominant instruction-response data; mixed-script records "
                        "are preserved and reported separately. This is not a curated "
                        "monolingual language annotation."
                    ),
                    "script_profile": script_counts,
                }
            },
            "source": {
                "format": "RFS2 instruction-response dataset",
                "archive_filename": source_path.name,
                "archive_sha256": sha256_file(source_path),
                "archive_bytes": source_path.stat().st_size,
                "record_count": len(records),
                "source_split_counts": {
                    "train": len(original_train),
                    "validation": len(original_validation),
                },
                "cross_split_exact_duplicates_removed_from_train": len(overlapping_train),
                "unique_source_train_groups_after_dedup": len(groups),
                "test_unique_groups": len(test_digests),
                "script_profile_all_records": script_counts,
                "note": (
                    "The source archive has no original test split. A new held-out test "
                    "was created from source train for this experiment; it is not an "
                    "external corpus and may have been seen by a previously trained model."
                ),
            },
        }

        metadata_path = staging_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest_sha256 = sha256_file(metadata_path)
        spool_path.unlink()
        os.rename(staging_dir, output_path)

        report = {
            "dataset_dir": str(output_path),
            "metadata_sha256": manifest_sha256,
            "source_archive_sha256": metadata["source"]["archive_sha256"],
            "records": {
                "source_total": len(records),
                "train": len(train_records),
                "validation": len(validation_records),
                "test": len(test_records),
                "cross_split_duplicates_removed_from_train": len(overlapping_train),
            },
            "script_profile": script_counts,
            "streams": {
                name: {
                    "file": info["file"],
                    "bytes": info["bytes"],
                    "sha256": info["sha256"],
                    "documents": info["documents"],
                }
                for name, info in split_info.items()
            },
        }
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return report
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Import an RFS2 instruction-response dataset into HEL Fractal "
            "tokenizer-free UTF-8 byte streams."
        )
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import_rfs2_dataset(
        args.archive,
        args.out_dir,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
