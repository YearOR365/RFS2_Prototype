from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from experiments.HEL_FRACTAL_INSTRUCT_PREPARE_MULTI_RFS2 import (
    DEFAULT_STORE,
    prepare_sources,
)
from experiments.HEL_FRACTAL_INSTRUCT_PREPARE_RFS2 import extract_instruction_pair
from hel.fractal_instruct_storage import DATA_FAMILY_ID, load_instruction_dataset
from rfs2.hel_native_store import RFS2HelStore


DATASET_ID = "d0rj/dialogsum-ru"
DATASET_REFERENCE = "main"
# The Hugging Face mirror tags this copy as MIT, but the upstream DialogSum
# authors declare CC BY-NC-SA 4.0 for the underlying dialogues. We record both
# declarations and conservatively treat source data as non-commercial/share-alike.
DATASET_LICENSE = "CC-BY-NC-SA-4.0"
MIRROR_METADATA_LICENSE = "MIT"
LICENSE_NOTE = (
    "Conflicting declarations: Hugging Face mirror metadata says MIT; the "
    "upstream DialogSum authors' repository says CC BY-NC-SA 4.0 and states "
    "dialogue copyright belongs to the original creators. Conservatively "
    "treat this data as CC BY-NC-SA 4.0 pending rights-holder clarification."
)
USER_AGENT = "HEL-RFS2-DialogSum-RU-Preparer/1.0"
CHUNK_BYTES = 1024 * 1024
DATASET_FILES: tuple[dict[str, Any], ...] = (
    {
        "split": "train",
        "file": "train-00000-of-00001-bcc43b46acda4001.parquet",
        "sha256": "72dd5bdbeadb3276eac7403d62c91c0bee0242d37d6a2238285fffd4e81ee89f",
        "rows": 12460,
    },
    {
        "split": "validation",
        "file": "validation-00000-of-00001-7e263d81db1c7a12.parquet",
        "sha256": "5b948feb8d36f80c9b5341b832185ccccf2aa8180620cb9e56ecc067a37394cd",
        "rows": 500,
    },
    {
        "split": "test",
        "file": "test-00000-of-00001-2f13615b955ea947.parquet",
        "sha256": "662c8628fcac8ef0a479cf5f1cd9b2346c7d714acd7623d795c184784ed52206",
        "rows": 1500,
    },
)
REQUIRED_COLUMNS = ("id", "dialogue", "summary", "topic")
SUMMARY_INSTRUCTION = (
    "Составь краткое резюме диалога. Сохрани ключевые факты, действия и "
    "важные имена. Не добавляй сведений, которых нет в разговоре."
)
TOPIC_INSTRUCTION = (
    "Сформулируй основную тему диалога одной короткой фразой. "
    "Используй только сведения из разговора."
)
DEFAULT_RAW_DIR = Path("datasets/raw/hel_dialogsum_ru")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(CHUNK_BYTES)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, destination: Path, expected_sha256: str) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and _sha256_file(destination) == expected_sha256:
        return {
            "file": destination.name,
            "bytes": destination.stat().st_size,
            "sha256": expected_sha256,
            "cached": True,
        }
    destination.unlink(missing_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/octet-stream"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            with partial.open("wb") as stream:
                while True:
                    block = response.read(CHUNK_BYTES)
                    if not block:
                        break
                    stream.write(block)
        if not partial.is_file() or partial.stat().st_size == 0:
            raise RuntimeError(f"Dataset download returned an empty file: {url}")
        actual = _sha256_file(partial)
        if actual != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {destination.name}: "
                f"expected={expected_sha256}, actual={actual}"
            )
        partial.replace(destination)
        return {
            "file": destination.name,
            "bytes": destination.stat().st_size,
            "sha256": actual,
            "cached": False,
        }
    except (urllib.error.URLError, TimeoutError, OSError):
        partial.unlink(missing_ok=True)
        raise
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError(
            "DialogSum-RU is published as Parquet. Install its reader first: "
            "python -m pip install pyarrow"
        ) from exc
    return parquet.read_table(path, columns=list(REQUIRED_COLUMNS)).to_pylist()


def _field(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return value.strip()


def make_task_records(row: Mapping[str, Any], split: str) -> list[dict[str, Any]]:
    """Expand one source dialogue into a summary task and a topic task."""
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unsupported DialogSum split: {split!r}")
    record_id = _field(row, "id")
    dialogue = _field(row, "dialogue")
    summary = _field(row, "summary")
    topic = _field(row, "topic")
    missing = [
        name for name, value in (
            ("id", record_id), ("dialogue", dialogue),
            ("summary", summary), ("topic", topic),
        ) if not value
    ]
    if missing:
        raise ValueError(
            f"DialogSum row is missing required fields {missing}: {record_id!r}"
        )
    common = {
        "source_dataset": DATASET_ID,
        "source_reference": DATASET_REFERENCE,
        "source_record_id": record_id,
        "official_split": split,
        "license": DATASET_LICENSE,
        "mirror_metadata_license": MIRROR_METADATA_LICENSE,
        "license_note": LICENSE_NOTE,
    }
    context = "Диалог:\n" + dialogue
    records = []
    for task, instruction, target, domain in (
        ("summary", SUMMARY_INSTRUCTION, summary, "dialogue_summarization"),
        ("topic", TOPIC_INSTRUCTION, topic, "dialogue_topic_generation"),
    ):
        metadata = {**common, "task": task}
        records.append({
            "instruction": instruction,
            "input": context,
            "output": target,
            "domain": domain,
            "topic": topic,
            "metadata": metadata,
            "source_record_id": record_id,
            # The multi-source preparer explicitly refuses "test".
            "_hel_split": split,
        })
    return records


def validate_split_rows(
    rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]]
) -> dict[str, int]:
    expected = {str(item["split"]): int(item["rows"]) for item in DATASET_FILES}
    seen_ids: set[str] = set()
    result: dict[str, int] = {}
    for split in ("train", "validation", "test"):
        rows = rows_by_split.get(split)
        if rows is None or len(rows) != expected[split]:
            actual = None if rows is None else len(rows)
            raise ValueError(
                f"DialogSum {split} row count mismatch: "
                f"expected={expected[split]}, actual={actual}"
            )
        for row in rows:
            record_id = _field(row, "id")
            if not record_id:
                raise ValueError(f"DialogSum {split} contains an empty id")
            if record_id in seen_ids:
                raise ValueError(
                    f"DialogSum id duplicated or crossing splits: {record_id}"
                )
            seen_ids.add(record_id)
            for column in ("dialogue", "summary", "topic"):
                if not _field(row, column):
                    raise ValueError(
                        f"DialogSum {split} row {record_id} has empty {column}"
                    )
        result[split] = len(rows)
    return result


def _write_jsonl(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    split: str,
) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            for record in make_task_records(row, split):
                stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                stream.write("\n")
                count += 1
    return count


def _exclude_train_prompt_overlap(
    train_rows: Sequence[Mapping[str, Any]],
    validation_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Keep validation groups intact and remove any overlapping train dialogues.

    The HEL split guard operates on the serialized prompt bytes, not source IDs.
    Distinct DialogSum IDs can still contain identical dialogue text, so the
    official partitions can otherwise leak the same prompt across train/val.
    """
    validation_prompt_hashes: set[bytes] = set()
    for row in validation_rows:
        for record in make_task_records(row, "validation"):
            pair = extract_instruction_pair(record)
            if pair is None:
                raise ValueError("DialogSum validation task cannot be serialized")
            validation_prompt_hashes.add(
                hashlib.sha256(pair[0].encode("utf-8")).digest()
            )

    kept: list[Mapping[str, Any]] = []
    removed_ids: list[str] = []
    removed_tasks = 0
    for row in train_rows:
        overlaps = False
        for record in make_task_records(row, "train"):
            pair = extract_instruction_pair(record)
            if pair is None:
                raise ValueError("DialogSum training task cannot be serialized")
            prompt_hash = hashlib.sha256(pair[0].encode("utf-8")).digest()
            if prompt_hash in validation_prompt_hashes:
                overlaps = True
                break
        if overlaps:
            removed_ids.append(_field(row, "id"))
            removed_tasks += len(make_task_records(row, "train"))
        else:
            kept.append(row)

    return kept, {
        "policy": (
            "official validation wins; entire train dialogue rows are excluded "
            "when any generated task prompt matches a validation prompt"
        ),
        "validation_prompt_groups": len(validation_prompt_hashes),
        "overlapping_train_dialogue_rows_removed": len(removed_ids),
        "train_task_records_removed": removed_tasks,
        "train_dialogue_rows_retained": len(kept),
        "removed_train_record_ids_sample": removed_ids[:25],
    }


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-")
    return (slug or "source")[:48]


def _rehydrate_previous_rfs2_sources(
    store_dir: Path,
    staging_dir: Path,
    dataset_revision: str | None = None,
) -> tuple[str, list[Path], list[dict[str, Any]], dict[str, int]]:
    """Recreate source groups from latest or an explicitly selected parent revision."""
    store = RFS2HelStore(store_dir, DATA_FAMILY_ID)
    previous_revision = dataset_revision or store.latest_revision()
    previous = load_instruction_dataset(store_dir, previous_revision)
    source_manifest = previous.metadata.get("source_manifest")
    if not isinstance(source_manifest, list) or not source_manifest:
        source_manifest = [{
            "source_id": "previous-rfs2-dataset",
            "source_index": 0,
            "source_name": "previous-rfs2-dataset",
            "unique_records": previous.record_count,
        }]
    if previous.source_indices is None:
        if len(source_manifest) > 1:
            raise ValueError(
                "Previous RFS2 has multiple sources but no per-record source indices; "
                "refusing to collapse replay strata."
            )
        source_indices = [0] * previous.record_count
    else:
        source_indices = [int(value) for value in previous.source_indices.tolist()]
    split_ids = [int(value) for value in previous.split_ids.tolist()]
    if len(source_indices) != previous.record_count or len(split_ids) != previous.record_count:
        raise ValueError("Previous RFS2 source/split tensors do not align with records")

    source_count = max(
        len(source_manifest),
        (max(source_indices) + 1) if source_indices else 1,
    )
    manifest_by_index = {
        int(item.get("source_index", index)): item
        for index, item in enumerate(source_manifest)
        if isinstance(item, Mapping)
    }
    staging_dir.mkdir(parents=True, exist_ok=True)
    paths_by_index: dict[int, Path] = {}
    handles: dict[int, Any] = {}
    counts = {index: 0 for index in range(source_count)}
    try:
        for index in range(source_count):
            entry = manifest_by_index.get(index, {})
            source_name = str(entry.get("source_name", f"source_{index}"))
            path = staging_dir / (
                f"prior_{index:03d}_{_safe_slug(Path(source_name).stem)}.jsonl"
            )
            paths_by_index[index] = path
            handles[index] = path.open("w", encoding="utf-8", newline="\n")

        for record_id in range(previous.record_count):
            source_index = source_indices[record_id]
            if source_index not in handles:
                raise ValueError(f"Invalid previous RFS2 source index {source_index}")
            base = int(previous.offsets[record_id])
            record_end = int(previous.offsets[record_id + 1])
            answer_start, answer_end = map(
                int, previous.answer_ranges[record_id].tolist()
            )
            if (
                record_end <= base + 2
                or int(previous.tokens[base]) != 257
                or int(previous.tokens[record_end - 1]) != 256
                or answer_start <= 1
                or answer_end <= answer_start
                or base + answer_end > record_end
                or int(previous.tokens[base + answer_end - 1]) != 256
            ):
                raise ValueError(f"Malformed previous RFS2 record {record_id}")
            prompt_values = previous.tokens[base + 1 : base + answer_start].tolist()
            answer_values = previous.tokens[
                base + answer_start : base + answer_end - 1
            ].tolist()
            if any(value < 0 or value > 255 for value in prompt_values + answer_values):
                raise ValueError(f"Non-byte token in previous RFS2 record {record_id}")
            try:
                prompt = bytes(prompt_values).decode("utf-8")
                answer = bytes(answer_values).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Invalid UTF-8 in previous RFS2 record {record_id}") from exc
            if not prompt or not answer:
                raise ValueError(f"Empty prompt/answer in previous RFS2 record {record_id}")

            entry = manifest_by_index.get(source_index, {})
            record = {
                "_hel_serialized_prompt": prompt,
                "_hel_serialized_answer": answer,
                "_hel_split": "validation" if split_ids[record_id] == 1 else "train",
                "metadata": {
                    "previous_dataset_revision": previous_revision,
                    "previous_source_id": str(
                        entry.get("source_id", f"source-{source_index}")
                    ),
                    "previous_source_name": str(entry.get("source_name", "")),
                },
            }
            handle = handles[source_index]
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
            counts[source_index] += 1
    finally:
        for handle in handles.values():
            handle.close()

    paths: list[Path] = []
    metadata: list[dict[str, Any]] = []
    final_counts: dict[str, int] = {}
    for index in range(source_count):
        count = counts[index]
        if count == 0:
            paths_by_index[index].unlink(missing_ok=True)
            continue
        entry = dict(manifest_by_index.get(index, {}))
        expected_records = entry.get("unique_records")
        if expected_records is not None and int(expected_records) != count:
            raise ValueError(
                f"Previous source {index} count mismatch: "
                f"manifest={expected_records}, reconstructed={count}"
            )
        paths.append(paths_by_index[index])
        metadata.append({
            "reconstructed_from_rfs2": True,
            "previous_dataset_revision": previous_revision,
            "previous_source_index": index,
            "previous_source_manifest": entry,
            "split_policy": "exactly_preserved_from_parent_rfs2",
        })
        final_counts[str(index)] = count

    if not paths:
        raise ValueError("Previous RFS2 dataset has no reconstructable sources")
    return previous_revision, paths, metadata, final_counts


def _contains_dialogsum_provenance(value: Any) -> bool:
    """Find DialogSum provenance, including nested rehydrated source manifests."""
    if isinstance(value, Mapping):
        if str(value.get("dataset_id", "")) == DATASET_ID:
            return True
        return any(_contains_dialogsum_provenance(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_dialogsum_provenance(item) for item in value)
    return False


def _refuse_duplicate_dialogsum_import(store_dir: Path) -> None:
    """Stop before downloads or writes when DialogSum is already in latest RFS2."""
    store = RFS2HelStore(store_dir, DATA_FAMILY_ID)
    try:
        revision = store.latest_revision()
    except FileNotFoundError:
        return
    metadata = store.load_family_graph(revision).metadata.get("dataset", {})
    if _contains_dialogsum_provenance(metadata.get("source_manifest", [])):
        raise RuntimeError(
            "DialogSum-RU is already present in the latest RFS2 dataset "
            f"({revision}). Refusing to import it twice. Keep this revision and "
            "continue training with --dataset-revision latest."
        )

def _validate_rebuild_parent(store_dir: Path, dataset_revision: str) -> None:
    """Allow an explicit rebuild only from a revision without DialogSum provenance."""
    store = RFS2HelStore(store_dir, DATA_FAMILY_ID)
    metadata = store.load_family_graph(dataset_revision).metadata.get("dataset", {})
    if not isinstance(metadata, Mapping):
        raise ValueError(
            f"Selected parent revision has no dataset metadata: {dataset_revision}"
        )
    if _contains_dialogsum_provenance(metadata.get("source_manifest", [])):
        raise RuntimeError(
            "Selected rebuild parent already contains DialogSum-RU: "
            f"{dataset_revision}. Choose the clean pre-DialogSum parent revision."
        )


def download_and_prepare(
    *,
    raw_dir: Path,
    store_dir: Path,
    keep_staging_jsonl: bool = False,
    parent_dataset_revision: str | None = None,
) -> str:
    raw_dir = raw_dir.expanduser().resolve()
    store_dir = store_dir.expanduser().resolve()
    if parent_dataset_revision is None:
        _refuse_duplicate_dialogsum_import(store_dir)
    else:
        _validate_rebuild_parent(store_dir, parent_dataset_revision)
    raw_dir.mkdir(parents=True, exist_ok=True)

    files_manifest: list[dict[str, Any]] = []
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for spec in DATASET_FILES:
        split = str(spec["split"])
        filename = str(spec["file"])
        url = (
            f"https://huggingface.co/datasets/{DATASET_ID}/resolve/"
            f"{DATASET_REFERENCE}/data/{filename}"
        )
        destination = raw_dir / filename
        downloaded = _download(url, destination, str(spec["sha256"]))
        rows_by_split[split] = _read_parquet_rows(destination)
        files_manifest.append({
            **spec,
            "local_file": filename,
            "bytes": downloaded["bytes"],
            "sha256_verified": downloaded["sha256"],
            "cached": downloaded["cached"],
        })
        print(
            f"[DIALOGSUM FILE] split={split} rows={len(rows_by_split[split]):,} "
            f"bytes={downloaded['bytes']:,} sha256={downloaded['sha256'][:16]}",
            flush=True,
        )

    row_counts = validate_split_rows(rows_by_split)
    staging_dir = raw_dir / "_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    parent_revision, prior_paths, prior_metadata, prior_counts = (
        _rehydrate_previous_rfs2_sources(
            store_dir, staging_dir, dataset_revision=parent_dataset_revision
        )
    )

    train_validation_path = staging_dir / "dialogsum_train_validation.jsonl"
    validation_path = staging_dir / "dialogsum_validation_tasks.jsonl"
    test_eval_path = raw_dir / "dialogsum_test_tasks.jsonl"

    filtered_train_rows, prompt_overlap_manifest = _exclude_train_prompt_overlap(
        rows_by_split["train"], rows_by_split["validation"]
    )
    train_task_count = _write_jsonl(
        train_validation_path, filtered_train_rows, "train"
    )
    validation_task_count = _write_jsonl(
        validation_path, rows_by_split["validation"], "validation"
    )
    with train_validation_path.open("ab") as target, validation_path.open("rb") as source:
        shutil.copyfileobj(source, target, length=CHUNK_BYTES)
    validation_path.unlink(missing_ok=True)
    test_task_count = _write_jsonl(test_eval_path, rows_by_split["test"], "test")

    upstream_provenance = {
        "dataset_id": DATASET_ID,
        "reference": DATASET_REFERENCE,
        "license": DATASET_LICENSE,
        "mirror_metadata_license": MIRROR_METADATA_LICENSE,
        "license_note": LICENSE_NOTE,
        "source_language_note": (
            "The dataset card says Russian text was translated from English using "
            "Google Translate; translation artifacts may be present."
        ),
        "files": files_manifest,
        "official_split_rows": row_counts,
        "task_expansion": {
            "tasks_per_dialogue": 2,
            "tasks": ["summary", "topic"],
            "train_examples_after_prompt_overlap_filter": train_task_count,
            "validation_examples_before_dedup": validation_task_count,
            "train_official_rows_before_overlap_filter": row_counts["train"],
            "train_official_rows_after_overlap_filter": len(filtered_train_rows),
            "test_examples_saved_for_evaluation": test_task_count,
        },
        "prompt_overlap_filter": prompt_overlap_manifest,
        "split_policy": (
            "All official train rows become train examples; all official validation "
            "rows remain validation; official test stays outside RFS2 and is saved "
            "as a separate evaluation JSONL."
        ),
    }
    staging_sources = [*prior_paths, train_validation_path]
    staging_metadata = [*prior_metadata, upstream_provenance]
    started = time.perf_counter()
    try:
        revision = prepare_sources(
            staging_sources,
            store_dir,
            source_metadata=staging_metadata,
        )
        dataset = load_instruction_dataset(store_dir, revision)
        manifest = dataset.metadata.get("source_manifest", [])
        if len(manifest) != len(staging_sources):
            raise ValueError("Prepared RFS2 source manifest count is inconsistent")
        dialogsum_entry = manifest[-1]
        if int(dialogsum_entry.get("unsupported_records", 0)) != 0:
            raise ValueError("DialogSum conversion unexpectedly skipped records")
        if int(dialogsum_entry.get("train_records", 0)) <= 0:
            raise ValueError("DialogSum source has no train records")
        if int(dialogsum_entry.get("validation_records", 0)) <= 0:
            raise ValueError("DialogSum source has no validation records")

        manifest_payload = {
            "dataset_id": DATASET_ID,
            "reference": DATASET_REFERENCE,
            "license": DATASET_LICENSE,
            "mirror_metadata_license": MIRROR_METADATA_LICENSE,
            "license_note": LICENSE_NOTE,
            "files": files_manifest,
            "official_split_rows": row_counts,
            "task_expansion": upstream_provenance["task_expansion"],
            "parent_rfs2_dataset_revision": parent_revision,
            "parent_source_record_counts": prior_counts,
            "new_rfs2_dataset_revision": revision,
            "rfs2_source_count": len(manifest),
            "dialogsum_rfs2_source": dialogsum_entry,
            "test_evaluation_jsonl": str(test_eval_path),
            "test_evaluation_sha256": _sha256_file(test_eval_path),
            "test_evaluation_bytes": test_eval_path.stat().st_size,
            "notes": (
                "All official train data is used. Official validation remains "
                "validation. Official test is retained separately and is not trained."
            ),
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        (raw_dir / "manifest.json").write_text(
            json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({
            "status": "prepared",
            "dataset_revision": revision,
            "parent_dataset_revision": parent_revision,
            "records_total": dataset.record_count,
            "train_records_total": len(dataset.train_ids),
            "validation_records_total": len(dataset.validation_ids),
            "prior_source_record_counts": prior_counts,
            "dialogsum_train_records": int(dialogsum_entry["train_records"]),
            "dialogsum_validation_records": int(dialogsum_entry["validation_records"]),
            "dialogsum_duplicates_removed": int(dialogsum_entry["duplicates_removed"]),
            "test_evaluation_jsonl": str(test_eval_path),
            "test_task_count": test_task_count,
            "store": str(store_dir),
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }, ensure_ascii=False, indent=2), flush=True)
    finally:
        if not keep_staging_jsonl:
            for path in staging_sources:
                path.unlink(missing_ok=True)
            try:
                staging_dir.rmdir()
            except OSError:
                pass
    return revision


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download full DialogSum-RU splits, preserve the previous RFS2 corpus, "
            "and prepare a new immutable composite HEL dataset revision."
        )
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--store-dir", type=Path, default=DEFAULT_STORE)
    parser.add_argument(
        "--parent-dataset-revision",
        default=None,
        help=(
            "Explicit clean parent revision for a controlled rebuild. The selected "
            "parent is rejected when it already contains DialogSum-RU provenance."
        ),
    )
    parser.add_argument(
        "--keep-staging-jsonl",
        action="store_true",
        help="Keep reconstructed parent and prepared DialogSum JSONL staging files.",
    )
    args = parser.parse_args()
    download_and_prepare(
        raw_dir=args.raw_dir,
        store_dir=args.store_dir,
        keep_staging_jsonl=args.keep_staging_jsonl,
        parent_dataset_revision=args.parent_dataset_revision,
    )


if __name__ == "__main__":
    main()
