from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from hel.fractal_instruct_storage import (
    DEFAULT_DATA_STORE,
    DEFAULT_DATA_STORE as _DEFAULT_DATA_STORE,
    DATA_FAMILY_ID,
    load_instruction_dataset,
)
from hel.fractal_instruct import BOS_ID, EOS_ID
from hel.rfs2_graph import RFS2GraphRepository

DEFAULT_MEMORY_STORE = Path("experiments/hel_fractal_instruct_rfs2/memory_store")
DEFAULT_FAMILY_ID = "hel.fractal-instruct.memory"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_queue(
    dataset: Any,
    dataset_revision: str,
    queue_path: Path,
    metadata_path: Path,
    *,
    language: str,
) -> dict[str, Any]:
    """Materialize only a deterministic train-split queue; RFS2 remains canonical."""
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    document_count = 0
    train_ids = dataset.train_ids
    source_manifest = dataset.metadata.get("source_manifest", [])
    manifest_payload = {
        "dataset_source_sha256": dataset.metadata.get("source_sha256"),
        "source_manifest": source_manifest,
        "train_records": len(train_ids),
        "family_id": DATA_FAMILY_ID,
    }
    manifest_bytes = json.dumps(
        manifest_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    dataset_manifest_sha256 = _sha256(manifest_bytes)

    with queue_path.open("wb") as stream:
        for record_id in train_ids:
            base = int(dataset.offsets[record_id])
            end = int(dataset.offsets[record_id + 1])
            record = [int(value) for value in dataset.tokens[base:end].tolist()]
            answer_start = int(dataset.answer_ranges[record_id, 0])
            answer_end = int(dataset.answer_ranges[record_id, 1])

            if not record or record[0] != BOS_ID:
                raise ValueError(f"Dataset record {record_id} does not start with BOS")
            if answer_start < 1 or answer_end <= answer_start or answer_end > len(record):
                raise ValueError(f"Dataset record {record_id} has invalid answer offsets")
            if record[answer_end - 1] != EOS_ID:
                raise ValueError(f"Dataset record {record_id} does not end its target with EOS")

            raw_text = bytes(record[1 : answer_end - 1])
            text_value = raw_text.decode("utf-8", errors="strict")
            if not text_value.strip():
                continue
            content_sha = _sha256(raw_text)
            # Content-addressed source IDs keep repeated dataset imports from
            # duplicating the same knowledge in the long-lived graph.
            source_id = "hel-instruct:" + _sha256(
                language.encode("utf-8") + b"\x00" + raw_text
            )
            row = {
                "source_id": source_id,
                "source_sha256": content_sha,
                "language": language,
                "split": "train",
                "dataset_revision": dataset_revision,
                "record_id": int(record_id),
                "text": text_value,
            }
            encoded = (
                json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                + b"\n"
            )
            stream.write(encoded)
            digest.update(encoded)
            document_count += 1

    if document_count < 1:
        raise ValueError("The selected RFS2 dataset has no non-empty training records")

    metadata = {
        "format": "HEL_DG03_DOCUMENT_QUEUE",
        "version": 1,
        "queue_sha256": digest.hexdigest(),
        "document_count": document_count,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "dataset_revision": dataset_revision,
        "dataset_source_sha256": dataset.metadata.get("source_sha256"),
        "dataset_train_records": len(train_ids),
        "queue_semantics": "content-addressed instruction/prompt plus assistant answer; train split only",
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="",
    )
    return metadata


def _has_graph_revision(store_dir: Path, family_id: str) -> bool:
    if not store_dir.exists():
        return False
    try:
        RFS2GraphRepository(str(store_dir), family_id).store.latest_revision()
    except FileNotFoundError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Accumulate HEL Fractal Instruct's training knowledge in an immutable "
            "RFS2 semantic graph. Model weights remain in their existing model family."
        )
    )
    parser.add_argument("--dataset-revision", default="latest")
    parser.add_argument("--data-store-dir", type=Path, default=DEFAULT_DATA_STORE)
    parser.add_argument("--memory-store-dir", type=Path, default=DEFAULT_MEMORY_STORE)
    parser.add_argument("--family-id", default=DEFAULT_FAMILY_ID)
    parser.add_argument("--language", default="ru")
    parser.add_argument("--epochs", type=int, default=1,
                        help="Absolute target epoch count for this memory queue")
    parser.add_argument("--batch-documents", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--legacy-cache-mib", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--allow-queue-transition", action="store_true",
                        help="Append a changed dataset only after the previous graph epoch was committed")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Write and report the deterministic queue without training the graph")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_documents < 1 or args.workers < 1:
        raise ValueError("epochs, batch-documents, and workers must be positive")
    if args.legacy_cache_mib < 1:
        raise ValueError("legacy-cache-mib must be positive")
    if not args.language.strip():
        raise ValueError("language must not be empty")

    dataset_revision = args.dataset_revision
    if dataset_revision == "latest":
        from rfs2.hel_native_store import RFS2HelStore

        dataset_revision = RFS2HelStore(
            args.data_store_dir, DATA_FAMILY_ID
        ).latest_revision()
    dataset = load_instruction_dataset(args.data_store_dir, dataset_revision)

    memory_store = args.memory_store_dir
    queue_dir = memory_store / ".queue"
    queue_path = queue_dir / "training_queue.jsonl"
    metadata_path = queue_dir / "training_queue.meta.json"
    queue_metadata = _write_queue(
        dataset,
        dataset_revision,
        queue_path,
        metadata_path,
        language=args.language.strip().lower(),
    )

    print(json.dumps({
        "dataset_revision": dataset_revision,
        "dataset_records": dataset.record_count,
        "train_records": len(dataset.train_ids),
        "queue_documents": queue_metadata["document_count"],
        "queue_sha256": queue_metadata["queue_sha256"],
        "dataset_manifest_sha256": queue_metadata["dataset_manifest_sha256"],
        "memory_store": str(memory_store),
        "family_id": args.family_id,
    }, ensure_ascii=False, indent=2), flush=True)

    if args.prepare_only:
        return

    command = [
        sys.executable,
        "-u",
        "-m",
        "experiments.HEL_DG_05_TRAIN_RFS2",
        "--queue", str(queue_path),
        "--queue-meta", str(metadata_path),
        "--output-dir", str(memory_store),
        "--family-id", args.family_id,
        "--epochs", str(args.epochs),
        "--batch-documents", str(args.batch_documents),
        "--workers", str(args.workers),
        "--legacy-cache-mib", str(args.legacy_cache_mib),
        "--learning-rate", str(args.learning_rate),
    ]
    if _has_graph_revision(memory_store, args.family_id):
        command.extend(["--resume-revision", "latest"])
    if args.allow_queue_transition:
        command.append("--allow-queue-transition")

    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError:
        print(
            "RFS2 memory training failed; deterministic queue and metadata were "
            f"preserved for an exact retry: {queue_dir}",
            file=sys.stderr,
        )
        raise
    else:
        # The queue is reproducible from its immutable HEL dataset revision and
        # is only a staging input; all learned graph state is committed in RFS2.
        shutil.rmtree(queue_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
