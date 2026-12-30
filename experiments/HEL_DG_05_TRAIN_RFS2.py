from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from hel.dynamic_growth_rfs2 import HELDynamicGraphState
from hel.observation_worker import build_observation_shards, read_observation_shard
from hel.rfs2_graph import RFS2GraphRepository


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def count_queue_rows(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                count += 1
    return count


def read_document_batch(
    path: Path,
    start_index: int,
    batch_size: int,
) -> tuple[list[dict[str, Any]], int]:
    documents: list[dict[str, Any]] = []
    line_index = 0
    next_index = start_index
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            if line_index < start_index:
                line_index += 1
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"Queue row {line_index} must be a JSON object")
            split = str(item.get("split", "train")).lower()
            if split != "train":
                raise ValueError(
                    f"Queue row {line_index} has split={split!r}; "
                    "this trainer accepts a train-only document queue"
                )
            text_value = item.get("text", item.get("content"))
            if text_value is None and item.get("path"):
                source_path = Path(str(item["path"]))
                if not source_path.is_absolute():
                    source_path = path.parent / source_path
                text_value = source_path.read_text(encoding="utf-8")
            if not isinstance(text_value, str) or not text_value:
                raise ValueError(f"Queue row {line_index} has no non-empty text")
            source_id = str(item.get("source_id", item.get("id", ""))).strip()
            language = str(item.get("language", "")).strip().lower()
            if not source_id or not language:
                raise ValueError(
                    f"Queue row {line_index} requires source_id and language"
                )
            document = {
                "source_id": source_id,
                "language": language,
                "text": text_value,
            }
            if item.get("source_sha256"):
                document["source_sha256"] = str(item["source_sha256"])
            documents.append(document)
            line_index += 1
            next_index = line_index
            if len(documents) >= batch_size:
                break
    return documents, next_index


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "HEL Dynamic Growth — RFS2-native training. Workers emit isolated "
            "RFS2 observation shards; one deterministic reducer publishes "
            "typed graph deltas. No SQLite training backend."
        )
    )
    parser.add_argument("--queue", type=Path, required=True,
                        help="Verified HEL DG03/DG04 training_queue.jsonl")
    parser.add_argument("--queue-meta", type=Path,
                        help="Optional training_queue.meta.json from DG03/DG04")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory holding immutable HEL .rfs2 revision archives")
    parser.add_argument("--family-id", type=str, default="hel.dynamic-growth")
    parser.add_argument(
        "--allow-queue-transition",
        action="store_true",
        help="Append a new immutable source queue only after the previous queue reached a committed epoch boundary",
    )
    parser.add_argument(
        "--resume-revision",
        type=str,
        help="RFS2 graph revision to continue; use 'latest' for the sole current leaf",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-documents", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--legacy-cache-mib", type=int, default=32,
                        help="Maximum decompressed legacy RFS2 chunk cache per reducer process")
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--l2", type=float, default=0.015)
    parser.add_argument("--min-sense-fit", type=float, default=-0.12)
    parser.add_argument("--sense-min-occurrences", type=int, default=4)
    parser.add_argument("--sense-min-documents", type=int, default=2)
    parser.add_argument("--pair-min-occurrences", type=int, default=3)
    parser.add_argument("--pair-min-documents", type=int, default=2)
    parser.add_argument("--negative-samples", type=int, default=1)
    args = parser.parse_args()

    queue_path = args.queue.expanduser().resolve(strict=True)
    output_dir = args.output_dir.expanduser().resolve()
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    if args.batch_documents < 1:
        raise ValueError("--batch-documents must be positive")
    if args.workers < 1:
        raise ValueError("--workers must be at least one")
    if args.legacy_cache_mib <= 0:
        raise ValueError("--legacy-cache-mib must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    queue_sha256 = sha256_file(queue_path)
    total_documents = count_queue_rows(queue_path)
    if total_documents <= 0:
        raise ValueError("The training queue is empty")

    queue_meta_path = (
        args.queue_meta.expanduser().resolve(strict=True)
        if args.queue_meta is not None
        else queue_path.with_name("training_queue.meta.json")
    )
    queue_metadata: dict[str, Any] = {}
    if queue_meta_path.is_file():
        queue_metadata = json.loads(queue_meta_path.read_text(encoding="utf-8"))
        if queue_metadata.get("queue_sha256") != queue_sha256:
            raise ValueError(
                "The document queue SHA-256 does not match training_queue.meta.json"
            )
        if int(queue_metadata.get("document_count", -1)) != total_documents:
            raise ValueError(
                "The queue document count does not match training_queue.meta.json"
            )
        if queue_metadata.get("format") != "HEL_DG03_DOCUMENT_QUEUE":
            raise ValueError("Unsupported training queue metadata format")

    repository = RFS2GraphRepository(str(output_dir), args.family_id)
    queue_transition_history: list[dict[str, Any]] = []
    active_manifest_sha = queue_metadata.get("dataset_manifest_sha256")
    resume_revision = args.resume_revision
    if resume_revision == "latest":
        resume_revision = repository.store.latest_revision()
    if resume_revision:
        latest_revision = repository.store.latest_revision()
        if resume_revision != latest_revision:
            raise ValueError(
                f"Resume revision {resume_revision!r} is not the sole current "
                f"RFS2 family leaf {latest_revision!r}. Refusing to fork the "
                "family implicitly; resume only from the latest committed leaf."
            )
        state = repository.load_state(
            resume_revision,
            legacy_cache_bytes=args.legacy_cache_mib * 1024 * 1024,
        )
        parent_revision = resume_revision
        saved_progress = dict(state.progress)
        saved_queue_sha = saved_progress.get("queue_sha256")
        if saved_progress:
            progress_format = saved_progress.get("format")
            if progress_format not in {
                "HEL_DG04_PROGRESS",
                "HEL_RFS2_PROGRESS",
            }:
                raise ValueError(
                    f"Unsupported saved training progress format: {progress_format!r}"
                )
            if not saved_queue_sha:
                raise ValueError(
                    "Saved training cursor has no queue SHA-256; refusing to resume "
                    "without source-order provenance."
                )

        saved_total_raw = saved_progress.get("total_documents")
        saved_total = (
            int(saved_total_raw) if saved_total_raw is not None else None
        )
        saved_epoch = int(saved_progress.get("epoch", state.active_epoch or 0))
        saved_epoch_complete = bool(saved_progress.get("epoch_complete", False))
        saved_next_document_index = int(
            saved_progress.get("next_document_index", 0)
        )
        saved_next_batch_index = int(saved_progress.get("next_batch_index", 1))
        if saved_total is not None and not 0 <= saved_next_document_index <= saved_total:
            raise ValueError("Saved queue cursor is outside its original document queue")
        if saved_next_batch_index < 1:
            raise ValueError("Saved next_batch_index must be positive")
        if saved_progress:
            if saved_epoch_complete and saved_total is not None and saved_next_document_index != saved_total:
                raise ValueError(
                    "Saved epoch_complete cursor does not point to the end of its original queue."
                )
            if not saved_epoch_complete and saved_total is not None and saved_next_document_index == saved_total:
                raise ValueError(
                    "Saved cursor reached its original queue end but epoch_complete is false."
                )
            completed_documents = saved_progress.get("completed_documents")
            if (
                completed_documents is not None
                and int(completed_documents) != saved_next_document_index
            ):
                raise ValueError(
                    "Saved completed_documents does not match next_document_index."
                )

        queue_changed = bool(saved_queue_sha and saved_queue_sha != queue_sha256)
        saved_manifest_sha = saved_progress.get("dataset_manifest_sha256")
        queue_manifest_sha = queue_metadata.get("dataset_manifest_sha256")
        if queue_changed:
            if not args.allow_queue_transition:
                raise ValueError(
                    "Resume queue SHA-256 differs from the RFS2 checkpoint. "
                    "Use --allow-queue-transition only after the previous queue "
                    "has a committed epoch-complete revision."
                )
            if not saved_progress or not saved_epoch_complete:
                raise ValueError(
                    "Queue transition is allowed only after a fully committed epoch boundary."
                )
            if saved_total is None or saved_next_document_index != saved_total:
                raise ValueError(
                    "Queue transition requires next_document_index == saved total_documents."
                )
            queue_transition_history = list(
                saved_progress.get("queue_transition_history", [])
            )
            queue_transition_history.append({
                "from_queue_sha256": saved_queue_sha,
                "to_queue_sha256": queue_sha256,
                "from_dataset_manifest_sha256": saved_manifest_sha,
                "to_dataset_manifest_sha256": queue_manifest_sha,
                "from_total_documents": saved_total,
                "to_total_documents": total_documents,
                "completed_epoch": saved_epoch,
                "policy": "explicit-epoch-boundary-rfs2-memory-append-v1",
            })
            active_manifest_sha = queue_manifest_sha
            start_epoch = saved_epoch + 1
            next_document_index = 0
            next_batch_index = 1
            print(
                f"[RFS2 MEMORY QUEUE TRANSITION] from={saved_queue_sha} "
                f"to={queue_sha256} start_epoch={start_epoch} "
                f"documents={total_documents}",
                flush=True,
            )
        else:
            if saved_total is not None and saved_total != total_documents:
                raise ValueError(
                    "Saved cursor total_documents differs from the unchanged queue."
                )
            if saved_manifest_sha:
                if not queue_manifest_sha:
                    raise ValueError(
                        "The checkpoint records a dataset manifest SHA-256, "
                        "but the queue metadata file is missing. Supply --queue-meta."
                    )
                if saved_manifest_sha != queue_manifest_sha:
                    raise ValueError(
                        "Training queue belongs to a different dataset manifest than "
                        "the RFS2 checkpoint."
                    )
            active_manifest_sha = queue_manifest_sha or saved_manifest_sha
            queue_transition_history = list(
                saved_progress.get("queue_transition_history", [])
            )
            if saved_epoch_complete:
                start_epoch = saved_epoch + 1
                next_document_index = 0
                next_batch_index = 1
            else:
                start_epoch = max(1, saved_epoch)
                next_document_index = saved_next_document_index
                next_batch_index = saved_next_batch_index
    else:
        try:
            latest = repository.store.latest_revision()
        except FileNotFoundError:
            latest = None
        if latest is not None:
            raise FileExistsError(
                f"RFS2 graph family already has revision {latest!r}; "
                "specify --resume-revision or choose another output directory/family."
            )
        state = HELDynamicGraphState(
            learning_rate=args.learning_rate,
            l2=args.l2,
            min_sense_fit=args.min_sense_fit,
            sense_min_occurrences=args.sense_min_occurrences,
            sense_min_documents=args.sense_min_documents,
            pair_min_occurrences=args.pair_min_occurrences,
            pair_min_documents=args.pair_min_documents,
            negative_samples=args.negative_samples,
        )
        parent_revision = None
        start_epoch = 1
        next_document_index = 0
        next_batch_index = 1

    if start_epoch > args.epochs:
        raise ValueError(
            f"Checkpoint is already at epoch {start_epoch - 1}; increase --epochs."
        )

    print(f"queue={queue_path}")
    print(f"queue_sha256={queue_sha256}")
    print(f"documents={total_documents}")
    print(f"family_id={args.family_id}")
    print(f"resume_revision={parent_revision}")
    print(f"workers={args.workers} batch_documents={args.batch_documents}")
    print("backend=RFS2-only; workers=observation-shards; reducer=single-coordinator")

    committed_batches = 0
    started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        if epoch != start_epoch:
            next_document_index = 0
            next_batch_index = 1
        epoch_started = time.time()

        while next_document_index < total_documents:
            documents, next_index = read_document_batch(
                queue_path,
                next_document_index,
                args.batch_documents,
            )
            if not documents:
                if next_index >= total_documents:
                    next_document_index = next_index
                    break
                raise RuntimeError(
                    f"No training documents after queue cursor {next_document_index}"
                )

            work_dir = (
                output_dir
                / ".hel-rfs2-workers"
                / f"epoch_{epoch:08d}_batch_{next_batch_index:06d}.work"
            )
            if work_dir.exists():
                raise FileExistsError(
                    f"Worker scratch already exists: {work_dir}. "
                    "Inspect it before resuming; it is not canonical graph state."
                )
            work_dir.mkdir(parents=True, exist_ok=False)

            try:
                worker_results = build_observation_shards(
                    documents,
                    work_dir,
                    epoch=epoch,
                    first_document_index=next_document_index,
                    workers=args.workers,
                )
                worker_results.sort(key=lambda row: int(row["document_index"]))
                if len(worker_results) != len(documents):
                    raise RuntimeError("Observation worker count mismatch")

                totals = {
                    "documents": 0,
                    "paragraphs": 0,
                    "sentences": 0,
                    "surface_occurrences": 0,
                    "composite_units": 0,
                    "skipped_duplicate": 0,
                }
                for worker_offset, worker_result in enumerate(worker_results):
                    expected_index = next_document_index + worker_offset
                    expected_document = documents[worker_offset]
                    expected_shard = (
                        work_dir / f"observation_{expected_index:08d}.rfs2"
                    ).resolve()
                    shard = Path(worker_result["path"]).expanduser().resolve(strict=True)
                    if shard != expected_shard:
                        raise ValueError(
                            "Worker returned a shard outside its assigned batch path"
                        )
                    if not bool(worker_result.get("integrity", False)):
                        raise ValueError("Worker reported an unverified RFS2 observation shard")
                    if (
                        str(worker_result.get("source_id")) != expected_document["source_id"]
                        or str(worker_result.get("source_sha256")) != expected_document["source_sha256"]
                        or int(worker_result.get("document_index", -1)) != expected_index
                    ):
                        raise ValueError("Worker result provenance does not match its input document")

                    observation = read_observation_shard(shard)
                    shard_meta = observation["metadata"]
                    if int(shard_meta["document_index"]) != expected_index:
                        raise ValueError("Worker shard order/cursor mismatch")
                    if (
                        str(shard_meta["source_id"]) != expected_document["source_id"]
                        or str(shard_meta["source_sha256"]) != expected_document["source_sha256"]
                        or str(shard_meta["language"]) != expected_document["language"]
                        or int(shard_meta["epoch"]) != epoch
                    ):
                        raise ValueError(
                            "Observation shard metadata does not match its queue record"
                        )
                    result = state.ingest_observation(observation, epoch=epoch)
                    for key in totals:
                        totals[key] += int(result.get(key, 0))

                epoch_complete = next_index >= total_documents
                progress = {
                    "format": "HEL_RFS2_PROGRESS",
                    "version": 1,
                    "epoch": epoch,
                    "epoch_complete": epoch_complete,
                    "completed_documents": next_index,
                    "next_document_index": next_index,
                    "next_batch_index": next_batch_index + 1,
                    "total_documents": total_documents,
                    "queue_sha256": queue_sha256,
                    "dataset_manifest_sha256": active_manifest_sha,
                    "queue_transition_history": queue_transition_history,
                    "last_batch_documents": totals["documents"],
                    "last_batch_sentences": totals["sentences"],
                    "last_batch_surface_occurrences": totals["surface_occurrences"],
                    "last_batch_composite_units": totals["composite_units"],
                }
                revision = (
                    f"epoch-{epoch:08d}-batch-{next_batch_index:06d}-rfs2"
                )
                result = state.commit_delta(
                    repository,
                    revision,
                    progress=progress,
                    parent_revision=parent_revision,
                )
                parent_revision = revision
                committed_batches += 1
                state.refresh_after_commit(
                    repository,
                    parent_revision,
                    cache_bytes=args.legacy_cache_mib * 1024 * 1024,
                )

                next_document_index = next_index
                next_batch_index += 1
                shutil.rmtree(work_dir)

                print(
                    f"batch_committed epoch={epoch} batch={next_batch_index - 1} "
                    f"documents={next_document_index}/{total_documents} "
                    f"sentences={totals['sentences']} "
                    f"surface_occurrences={totals['surface_occurrences']} "
                    f"composite_units={totals['composite_units']} "
                    f"domains={state.statistics()['domains']} "
                    f"relation_parameters={state.statistics()['relation_parameters']} "
                    f"revision={parent_revision}"
                )
            except BaseException:
                print(f"worker_shards_preserved={work_dir}")
                raise

        if next_document_index >= total_documents:
            # Mark the epoch complete in an immutable metadata-only revision.
            completion_revision = f"epoch-{epoch:08d}-complete-rfs2"
            progress = {
                "format": "HEL_RFS2_PROGRESS",
                "version": 1,
                "epoch": epoch,
                "epoch_complete": True,
                "completed_documents": total_documents,
                "next_document_index": total_documents,
                "next_batch_index": next_batch_index,
                "total_documents": total_documents,
                "queue_sha256": queue_sha256,
                "dataset_manifest_sha256": active_manifest_sha,
                "queue_transition_history": queue_transition_history,
            }
            result = state.commit_delta(
                repository,
                completion_revision,
                progress=progress,
                parent_revision=parent_revision,
            )
            parent_revision = completion_revision
            state.refresh_after_commit(
                repository,
                parent_revision,
                cache_bytes=args.legacy_cache_mib * 1024 * 1024,
            )
            state.progress = progress
            print(
                f"epoch_complete epoch={epoch} elapsed={time.time() - epoch_started:.1f}s "
                f"revision={parent_revision}"
            )

    final_state = state.statistics()
    print(json.dumps({
        "ok": True,
        "revision": parent_revision,
        "statistics": final_state,
        "elapsed_seconds": round(time.time() - started, 2),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
