from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Iterator

from experiments.HEL_DG_01_MODEL import HELDynamicGraph
from experiments.HEL_DG_01_TRAIN import (
    LANGUAGES,
    evaluate_validation,
    iter_source_documents,
    load_dataset_manifest,
)
from experiments.HEL_DG_02_EXECUTOR import (
    EVENT_TABLE,
    create_worker_seed,
    merge_worker_shards,
    process_worker_shard,
    promote_sense_candidates,
)
from rfs2.reader import RFS2Reader


MAX_WORKERS = 8
QUEUE_NAME = "training_queue.jsonl"
QUEUE_META_NAME = "training_queue.meta.json"


def _model_args(config: dict[str, Any]) -> dict[str, Any]:
    required = (
        "learning_rate",
        "l2",
        "min_sense_fit",
        "sense_min_occurrences",
        "sense_min_documents",
        "pair_min_occurrences",
        "pair_min_documents",
        "negative_samples",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Training config is missing keys: {missing}")
    return {key: config[key] for key in required}


def _documents(
    data_dir: Path,
    manifest: dict[str, Any],
) -> Iterator[tuple[str, str, str, str]]:
    for language in LANGUAGES:
        yield from (
            (language, source_id, source_sha, text)
            for source_id, source_sha, text in iter_source_documents(
                data_dir, manifest, language, "train"
            )
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def ensure_document_queue(
    data_dir: Path,
    manifest: dict[str, Any],
    manifest_sha256: str,
    output_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    """Persist the exact ordered document stream so mid-epoch resume is stable."""
    queue_path = output_dir / QUEUE_NAME
    meta_path = output_dir / QUEUE_META_NAME

    if queue_path.is_file() and meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_sha = _sha256_file(queue_path)
        if metadata.get("dataset_manifest_sha256") != manifest_sha256:
            raise ValueError(
                "The saved training queue belongs to a different dataset manifest. "
                "Use a new output directory."
            )
        if metadata.get("queue_sha256") != actual_sha:
            raise ValueError(
                "The saved training queue checksum is invalid; refusing to resume."
            )
        return queue_path, metadata

    if queue_path.exists() and not meta_path.exists():
        orphan = output_dir / "training_queue.unverified.jsonl"
        suffix = 1
        while orphan.exists():
            orphan = output_dir / f"training_queue.unverified.{suffix}.jsonl"
            suffix += 1
        os.replace(queue_path, orphan)
        print(
            f"queue_orphan_preserved path={orphan}; rebuilding from verified dataset",
            flush=True,
        )
    elif meta_path.exists() and not queue_path.exists():
        raise FileNotFoundError(
            "Training queue metadata exists but queue data is missing. "
            "Preserve the output directory and use a new output directory."
        )

    temporary = queue_path.with_suffix(queue_path.suffix + ".tmp")
    digest = hashlib.sha256()
    count = 0
    byte_count = 0
    with temporary.open("wb") as output:
        for language, source_id, source_sha, text in _documents(data_dir, manifest):
            record = {
                "language": language,
                "source_id": source_id,
                "source_sha256": source_sha,
                "text": text,
            }
            encoded = (
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            output.write(encoded)
            digest.update(encoded)
            count += 1
            byte_count += len(encoded)
            if count % 5 == 0:
                print(
                    f"queue_staging_progress documents={count} bytes={byte_count}",
                    flush=True,
                )
        output.flush()
        os.fsync(output.fileno())

    if count == 0:
        temporary.unlink(missing_ok=True)
        raise ValueError("Training manifest contains no training documents")

    os.replace(temporary, queue_path)
    metadata = {
        "format": "HEL_DG03_DOCUMENT_QUEUE",
        "version": 1,
        "dataset_manifest_sha256": manifest_sha256,
        "queue_sha256": digest.hexdigest(),
        "document_count": count,
        "queue_bytes": byte_count,
    }
    _atomic_write_json(meta_path, metadata)
    print(
        f"queue_staging_complete documents={count} bytes={byte_count} "
        f"sha256={metadata['queue_sha256']}",
        flush=True,
    )
    return queue_path, metadata


def read_document_batch(
    queue_path: Path,
    start_index: int,
    maximum_documents: int,
) -> list[dict[str, str]]:
    """Read a deterministic contiguous batch without loading the whole corpus."""
    if start_index < 0 or maximum_documents <= 0:
        raise ValueError("Invalid document batch range")
    documents: list[dict[str, str]] = []
    with queue_path.open("r", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if index < start_index:
                continue
            if len(documents) >= maximum_documents:
                break
            if not line.strip():
                raise ValueError(f"Blank queue record at document index {index}")
            item = json.loads(line)
            required = ("language", "source_id", "source_sha256", "text")
            if any(key not in item for key in required):
                raise ValueError(f"Malformed queue record at document index {index}")
            documents.append({key: str(item[key]) for key in required})
    return documents


def write_checkpoint_atomic(
    model: HELDynamicGraph,
    checkpoint_path: Path,
    *,
    epoch: int,
    manifest_sha256: str,
    base_config: dict[str, Any],
    progress: dict[str, Any],
    worker_count: int,
    revision: str,
    parent_revision: str | None,
) -> None:
    """Write a complete RFS2 archive beside the last good one, then atomically swap."""
    pending_path = checkpoint_path.with_name(
        checkpoint_path.stem + ".pending" + checkpoint_path.suffix
    )
    pending_family = pending_path.with_suffix(".family.json")
    final_family = checkpoint_path.with_suffix(".family.json")
    pending_path.unlink(missing_ok=True)
    pending_family.unlink(missing_ok=True)
    pending_snapshot = pending_path.with_suffix(
        pending_path.suffix + ".snapshot.sqlite3"
    )
    pending_snapshot.unlink(missing_ok=True)

    config = dict(base_config)
    config["workers"] = int(worker_count)
    config["workers_requested"] = int(base_config["workers"])
    config["checkpoint_revision"] = revision
    config["family_revision"] = revision
    config["family_parent_revision"] = parent_revision
    config["family_archive_name"] = checkpoint_path.name
    config["family_archive_uri"] = checkpoint_path.as_posix()
    config["training_progress"] = dict(progress)

    model.save_rfs2_checkpoint(
        pending_path,
        epoch=epoch,
        dataset_manifest_sha256=manifest_sha256,
        config=config,
    )

    with RFS2Reader(pending_path) as reader:
        reader.verify_integrity()
        metadata = reader.manifest.get("model", {})
        if metadata.get("training_progress") != progress:
            raise ValueError("RFS2 checkpoint progress metadata did not round-trip")

    os.replace(pending_path, checkpoint_path)
    if pending_family.exists():
        os.replace(pending_family, final_family)
    print(
        f"checkpoint_committed path={checkpoint_path} revision={revision} "
        f"epoch={epoch} next_document={progress['next_document_index']}/"
        f"{progress['total_documents']} epoch_complete={progress['epoch_complete']}",
        flush=True,
    )


def cleanup_committed_workdirs(
    output_dir: Path,
    *,
    current_epoch: int,
    next_batch_index: int,
) -> None:
    """Remove scratch directories whose batches are already in the RFS2 checkpoint."""
    for work_dir in output_dir.glob("hel_dg03_epoch_*_batch_*.work"):
        parts = work_dir.stem.split("_")
        try:
            saved_epoch = int(parts[3])
            saved_batch = int(parts[5])
        except (IndexError, ValueError):
            continue
        if saved_epoch < current_epoch or (
            saved_epoch == current_epoch and saved_batch < next_batch_index
        ):
            shutil.rmtree(work_dir, ignore_errors=True)


def apply_round_relation_events(model: HELDynamicGraph) -> int:
    """Apply one globally aggregated sparse gradient per relation for this batch."""
    rows = model.connection.execute(
        f"SELECT domain_id,role,feature_domain_id,"
        f"SUM(positive_mass) AS positive_mass,"
        f"SUM(negative_mass) AS negative_mass,"
        f"SUM(positive_count) AS positive_count,"
        f"SUM(negative_count) AS negative_count "
        f"FROM {EVENT_TABLE} "
        "GROUP BY domain_id,role,feature_domain_id "
        "ORDER BY domain_id,role,feature_domain_id"
    )
    updated = 0
    for row in rows:
        domain_id = int(row["domain_id"])
        role = str(row["role"])
        feature_id = int(row["feature_domain_id"])
        positive_mass = float(row["positive_mass"] or 0.0)
        negative_mass = float(row["negative_mass"] or 0.0)
        positive_count = int(row["positive_count"] or 0)
        negative_count = int(row["negative_count"] or 0)
        total_examples = positive_count + negative_count
        if total_examples <= 0:
            continue

        current = model.connection.execute(
            "SELECT weight FROM feature_weights "
            "WHERE domain_id=? AND role=? AND feature_domain_id=?",
            (domain_id, role, feature_id),
        ).fetchone()
        weight = 0.0 if current is None else float(current["weight"])
        probability = model._sigmoid(weight)
        gradient = (
            positive_mass * (1.0 - probability)
            - negative_mass * probability
        ) / total_examples - model.l2 * weight
        new_weight = max(-8.0, min(8.0, weight + model.learning_rate * gradient))

        if current is None:
            model.connection.execute(
                "INSERT INTO feature_weights(domain_id,role,feature_domain_id,"
                "weight,positive_count,negative_count) VALUES(?,?,?,?,?,?)",
                (
                    domain_id, role, feature_id, new_weight,
                    positive_count, negative_count,
                ),
            )
        else:
            model.connection.execute(
                "UPDATE feature_weights SET weight=?,"
                "positive_count=positive_count+?,negative_count=negative_count+? "
                "WHERE domain_id=? AND role=? AND feature_domain_id=?",
                (
                    new_weight, positive_count, negative_count,
                    domain_id, role, feature_id,
                ),
            )
        updated += 1

    model.connection.execute(f"DELETE FROM {EVENT_TABLE}")
    return updated


def run_document_batch(
    model: HELDynamicGraph,
    documents: list[dict[str, str]],
    *,
    epoch: int,
    batch_index: int,
    output_dir: Path,
    model_args: dict[str, Any],
    manifest_sha256: str,
    next_document_index: int,
    total_documents: int,
) -> tuple[dict[str, int], int, int, int, int, Path]:
    """Observe one document per process, reduce once, and commit one canonical batch."""
    work_dir = output_dir / (
        f"hel_dg03_epoch_{epoch:04d}_batch_{batch_index:06d}.work"
    )
    if work_dir.exists():
        # This directory can only belong to an uncommitted attempt. The canonical
        # RFS2 checkpoint is the authority and will be restored before this call.
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=False)

    worker_model_args = dict(model_args)
    worker_model_args["sense_min_occurrences"] = 1 << 60
    worker_model_args["sense_min_documents"] = 1 << 60

    input_paths: list[Path] = []
    database_paths: list[Path] = []
    try:
        model.connection.commit()
        model.connection.execute("PRAGMA wal_checkpoint(FULL)")
        model.connection.commit()
        print(
            f"incremental_batch_prepare_start epoch={epoch} batch={batch_index} "
            f"workers={len(documents)}",
            flush=True,
        )

        for worker_index, document in enumerate(documents):
            input_path = work_dir / f"worker_{worker_index:02d}.input.jsonl"
            input_record = json.dumps(
                document, ensure_ascii=False, separators=(",", ":")
            )
            input_path.write_text(input_record + "\n", encoding="utf-8")
            worker_db = work_dir / f"worker_{worker_index:02d}.sqlite3"
            create_worker_seed(model.database_path, worker_db, worker_model_args)
            input_paths.append(input_path)
            database_paths.append(worker_db)
            print(
                f"worker_seed_ready id={worker_index} database_bytes={worker_db.stat().st_size}",
                flush=True,
            )

        worker_results: dict[int, dict[str, Any]] = {}
        futures = {}
        print(
            f"incremental_batch_start epoch={epoch} batch={batch_index} "
            f"documents={len(documents)} workers={len(documents)} "
            f"canonical_next_document={next_document_index}/{total_documents}",
            flush=True,
        )

        with ProcessPoolExecutor(
            max_workers=len(documents),
            mp_context=get_context("spawn"),
        ) as executor:
            for worker_index, (input_path, database_path) in enumerate(
                zip(input_paths, database_paths)
            ):
                future = executor.submit(
                    process_worker_shard,
                    worker_index,
                    str(input_path),
                    str(database_path),
                    epoch,
                    worker_model_args,
                )
                futures[future] = worker_index

            for future in as_completed(futures):
                worker_index = futures[future]
                result = future.result()
                worker_results[worker_index] = result
                print(
                    f"incremental_worker_result id={worker_index} "
                    f"documents={result['documents']} "
                    f"sentences={result['sentences']} "
                    f"surfaces={result['surface_occurrences']} "
                    f"elapsed={result['elapsed_seconds']:.1f}s",
                    flush=True,
                )

        totals = {
            "documents": sum(int(row["documents"]) for row in worker_results.values()),
            "paragraphs": sum(int(row["paragraphs"]) for row in worker_results.values()),
            "sentences": sum(int(row["sentences"]) for row in worker_results.values()),
            "surface_occurrences": sum(
                int(row["surface_occurrences"]) for row in worker_results.values()
            ),
            "composite_units": sum(
                int(row["composite_units"]) for row in worker_results.values()
            ),
        }
        if totals["documents"] != len(documents):
            raise RuntimeError(
                f"Worker document count mismatch: {totals['documents']} "
                f"!= {len(documents)}"
            )

        with model.connection:
            merge_worker_shards(model, database_paths, epoch=epoch)
            relation_updates = apply_round_relation_events(model)
            new_senses = promote_sense_candidates(model, epoch=epoch)
            new_composites = model.promote_composites(epoch=epoch, commit=False)

            model.set_meta("active_epoch", epoch)
            model.set_meta("last_committed_document_index", next_document_index)
            model.set_meta("last_dataset_manifest_sha256", manifest_sha256)
            model.set_meta("training_executor", "hel.dynamic_growth.cpu_graph.v3")
            model.set_meta("training_workers", len(documents))
            model.set_meta("last_batch_index", batch_index)

            if next_document_index >= total_documents:
                model.set_meta("last_completed_epoch", epoch)

        print(
            f"incremental_reduction_complete epoch={epoch} batch={batch_index} "
            f"documents={totals['documents']} relation_updates={relation_updates} "
            f"new_senses={new_senses} new_composites={new_composites} "
            f"canonical_documents={next_document_index}/{total_documents}",
            flush=True,
        )
        return (
            totals,
            relation_updates,
            new_senses,
            new_composites,
            len(documents),
            work_dir,
        )
    except Exception:
        print(f"incremental_batch_preserved path={work_dir}", flush=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train HEL Dynamic Growth with parallel document workers, "
            "incremental canonical reduction, and mid-epoch RFS2 checkpoints."
        )
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("experiments/hel_fractal_01/data")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/hel_dynamic_growth_03")
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()

    raw_config: dict[str, Any] = {
        "learning_rate": 0.08,
        "l2": 0.015,
        "min_sense_fit": -0.12,
        "sense_min_occurrences": 4,
        "sense_min_documents": 2,
        "pair_min_occurrences": 3,
        "pair_min_documents": 2,
        "negative_samples": 1,
        "workers": 8,
        "epochs": 3,
        "checkpoint_name": "latest.rfs2",
        "checkpoint_executor": (
            "HELDynamicGraph + HEL DG 0.3 Incremental Multi-Process Executor"
        ),
        "rfs2_executor_id": "hel.dynamic_growth.cpu_graph.v3",
        "rfs2_executor_version": "0.3",
        "training_execution_mode": (
            "parallel_document_observation_incremental_canonical_reduction"
        ),
        "relation_weight_policy": "deterministic_round_aggregate_sparse_gradient",
        "in_epoch_weight_policy": "updated_after_each_document_batch",
        "growth_commit_policy": "after_each_document_batch",
        "rfs2_executor_capabilities": [
            "recursive_domain_lookup",
            "context_resolution",
            "evidence_retrieval",
            "parallel_document_observation",
            "incremental_sparse_relation_learning",
            "incremental_recursive_growth",
            "mid_epoch_rfs2_resume",
        ],
    }
    if args.config:
        loaded = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict) or not isinstance(loaded.get("training"), dict):
            raise ValueError("Config must contain a training object")
        raw_config.update(loaded["training"])

    epochs = int(args.epochs or raw_config["epochs"])
    requested_workers = int(args.workers or raw_config["workers"])
    raw_config["workers"] = requested_workers
    if epochs <= 0:
        raise ValueError("--epochs must be positive")
    if requested_workers <= 0 or requested_workers > MAX_WORKERS:
        raise ValueError(f"--workers must be between 1 and {MAX_WORKERS}")

    data_dir = args.data_dir.expanduser().resolve(strict=True)
    output_dir = args.output_dir.expanduser().resolve()
    if (
        data_dir == output_dir
        or data_dir in output_dir.parents
        or output_dir in data_dir.parents
    ):
        raise ValueError("Output directory must be separate from the dataset directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest, manifest_sha256 = load_dataset_manifest(data_dir)
    queue_path, queue_metadata = ensure_document_queue(
        data_dir, manifest, manifest_sha256, output_dir
    )
    total_documents = int(queue_metadata["document_count"])

    database_path = output_dir / "domain_graph.sqlite3"
    checkpoint_path = output_dir / str(raw_config["checkpoint_name"])
    start_epoch = 1
    next_document_index = 0
    next_batch_index = 1
    parent_revision: str | None = None

    if args.resume:
        resume_path = args.resume.expanduser().resolve(strict=True)
        database_path.unlink(missing_ok=True)
        for suffix in ("-wal", "-shm"):
            Path(str(database_path) + suffix).unlink(missing_ok=True)
        metadata = HELDynamicGraph.restore_rfs2_checkpoint(
            resume_path, database_path
        )
        if metadata.get("dataset_manifest_sha256") != manifest_sha256:
            raise ValueError("Resume checkpoint uses a different dataset manifest")

        saved_progress = metadata.get("training_progress")
        parent_revision = metadata.get(
            "checkpoint_revision", f"epoch-{int(metadata.get('epoch', 0)):08d}"
        )
        if isinstance(saved_progress, dict) and saved_progress:
            if saved_progress.get("queue_sha256") != queue_metadata["queue_sha256"]:
                raise ValueError("Resume checkpoint belongs to a different document queue")
            saved_epoch = int(saved_progress.get("epoch", metadata.get("epoch", 0)))
            if bool(saved_progress.get("epoch_complete", False)):
                start_epoch = saved_epoch + 1
                next_document_index = 0
                next_batch_index = 1
            else:
                start_epoch = saved_epoch
                next_document_index = int(
                    saved_progress.get("next_document_index", 0)
                )
                next_batch_index = int(saved_progress.get("next_batch_index", 1))
            if not 0 <= next_document_index <= total_documents:
                raise ValueError("Checkpoint document cursor is outside the training queue")
            if start_epoch == saved_epoch and next_document_index >= total_documents:
                raise ValueError(
                    "Checkpoint cursor reached the end but epoch_complete is false"
                )
        else:
            # Legacy DG 0.1/0.2 checkpoints were written only at epoch barriers.
            start_epoch = int(metadata.get("epoch", 0)) + 1
            next_document_index = 0
            next_batch_index = 1
    else:
        if database_path.exists() or checkpoint_path.exists():
            raise FileExistsError(
                f"Output already contains a graph or checkpoint: {output_dir}. "
                "Use a new output directory or resume from latest.rfs2."
            )

    if start_epoch > epochs:
        raise ValueError(
            f"Checkpoint already reached the requested target: next_epoch={start_epoch}, "
            f"target_epochs={epochs}. Increase --epochs to continue."
        )

    model_args = _model_args(raw_config)
    print("HEL Fractal Dynamic Growth 0.3 Incremental Multi-Process Executor")
    print("executor=parallel document observation + incremental canonical reducer")
    print("worker_topology=one document per isolated process per reduction batch")
    print("canonical_graph=one SQLite graph | workers=private disposable graph copies")
    print("growth=recursive evidence-gated promotion after every reduced batch")
    print("fixed_width=False | fixed_layers=False | fixed_vocabulary=False")
    print("fixed_context_window=False | recursive_composition=variable-depth")
    print(
        "RFS2=canonical graph snapshot as U8 tensor + FamilyGraph revision metadata; "
        "no new .rfs2/.rfsrf semantics"
    )
    print(f"dataset={data_dir}")
    print(f"manifest_sha256={manifest_sha256}")
    print(f"queue={queue_path} documents={total_documents}")
    print(f"workers_requested={requested_workers} | max_workers={MAX_WORKERS}")
    print(f"epochs={epochs} | starting_epoch={start_epoch}")
    print(f"starting_document={next_document_index}/{total_documents}")
    print(f"output={output_dir}")

    checkpoint_revision = parent_revision
    cleanup_committed_workdirs(
        output_dir,
        current_epoch=start_epoch,
        next_batch_index=next_batch_index,
    )
    started = time.time()
    with HELDynamicGraph(database_path, **model_args) as model:
        if not args.resume:
            initial_progress = {
                "format": "HEL_DG03_PROGRESS",
                "version": 1,
                "epoch": 1,
                "epoch_complete": False,
                "completed_documents": 0,
                "next_document_index": 0,
                "next_batch_index": 1,
                "total_documents": total_documents,
                "dataset_manifest_sha256": manifest_sha256,
                "queue_sha256": queue_metadata["queue_sha256"],
            }
            with model.connection:
                model.set_meta("active_epoch", 1)
                model.set_meta("last_committed_document_index", 0)
                model.set_meta("last_dataset_manifest_sha256", manifest_sha256)
                model.set_meta("training_executor", "hel.dynamic_growth.cpu_graph.v3")
            checkpoint_revision = "epoch-00000001-batch-000000"
            write_checkpoint_atomic(
                model,
                checkpoint_path,
                epoch=1,
                manifest_sha256=manifest_sha256,
                base_config=raw_config,
                progress=initial_progress,
                worker_count=0,
                revision=checkpoint_revision,
                parent_revision=None,
            )
            print("initial_checkpoint_ready; safe to interrupt and resume", flush=True)

        for epoch in range(start_epoch, epochs + 1):
            if epoch != start_epoch:
                next_document_index = 0
                next_batch_index = 1

            epoch_started = time.time()
            print(
                f"epoch_start epoch={epoch} next_document={next_document_index}/"
                f"{total_documents}",
                flush=True,
            )

            while next_document_index < total_documents:
                batch_documents = read_document_batch(
                    queue_path, next_document_index, requested_workers
                )
                if not batch_documents:
                    raise RuntimeError(
                        f"Training queue ended unexpectedly at index {next_document_index}"
                    )

                next_index = next_document_index + len(batch_documents)
                epoch_complete = next_index >= total_documents
                (
                    totals,
                    relation_updates,
                    new_senses,
                    new_composites,
                    actual_workers,
                    work_dir,
                ) = run_document_batch(
                    model,
                    batch_documents,
                    epoch=epoch,
                    batch_index=next_batch_index,
                    output_dir=output_dir,
                    model_args=model_args,
                    manifest_sha256=manifest_sha256,
                    next_document_index=next_index,
                    total_documents=total_documents,
                )

                revision = (
                    f"epoch-{epoch:08d}-batch-{next_batch_index:06d}"
                )
                progress = {
                    "format": "HEL_DG03_PROGRESS",
                    "version": 1,
                    "epoch": epoch,
                    "epoch_complete": epoch_complete,
                    "completed_documents": next_index,
                    "next_document_index": next_index,
                    "next_batch_index": next_batch_index + 1,
                    "total_documents": total_documents,
                    "dataset_manifest_sha256": manifest_sha256,
                    "queue_sha256": queue_metadata["queue_sha256"],
                    "last_batch_documents": len(batch_documents),
                    "last_batch_sentences": totals["sentences"],
                    "last_batch_surface_occurrences": totals["surface_occurrences"],
                    "last_batch_relation_updates": relation_updates,
                    "last_batch_new_senses": new_senses,
                    "last_batch_new_composites": new_composites,
                }
                write_checkpoint_atomic(
                    model,
                    checkpoint_path,
                    epoch=epoch,
                    manifest_sha256=manifest_sha256,
                    base_config=raw_config,
                    progress=progress,
                    worker_count=actual_workers,
                    revision=revision,
                    parent_revision=checkpoint_revision,
                )
                checkpoint_revision = revision
                shutil.rmtree(work_dir, ignore_errors=True)

                stats = model.statistics()
                print(
                    f"batch_committed epoch={epoch} batch={next_batch_index} "
                    f"documents={next_index}/{total_documents} "
                    f"sentences={totals['sentences']} "
                    f"surface_occurrences={totals['surface_occurrences']} "
                    f"relation_updates={relation_updates} "
                    f"new_senses={new_senses} new_composites={new_composites} "
                    f"domains={stats['domains']} "
                    f"relation_parameters={stats['relation_parameters']}",
                    flush=True,
                )
                next_document_index = next_index
                next_batch_index += 1

            print(
                f"epoch={epoch} complete documents={total_documents} "
                f"elapsed={time.time() - epoch_started:.1f}s "
                f"checkpoint={checkpoint_path}",
                flush=True,
            )

        validation = evaluate_validation(model, data_dir, manifest)
        print("validation lexical coverage (not a semantic score):", flush=True)
        for language, metrics in validation.items():
            print(
                f"{language}: known_surface_rate={metrics['known_surface_rate']:.4f} "
                f"known={int(metrics['known_surfaces'])} "
                f"total={int(metrics['total_surfaces'])}",
                flush=True,
            )
        print("final graph statistics:", flush=True)
        for key, value in model.statistics().items():
            print(f"{key}={value}", flush=True)
        print(f"checkpoint={checkpoint_path}", flush=True)
        print(f"family_graph={checkpoint_path.with_suffix('.family.json')}", flush=True)
        print(f"total_elapsed={time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
