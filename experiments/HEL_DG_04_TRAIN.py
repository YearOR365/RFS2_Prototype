from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable

from experiments.HEL_DG_01_MODEL import HELDynamicGraph
from experiments.HEL_DG_02_EXECUTOR import promote_sense_candidates
from experiments.HEL_DG_01_TRAIN import evaluate_validation, load_dataset_manifest
from experiments.HEL_DG_03_TRAIN import (
    ensure_document_queue,
    read_document_batch,
)
from experiments.HEL_DG_04_RESOURCE_EXECUTOR import (
    MAX_WORKERS,
    ResourcePlan,
    ResourcePlanner,
    apply_relation_events_resource_aware,
    merge_worker_shards_with_progress,
    process_worker_document,
    seed_worker_pool,
    terminate_process_pool,
)
from rfs2.reader import RFS2Reader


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


def _log(message: str) -> None:
    print(message, flush=True)


def _configure_native_thread_caps() -> None:
    """One native BLAS/OpenMP thread per worker; process count owns CPU parallelism."""
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, indent=2
    ).encode("utf-8")
    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _write_checkpoint_atomic(
    model: HELDynamicGraph,
    checkpoint_path: Path,
    *,
    epoch: int,
    manifest_sha256: str,
    base_config: dict[str, Any],
    progress: dict[str, Any],
    worker_count: int,
    requested_workers: str,
    resource_plan: ResourcePlan,
    revision: str,
    parent_revision: str | None,
) -> None:
    pending_path = checkpoint_path.with_name(
        checkpoint_path.stem + ".pending" + checkpoint_path.suffix
    )
    pending_family = pending_path.with_suffix(".family.json")
    pending_snapshot = pending_path.with_suffix(
        pending_path.suffix + ".snapshot.sqlite3"
    )
    final_family = checkpoint_path.with_suffix(".family.json")

    pending_path.unlink(missing_ok=True)
    pending_family.unlink(missing_ok=True)
    pending_snapshot.unlink(missing_ok=True)

    config = dict(base_config)
    config["workers"] = int(worker_count)
    config["workers_requested"] = (
        int(requested_workers)
        if requested_workers != "auto"
        else int(base_config.get("maximum_workers", worker_count))
    )
    config["workers_requested_mode"] = requested_workers
    config["resource_policy"] = {
        "cpu_fraction_cap": 0.75,
        "ram_fraction_cap": 0.75,
        "gpu_vram_fraction_cap": 0.75,
        "dynamic_per_batch_detection": True,
        "resource_plan": resource_plan.to_dict(),
    }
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

    # RFS2 is the durable commit point. Verify its manifest/chunks and cursor
    # before replacing the previous known-good checkpoint.
    with RFS2Reader(pending_path) as reader:
        reader.verify_integrity()
        metadata = reader.manifest.get("model", {})
        if metadata.get("training_progress") != progress:
            raise ValueError("RFS2 checkpoint progress metadata did not round-trip")
        if metadata.get("checkpoint_revision") != revision:
            raise ValueError("RFS2 checkpoint revision metadata did not round-trip")

    os.replace(pending_path, checkpoint_path)
    if pending_family.exists():
        os.replace(pending_family, final_family)
    _write_json_atomic(
        checkpoint_path.with_name("resources.latest.json"),
        {
            "checkpoint_revision": revision,
            "training_progress": progress,
            "resource_plan": resource_plan.to_dict(),
            "worker_count": worker_count,
            "requested_workers": requested_workers,
            "resource_caps": {
                "cpu": 0.75,
                "ram": 0.75,
                "gpu_vram": 0.75,
            },
        },
    )
    _log(
        f"checkpoint_committed path={checkpoint_path} revision={revision} "
        f"epoch={epoch} next_document={progress['next_document_index']}/"
        f"{progress['total_documents']} epoch_complete={progress['epoch_complete']} "
        f"workers={worker_count}"
    )


def _cleanup_dg04_workdirs(
    output_dir: Path,
    *,
    current_epoch: int,
    next_batch_index: int,
) -> None:
    for work_dir in output_dir.glob("hel_dg04_epoch_*_batch_*.work"):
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


def _model_sqlite_budget(model: HELDynamicGraph, plan: ResourcePlan) -> None:
    cache_kib = max(32, int(plan.sqlite_canonical_cache_mib) * 1024)
    model.connection.execute(f"PRAGMA cache_size=-{cache_kib}")
    model.connection.execute("PRAGMA temp_store=FILE")
    # SQLite may use auxiliary sort workers when built with worker-thread support.
    # This never permits concurrent writes to the canonical graph.
    try:
        model.connection.execute(
            f"PRAGMA threads={max(1, int(round(plan.cpu_budget_equivalents)))}"
        )
    except Exception as exc:
        _log(f"sqlite_parallel_sort_unavailable reason={type(exc).__name__}")


def _load_reusable_worker_results(
    work_dir: Path,
    documents: list[dict[str, str]],
    *,
    epoch: int,
) -> tuple[dict[int, dict[str, Any]] | None, str | None]:
    """Reuse only fully committed worker shards from an interrupted reducer batch."""
    if not work_dir.is_dir():
        return None, "work_directory_missing"

    results: dict[int, dict[str, Any]] = {}
    try:
        for worker_index, document in enumerate(documents):
            input_path = work_dir / f"worker_{worker_index:02d}.input.jsonl"
            database_path = work_dir / f"worker_{worker_index:02d}.sqlite3"
            if not input_path.is_file() or not database_path.is_file():
                return None, f"worker_{worker_index}_files_missing"

            saved_input = json.loads(input_path.read_text(encoding="utf-8"))
            if saved_input != document:
                return None, f"worker_{worker_index}_input_mismatch"

            connection = sqlite3.connect(str(database_path))
            try:
                integrity = str(
                    connection.execute("PRAGMA integrity_check").fetchone()[0]
                )
                if integrity.lower() != "ok":
                    return None, f"worker_{worker_index}_integrity={integrity}"

                source_rows = connection.execute(
                    "SELECT source_id,source_sha256,language,split,last_epoch,byte_count "
                    "FROM training_sources"
                ).fetchall()
                expected_source = (
                    str(document["source_id"]),
                    str(document["source_sha256"]),
                    str(document["language"]),
                    "train",
                    int(epoch),
                    len(str(document["text"]).encode("utf-8")),
                )
                if len(source_rows) != 1 or tuple(source_rows[0]) != expected_source:
                    return None, f"worker_{worker_index}_source_not_committed"

                document_contexts = int(connection.execute(
                    "SELECT COUNT(*) FROM context_records "
                    "WHERE source_id=? AND source_sha256=? AND kind='document'",
                    (expected_source[0], expected_source[1]),
                ).fetchone()[0])
                if document_contexts != 1:
                    return None, f"worker_{worker_index}_document_context_missing"

                context_counts = {
                    str(row[0]): int(row[1])
                    for row in connection.execute(
                        "SELECT kind,COUNT(*) FROM context_records "
                        "WHERE source_id=? AND source_sha256=? GROUP BY kind",
                        (expected_source[0], expected_source[1]),
                    )
                }
                surface_occurrences = int(connection.execute(
                    "SELECT COUNT(*) FROM context_members m "
                    "JOIN context_records c ON c.context_domain_id=m.context_id "
                    "WHERE c.source_id=? AND c.source_sha256=? AND m.role='surface'",
                    (expected_source[0], expected_source[1]),
                ).fetchone()[0])
                composite_units = int(connection.execute(
                    "SELECT COUNT(*) FROM context_members m "
                    "JOIN context_records c ON c.context_domain_id=m.context_id "
                    "WHERE c.source_id=? AND c.source_sha256=? "
                    "AND m.role='unit' AND m.surface_id IS NULL",
                    (expected_source[0], expected_source[1]),
                ).fetchone()[0])

                event_table = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' "
                    "AND name='dg02_relation_events_v2'"
                ).fetchone()
                if event_table is None:
                    return None, f"worker_{worker_index}_relation_events_missing"

                results[worker_index] = {
                    "documents": 1,
                    "paragraphs": context_counts.get("paragraph", 0),
                    "sentences": context_counts.get("sentence", 0),
                    "surface_occurrences": surface_occurrences,
                    "composite_units": composite_units,
                    "elapsed_seconds": 0.0,
                }
            finally:
                connection.close()
    except Exception as exc:
        return None, f"{type(exc).__name__}:{exc}"

    if len(results) != len(documents):
        return None, "worker_result_count_mismatch"
    return results, None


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
    resource_plan: ResourcePlan,
    planner: ResourcePlanner,
) -> tuple[dict[str, int], int, int, int, int, str, Path]:
    """Parallel observations, one canonical reduction/learning transaction."""
    worker_count = len(documents)
    if worker_count != resource_plan.workers:
        raise ValueError(
            f"Resource plan/document mismatch: {resource_plan.workers} != {worker_count}"
        )

    work_dir = output_dir / (
        f"hel_dg04_epoch_{epoch:04d}_batch_{batch_index:06d}.work"
    )
    input_paths = [
        work_dir / f"worker_{worker_index:02d}.input.jsonl"
        for worker_index in range(worker_count)
    ]
    database_paths = [
        work_dir / f"worker_{worker_index:02d}.sqlite3"
        for worker_index in range(worker_count)
    ]

    reusable_totals, reuse_reason = _load_reusable_worker_results(
        work_dir, documents, epoch=epoch
    )
    if reusable_totals is None:
        if work_dir.exists():
            _log(
                f"worker_shard_reuse_rejected path={work_dir} "
                f"reason={reuse_reason}; preserving old work directory"
            )
            preserved_dir = work_dir.with_name(work_dir.name + ".preserved")
            suffix = 1
            while preserved_dir.exists():
                preserved_dir = work_dir.with_name(
                    work_dir.name + f".preserved.{suffix}"
                )
                suffix += 1
            work_dir.replace(preserved_dir)
        work_dir.mkdir(parents=True, exist_ok=False)
    else:
        _log(
            f"worker_shards_reuse_validated workers={worker_count} "
            f"path={work_dir}; skipping document reprocessing"
        )

    worker_model_args = dict(model_args)
    worker_model_args["sense_min_occurrences"] = 1 << 60
    worker_model_args["sense_min_documents"] = 1 << 60

    try:
        model.connection.commit()
        _model_sqlite_budget(model, resource_plan)
        model.connection.execute("PRAGMA wal_checkpoint(FULL)")
        model.connection.commit()

        if reusable_totals is None:
            for worker_index, document in enumerate(documents):
                input_record = json.dumps(
                    document, ensure_ascii=False, separators=(",", ":")
                )
                input_paths[worker_index].write_text(
                    input_record + "\n", encoding="utf-8"
                )

        process_commit_mib = (
            "unknown"
            if resource_plan.process_private_commit_bytes is None
            else str(resource_plan.process_private_commit_bytes // (1024 * 1024))
        )
        _log(
            f"resource_plan epoch={epoch} batch={batch_index} "
            f"cpu_allowed={resource_plan.cpu_logical_allowed} "
            f"cpu_busy={resource_plan.cpu_utilization:.1%} "
            f"cpu_budget={resource_plan.cpu_rate_percent:.1f}% "
            f"workers={worker_count} "
            f"ram_free_mib={resource_plan.ram_available_bytes // (1024*1024)} "
            f"ram_budget_mib={resource_plan.ram_budget_bytes // (1024*1024)} "
            f"commit_total_mib={resource_plan.commit_total_bytes // (1024*1024)} "
            f"commit_free_mib={resource_plan.commit_available_bytes // (1024*1024)} "
            f"commit_budget_mib={resource_plan.commit_budget_bytes // (1024*1024)} "
            f"process_commit_mib={process_commit_mib} "
            f"job_memory_cap_mib={resource_plan.job_memory_cap_bytes // (1024*1024)} "
            f"worker_estimate_mib={resource_plan.ram_estimated_per_worker_bytes // (1024*1024)} "
            f"sqlite_cache_mib={resource_plan.sqlite_worker_cache_mib} "
            f"gpu={resource_plan.gpu_name or 'CPU fallback'} "
            f"gpu_free_mib={resource_plan.gpu_free_bytes // (1024*1024)} "
            f"gpu_budget_mib={resource_plan.gpu_budget_bytes // (1024*1024)} "
            f"enforcement={resource_plan.enforcement}"
        )
        for warning in resource_plan.warnings:
            _log(f"resource_warning {warning}")

        if reusable_totals is not None:
            totals_by_worker = reusable_totals
            for worker_index, result in sorted(totals_by_worker.items()):
                _log(
                    f"incremental_worker_reused id={worker_index} "
                    f"documents={result['documents']} "
                    f"sentences={result['sentences']} "
                    f"surfaces={result['surface_occurrences']}"
                )
            _log(
                f"incremental_workers_reused workers={worker_count} "
                f"elapsed=0.0s"
            )
        else:
            # Preparing each isolated shard is itself parallel. The 8.7M-row
            # feature_weights table is not copied: workers query the frozen canonical
            # table read-only and store only local relation deltas.
            seed_started = time.perf_counter()
            _log(
                f"worker_seed_pool_start workers={worker_count} "
                f"feature_weights_copy=False shared_read_only=True"
            )
            seed_worker_pool(
                model.database_path,
                database_paths,
                worker_model_args,
                workers=worker_count,
                cache_mib=resource_plan.sqlite_worker_cache_mib,
                log=_log,
            )
            _log(
                f"worker_seed_pool_complete elapsed={time.perf_counter() - seed_started:.1f}s"
            )

            totals_by_worker: dict[int, dict[str, Any]] = {}
            futures = {}
            _log(
                f"incremental_batch_start epoch={epoch} batch={batch_index} "
                f"documents={worker_count} workers={worker_count} "
                f"canonical_next_document={next_document_index}/{total_documents}"
            )
            worker_started = time.perf_counter()
            executor = ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=get_context("spawn"),
            )
            try:
                for worker_index, (input_path, database_path) in enumerate(
                    zip(input_paths, database_paths)
                ):
                    future = executor.submit(
                        process_worker_document,
                        worker_index,
                        str(input_path),
                        str(database_path),
                        str(model.database_path),
                        epoch,
                        worker_model_args,
                        resource_plan.sqlite_worker_cache_mib,
                    )
                    futures[future] = worker_index

                for future in as_completed(futures):
                    worker_index = futures[future]
                    result = future.result()
                    totals_by_worker[worker_index] = result
                    _log(
                        f"incremental_worker_result id={worker_index} "
                        f"documents={result['documents']} "
                        f"sentences={result['sentences']} "
                        f"surfaces={result['surface_occurrences']} "
                        f"elapsed={result['elapsed_seconds']:.1f}s"
                    )
            except BaseException:
                _log(
                    f"worker_pool_interrupted_or_failed epoch={epoch} batch={batch_index}; "
                    "terminating remaining workers; canonical graph remains unchanged"
                )
                terminate_process_pool(executor)
                raise
            else:
                executor.shutdown(wait=True)

            _log(
                f"incremental_workers_complete workers={worker_count} "
                f"elapsed={time.perf_counter() - worker_started:.1f}s"
            )

        totals = {
            "documents": sum(int(row["documents"]) for row in totals_by_worker.values()),
            "paragraphs": sum(int(row["paragraphs"]) for row in totals_by_worker.values()),
            "sentences": sum(int(row["sentences"]) for row in totals_by_worker.values()),
            "surface_occurrences": sum(
                int(row["surface_occurrences"]) for row in totals_by_worker.values()
            ),
            "composite_units": sum(
                int(row["composite_units"]) for row in totals_by_worker.values()
            ),
        }
        if totals["documents"] != worker_count:
            raise RuntimeError(
                f"Worker document count mismatch: {totals['documents']} != {worker_count}"
            )

        # Refresh hardware telemetry after workers exit. Other applications may
        # have claimed RAM/VRAM while the documents were being processed.
        resource_plan = planner.refresh_memory(resource_plan)
        # The outer ResourcePlanner owns the Windows Job Object. The refreshed
        # snapshot is only used to bound GPU/host chunk sizes for this reducer.
        _log(
            f"resource_refresh_before_reducer cpu_busy={resource_plan.cpu_utilization:.1%} "
            f"cpu_job_cap={resource_plan.cpu_rate_percent:.2f}% "
            f"ram_budget_mib={resource_plan.ram_budget_bytes // (1024*1024)} "
            f"job_memory_cap_mib={resource_plan.job_memory_cap_bytes // (1024*1024)} "
            f"gpu_budget_mib={resource_plan.gpu_budget_bytes // (1024*1024)} "
            f"gpu={resource_plan.gpu_name or 'CPU fallback'} "
            f"enforcement={resource_plan.enforcement}"
        )

        _log(
            f"incremental_reduction_start epoch={epoch} batch={batch_index} "
            f"workers={worker_count} canonical_writer=single_transaction"
        )
        relation_backend = "not_started"
        with model.connection:
            merge_worker_shards_with_progress(
                model,
                database_paths,
                epoch=epoch,
                log=_log,
            )
            relation_updates, relation_backend = apply_relation_events_resource_aware(
                model,
                resource_plan,
                log=_log,
            )
            new_senses = promote_sense_candidates(model, epoch=epoch)
            new_composites = model.promote_composites(epoch=epoch, commit=False)

            model.set_meta("active_epoch", epoch)
            model.set_meta("last_committed_document_index", next_document_index)
            model.set_meta("last_dataset_manifest_sha256", manifest_sha256)
            model.set_meta("training_executor", "hel.dynamic_growth.cpu_graph.v4")
            model.set_meta("training_workers", worker_count)
            model.set_meta("last_batch_index", batch_index)
            model.set_meta("last_relation_backend", relation_backend)
            model.set_meta(
                "last_resource_policy",
                json.dumps(resource_plan.to_dict(), sort_keys=True),
            )
            if next_document_index >= total_documents:
                model.set_meta("last_completed_epoch", epoch)

        _log(
            f"incremental_reduction_complete epoch={epoch} batch={batch_index} "
            f"documents={totals['documents']} relation_updates={relation_updates} "
            f"relation_backend={relation_backend} "
            f"new_senses={new_senses} new_composites={new_composites} "
            f"canonical_documents={next_document_index}/{total_documents}"
        )
        return (
            totals,
            relation_updates,
            new_senses,
            new_composites,
            worker_count,
            relation_backend,
            work_dir,
        )
    except BaseException:
        _log(f"incremental_batch_preserved path={work_dir}")
        raise


def _plan_batch(
    planner: ResourcePlanner,
    queue_path: Path,
    next_document_index: int,
    requested_workers: str,
    base_database: Path,
) -> tuple[list[dict[str, str]], ResourcePlan]:
    # First get a CPU/RAM capacity bound without loading a large queue window.
    placeholder = [{"text": ""} for _ in range(MAX_WORKERS)]
    capacity_plan = planner.plan_batch(
        placeholder,
        requested_workers=requested_workers,
        base_database=base_database,
    )
    candidates = read_document_batch(
        queue_path, next_document_index, max(1, capacity_plan.workers)
    )
    if not candidates:
        return [], capacity_plan

    plan = planner.plan_batch(
        candidates,
        requested_workers=requested_workers,
        base_database=base_database,
    )
    selected = candidates[:plan.workers]
    if len(selected) != plan.workers:
        plan = planner.plan_batch(
            selected,
            requested_workers=str(len(selected)),
            base_database=base_database,
        )
    return selected, plan


def main() -> None:
    raise SystemExit(
        "HEL DG 0.4 is frozen: this trainer writes its canonical graph through "
        "SQLite and is not an allowed training path anymore. Do not start a new "
        "DG04 run or resume it as a training backend. Preserve the existing "
        "latest.rfs2 and domain_graph.sqlite3 until a verified read-only "
        "migration has committed the required tensors into the RFS2-native "
        "store. Use rfs2.hel_native_store.RFS2HelStore for new durable state."
    )

    parser = argparse.ArgumentParser(
        description=(
            "HEL DG 0.4: adaptive CPU/RAM/CUDA budgets, shared read-only base weights, "
            "parallel workers and incremental canonical growth."
        )
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("experiments/hel_fractal_01/data")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/hel_dynamic_growth_04")
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--workers", type=str)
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
        "workers": "auto",
        "epochs": 3,
        "checkpoint_name": "latest.rfs2",
        "checkpoint_executor": (
            "HELDynamicGraph + HEL DG 0.4 Adaptive Resource Executor"
        ),
        "rfs2_executor_id": "hel.dynamic_growth.cpu_graph.v4",
        "rfs2_executor_version": "0.4",
        "training_execution_mode": (
            "adaptive_parallel_observation_shared_weights_incremental_reducer"
        ),
        "relation_weight_policy": "chunked_sparse_gradient_cuda_or_numpy",
        "in_epoch_weight_policy": "updated_after_each_resource_sized_batch",
        "growth_commit_policy": "after_each_document_batch",
        "rfs2_executor_capabilities": [
            "recursive_domain_lookup",
            "context_resolution",
            "evidence_retrieval",
            "adaptive_cpu_parallel_document_observation",
            "shared_read_only_relation_weights",
            "cuda_sparse_relation_gradient",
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
    requested_workers = str(args.workers or raw_config.get("workers", "auto")).lower()
    if epochs <= 0:
        raise ValueError("--epochs must be positive")
    if requested_workers != "auto":
        requested_int = int(requested_workers)
        if requested_int <= 0 or requested_int > MAX_WORKERS:
            raise ValueError(f"--workers must be 'auto' or between 1 and {MAX_WORKERS}")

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
            # DG 0.1/0.2 legacy checkpoints are epoch-boundary checkpoints.
            start_epoch = int(metadata.get("epoch", 0)) + 1
            next_document_index = 0
            next_batch_index = 1
    else:
        if database_path.exists() or checkpoint_path.exists():
            raise FileExistsError(
                f"Output already contains a graph or checkpoint: {output_dir}. "
                "Resume from latest.rfs2 or choose a new output directory."
            )

    if start_epoch > epochs:
        raise ValueError(
            f"Checkpoint already reached target epoch {start_epoch - 1}; "
            f"increase --epochs above {epochs}."
        )

    model_args = _model_args(raw_config)
    planner = ResourcePlanner(
        cpu_fraction=0.75,
        memory_fraction=0.75,
        gpu_fraction=0.75,
        maximum_workers=int(raw_config.get("maximum_workers", MAX_WORKERS)),
    )
    _cleanup_dg04_workdirs(
        output_dir,
        current_epoch=start_epoch,
        next_batch_index=next_batch_index,
    )
    # DG03 scratch is left untouched for diagnosis; only DG04 scratch whose
    # reducer batch is already in latest.rfs2 is eligible for cleanup.
    _log("HEL Fractal Dynamic Growth 0.4 Adaptive Resource Executor")
    _log("architecture=recursive variable-domain HEL graph; no fixed width/layers/vocabulary/window")
    _log("RFS2=Archive + Family revision + Reader integrity; HEL graph remains U8 tensor payload")
    _log("resource_caps=up to 75% of currently idle CPU, currently available RAM and free CUDA VRAM")
    _log("worker_policy=automatic; process-tree CPU/RAM caps applied where Windows Job Object is available")
    _log("gpu_scope=CUDA accelerates sparse relation-gradient chunks; SQLite graph/provenance remains CPU")
    _configure_native_thread_caps()
    _log(f"dataset={data_dir}")
    _log(f"manifest_sha256={manifest_sha256}")
    _log(f"queue={queue_path} documents={total_documents}")
    _log(f"workers_requested={requested_workers}")
    _log(f"epochs={epochs} | starting_epoch={start_epoch}")
    _log(f"starting_document={next_document_index}/{total_documents}")
    _log(f"output={output_dir}")

    checkpoint_revision = parent_revision
    started = time.time()
    try:
        with HELDynamicGraph(database_path, **model_args) as model:
            if not args.resume:
                initial_plan = planner.plan_batch(
                    [],
                    requested_workers=requested_workers,
                    base_database=database_path,
                )
                initial_progress = {
                    "format": "HEL_DG04_PROGRESS",
                    "version": 1,
                    "epoch": 1,
                    "epoch_complete": False,
                    "completed_documents": 0,
                    "next_document_index": 0,
                    "next_batch_index": 1,
                    "total_documents": total_documents,
                    "dataset_manifest_sha256": manifest_sha256,
                    "queue_sha256": queue_metadata["queue_sha256"],
                    "resource_plan": initial_plan.to_dict(),
                }
                with model.connection:
                    model.set_meta("active_epoch", 1)
                    model.set_meta("last_committed_document_index", 0)
                    model.set_meta("last_dataset_manifest_sha256", manifest_sha256)
                    model.set_meta("training_executor", "hel.dynamic_growth.cpu_graph.v4")
                checkpoint_revision = "epoch-00000001-batch-000000"
                _write_checkpoint_atomic(
                    model,
                    checkpoint_path,
                    epoch=1,
                    manifest_sha256=manifest_sha256,
                    base_config=raw_config,
                    progress=initial_progress,
                    worker_count=0,
                    requested_workers=requested_workers,
                    resource_plan=initial_plan,
                    revision=checkpoint_revision,
                    parent_revision=None,
                )
                _log("initial_checkpoint_ready; safe to interrupt and resume")

            for epoch in range(start_epoch, epochs + 1):
                if epoch != start_epoch:
                    next_document_index = 0
                    next_batch_index = 1

                epoch_started = time.time()
                _log(
                    f"epoch_start epoch={epoch} next_document={next_document_index}/"
                    f"{total_documents}"
                )

                while next_document_index < total_documents:
                    batch_documents, resource_plan = _plan_batch(
                        planner,
                        queue_path,
                        next_document_index,
                        requested_workers,
                        database_path,
                    )
                    if not batch_documents:
                        raise RuntimeError(
                            f"Training queue ended at document {next_document_index}"
                        )

                    next_index = next_document_index + len(batch_documents)
                    epoch_complete = next_index >= total_documents
                    (
                        totals,
                        relation_updates,
                        new_senses,
                        new_composites,
                        actual_workers,
                        relation_backend,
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
                        resource_plan=resource_plan,
                        planner=planner,
                    )

                    revision = f"epoch-{epoch:08d}-batch-{next_batch_index:06d}"
                    progress = {
                        "format": "HEL_DG04_PROGRESS",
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
                        "relation_backend": relation_backend,
                        "resource_plan": resource_plan.to_dict(),
                    }
                    _write_checkpoint_atomic(
                        model,
                        checkpoint_path,
                        epoch=epoch,
                        manifest_sha256=manifest_sha256,
                        base_config=raw_config,
                        progress=progress,
                        worker_count=actual_workers,
                        requested_workers=requested_workers,
                        resource_plan=resource_plan,
                        revision=revision,
                        parent_revision=checkpoint_revision,
                    )
                    checkpoint_revision = revision
                    shutil.rmtree(work_dir, ignore_errors=True)

                    stats = model.statistics()
                    _log(
                        f"batch_committed epoch={epoch} batch={next_batch_index} "
                        f"documents={next_index}/{total_documents} "
                        f"sentences={totals['sentences']} "
                        f"surface_occurrences={totals['surface_occurrences']} "
                        f"relation_updates={relation_updates} "
                        f"relation_backend={relation_backend} "
                        f"new_senses={new_senses} new_composites={new_composites} "
                        f"domains={stats['domains']} "
                        f"relation_parameters={stats['relation_parameters']}"
                    )
                    next_document_index = next_index
                    next_batch_index += 1

                _log(
                    f"epoch={epoch} complete documents={total_documents} "
                    f"elapsed={time.time() - epoch_started:.1f}s "
                    f"checkpoint={checkpoint_path}"
                )

            validation = evaluate_validation(model, data_dir, manifest)
            _log("validation lexical coverage (not a semantic score):")
            for language, metrics in validation.items():
                _log(
                    f"{language}: known_surface_rate={metrics['known_surface_rate']:.4f} "
                    f"known={int(metrics['known_surfaces'])} "
                    f"total={int(metrics['total_surfaces'])}"
                )
            _log("final graph statistics:")
            for key, value in model.statistics().items():
                _log(f"{key}={value}")
            _log(f"checkpoint={checkpoint_path}")
            _log(f"family_graph={checkpoint_path.with_suffix('.family.json')}")
            _log(f"total_elapsed={time.time() - started:.1f}s")
    finally:
        planner.close()


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
