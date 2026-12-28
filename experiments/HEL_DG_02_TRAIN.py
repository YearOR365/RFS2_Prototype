from __future__ import annotations

import argparse
import json
import shutil
import tempfile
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
    apply_relation_events,
    create_worker_seed,
    merge_worker_shards,
    process_worker_shard,
    promote_sense_candidates,
    stage_documents,
)

MAX_WORKERS = 8


def _model_args(config: dict[str, Any]) -> dict[str, Any]:
    return {
        key: config[key]
        for key in (
            "learning_rate", "l2", "min_sense_fit",
            "sense_min_occurrences", "sense_min_documents",
            "pair_min_occurrences", "pair_min_documents", "negative_samples",
        )
    }


def _documents(
    data_dir: Path,
    manifest: dict[str, Any],
) -> Iterator[tuple[str, str, str, str]]:
    for language in LANGUAGES:
        for source_id, source_sha, text in iter_source_documents(
            data_dir, manifest, language, "train"
        ):
            yield language, source_id, source_sha, text


def run_parallel_epoch(
    model: HELDynamicGraph,
    *,
    data_dir: Path,
    manifest: dict[str, Any],
    epoch: int,
    requested_workers: int,
    model_args: dict[str, Any],
    output_dir: Path,
    manifest_sha: str,
) -> tuple[dict[str, int], int, int, int, int]:
    work_dir = Path(
        tempfile.mkdtemp(prefix=f"hel_dg02_epoch_{epoch:04d}_", dir=output_dir)
    )
    succeeded = False
    try:
        input_paths = stage_documents(
            _documents(data_dir, manifest), work_dir, requested_workers
        )
        worker_count = len(input_paths)
        worker_model_args = dict(model_args)
        worker_model_args["sense_min_occurrences"] = 1 << 60
        worker_model_args["sense_min_documents"] = 1 << 60

        model.connection.commit()
        model.connection.execute("PRAGMA wal_checkpoint(FULL)")
        model.connection.commit()

        database_paths: list[Path] = []
        for index in range(worker_count):
            worker_db = work_dir / f"worker_{index:02d}.sqlite3"
            create_worker_seed(model.database_path, worker_db, worker_model_args)
            database_paths.append(worker_db)

        futures = {}
        worker_totals: dict[int, dict[str, Any]] = {}
        print(
            f"parallel_executor_start workers={worker_count} "
            f"epoch={epoch} reducer=single_canonical_writer",
            flush=True,
        )
        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=get_context("spawn"),
        ) as executor:
            for index, (input_path, database_path) in enumerate(
                zip(input_paths, database_paths)
            ):
                future = executor.submit(
                    process_worker_shard,
                    index,
                    str(input_path),
                    str(database_path),
                    epoch,
                    worker_model_args,
                )
                futures[future] = index

            for future in as_completed(futures):
                index = futures[future]
                result = future.result()
                worker_totals[index] = result
                print(
                    f"parallel_worker_result id={index} "
                    f"documents={result['documents']} "
                    f"sentences={result['sentences']} "
                    f"elapsed={result['elapsed_seconds']:.1f}s",
                    flush=True,
                )

        totals = {
            "documents": sum(int(row["documents"]) for row in worker_totals.values()),
            "paragraphs": sum(int(row["paragraphs"]) for row in worker_totals.values()),
            "sentences": sum(int(row["sentences"]) for row in worker_totals.values()),
            "surface_occurrences": sum(
                int(row["surface_occurrences"]) for row in worker_totals.values()
            ),
            "composite_units": sum(
                int(row["composite_units"]) for row in worker_totals.values()
            ),
        }

        # One canonical epoch transaction: either graph merge, batch learning
        # and evidence-gated growth all commit, or none of them do.
        with model.connection:
            merge_worker_shards(model, database_paths, epoch=epoch)
            relation_batch_updates = apply_relation_events(model)
            new_senses = promote_sense_candidates(model, epoch=epoch)
            new_composites = model.promote_composites(epoch=epoch, commit=False)
            model.set_meta("active_epoch", epoch)
            model.set_meta("last_dataset_manifest_sha256", manifest_sha)
            model.set_meta("last_completed_epoch", epoch)
            model.set_meta("training_executor", "hel.dynamic_growth.cpu_graph.v2")
            model.set_meta("training_workers", worker_count)
        succeeded = True
        print(
            f"parallel_reduction_complete documents={totals['documents']} "
            f"relation_batch_updates={relation_batch_updates} "
            f"new_sense_domains={new_senses} "
            f"new_composite_domains={new_composites}",
            flush=True,
        )
        return totals, relation_batch_updates, new_senses, new_composites, worker_count
    finally:
        if succeeded:
            shutil.rmtree(work_dir, ignore_errors=True)
        else:
            print(
                f"parallel_work_preserved path={work_dir} "
                "canonical graph was not checkpointed for this epoch",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train HEL Fractal Dynamic Growth 0.2 with process-isolated workers."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("experiments/hel_fractal_01/data"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/hel_dynamic_growth_02")
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--overwrite", action="store_true")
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
        "checkpoint_executor": "HELDynamicGraph + HEL DG 0.2 Multi-Process Executor",
        "rfs2_executor_id": "hel.dynamic_growth.cpu_graph.v2",
        "rfs2_executor_version": "0.2",
        "training_execution_mode": "isolated_document_shards_batch_relation_reducer",
        "relation_weight_policy": "deterministic_per_shard_minibatch_gradient",
        "in_epoch_weight_policy": "frozen_during_parallel_observation",
        "growth_commit_policy": "single_sqlite_epoch_transaction",
        "rfs2_executor_capabilities": [
            "recursive_domain_lookup",
            "context_resolution",
            "evidence_retrieval",
            "parallel_document_observation",
            "batch_sparse_relation_learning",
            "epoch_barrier_recursive_growth",
        ],
    }
    if args.config:
        loaded = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict) or not isinstance(loaded.get("training"), dict):
            raise ValueError("Config must contain a training object")
        raw_config.update(loaded["training"])

    epochs = int(args.epochs or raw_config["epochs"])
    requested_workers = int(args.workers or raw_config["workers"])
    if epochs <= 0:
        raise ValueError("--epochs must be positive")
    if requested_workers <= 0 or requested_workers > MAX_WORKERS:
        raise ValueError(f"--workers must be between 1 and {MAX_WORKERS}")

    data_dir = args.data_dir.expanduser().resolve(strict=True)
    output_dir = args.output_dir.expanduser().resolve()
    if data_dir == output_dir or data_dir in output_dir.parents or output_dir in data_dir.parents:
        raise ValueError("Output directory must be separate from the dataset directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest, manifest_sha = load_dataset_manifest(data_dir)
    database_path = output_dir / "domain_graph.sqlite3"
    checkpoint_path = output_dir / str(raw_config["checkpoint_name"])
    start_epoch = 1

    if args.resume:
        resume_path = args.resume.expanduser().resolve(strict=True)
        database_path.unlink(missing_ok=True)
        for suffix in ("-wal", "-shm"):
            Path(str(database_path) + suffix).unlink(missing_ok=True)
        metadata = HELDynamicGraph.restore_rfs2_checkpoint(resume_path, database_path)
        if metadata.get("dataset_manifest_sha256") != manifest_sha:
            raise ValueError("Resume checkpoint uses a different dataset manifest")
        start_epoch = int(metadata.get("epoch", 0)) + 1
        if start_epoch > epochs:
            raise ValueError(
                f"Checkpoint already reached epoch {start_epoch - 1}; "
                "increase --epochs to continue."
            )
    elif database_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {database_path}; choose another output directory, "
            "use --overwrite, or pass --resume."
        )
    elif database_path.exists():
        database_path.unlink()
        for suffix in ("-wal", "-shm"):
            Path(str(database_path) + suffix).unlink(missing_ok=True)

    if not args.resume and checkpoint_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}; pass --resume or --overwrite."
        )
    if args.overwrite and not args.resume:
        checkpoint_path.unlink(missing_ok=True)
        checkpoint_path.with_suffix(".family.json").unlink(missing_ok=True)

    model_args = _model_args(raw_config)
    print("HEL Fractal Dynamic Growth 0.2")
    print("executor=8-process document observation + deterministic graph reducer")
    print("canonical_graph=one SQLite database | worker_graphs=isolated temporary shards")
    print("fixed_width=False | fixed_layers=False | fixed_vocabulary=False")
    print("fixed_context_window=False | recursive_composition=unbounded_by_fixed_depth")
    print(
        "training_objective=batch sparse relational likelihood + "
        "epoch-barrier evidence-gated growth"
    )
    print(f"dataset={data_dir}")
    print(f"manifest_sha256={manifest_sha}")
    print(f"workers_requested={requested_workers} | max_workers={MAX_WORKERS}")
    print(f"epochs={epochs} | starting_epoch={start_epoch}")
    print(f"output={output_dir}")

    started = time.time()
    with HELDynamicGraph(database_path, **model_args) as model:
        for epoch in range(start_epoch, epochs + 1):
            epoch_started = time.time()
            totals, relation_batch_updates, new_senses, new_composites, actual_workers = run_parallel_epoch(
                model,
                data_dir=data_dir,
                manifest=manifest,
                epoch=epoch,
                requested_workers=requested_workers,
                model_args=model_args,
                output_dir=output_dir,
                manifest_sha=manifest_sha,
            )

            checkpoint_config = dict(raw_config)
            checkpoint_config["workers"] = actual_workers
            checkpoint_config["workers_requested"] = requested_workers
            checkpoint_path = model.save_rfs2_checkpoint(
                checkpoint_path,
                epoch=epoch,
                dataset_manifest_sha256=manifest_sha,
                config=checkpoint_config,
            )

            stats = model.statistics()
            elapsed = time.time() - epoch_started
            print(
                f"epoch={epoch} complete | workers={actual_workers} "
                f"documents={totals['documents']} paragraphs={totals['paragraphs']} "
                f"sentences={totals['sentences']} "
                f"surface_occurrences={totals['surface_occurrences']} "
                f"composite_units_used={totals['composite_units']} "
                f"new_sense_domains={new_senses} "
                f"new_composite_domains={new_composites} "
                f"batch_relation_batch_updates={relation_batch_updates} "
                f"domains={stats['domains']} "
                f"trainable_relation_parameters={stats['relation_parameters']} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
            print(f"checkpoint={checkpoint_path}", flush=True)

        validation = evaluate_validation(model, data_dir, manifest)
        print("validation lexical coverage (not a semantic score):")
        for language, metrics in validation.items():
            print(
                f"{language}: known_surface_rate={metrics['known_surface_rate']:.4f} "
                f"known={int(metrics['known_surfaces'])} total={int(metrics['total_surfaces'])}",
                flush=True,
            )
        print("final graph statistics:")
        for key, value in model.statistics().items():
            print(f"{key}={value}", flush=True)
        print(f"checkpoint={checkpoint_path}", flush=True)
        print(f"total_elapsed={time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
