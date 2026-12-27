from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Iterator

from experiments.HEL_DG_01_MODEL import HELDynamicGraph, sha256_file

LANGUAGES = ("ru", "en", "zh")
DATA_FORMAT = "HEL-FRACTAL-BYTE-DATA-v1"


def load_dataset_manifest(data_dir: Path) -> tuple[dict[str, Any], str]:
    manifest_path = data_dir / "metadata.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset metadata is missing or unsafe: {manifest_path}")
    raw = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(raw).hexdigest()
    value = json.loads(raw.decode("utf-8"))
    if value.get("format") != DATA_FORMAT:
        raise ValueError(f"Expected {DATA_FORMAT} dataset")
    if not isinstance(value.get("languages"), dict):
        raise ValueError("Dataset manifest has no languages object")
    return value, manifest_sha


def iter_source_documents(
    data_dir: Path,
    manifest: dict[str, Any],
    language: str,
    split: str,
) -> Iterator[tuple[str, str, str]]:
    """Read the builder's document-preserving byte stream without merging sources."""
    try:
        info = manifest["languages"][language][split]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing dataset entry {language}/{split}") from exc

    relative = Path(str(info["file"]))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe dataset stream path")
    root = data_dir.resolve(strict=True)
    candidate = root / relative
    if candidate.is_symlink():
        raise ValueError(f"Dataset stream must not be a symlink: {candidate}")
    stream_path = candidate.resolve(strict=True)
    if root not in stream_path.parents or not stream_path.is_file():
        raise FileNotFoundError(f"Dataset stream is missing or unsafe: {stream_path}")

    expected_size = int(info["bytes"])
    if stream_path.stat().st_size != expected_size:
        raise ValueError(f"Dataset stream size mismatch: {stream_path}")
    if sha256_file(stream_path) != str(info["sha256"]):
        raise ValueError(f"Dataset stream SHA-256 mismatch: {stream_path}")

    source_rows = info.get("source_files")
    if not isinstance(source_rows, list) or not source_rows:
        raise ValueError(
            f"{language}/{split} has no document-level provenance; "
            "rebuild only into a new dataset directory using the HEL byte-data builder."
        )

    consumed = 0
    with stream_path.open("rb") as stream:
        for index, row in enumerate(source_rows):
            if not isinstance(row, dict):
                raise ValueError(f"Invalid source metadata row in {language}/{split}")
            source_name = str(row.get("source", "")).replace("\\", "/")
            if not source_name or source_name.startswith("/") or ".." in Path(source_name).parts:
                raise ValueError(f"Unsafe source name in dataset manifest: {source_name!r}")
            payload_size = int(row["utf8_bytes_in_stream"])
            if payload_size <= 0:
                raise ValueError(f"Empty source payload in dataset manifest: {source_name}")
            payload = stream.read(payload_size)
            if len(payload) != payload_size:
                raise ValueError(f"Truncated document payload: {source_name}")
            consumed += payload_size
            try:
                text = payload.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Document is not valid UTF-8: {source_name}") from exc

            source_id = f"{language}/{split}/{source_name}"
            source_sha = str(row.get("source_sha256", ""))
            if len(source_sha) != 64:
                raise ValueError(f"Missing source SHA-256 for {source_name}")
            yield source_id, source_sha, text

            if index + 1 < len(source_rows):
                separator = stream.read(2)
                if separator != b"\n\n":
                    raise ValueError(
                        f"Unexpected document separator after {source_name}: {separator!r}"
                    )
                consumed += 2

        if stream.read(1):
            raise ValueError(f"Unclaimed trailing bytes in {stream_path}")
    if consumed != expected_size:
        raise ValueError(
            f"Document manifest accounts for {consumed} bytes, expected {expected_size}"
        )


def evaluate_validation(
    model: HELDynamicGraph,
    data_dir: Path,
    manifest: dict[str, Any],
) -> dict[str, dict[str, float]]:
    """Report lexical coverage only; this is not a semantic-understanding score."""
    report: dict[str, dict[str, float]] = {}
    for language in LANGUAGES:
        known = 0.0
        total = 0.0
        for _, _, text in iter_source_documents(data_dir, manifest, language, "validation"):
            row = model.evaluate_coverage(text, language)
            known += row["known_surfaces"]
            total += row["total_surfaces"]
        report[language] = {
            "known_surface_rate": known / total if total else 0.0,
            "known_surfaces": known,
            "total_surfaces": total,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train HEL Fractal Dynamic Growth: a variable recursive domain graph."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("experiments/hel_fractal_01/data"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/hel_dynamic_growth"),
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int)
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
        "epochs": 3,
        "checkpoint_name": "latest.rfs2",
    }
    if args.config:
        loaded = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict) or not isinstance(loaded.get("training"), dict):
            raise ValueError("Config must contain a training object")
        raw_config.update(loaded["training"])

    epochs = int(args.epochs or raw_config["epochs"])
    if epochs <= 0:
        raise ValueError("--epochs must be positive")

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
        if not args.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        database_path.unlink(missing_ok=True)
        for suffix in ("-wal", "-shm"):
            Path(str(database_path) + suffix).unlink(missing_ok=True)
        metadata = HELDynamicGraph.restore_rfs2_checkpoint(args.resume, database_path)
        if metadata.get("dataset_manifest_sha256") != manifest_sha:
            raise ValueError("Resume checkpoint uses a different dataset manifest")
        start_epoch = int(metadata.get("epoch", 0)) + 1
        if start_epoch > epochs:
            raise ValueError(
                f"Checkpoint already reached epoch {start_epoch - 1}; requested total is {epochs}"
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

    model_args = {
        key: raw_config[key]
        for key in (
            "learning_rate",
            "l2",
            "min_sense_fit",
            "sense_min_occurrences",
            "sense_min_documents",
            "pair_min_occurrences",
            "pair_min_documents",
            "negative_samples",
        )
    }

    print("HEL Fractal Dynamic Growth 0.1")
    print("executor=variable-domain SQLite graph | device=CPU")
    print("fixed_width=False | fixed_layers=False | fixed_context_window=False")
    print(f"dataset={data_dir}")
    print(f"manifest_sha256={manifest_sha}")
    print(f"epochs={epochs} | starting_epoch={start_epoch}")
    print("training objective=online sparse relational likelihood + evidence-gated growth")

    started = time.time()
    with HELDynamicGraph(database_path, **model_args) as model:
        for epoch in range(start_epoch, epochs + 1):
            epoch_started = time.time()
            doc_count = 0
            totals = {
                "paragraphs": 0,
                "sentences": 0,
                "surface_occurrences": 0,
                "composite_units": 0,
            }

            for language in LANGUAGES:
                train_info = manifest["languages"][language]["train"]
                language_doc_total = len(train_info.get("source_files", []))
                for language_doc_index, (source_id, source_sha, text) in enumerate(
                    iter_source_documents(data_dir, manifest, language, "train"),
                    start=1,
                ):
                    document_started = time.perf_counter()
                    document_bytes = len(text.encode("utf-8"))
                    print(
                        f"document_start epoch={epoch} lang={language} "
                        f"document={language_doc_index}/{language_doc_total} "
                        f"bytes={document_bytes} source={source_id[:120]}",
                        flush=True,
                    )

                    def report_ingest_progress(event: dict[str, Any]) -> None:
                        event_name = event.get("event", "progress")
                        if event_name == "document_started":
                            return
                        if event_name == "paragraph_started":
                            print(
                                f"document_progress lang={language} "
                                f"paragraph={event['paragraph']} "
                                f"sentences={event['sentences_completed']}",
                                flush=True,
                            )
                        elif event_name == "sentence_progress":
                            print(
                                f"document_progress lang={language} "
                                f"paragraph={event['paragraph']} "
                                f"sentences={event['sentences_completed']} "
                                f"surfaces={event['surface_occurrences']} "
                                f"composite_units={event['composite_units']}",
                                flush=True,
                            )

                    result = model.ingest_document(
                        language=language,
                        source_id=source_id,
                        source_sha256=source_sha,
                        text=text,
                        epoch=epoch,
                        progress_callback=report_ingest_progress,
                    )
                    doc_count += 1
                    for key in totals:
                        totals[key] += result[key]
                    print(
                        f"document_complete epoch={epoch} lang={language} "
                        f"document={language_doc_index}/{language_doc_total} "
                        f"sentences={result['sentences']} "
                        f"surfaces={result['surface_occurrences']} "
                        f"elapsed={time.perf_counter() - document_started:.1f}s "
                        f"total_documents={doc_count}",
                        flush=True,
                    )

            new_composites = model.promote_composites(epoch=epoch)
            model.set_meta("active_epoch", epoch)
            model.set_meta("last_dataset_manifest_sha256", manifest_sha)
            model.set_meta("last_completed_epoch", epoch)
            model.connection.commit()

            checkpoint_path = model.save_rfs2_checkpoint(
                checkpoint_path,
                epoch=epoch,
                dataset_manifest_sha256=manifest_sha,
                config=raw_config,
            )

            stats = model.statistics()
            elapsed = time.time() - epoch_started
            print(
                f"epoch={epoch} complete | documents={doc_count} "
                f"paragraphs={totals['paragraphs']} sentences={totals['sentences']} "
                f"surface_occurrences={totals['surface_occurrences']} "
                f"composite_units_used={totals['composite_units']} "
                f"new_composite_domains={new_composites} "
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
                f"known={int(metrics['known_surfaces'])} total={int(metrics['total_surfaces'])}"
            )

        final_stats = model.statistics()
        print("final graph statistics:")
        for key, value in final_stats.items():
            print(f"{key}={value}")
        print(f"checkpoint={checkpoint_path}")
        print(f"total_elapsed={time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
