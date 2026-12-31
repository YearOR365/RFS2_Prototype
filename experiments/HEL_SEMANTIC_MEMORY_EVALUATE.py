#!/usr/bin/env python3
"""Read-only evaluator for an independently labelled HEL Semantic Memory corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from hel.semantic_evaluation import evaluate_semantic_cases, load_evaluation_corpus
from hel.semantic_rfs2 import load_semantic_graph


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_report(path: Path, payload: dict, *, protected_paths: tuple[Path, ...]) -> None:
    path = path.expanduser().absolute()
    if path.is_symlink() or path.exists():
        raise ValueError("Output path must be a new regular-file path; refusing overwrite")
    for component in (path.parent, *path.parent.parents):
        if component.is_symlink():
            raise ValueError("Output directory path must not contain symlinks")
    path.parent.mkdir(parents=True, exist_ok=True)
    output_resolved = path.resolve(strict=False)
    for protected in protected_paths:
        if output_resolved == protected.resolve(strict=True):
            raise ValueError("Output path must not overwrite an input, source, or graph archive")
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, temp_name = tempfile.mkstemp(prefix=".hel-semantic-eval-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True, help="Immutable HEL Semantic Memory .rfs2 snapshot")
    parser.add_argument("--manifest", required=True, help="HEL-SEMANTIC-EVAL-CORPUS JSON manifest")
    parser.add_argument("--cases", required=True, help="Human-labelled JSONL cases")
    parser.add_argument("--output", required=True, help="Write evaluation JSON report here")
    parser.add_argument(
        "--max-source-bytes",
        type=int,
        default=128 * 1024 * 1024,
        help="Aggregate source file read budget (default: 128 MiB)",
    )
    args = parser.parse_args()

    try:
        graph_path = Path(args.graph).expanduser().absolute()
        if graph_path.is_symlink() or not graph_path.is_file():
            raise ValueError("Graph archive must be a regular, non-symlink file")
        graph = load_semantic_graph(graph_path)
        corpus = load_evaluation_corpus(
            args.manifest,
            args.cases,
            max_source_bytes=args.max_source_bytes,
        )
        report = evaluate_semantic_cases(
            graph,
            corpus.cases,
            corpus.source_bytes_by_id,
            corpus_id=corpus.corpus_id,
            annotator_id=corpus.annotator_id,
            annotation_policy=corpus.annotation_policy,
            split="independent_test",
            manifest_sha256=corpus.manifest_sha256,
            cases_sha256=corpus.cases_sha256,
            graph_archive_sha256=_sha256_file(graph_path),
            source_bytes_loaded=corpus.source_bytes_loaded,
        )
        protected_paths = (
            graph_path,
            Path(args.manifest).expanduser().resolve(strict=True),
            Path(args.cases).expanduser().resolve(strict=True),
            *corpus.source_paths,
        )
        _write_report(Path(args.output), report, protected_paths=protected_paths)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    metrics = report["metrics"]
    print(
        "HEL SEMANTIC EVALUATION "
        f"cases={metrics['case_count']} "
        f"decision_accuracy={metrics['decision_accuracy']:.4f} "
        f"abstention_rate={metrics['abstention']['rate']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
