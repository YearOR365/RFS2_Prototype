from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from experiments.HEL_FRACTAL_INSTRUCT_PREPARE_MULTI_RFS2 import (
    DEFAULT_STORE,
    prepare_sources,
)
from hel.fractal_instruct_storage import load_instruction_dataset


# Pinned to the dataset commit inspected during HEL curriculum design.
DATASET_ID = "Imperius/ru-classic"
DATASET_REVISION = "7434b8c493ec7b4d7ab78c9c6c39ed9ab932cdf2"
DATASET_LICENSE = "CC0-1.0"
USER_AGENT = "HEL-RFS2-Russian-Corpus-Preparer/1.0"
CHUNK_BYTES = 1024 * 1024

# The selected per-author files total approximately 91 MB according to the
# Hugging Face repository file listing; exact downloaded sizes are recorded.
AUTHORS: tuple[tuple[str, str], ...] = (
    ("chekhov.txt", "Антон Чехов"),
    ("gogol.txt", "Николай Гоголь"),
    ("bunin.txt", "Иван Бунин"),
    ("blok.txt", "Александр Блок"),
    ("lermontov.txt", "Михаил Лермонтов"),
    ("griboedov.txt", "Александр Грибоедов"),
)
PROMPT_TEMPLATE = (
    "Продолжи фрагмент классической русской прозы или поэзии. Автор: {author}."
)
DEFAULT_INSTRUCTION_SOURCE = Path(
    "datasets/raw/russian_instructions_2_cleaned.jsonl"
)
DEFAULT_RAW_DIR = Path("datasets/raw/hel_russian_classics")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/plain,*/*"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            with partial.open("wb") as stream:
                while True:
                    chunk = response.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    stream.write(chunk)
        if not partial.is_file() or partial.stat().st_size == 0:
            raise RuntimeError(f"Dataset download returned an empty file: {url}")
        partial.replace(destination)
    except (urllib.error.URLError, TimeoutError, OSError):
        partial.unlink(missing_ok=True)
        raise


def _read_author_text(path: Path) -> str:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path.name} is not valid UTF-8: {exc}") from exc
    text = text.strip()
    if len(text) < 100_000:
        raise ValueError(
            f"{path.name} is unexpectedly small ({len(raw):,} bytes); "
            "refusing to prepare an incomplete author corpus."
        )
    return text


def _validate_document_split() -> dict[str, str]:
    """The six author documents must split as whole groups, not interleaved chunks."""
    assignments: dict[str, str] = {}
    for filename, author in AUTHORS:
        instruction = PROMPT_TEMPLATE.format(author=author)
        # Match the exact prompt serialization used by extract_instruction_pair()
        # and prepare_sources(); hashing only the bare instruction would predict
        # a different author split from the split HEL actually stores in RFS2.
        serialized_prompt = (
            "### Инструкция:\\n"
            + instruction
            + "\\n### Ответ:\\n"
        )
        digest = hashlib.sha256(serialized_prompt.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "little") % 100
        assignments[filename] = "validation" if bucket < 10 else "train"
    if not any(value == "train" for value in assignments.values()):
        raise RuntimeError("The selected classical corpus has no training author groups")
    if not any(value == "validation" for value in assignments.values()):
        raise RuntimeError(
            "The selected classical corpus has no held-out author. "
            "Review the deterministic prompt split before preparing."
        )
    return assignments


def download_and_prepare(
    *,
    instruction_source: Path,
    raw_dir: Path,
    store_dir: Path,
    keep_prepared_jsonl: bool = False,
) -> str:
    instruction_source = instruction_source.expanduser().resolve(strict=True)
    if not instruction_source.is_file():
        raise FileNotFoundError(
            "The previous HEL instruction JSONL is required for replay and must be "
            f"a regular file: {instruction_source}"
        )
    raw_dir = raw_dir.expanduser().resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)

    author_splits = _validate_document_split()
    files_manifest: list[dict[str, Any]] = []
    author_records: list[dict[str, Any]] = []
    total_bytes = 0

    for filename, author in AUTHORS:
        relative_path = f"per_author/{filename}"
        url = (
            f"https://huggingface.co/datasets/{DATASET_ID}/resolve/"
            f"{DATASET_REVISION}/{relative_path}"
        )
        destination = raw_dir / filename
        if not destination.is_file() or destination.stat().st_size < 100_000:
            print(f"[DOWNLOAD] {relative_path}", flush=True)
            _download(url, destination)
        text = _read_author_text(destination)
        file_size = destination.stat().st_size
        total_bytes += file_size
        file_sha = _sha256_file(destination)
        prompt = PROMPT_TEMPLATE.format(author=author)
        author_records.append(
            {
                "instruction": prompt,
                "output": text,
                "domain": "russian_classical_literature",
                "author": author,
                "metadata": {
                    "source_repository": DATASET_ID,
                    "source_revision": DATASET_REVISION,
                    "source_file": relative_path,
                    "license": DATASET_LICENSE,
                    "document_level_split": author_splits[filename],
                },
            }
        )
        files_manifest.append(
            {
                "file": relative_path,
                "local_file": filename,
                "author": author,
                "bytes": file_size,
                "sha256": file_sha,
                "records": 1,
                "split": author_splits[filename],
            }
        )
        print(
            f"[CORPUS FILE] author={author} bytes={file_size:,} "
            f"sha256={file_sha[:16]} split={author_splits[filename]}",
            flush=True,
        )

    if total_bytes >= 120 * 1024 * 1024:
        raise RuntimeError(
            f"The selected corpus is {total_bytes:,} bytes, not below the 120 MiB target."
        )

    manifest = {
        "dataset_id": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "license_note": (
            "The dataset card declares CC0-1.0 for the compilation and states "
            "that the source works are public domain."
        ),
        "total_bytes": total_bytes,
        "total_mib": total_bytes / (1024 * 1024),
        "document_split_policy": "author-level deterministic prompt-hash split; no within-author train/validation mixing",
        "author_splits": author_splits,
        "files": files_manifest,
    }
    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # The source records are converted into one temporary JSONL so the existing
    # multi-source preparer can commit both the old instruction corpus and the
    # new literature source into a single immutable RFS2 dataset revision.
    prepared_path = raw_dir / "hel_russian_classics_prepared.jsonl"
    with prepared_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in author_records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            stream.write("\n")

    started = time.perf_counter()
    upstream_provenance = {
        "dataset_id": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "license_note": (
            "The dataset card declares CC0-1.0 for the compilation and states "
            "that the underlying source works are public domain."
        ),
        "total_bytes": total_bytes,
        "author_level_split_policy": (
            "deterministic prompt-hash split by author; no within-author "
            "train/validation mixing"
        ),
        "authors": files_manifest,
    }
    revision = prepare_sources(
        [instruction_source, prepared_path],
        store_dir,
        source_metadata=[None, upstream_provenance],
    )
    elapsed = time.perf_counter() - started
    dataset = load_instruction_dataset(store_dir, revision)
    dataset_metadata = dataset.metadata
    report = {
        "status": "prepared",
        "dataset_revision": revision,
        "dataset_records": dataset.record_count,
        "train_records": len(dataset.train_ids),
        "validation_records": len(dataset.validation_ids),
        "source_count": len(dataset_metadata.get("source_manifest", [])),
        "assistant_target_bytes": dataset_metadata.get("assistant_target_bytes"),
        "new_classics_bytes": total_bytes,
        "new_classics_mib": round(total_bytes / (1024 * 1024), 2),
        "new_classics_sha256_manifest": str(manifest_path),
        "rfs2_store": str(store_dir),
        "elapsed_seconds": round(elapsed, 2),
        "author_level_split": author_splits,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not keep_prepared_jsonl:
        prepared_path.unlink(missing_ok=True)
    return revision


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download a pinned <120 MiB Russian classical-text subset and prepare "
            "it together with HEL's previous instruction source as one immutable RFS2 dataset."
        )
    )
    parser.add_argument("--instruction-source", type=Path, default=DEFAULT_INSTRUCTION_SOURCE)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--store-dir", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--keep-prepared-jsonl", action="store_true")
    args = parser.parse_args()
    download_and_prepare(
        instruction_source=args.instruction_source,
        raw_dir=args.raw_dir,
        store_dir=args.store_dir,
        keep_prepared_jsonl=args.keep_prepared_jsonl,
    )


if __name__ == "__main__":
    main()
