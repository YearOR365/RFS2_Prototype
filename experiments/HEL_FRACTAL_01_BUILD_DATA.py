from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

LANGUAGES = ("ru", "en", "zh")
TEXT_SUFFIXES = {".txt"}


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def find_documents(language_dir: Path) -> list[Path]:
    if language_dir.is_symlink() or not language_dir.is_dir():
        raise FileNotFoundError(f"Language source directory is missing or unsafe: {language_dir}")
    files = sorted(language_dir.rglob("*.txt"))
    safe_files: list[Path] = []
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Source document is not a regular file: {path}")
        safe_files.append(path)
    if len(safe_files) < 2:
        raise ValueError(
            f"{language_dir} must contain at least two UTF-8 .txt documents; "
            "the split is performed by document, never by paragraph."
        )
    return safe_files


def write_split(
    language_dir: Path,
    documents: list[Path],
    output_path: Path,
) -> dict[str, Any]:
    total_bytes = 0
    source_rows: list[dict[str, Any]] = []
    with output_path.open("wb") as target:
        for index, source_path in enumerate(documents):
            try:
                text = source_path.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Source file must be UTF-8: {source_path}") from exc
            text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
            if not text:
                continue
            payload = text.encode("utf-8")
            if index:
                target.write(b"\n\n")
                total_bytes += 2
            target.write(payload)
            total_bytes += len(payload)
            digest, source_bytes = sha256_file(source_path)
            source_rows.append(
                {
                    "source": source_path.relative_to(language_dir).as_posix(),
                    "source_sha256": digest,
                    "source_bytes": source_bytes,
                    "utf8_bytes_in_stream": len(payload),
                }
            )

    if total_bytes < 2:
        output_path.unlink(missing_ok=True)
        raise ValueError(f"No usable UTF-8 text was written to {output_path}")

    output_sha, observed_bytes = sha256_file(output_path)
    return {
        "file": output_path.name,
        "bytes": observed_bytes,
        "sha256": output_sha,
        "documents": len(source_rows),
        "source_files": source_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build tokenizer-free UTF-8 byte streams for the HEL fractal prototype."
    )
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 0.01 <= args.val_fraction <= 0.25:
        raise ValueError("--val-fraction must be between 0.01 and 0.25")
    if args.raw_dir.is_symlink() or args.out_dir.is_symlink():
        raise ValueError("Source and output directories must not be symlinks")

    raw_dir = args.raw_dir.resolve(strict=True)
    if not raw_dir.is_dir():
        raise ValueError("--raw-dir must be a directory")
    out_dir = args.out_dir.expanduser().resolve()
    if out_dir == raw_dir or out_dir in raw_dir.parents or raw_dir in out_dir.parents:
        raise ValueError("Output directory must be outside the raw source directory tree")
    out_dir.mkdir(parents=True, exist_ok=True)

    for language in LANGUAGES:
        for split in ("train", "val"):
            path = out_dir / f"{split}_{language}.u8"
            if path.exists() and not args.overwrite:
                raise FileExistsError(
                    f"Refusing to overwrite {path}; choose another output directory or use --overwrite"
                )

    metadata: dict[str, Any] = {
        "format": "HEL-FRACTAL-BYTE-DATA-v1",
        "encoding": "UTF-8 raw bytes; no tokenizer; no BPE; no vocabulary",
        "split_policy": "document-level deterministic split",
        "seed": args.seed,
        "validation_fraction": args.val_fraction,
        "languages": {},
    }

    for language_index, language in enumerate(LANGUAGES):
        language_dir = raw_dir / language
        documents = find_documents(language_dir)
        shuffled = documents[:]
        random.Random(args.seed + language_index).shuffle(shuffled)
        val_count = max(1, int(round(len(shuffled) * args.val_fraction)))
        val_count = min(val_count, len(shuffled) - 1)
        val_set = set(shuffled[:val_count])
        train_docs = [path for path in documents if path not in val_set]
        val_docs = [path for path in documents if path in val_set]

        train_path = out_dir / f"train_{language}.u8"
        val_path = out_dir / f"val_{language}.u8"
        train_info = write_split(language_dir, train_docs, train_path)
        val_info = write_split(language_dir, val_docs, val_path)
        metadata["languages"][language] = {
            "train": train_info,
            "validation": val_info,
        }

        print(
            f"{language}: train={train_info['bytes']:,} bytes "
            f"({train_info['documents']:,} docs), "
            f"validation={val_info['bytes']:,} bytes "
            f"({val_info['documents']:,} docs)",
            flush=True,
        )

    metadata_path = out_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    metadata_sha, metadata_bytes = sha256_file(metadata_path)
    print(f"Dataset directory: {out_dir}")
    print(f"Metadata: {metadata_path}")
    print(f"Metadata SHA-256: {metadata_sha} ({metadata_bytes} bytes)")


if __name__ == "__main__":
    main()
