from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any


SPLITS = ("train", "validation", "test")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_documents(split_dir: Path) -> list[Path]:
    if split_dir.is_symlink() or not split_dir.is_dir():
        if split_dir.exists() or split_dir.is_symlink():
            raise ValueError(f"Split directory must be a real directory: {split_dir}")
        return []

    documents: list[Path] = []
    for current, dirs, files in os.walk(split_dir, followlinks=False):
        current_path = Path(current)
        safe_dirs = []
        for name in sorted(dirs):
            candidate = current_path / name
            if candidate.is_symlink():
                raise ValueError(f"Symlink directories are not allowed: {candidate}")
            safe_dirs.append(name)
        dirs[:] = safe_dirs

        for name in sorted(files):
            candidate = current_path / name
            if candidate.is_symlink():
                raise ValueError(f"Symlink documents are not allowed: {candidate}")
            if candidate.suffix.lower() == ".txt":
                if not candidate.is_file():
                    raise ValueError(f"Document is not a regular file: {candidate}")
                documents.append(candidate)

    return sorted(documents, key=lambda item: item.relative_to(split_dir).as_posix())


def read_normalized_document(path: Path) -> tuple[bytes, dict[str, Any]]:
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="strict")
    normalized_text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    normalized = normalized_text.encode("utf-8")
    if not normalized.strip():
        raise ValueError(f"Empty text document: {path}")
    return normalized, {
        "name": path.name,
        "raw_bytes": len(raw),
        "raw_sha256": sha256_bytes(raw),
        "normalized_bytes": len(normalized),
        "normalized_sha256": sha256_bytes(normalized),
    }


def build_dataset(
    input_dir: Path,
    output_dir: Path,
    *,
    language: str = "ru",
    min_context_bytes: int = 128,
) -> dict[str, Any]:
    if not language or not language.isascii() or not language.isalpha() or language.lower() != language:
        raise ValueError("language must be a lowercase ASCII language code such as 'ru'")
    if (
        isinstance(min_context_bytes, bool)
        or not isinstance(min_context_bytes, int)
        or min_context_bytes < 1
    ):
        raise ValueError("min_context_bytes must be a positive integer")
    if input_dir.is_symlink() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory is missing or unsafe: {input_dir}")
    if output_dir.exists():
        if output_dir.is_symlink():
            raise ValueError(f"Output directory must not be a symlink: {output_dir}")
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise FileExistsError(
                f"Output directory must be new or empty: {output_dir}"
            )

    input_root = input_dir.resolve(strict=True)
    output_root = output_dir.resolve()
    if input_root == output_root or input_root in output_root.parents:
        raise ValueError("Output directory must not be inside the input corpus directory")

    output_root.mkdir(parents=True, exist_ok=True)
    source_root = output_root / "source"
    source_root.mkdir(parents=True, exist_ok=True)

    assembled: dict[str, list[bytes]] = {split: [] for split in SPLITS}
    provenance: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    seen_hashes: dict[str, str] = {}

    for split in SPLITS:
        split_dir = input_root / split
        documents = list_documents(split_dir)
        if split in ("train", "validation") and not documents:
            raise ValueError(f"At least one .txt document is required under {split_dir}")
        if split == "test" and not documents:
            continue

        copied_dir = source_root / split
        copied_dir.mkdir(parents=True, exist_ok=True)
        for document in documents:
            normalized, info = read_normalized_document(document)
            digest = info["normalized_sha256"]
            previous_split = seen_hashes.get(digest)
            if previous_split is not None and previous_split != split:
                raise ValueError(
                    f"Exact document content leaks across {previous_split} and {split}: {document}"
                )
            seen_hashes[digest] = split

            relative = document.relative_to(split_dir).as_posix()
            target = copied_dir / Path(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(normalized)

            info.update({
                "relative_path": f"{split}/{relative}",
                "normalized_sha256": digest,
                "source_copy": target.relative_to(output_root).as_posix(),
            })
            assembled[split].append(normalized)
            provenance[split].append(info)

        if not assembled[split]:
            continue

        joined = b"\n\n".join(assembled[split])
        if len(joined) <= min_context_bytes:
            raise ValueError(
                f"{split} split has {len(joined)} bytes; need more than "
                f"{min_context_bytes} bytes for the selected context"
            )
        filename = f"{split}_{language}.u8"
        (output_root / filename).write_bytes(joined)

    split_meta: dict[str, Any] = {}
    for split in SPLITS:
        documents = assembled[split]
        if not documents:
            continue
        joined = b"\n\n".join(documents)
        filename = f"{split}_{language}.u8"
        split_meta[split] = {
            "file": filename,
            "bytes": len(joined),
            "sha256": sha256_bytes(joined),
        }

    metadata = {
        "format": "HEL-FRACTAL-BYTE-DATA-v3",
        "source": {
            "kind": "user_supplied_text_files",
            "language": language,
            "split_policy": "whole_document_holdout; no exact document content shared across splits",
            "input_layout": "train/*.txt, validation/*.txt, optional test/*.txt",
        },
        "languages": {
            language: split_meta,
        },
        "documents_by_split": provenance,
    }
    meta_path = output_root / "metadata.json"
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "output_dir": str(output_root),
        "metadata_sha256": sha256_file(meta_path),
        "splits": {
            split: {
                **split_meta[split],
                "documents": len(provenance[split]),
            }
            for split in split_meta
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a tokenizer-free HEL byte corpus from whole UTF-8 text documents."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--language", default="ru")
    parser.add_argument("--min-context-bytes", type=int, default=128)
    args = parser.parse_args()
    result = build_dataset(
        args.input_dir,
        args.output_dir,
        language=args.language,
        min_context_bytes=args.min_context_bytes,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
