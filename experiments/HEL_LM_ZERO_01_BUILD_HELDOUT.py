"""Build an independent HEL-LM-Zero held-out corpus.

The downloader reads the original raw-source manifests, excludes their article
IDs and normalized content hashes, and streams a second sample from the same
pinned Wikimedia snapshot. The preparer encodes that corpus with the exact
training tokenizer into separate evaluation-only token streams.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DATASET_ID = "wikimedia/wikipedia"
SNAPSHOT = "20231101"
LANGUAGES = ("ru", "en", "zh")
DATASET_CONFIGS = {lang: f"{SNAPSHOT}.{lang}" for lang in LANGUAGES}
SPECIAL_LANGUAGE_TAGS = {lang: f"<|{lang}|>" for lang in LANGUAGES}
MIN_CONTENT_CHARS = 100


def clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFC", value)
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def content_hash(text: str) -> str:
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def read_training_exclusions(training_raw_dir: Path, language: str) -> tuple[set[str], set[str]]:
    manifest = training_raw_dir / language / f"wiki_{SNAPSHOT}_{language}_sources.jsonl"
    if manifest.is_symlink() or not manifest.is_file():
        raise FileNotFoundError(
            f"Missing original corpus provenance manifest: {manifest}. "
            "Point --training-raw-dir to the original archive's data/raw directory."
        )
    article_ids: set[str] = set()
    hashes: set[str] = set()
    with manifest.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("language") != language:
                raise ValueError(f"Invalid training provenance row {line_number}: {manifest}")
            article_id = str(row.get("article_id", "")).strip()
            digest = str(row.get("content_sha256", "")).lower()
            if (
                not article_id
                or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)
            ):
                raise ValueError(f"Training provenance lacks article_id/content_sha256: {manifest}")
            article_ids.add(article_id)
            hashes.add(digest)
    if not article_ids or not hashes:
        raise ValueError(f"Training exclusion manifest is empty: {manifest}")
    return article_ids, hashes


def download_language(
    language: str,
    output_dir: Path,
    excluded_article_ids: set[str],
    excluded_hashes: set[str],
    *,
    max_docs: int,
    min_chars: int,
    shuffle_buffer: int,
    seed: int,
    overwrite: bool,
) -> dict[str, Any]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Package 'datasets' is required. Install it in the active environment: "
            "python -m pip install datasets"
        ) from exc

    output_path = output_dir / f"heldout_{language}.jsonl"
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Held-out output already exists: {output_path}. Use another --out-dir or --overwrite."
        )
    if output_path.is_symlink():
        raise ValueError(f"Symlink output is not accepted: {output_path}")
    if output_path.exists():
        output_path.unlink()

    config = DATASET_CONFIGS[language]
    print(
        f"[{language}] Streaming {DATASET_ID}/{config}; "
        f"excluding {len(excluded_article_ids):,} original article IDs and "
        f"{len(excluded_hashes):,} original content hashes",
        flush=True,
    )
    dataset = load_dataset(DATASET_ID, config, split="train", streaming=True)
    dataset = dataset.shuffle(
        seed=seed + LANGUAGES.index(language),
        buffer_size=shuffle_buffer,
    )

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    accepted = 0
    duplicates = 0
    too_short = 0
    total_chars = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in dataset:
            text = clean_text(row.get("text", ""))
            title = clean_text(row.get("title", ""))
            if len(text) < min_chars:
                too_short += 1
                continue
            article_id = str(row.get("id", "")).strip()
            if not article_id:
                continue
            digest = content_hash(text)
            if (
                article_id in excluded_article_ids
                or digest in excluded_hashes
                or article_id in seen_ids
                or digest in seen_hashes
            ):
                duplicates += 1
                continue

            item = {
                "dataset": DATASET_ID,
                "config": config,
                "snapshot": SNAPSHOT,
                "language": language,
                "dataset_part": "held_out",
                "article_id": article_id,
                "title": title,
                "url": str(row.get("url", "")),
                "text": text,
                "content_sha256": digest,
                "license_reference": (
                    "wikimedia/wikipedia dataset card; GFDL and CC BY-SA 3.0, "
                    "with possible per-source variations"
                ),
                "sampling_seed": seed + LANGUAGES.index(language),
                "sampled_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            seen_ids.add(article_id)
            seen_hashes.add(digest)
            accepted += 1
            total_chars += len(text)
            if accepted >= max_docs:
                break

    if accepted == 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(f"No independent held-out articles were found for {language}")
    if accepted < max_docs:
        print(
            f"[{language}] Warning: found only {accepted:,} independent articles "
            f"(requested {max_docs:,}).",
            flush=True,
        )

    manifest_sha, manifest_bytes = sha256_file(output_path)
    return {
        "language": language,
        "dataset": DATASET_ID,
        "config": config,
        "snapshot": SNAPSHOT,
        "dataset_part": "held_out",
        "accepted_articles": accepted,
        "characters": total_chars,
        "duplicates_excluded": duplicates,
        "too_short_excluded": too_short,
        "article_id_count": len(seen_ids),
        "unique_content_hash_count": len(seen_hashes),
        "manifest": output_path.name,
        "manifest_sha256": manifest_sha,
        "manifest_bytes": manifest_bytes,
    }


def download_command(args: argparse.Namespace) -> None:
    if args.training_raw_dir.is_symlink():
        raise ValueError("--training-raw-dir must not be a symlink")
    training_raw_dir = args.training_raw_dir.resolve(strict=True)
    if not training_raw_dir.is_dir():
        raise ValueError("--training-raw-dir must be a directory")
    output_input = args.out_dir.expanduser()
    if output_input.is_symlink():
        raise ValueError("--out-dir must not be a symlink")
    output_dir = output_input.resolve()
    if (
        output_dir == training_raw_dir
        or training_raw_dir in output_dir.parents
        or output_dir in training_raw_dir.parents
    ):
        raise ValueError(
            "Held-out raw corpus must be stored outside the original training raw directory tree."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.is_symlink():
        raise ValueError("--out-dir must not be a symlink")

    reports = []
    for language in args.langs:
        excluded_ids, excluded_hashes = read_training_exclusions(training_raw_dir, language)
        report = download_language(
            language,
            output_dir,
            excluded_ids,
            excluded_hashes,
            max_docs=args.max_docs,
            min_chars=args.min_chars,
            shuffle_buffer=args.shuffle_buffer,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        reports.append(report)

    report_path = output_dir / "download_report.json"
    if report_path.is_symlink():
        raise ValueError("download_report.json must not be a symlink")
    report_path.write_text(
        json.dumps(reports, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Held-out source manifests: {output_dir}")
    print(f"Download report: {report_path}")


def split_text(text: str, target_chars: int = 4000) -> list[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
    chunks: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= target_chars:
            chunks.append(paragraph)
            continue
        pieces = re.split(r"(?<=[.!?。！？])\s+", paragraph)
        buffer = ""
        for piece in pieces:
            if buffer and len(buffer) + len(piece) + 1 > target_chars:
                chunks.append(buffer.strip())
                buffer = piece
            else:
                buffer = f"{buffer} {piece}".strip()
        if buffer.strip():
            chunks.append(buffer.strip())
    filtered = [chunk for chunk in chunks if len(chunk) >= 80]
    return filtered or ([max(chunks, key=len)] if chunks else [])


def prepare_language(
    language: str,
    raw_path: Path,
    tokenizer: Any,
    out_dir: Path,
) -> dict[str, Any]:
    if raw_path.is_symlink() or not raw_path.is_file():
        raise FileNotFoundError(f"Held-out JSONL manifest is missing or unsafe: {raw_path}")
    manifest_sha, manifest_bytes = sha256_file(raw_path)
    language_tag_id = tokenizer.token_to_id(SPECIAL_LANGUAGE_TAGS[language])
    eos_id = tokenizer.token_to_id("[EOS]")
    if language_tag_id is None or eos_id is None:
        raise ValueError("Pinned tokenizer lacks HEL-LM-Zero language or EOS special tokens")

    token_ids: list[int] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    document_count = 0
    with raw_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or row.get("language") != language
                or row.get("dataset_part") != "held_out"
            ):
                raise ValueError(f"Invalid held-out row {line_number}: {raw_path}")
            article_id = str(row.get("article_id", "")).strip()
            text = clean_text(row.get("text", ""))
            title = clean_text(row.get("title", ""))
            digest = str(row.get("content_sha256", "")).lower()
            if not article_id or digest != content_hash(text):
                raise ValueError(f"Held-out raw provenance/hash mismatch at row {line_number}")
            if article_id in seen_ids or digest in seen_hashes:
                raise ValueError(f"Duplicate held-out article at row {line_number}")
            seen_ids.add(article_id)
            seen_hashes.add(digest)
            document = f"{title}\n\n{text}" if title else text
            for chunk in split_text(document):
                token_ids.append(int(language_tag_id))
                token_ids.extend(tokenizer.encode(chunk, add_special_tokens=False).ids)
                token_ids.append(int(eos_id))
            document_count += 1

    if not token_ids:
        raise ValueError(f"No tokens were produced for held-out language {language}")
    vocab_size = int(tokenizer.get_vocab_size())
    if max(token_ids) >= vocab_size:
        raise ValueError("Tokenizer emitted a token ID outside its vocabulary")
    dtype = np.uint16 if max(token_ids) < np.iinfo(np.uint16).max else np.uint32
    values = np.asarray(token_ids, dtype=dtype)
    output_path = out_dir / f"heldout_{language}.bin"
    values.tofile(output_path)
    token_sha, token_bytes = sha256_file(output_path)
    return {
        "language": language,
        "dataset_part": "held_out",
        "documents": document_count,
        "tokens": int(values.size),
        "file": output_path.name,
        "dtype": str(values.dtype),
        "sha256": token_sha,
        "bytes": token_bytes,
        "source_manifest": raw_path.name,
        "source_manifest_sha256": manifest_sha,
        "source_manifest_bytes": manifest_bytes,
        "article_id_count": len(seen_ids),
        "content_hash_count": len(seen_hashes),
    }


def prepare_command(args: argparse.Namespace) -> None:
    raw_dir = args.raw_dir.expanduser().resolve(strict=True)
    if not raw_dir.is_dir():
        raise ValueError("--raw-dir must be a directory")
    tokenizer_input = args.tokenizer.expanduser()
    if tokenizer_input.is_symlink():
        raise ValueError("--tokenizer must not be a symlink")
    tokenizer_path = tokenizer_input.resolve(strict=True)
    if not tokenizer_path.is_file():
        raise ValueError("--tokenizer must be a regular local file")
    tokenizer_sha, tokenizer_bytes = sha256_file(tokenizer_path)

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Package 'tokenizers' is required. Install it in the active environment: "
            "python -m pip install tokenizers"
        ) from exc
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = int(tokenizer.get_vocab_size())
    if vocab_size != args.expected_vocab_size:
        raise ValueError(
            f"Tokenizer vocab is {vocab_size}, expected {args.expected_vocab_size}"
        )

    out_input = args.out_dir.expanduser()
    if out_input.is_symlink():
        raise ValueError("--out-dir must not be a symlink")
    out_dir = out_input.resolve()
    if (
        out_dir == raw_dir
        or raw_dir in out_dir.parents
        or out_dir in raw_dir.parents
    ):
        raise ValueError("Processed held-out streams must be stored outside the raw manifest directory.")
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": "HEL-LM-Zero-token-stream-v1",
        "dataset_part": "held_out",
        "vocab_size": vocab_size,
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha256": tokenizer_sha,
        "tokenizer_bytes": tokenizer_bytes,
        "languages": {},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    for language in args.langs:
        raw_path = raw_dir / f"heldout_{language}.jsonl"
        info = prepare_language(language, raw_path, tokenizer, out_dir)
        metadata["languages"][language] = info
        print(
            f"{language}: {info['documents']:,} documents, "
            f"{info['tokens']:,} tokens, SHA-256 {info['sha256']}",
            flush=True,
        )

    metadata_path = out_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metadata_sha, metadata_bytes = sha256_file(metadata_path)
    print(
        f"Held-out token streams prepared: {out_dir}\n"
        f"Tokenizer SHA-256: {tokenizer_sha}\n"
        f"Metadata SHA-256: {metadata_sha} ({metadata_bytes} bytes)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and tokenize an independent HEL-LM-Zero held-out corpus."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser(
        "download",
        help="Stream a new Wikimedia sample while excluding original train/validation source articles.",
    )
    download.add_argument("--training-raw-dir", type=Path, required=True)
    download.add_argument("--out-dir", type=Path, required=True)
    download.add_argument("--langs", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    download.add_argument("--max-docs", type=int, default=2000)
    download.add_argument("--min-chars", type=int, default=500)
    download.add_argument("--shuffle-buffer", type=int, default=5000)
    download.add_argument("--seed", type=int, default=1729)
    download.add_argument("--overwrite", action="store_true")
    download.set_defaults(func=download_command)

    prepare = commands.add_parser(
        "prepare",
        help="Encode held-out documents with the existing HEL-LM-Zero tokenizer.",
    )
    prepare.add_argument("--raw-dir", type=Path, required=True)
    prepare.add_argument("--tokenizer", type=Path, required=True)
    prepare.add_argument("--out-dir", type=Path, required=True)
    prepare.add_argument("--langs", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    prepare.add_argument("--expected-vocab-size", type=int, default=16000)
    prepare.set_defaults(func=prepare_command)

    args = parser.parse_args()
    if args.command == "download":
        if args.max_docs <= 0 or args.min_chars <= 0 or args.shuffle_buffer <= 0:
            parser.error("--max-docs, --min-chars and --shuffle-buffer must be positive")
    elif args.expected_vocab_size <= 0:
        parser.error("--expected-vocab-size must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
