from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATASET_ID = "wikimedia/wikipedia"
SNAPSHOT = "20231101"
LANGUAGES = ("ru", "en", "zh")
DATASET_CONFIGS = {lang: f"{SNAPSHOT}.{lang}" for lang in LANGUAGES}
LICENSE_NOTICE = (
    "The wikimedia/wikipedia dataset card states that original Wikipedia text is licensed under "
    "GNU Free Documentation License (GFDL) and Creative Commons Attribution-ShareAlike 3.0 "
    "(CC BY-SA 3.0). Some source texts may have additional or different terms. Preserve source "
    "metadata and review the dataset card and license terms before redistribution or commercial use."
)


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


def write_shard(output_dir: Path, language: str, shard_index: int, documents: list[dict[str, str]]) -> Path:
    language_dir = output_dir / language
    language_dir.mkdir(parents=True, exist_ok=True)
    path = language_dir / f"wiki_{SNAPSHOT}_{language}_{shard_index:03d}.txt"
    parts: list[str] = []
    for document in documents:
        title = document["title"].strip()
        body = document["text"].strip()
        parts.append(f"{title}\n\n{body}" if title else body)
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return path


def export_language(
    language: str,
    output_dir: Path,
    max_docs: int,
    docs_per_shard: int,
    min_chars: int,
    shuffle_buffer: int,
    seed: int,
    overwrite: bool,
) -> dict[str, Any]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Package 'datasets' is required. Install it in the project .venv: "
            "python -m pip install datasets"
        ) from exc

    if language not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported language: {language}")

    language_dir = output_dir / language
    language_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"wiki_{SNAPSHOT}_{language}_"
    existing = list(language_dir.glob(f"{prefix}*.txt"))
    manifest_path = language_dir / f"{prefix}sources.jsonl"
    if (existing or manifest_path.exists()) and not overwrite:
        raise FileExistsError(
            f"Output already contains files for {language}: {language_dir}. "
            "Choose another --out-dir or pass --overwrite."
        )
    if overwrite:
        for path in existing:
            path.unlink()
        if manifest_path.exists():
            manifest_path.unlink()

    config = DATASET_CONFIGS[language]
    print(f"[{language}] Streaming {DATASET_ID}/{config}", flush=True)
    dataset = load_dataset(DATASET_ID, config, split="train", streaming=True)
    dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)

    seen_hashes: set[str] = set()
    shard_docs: list[dict[str, str]] = []
    shard_index = 0
    accepted = 0
    duplicates = 0
    too_short = 0
    total_chars = 0
    manifest_rows: list[dict[str, Any]] = []

    for row in dataset:
        raw_text = clean_text(row.get("text", ""))
        title = clean_text(row.get("title", ""))
        if len(raw_text) < min_chars:
            too_short += 1
            continue
        digest = content_hash(raw_text)
        if digest in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(digest)

        document = {"title": title, "text": raw_text}
        shard_docs.append(document)
        accepted += 1
        total_chars += len(raw_text)
        manifest_rows.append(
            {
                "dataset": DATASET_ID,
                "config": config,
                "snapshot": SNAPSHOT,
                "language": language,
                "article_id": str(row.get("id", "")),
                "title": title,
                "url": str(row.get("url", "")),
                "content_sha256": digest,
                "license_reference": "wikimedia/wikipedia dataset card; GFDL and CC BY-SA 3.0, with possible per-source variations",
            }
        )

        if len(shard_docs) >= docs_per_shard:
            path = write_shard(output_dir, language, shard_index, shard_docs)
            print(f"[{language}] wrote {path.name} ({len(shard_docs)} articles)", flush=True)
            shard_index += 1
            shard_docs = []

        if accepted >= max_docs:
            break

    if shard_docs:
        path = write_shard(output_dir, language, shard_index, shard_docs)
        print(f"[{language}] wrote {path.name} ({len(shard_docs)} articles)", flush=True)
        shard_index += 1

    if accepted == 0:
        raise RuntimeError(f"No usable articles were exported for {language}.")
    if shard_index < 2:
        raise RuntimeError(
            f"Only {shard_index} shard(s) created for {language}. Need at least 2 files "
            "for the current train/validation split. Increase --max-docs or lower --docs-per-shard."
        )

    with manifest_path.open("w", encoding="utf-8") as handle:
        for item in manifest_rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {
        "language": language,
        "dataset": DATASET_ID,
        "config": config,
        "accepted_articles": accepted,
        "shards": shard_index,
        "characters": total_chars,
        "duplicates_skipped": duplicates,
        "too_short_skipped": too_short,
        "average_chars_per_article": round(total_chars / accepted),
        "manifest": manifest_path.name,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream a bounded Wikimedia Wikipedia sample into HEL-LM raw text folders."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--langs", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    parser.add_argument("--max-docs", type=int, default=5000)
    parser.add_argument("--docs-per-shard", type=int, default=250)
    parser.add_argument("--min-chars", type=int, default=500)
    parser.add_argument("--shuffle-buffer", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.max_docs < 2 or args.docs_per_shard < 1:
        parser.error("--max-docs must be >= 2 and --docs-per-shard must be >= 1")
    if args.min_chars < 1 or args.shuffle_buffer < 1:
        parser.error("--min-chars and --shuffle-buffer must be >= 1")

    output_dir = args.out_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    notice_path = output_dir / "WIKIMEDIA_LICENSE_NOTICE.txt"
    if not notice_path.exists():
        notice_path.write_text(LICENSE_NOTICE + "\n", encoding="utf-8")

    reports = []
    for language in args.langs:
        report = export_language(
            language=language,
            output_dir=output_dir,
            max_docs=args.max_docs,
            docs_per_shard=args.docs_per_shard,
            min_chars=args.min_chars,
            shuffle_buffer=args.shuffle_buffer,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        reports.append(report)

    report_path = output_dir / "download_report.json"
    report_path.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nExport complete: {output_dir}")
    print(f"Report: {report_path}")
    print("Next: run HEL_LM_ZERO_01_PREPARE_DATA with --raw-dir and --out-dir")


if __name__ == "__main__":
    main()
