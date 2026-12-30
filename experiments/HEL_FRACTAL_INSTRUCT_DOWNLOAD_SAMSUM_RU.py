from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen


DATASET_ID = "d0rj/samsum-ru"
DATASET_REVISION = "1793e9dd237ca8960f16ca3aefdcd65f08e3de9a"
LICENSE = "CC-BY-NC-ND-4.0"

FILES: dict[str, dict[str, Any]] = {
    "train": {
        "name": "train-00000-of-00001-76cc3fe8132d8f4b.parquet",
        "sha256": "6207a7360abbd31b525202a5af285983009c1134eaeb9ca0f133160f426db50f",
        "rows": 14731,
    },
    "validation": {
        "name": "validation-00000-of-00001-111fbc2081be60b7.parquet",
        "sha256": "722f175a3d16a1e1658d2a5c82d893f39980790be7221f90c0619a32df34afab",
        "rows": 818,
    },
    "test": {
        "name": "test-00000-of-00001-e5495f81e41a1924.parquet",
        "sha256": "ca670738f2ee199a6e7f5a725fe99c5bb0945938bd4cc0bfe1c8a7df453d6b53",
        "rows": 819,
    },
}

DEFAULT_OUTPUT = Path("datasets/raw/hel_samsum_ru")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(split: str, output_dir: Path) -> Path:
    item = FILES[split]
    filename = str(item["name"])
    destination = output_dir / filename
    expected = str(item["sha256"])

    if destination.exists():
        observed = sha256_file(destination)
        if observed == expected:
            print(f"[DATA] verified existing {filename}", flush=True)
            return destination
        print(f"[DATA] replacing file with unexpected SHA-256: {filename}", flush=True)

    url = (
        "https://huggingface.co/datasets/"
        f"{DATASET_ID}/resolve/{DATASET_REVISION}/data/{filename}"
    )
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = Request(
        url,
        headers={"User-Agent": "HEL-RFS2-SAMSum-RU-preparer/1.0"},
    )
    digest = hashlib.sha256()
    started = time.perf_counter()
    received = 0

    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as stream:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                stream.write(block)
                digest.update(block)
                received += len(block)
        observed = digest.hexdigest()
        if observed != expected:
            raise ValueError(
                f"SHA-256 mismatch for {filename}: expected {expected}, got {observed}"
            )
        os.replace(temporary, destination)
    except Exception:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    print(
        f"[DATA] downloaded {filename}: {received:,} bytes "
        f"in {time.perf_counter() - started:.1f}s; SHA-256 verified",
        flush=True,
    )
    return destination


def read_parquet_rows(path: Path, expected_rows: int) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "SAMSum-RU is supplied as Parquet. Install pyarrow in the HEL Python "
            "environment: python -m pip install pyarrow"
        ) from exc

    table = pq.read_table(path, columns=["id", "dialogue", "summary"])
    actual_rows = int(table.num_rows)
    if actual_rows != int(expected_rows):
        raise ValueError(
            f"Unexpected row count in {path.name}: expected {expected_rows}, got {actual_rows}"
        )

    rows = table.to_pylist()
    seen_ids: set[str] = set()
    for index, row in enumerate(rows, 1):
        identifier = str(row.get("id") or "").strip()
        dialogue = row.get("dialogue")
        summary = row.get("summary")
        if not identifier or not isinstance(dialogue, str) or not dialogue.strip():
            raise ValueError(f"Invalid dialogue row {index} in {path.name}")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError(f"Invalid summary row {index} in {path.name}")
        if identifier in seen_ids:
            raise ValueError(f"Duplicate SAMSum-RU id {identifier!r} in {path.name}")
        seen_ids.add(identifier)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    temporary = path.with_suffix(path.suffix + ".part")
    digest = hashlib.sha256()
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                encoded = line.encode("utf-8")
                stream.write(line)
                digest.update(encoded)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download the pinned SAMSum-RU snapshot and export official "
            "train/validation and test records for HEL."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--accept-license-cc-by-nc-nd",
        action="store_true",
        help=(
            "Acknowledge the dataset's declared CC BY-NC-ND 4.0 terms. "
            "This flag is not a legal determination or a grant of model-training rights."
        ),
    )
    args = parser.parse_args()

    if not args.accept_license_cc_by_nc_nd:
        parser.error(
            "SAMSum-RU declares CC BY-NC-ND 4.0, including a NoDerivatives condition. "
            "Review whether the intended model training is permitted and obtain "
            "rights-holder/legal clearance where needed before proceeding. The "
            "--accept-license-cc-by-nc-nd flag only acknowledges the declared terms."
        )

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required. Install it in the HEL environment with "
            "python -m pip install pyarrow"
        ) from exc

    parquet_paths = {
        split: download_verified(split, output_dir)
        for split in ("train", "validation", "test")
    }
    source_rows = {
        split: read_parquet_rows(parquet_paths[split], int(FILES[split]["rows"]))
        for split in ("train", "validation", "test")
    }

    train_validation: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        for row in source_rows[split]:
            train_validation.append(
                {
                    "id": str(row["id"]),
                    "dialogue": str(row["dialogue"]).strip(),
                    "summary": str(row["summary"]).strip(),
                    "_hel_split": split,
                    "_hel_dataset": DATASET_ID,
                    "_hel_dataset_revision": DATASET_REVISION,
                }
            )

    test_rows = [
        {
            "id": str(row["id"]),
            "dialogue": str(row["dialogue"]).strip(),
            "summary": str(row["summary"]).strip(),
            # The RFS2 appender explicitly rejects this marker. Test data must
            # never be included in the train/validation archive.
            "_hel_split": "test",
            "_hel_dataset": DATASET_ID,
            "_hel_dataset_revision": DATASET_REVISION,
        }
        for row in source_rows["test"]
    ]

    train_validation_path = output_dir / "samsum_ru_train_validation.jsonl"
    test_path = output_dir / "samsum_ru_test_external.jsonl"
    train_validation_sha = write_jsonl(train_validation_path, train_validation)
    test_sha = write_jsonl(test_path, test_rows)

    manifest = {
        "schema": "HEL-SAMSUM-RU-SOURCE-MANIFEST-v1",
        "dataset_id": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": LICENSE,
        "license_scope": (
            "The dataset card declares CC BY-NC-ND 4.0, including a NoDerivatives "
            "condition. The license metadata does not by itself establish that "
            "training model weights is permitted. Confirm the intended use with "
            "the rights holder or qualified legal counsel before training. Do not "
            "redistribute the raw data, adapted data, model weights, or other "
            "derivatives without separate rights-holder/legal clearance."
        ),
        "language": "Russian, translated from English using Google Translator",
        "task": "dialogue summarization",
        "fields": ["id", "dialogue", "summary"],
        "official_splits": {
            split: {
                "rows": int(FILES[split]["rows"]),
                "parquet_file": str(FILES[split]["name"]),
                "parquet_sha256": str(FILES[split]["sha256"]),
            }
            for split in ("train", "validation", "test")
        },
        "exported_files": {
            "train_validation_jsonl": {
                "path": str(train_validation_path),
                "rows": len(train_validation),
                "sha256": train_validation_sha,
                "contains_splits": ["train", "validation"],
            },
            "test_jsonl": {
                "path": str(test_path),
                "rows": len(test_rows),
                "sha256": test_sha,
                "contains_splits": ["test"],
                "rfs2_training_allowed": False,
            },
        },
        "training_policy": {
            "preserve_official_validation": True,
            "test_is_external_to_rfs2": True,
            "cross_source_prompt_overlap_checked_by_appender": True,
        },
    }

    manifest_path = output_dir / "samsum_ru_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "status": "downloaded_and_verified",
                "dataset": DATASET_ID,
                "revision": DATASET_REVISION,
                "license": LICENSE,
                "train_rows": len(source_rows["train"]),
                "validation_rows": len(source_rows["validation"]),
                "test_rows": len(source_rows["test"]),
                "train_validation_jsonl": str(train_validation_path),
                "test_external_jsonl": str(test_path),
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
