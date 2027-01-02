from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

SOURCE_REPOSITORY = "https://github.com/nevmenandr/RSD"
SOURCE_COMMIT = "506c235531eaf8dc74303e36bed0f9448a509088"
RAW_BASE = f"https://raw.githubusercontent.com/nevmenandr/RSD/{SOURCE_COMMIT}/"
EXPECTED_BASE_MANIFEST_SHA256 = "186de6fb788a1fff8c746b25b43f8d55e3cd7da2f613f996547232cdf52c65da"
EXPECTED_BASE_TRAIN_SHA256 = "dac110126dcaf56fc820919da1b1a36400f013218f296e1fca7c9d87c3f65db5"
EXPECTED_BASE_VALIDATION_SHA256 = "0e3fa3436d6e261ae68fb625e57fdc30afa8e3a0128da4fcf35423fc6aab9ff9"

# These are three complete, previously unused RSD works. Earlier HEL runs
# consumed other RSD test documents (Radishchev/Krylov), not these works.
FRESH_TEST_DOCUMENTS = {
    "author/fiction/period/19-1/corpus/bestuzhev_mulla.txt":
        "9a78da400d18ef9eb778a4efeeefc147b2fe96bb",
    "author/fiction/period/19-1/corpus/lermontov_vadim.txt":
        "6e24b3e5b5ebb6a9af52bad6aa2613fe8e70e796",
    "author/fiction/period/19-1/corpus/pushkin_dubrovsky.txt":
        "c74ff6935705ee45eded06a188c2b6f299e80111",
}


# Whole works used by the earlier RSD holdout. Their immutable Git blob IDs
# are pinned so a future extension cannot silently recycle those documents.
PREVIOUSLY_CONSUMED_TEST_DOCUMENTS = {
    "author/fiction/period/18/corpus/radischev_put1.txt":
        "220fa1d00e15d36bf02406e9ceb6783eb08b0707",
    "author/fiction/period/18/corpus/krylov_kaib.txt":
        "8b877f1d9afe62b4cc171346e6b4e8d9a2fc92f8",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def git_blob_sha1(payload: bytes) -> str:
    header = b"blob " + str(len(payload)).encode("ascii") + b"\0"
    return hashlib.sha1(header + payload).hexdigest()


def normalize_document(raw: bytes, source_path: str) -> bytes:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"RSD document is not UTF-8: {source_path}") from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError(f"RSD document is empty after normalization: {source_path}")
    return text.encode("utf-8")


def fetch_fresh_test_document(source_path: str, expected_git_blob: str) -> tuple[bytes, dict[str, Any]]:
    if source_path.startswith("/") or ".." in Path(source_path).parts:
        raise ValueError(f"Unsafe pinned source path: {source_path}")
    request = urllib.request.Request(
        RAW_BASE + source_path,
        headers={"User-Agent": "HEL-Fractal-Unseen-Holdout/1.0"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        raw = response.read()
    observed_git_blob = git_blob_sha1(raw)
    if observed_git_blob != expected_git_blob:
        raise ValueError(
            f"RSD git blob mismatch for {source_path}: "
            f"{observed_git_blob} != {expected_git_blob}"
        )
    payload = normalize_document(raw, source_path)
    return payload, {
        "source": source_path,
        "source_git_blob_sha1": observed_git_blob,
        "source_sha256": sha256_bytes(raw),
        "source_bytes": len(raw),
        "normalized_sha256": sha256_bytes(payload),
        "utf8_bytes_in_stream": len(payload),
    }


def build_dataset(base_dataset: Path, out_dir: Path) -> dict[str, Any]:
    base_dataset = base_dataset.expanduser().resolve(strict=True)
    if not base_dataset.is_dir():
        raise ValueError("--base-dataset must be a directory")
    if out_dir.is_symlink() or out_dir.exists():
        raise FileExistsError(f"Refusing an existing or symlink output directory: {out_dir}")
    out_dir = out_dir.expanduser()
    out_dir.mkdir(parents=True)

    base_manifest = base_dataset / "metadata.json"
    if base_manifest.is_symlink() or not base_manifest.is_file():
        raise FileNotFoundError("Base RSD starter metadata.json is missing")
    base_manifest_sha = sha256_bytes(base_manifest.read_bytes())
    if base_manifest_sha != EXPECTED_BASE_MANIFEST_SHA256:
        raise ValueError(
            "Base dataset is not the pinned RSD starter manifest: "
            f"{base_manifest_sha} != {EXPECTED_BASE_MANIFEST_SHA256}"
        )
    metadata = json.loads(base_manifest.read_text(encoding="utf-8"))
    if metadata.get("format") != "HEL-FRACTAL-BYTE-DATA-v2":
        raise ValueError("Base dataset must use HEL-FRACTAL-BYTE-DATA-v2")
    ru = metadata.get("languages", {}).get("ru")
    if not isinstance(ru, dict) or "test" in ru:
        raise ValueError("Expected the original RU train/validation-only RSD starter")
    if set(FRESH_TEST_DOCUMENTS) & set(PREVIOUSLY_CONSUMED_TEST_DOCUMENTS):
        raise ValueError("Fresh test document path overlaps a previously consumed RSD test")
    if set(FRESH_TEST_DOCUMENTS.values()) & set(PREVIOUSLY_CONSUMED_TEST_DOCUMENTS.values()):
        raise ValueError("Fresh test Git blob overlaps a previously consumed RSD test")

    train_info = ru["train"]
    validation_info = ru["validation"]
    if train_info["sha256"] != EXPECTED_BASE_TRAIN_SHA256:
        raise ValueError("Pinned base train split differs")
    if validation_info["sha256"] != EXPECTED_BASE_VALIDATION_SHA256:
        raise ValueError("Pinned base validation split differs")

    copied: dict[str, dict[str, Any]] = {}
    for split, info in (("train", train_info), ("validation", validation_info)):
        relative = Path(str(info["file"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe base split file path: {relative}")
        source = (base_dataset / relative).resolve(strict=True)
        if base_dataset not in source.parents or source.is_symlink():
            raise ValueError("Base split file is outside the dataset directory or is a symlink")
        payload = source.read_bytes()
        if len(payload) != int(info["bytes"]) or sha256_bytes(payload) != info["sha256"]:
            raise ValueError(f"Base {split} stream integrity check failed")
        target_name = "train_ru.u8" if split == "train" else "val_ru.u8"
        target = out_dir / target_name
        target.write_bytes(payload)
        copied[split] = {
            "file": target_name,
            "bytes": len(payload),
            "sha256": sha256_bytes(payload),
            "documents": info["documents"],
            "source_files": info["source_files"],
        }

    test_payloads: list[bytes] = []
    test_rows: list[dict[str, Any]] = []
    for path, git_sha1 in FRESH_TEST_DOCUMENTS.items():
        payload, info = fetch_fresh_test_document(path, git_sha1)
        test_payloads.append(payload)
        test_rows.append(info)
    test_stream = b"\n\n".join(test_payloads)
    test_path = out_dir / "test_ru.u8"
    test_path.write_bytes(test_stream)
    test_info = {
        "file": test_path.name,
        "bytes": len(test_stream),
        "sha256": sha256_bytes(test_stream),
        "documents": len(test_rows),
        "source_files": test_rows,
    }

    existing_sources = {
        row["source_sha256"]
        for split in (copied["train"], copied["validation"])
        for row in split["source_files"]
    }
    test_sources = {row["source_sha256"] for row in test_rows}
    if existing_sources & test_sources:
        raise RuntimeError("Fresh test document duplicates a train/validation source document")
    if len(test_sources) != len(test_rows):
        raise RuntimeError("Fresh test inventory contains duplicate source documents")
    if set(FRESH_TEST_DOCUMENTS) & {
        row["source"] for split in (copied["train"], copied["validation"])
        for row in split["source_files"]
    }:
        raise RuntimeError("Fresh test work path overlaps the original train/validation inventory")

    expanded = copy.deepcopy(metadata)
    expanded["source"] = dict(expanded.get("source", {}))
    expanded["source"].update({
        "repository": SOURCE_REPOSITORY,
        "commit": SOURCE_COMMIT,
        "fresh_test_extension": "three whole works not used for prior HEL RSD model evaluation",
        "base_manifest_sha256": base_manifest_sha,
        "test_policy": (
            "One-time unseen-work holdout extension. Original train and validation "
            "streams are byte-identical to the parent starter. Pinned test source bytes "
            "are read to build test_ru.u8, but no model evaluation is performed and "
            "test bytes are not used for training or validation."
        ),
    })
    expanded["split_policy"] = (
        "Original 8-work train and 3-work validation retained byte-identically; "
        "3 additional previously unused complete RSD works form a new one-time test split."
    )
    expanded["languages"]["ru"] = {
        "train": copied["train"],
        "validation": copied["validation"],
        "test": test_info,
    }
    expanded["holdout_extension"] = {
        "format": "HEL-FRACTAL-FRESH-UNSEEN-HOLDOUT-v1",
        "test_documents": [row["source"] for row in test_rows],
        "test_source_sha256": [row["source_sha256"] for row in test_rows],
        "test_source_documents_read_for_dataset_creation": True,
        "test_stream_created": True,
        "test_model_evaluation_performed_during_build": False,
        "test_bytes_used_for_training_or_validation": False,
        "previously_consumed_test_documents_reused": False,
        "parent_manifest_sha256": base_manifest_sha,
    }
    manifest_path = out_dir / "metadata.json"
    manifest_path.write_text(
        json.dumps(expanded, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "output_dir": str(out_dir.resolve()),
        "base_manifest_sha256": base_manifest_sha,
        "expanded_manifest_sha256": sha256_bytes(manifest_path.read_bytes()),
        "train_bytes": copied["train"]["bytes"],
        "validation_bytes": copied["validation"]["bytes"],
        "fresh_test_bytes": test_info["bytes"],
        "fresh_test_documents": len(test_rows),
        "test_documents": [row["source"] for row in test_rows],
        "all_splits_document_disjoint": True,
        "test_source_documents_read_for_dataset_creation": True,
        "test_stream_created": True,
        "test_model_evaluation_performed_during_build": False,
        "test_bytes_used_for_training_or_validation": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add a new, whole-work, previously unseen RSD holdout without changing RU train/validation bytes."
    )
    parser.add_argument("--base-dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.base_dataset, args.out_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
