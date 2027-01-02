from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

SOURCE_REPOSITORY = "https://github.com/nevmenandr/RSD"
SOURCE_COMMIT = "506c235531eaf8dc74303e36bed0f9448a509088"
RAW_BASE = f"https://raw.githubusercontent.com/nevmenandr/RSD/{SOURCE_COMMIT}/"

# The old RSD test works have already been opened by the earlier exploratory
# HEL runs. This release intentionally rebuilds only train/validation. It does
# not recreate, copy, download, or publish that consumed test split.
DOCUMENTS: dict[str, tuple[str, ...]] = {
    "train": (
        "author/fiction/period/19-1/corpus/bestuzhev_fregat.txt",
        "author/fiction/period/19-1/corpus/bulgarin_dimitriy_b1.txt",
        "author/fiction/period/19-1/corpus/gogol_mertvye_b1.txt",
        "author/fiction/period/19-1/corpus/lazhechnikov_ledyanoy_b1.txt",
        "author/fiction/period/19-1/corpus/narezhnyy_zhilblaz_b1.txt",
        "author/fiction/period/19-1/corpus/pogorelskiy_monastyrka.txt",
        "author/fiction/period/19-1/corpus/pushkin_kapitanskaya.txt",
        "author/fiction/period/19-1/corpus/zagoskin_roslavlev_b1.txt",
    ),
    "validation": (
        "author/fiction/period/19-1/corpus/gogol_taras.txt",
        "author/fiction/period/19-1/corpus/lermontov_mary.txt",
        "author/fiction/period/19-1/corpus/saltykov_protivorechiya.txt",
    ),
}

# SHA-256 of normalized UTF-8 documents, independently recorded in the
# earlier corpus manifest. These pins detect upstream replacement or drift.
EXPECTED_NORMALIZED_SHA256 = {
    "author/fiction/period/19-1/corpus/bestuzhev_fregat.txt": "fe3ea93a3c7a1f96cf3fabd106ed864c2f75f3e75e98f239d09f68a8cd19ea4a",
    "author/fiction/period/19-1/corpus/bulgarin_dimitriy_b1.txt": "97ad6dae26d6c6eafe0b84b482d785d079af610a3af7f5f773c98efbb2394842",
    "author/fiction/period/19-1/corpus/gogol_mertvye_b1.txt": "19f2f912d7a01cc290345648b5d28f16365df9135a6ae0e010e7060aaf3a9142",
    "author/fiction/period/19-1/corpus/lazhechnikov_ledyanoy_b1.txt": "3c3a772334a4ae57d4ce203e5b8f4996798465bc9681659f6523201fc4f076f9",
    "author/fiction/period/19-1/corpus/narezhnyy_zhilblaz_b1.txt": "10a3ef52bc44bb0c0f8f3dd61060153af53049b098472c1b74a96182f07f9f77",
    "author/fiction/period/19-1/corpus/pogorelskiy_monastyrka.txt": "59ece8f56d1570fefc5dbbfb9cd618cf6ccd66bf5787c0361c3f4258abee13ee",
    "author/fiction/period/19-1/corpus/pushkin_kapitanskaya.txt": "d1a90c34deb18deeae1ee47892a7b146305cbe4ae3f205e7fc043c35fa840574",
    "author/fiction/period/19-1/corpus/zagoskin_roslavlev_b1.txt": "0932625fcd6884c8b51697ba40bb67aae9d1da4e23f86ca7d4eade300c3e72fb",
    "author/fiction/period/19-1/corpus/gogol_taras.txt": "d783c5dfad381574681244c90a58e4b7439dc1ebff8fe01015a9b7019dbd85cd",
    "author/fiction/period/19-1/corpus/lermontov_mary.txt": "ee803c4375140108f95c1e13d7b897aa880699b8469d9277f6d5343d0a0c0500",
    "author/fiction/period/19-1/corpus/saltykov_protivorechiya.txt": "17668b60e123f390324adb54c54dc6eec384be0db936b4088a17171b6a34cdca",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def normalize_document(raw: bytes, source_path: str) -> bytes:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Source document is not UTF-8: {source_path}") from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError(f"Source document is empty after normalization: {source_path}")
    payload = text.encode("utf-8")
    expected = EXPECTED_NORMALIZED_SHA256[source_path]
    observed = sha256_bytes(payload)
    if observed != expected:
        raise ValueError(
            f"Normalized source SHA-256 mismatch for {source_path}: "
            f"{observed} != {expected}"
        )
    return payload


def fetch_document(source_path: str) -> tuple[bytes, dict[str, Any]]:
    if source_path.startswith("/") or ".." in Path(source_path).parts:
        raise ValueError(f"Unsafe pinned source path: {source_path}")
    request = urllib.request.Request(
        RAW_BASE + source_path,
        headers={"User-Agent": "HEL-Fractal-RSD-Starter/1.0"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        raw = response.read()
    payload = normalize_document(raw, source_path)
    return payload, {
        "source": source_path,
        "source_sha256": sha256_bytes(raw),
        "source_bytes": len(raw),
        "normalized_sha256": sha256_bytes(payload),
        "utf8_bytes_in_stream": len(payload),
    }


def write_split(out_dir: Path, split: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    for source_path in DOCUMENTS[split]:
        payload, info = fetch_document(source_path)
        chunks.append(payload)
        rows.append(info)

    stream = b"\n\n".join(chunks)
    filename = "train_ru.u8" if split == "train" else "val_ru.u8"
    target = out_dir / filename
    with target.open("xb") as handle:
        handle.write(stream)
    return {
        "file": filename,
        "bytes": len(stream),
        "sha256": sha256_bytes(stream),
        "documents": len(rows),
        "source_files": rows,
    }


def build_dataset(out_dir: Path) -> dict[str, Any]:
    if out_dir.is_symlink() or out_dir.exists():
        raise FileExistsError(f"Refusing an existing or symlink output directory: {out_dir}")
    out_dir.mkdir(parents=True)
    train_paths = set(DOCUMENTS["train"])
    validation_paths = set(DOCUMENTS["validation"])
    if train_paths & validation_paths:
        raise RuntimeError("A source document appears in both train and validation")
    if set(EXPECTED_NORMALIZED_SHA256) != train_paths | validation_paths:
        raise RuntimeError("Pinned SHA inventory differs from the split inventory")

    train = write_split(out_dir, "train")
    validation = write_split(out_dir, "validation")
    train_sources = {row["source_sha256"] for row in train["source_files"]}
    validation_sources = {row["source_sha256"] for row in validation["source_files"]}
    if train_sources & validation_sources:
        raise RuntimeError("Exact source document duplicate crossed the split boundary")

    metadata: dict[str, Any] = {
        "format": "HEL-FRACTAL-BYTE-DATA-v2",
        "encoding": "UTF-8 raw bytes; no tokenizer; no BPE; no vocabulary",
        "seed": 20270102,
        "split_policy": (
            "Fixed whole-document and whole-work RU split pinned to the RSD source commit. "
            "Only train and validation are emitted. The historic RSD test documents were "
            "already opened by earlier exploratory HEL runs and are intentionally excluded; "
            "this release makes no untouched-test or independent-generalization claim."
        ),
        "languages": {
            "ru": {
                "train": train,
                "validation": validation,
            }
        },
        "source": {
            "repository": SOURCE_REPOSITORY,
            "commit": SOURCE_COMMIT,
            "license_note": "The pinned RSD README describes the corpus texts as public domain.",
            "readme": SOURCE_REPOSITORY + "#readme",
            "test_status": "excluded_previously_consumed_holdout",
        },
    }
    manifest_path = out_dir / "metadata.json"
    manifest_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "output_dir": str(out_dir.resolve()),
        "manifest_sha256": sha256_bytes(manifest_path.read_bytes()),
        "train_bytes": train["bytes"],
        "validation_bytes": validation["bytes"],
        "train_documents": train["documents"],
        "validation_documents": validation["documents"],
        "test_stream_created": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the pinned RU train/validation dataset for a HEL Fractal starter."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.out_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
