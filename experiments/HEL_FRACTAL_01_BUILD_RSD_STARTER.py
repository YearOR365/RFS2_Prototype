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
    "author/fiction/period/19-1/corpus/bestuzhev_fregat.txt": "32bfe9dc3d920a4413e99a8245db345d6c21a55884a5588eeed9497f431f2523",
    "author/fiction/period/19-1/corpus/bulgarin_dimitriy_b1.txt": "90e0ba141e453459e7dbc0d2a860c6fcd1228e9a942b6e309d7b45d90892e18e",
    "author/fiction/period/19-1/corpus/gogol_mertvye_b1.txt": "a01faa6398db1f95b3f2541f91611538fe29b06b452103ca489858fc8fa614a4",
    "author/fiction/period/19-1/corpus/lazhechnikov_ledyanoy_b1.txt": "97b44920611ca3c9070277bdc8a7468f3931cca998012da738ba1e1a31e18d5a",
    "author/fiction/period/19-1/corpus/narezhnyy_zhilblaz_b1.txt": "f92030ea62f0f3f07b586cceaf303a1f28a4edbf5c34c2d3efcbe4cd58478aea",
    "author/fiction/period/19-1/corpus/pogorelskiy_monastyrka.txt": "467e5c54834314c8f1378ef04218506a68ea3e798ff60ff0d1d70ff949f1ce68",
    "author/fiction/period/19-1/corpus/pushkin_kapitanskaya.txt": "91b2f01b6b9a3f3725adc9966aeb0e6a5d61db1ffd8a25492f0b539cc162f34e",
    "author/fiction/period/19-1/corpus/zagoskin_roslavlev_b1.txt": "94ba79536db6f168adcbc594f5e6e69e3ca750fe2f1431222e1ea7b4f08b9ddc",
    "author/fiction/period/19-1/corpus/gogol_taras.txt": "d6fbf95a31a6bcd02a006e5e2d88069eee362aaeec476eca4cac06c8af8d8f3f",
    "author/fiction/period/19-1/corpus/lermontov_mary.txt": "16e52f62c1f19c70d798deb7ae46452175d90eebc6a7619e622d7199043fcbc1",
    "author/fiction/period/19-1/corpus/saltykov_protivorechiya.txt": "2c9de64dfcadf2f47175f8a8295065e7ea1b8fefed0525f516cba49e75c7d973",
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
