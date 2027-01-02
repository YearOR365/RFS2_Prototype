#!/usr/bin/env python3
"""Comparable real-Safetensors round-trip benchmark for RFS2 main/QOPT/candidate snapshots.

No torch/model execution is required. The benchmark hashes the pinned source file,
streams tensor bytes into RFS2, then verifies each reconstructed tensor byte-for-byte.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import platform
import random
import struct
import sys
import time
from pathlib import Path
from statistics import median


MIB = 1024 * 1024
BLOCK = 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * MIB), b""):
            h.update(block)
    return h.hexdigest()


def read_safetensors(path: Path, expected_sha: str) -> tuple[list[dict], int]:
    if sha256_file(path) != expected_sha.lower():
        raise ValueError(f"{path.name}: source SHA-256 mismatch")
    size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated Safetensors header length")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len <= 0 or header_len > min(size - 8, 100 * MIB):
            raise ValueError("invalid Safetensors header length")
        raw_header = f.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError("truncated Safetensors header")
    header = json.loads(raw_header.decode("utf-8"))
    data_offset = 8 + header_len
    item_sizes = {
        "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
        "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
        "U32": 4, "I32": 4, "F32": 4,
        "U64": 8, "I64": 8, "F64": 8,
    }
    tensors = []
    for name, desc in header.items():
        if name == "__metadata__":
            continue
        dtype = str(desc["dtype"]).upper()
        shape = [int(x) for x in desc["shape"]]
        offsets = desc["data_offsets"]
        if dtype not in item_sizes or len(offsets) != 2:
            raise ValueError(f"unsupported tensor descriptor {name}/{dtype}")
        start, stop = int(offsets[0]), int(offsets[1])
        nbytes = 1
        for dim in shape:
            if dim < 0:
                raise ValueError(f"negative dimension in {name}")
            nbytes *= dim
        nbytes *= item_sizes[dtype]
        if start < 0 or stop < start or stop - start != nbytes:
            raise ValueError(f"shape/offset mismatch in {name}")
        if data_offset + stop > size:
            raise ValueError(f"tensor {name} extends past file end")
        tensors.append({
            "name": name, "dtype": dtype, "shape": shape,
            "offset": data_offset + start, "nbytes": nbytes,
        })
    ranges = sorted((t["offset"], t["offset"] + t["nbytes"], t["name"]) for t in tensors)
    cursor = data_offset
    for start, stop, name in ranges:
        if start != cursor:
            raise ValueError(f"Safetensors payload gap/overlap at {name}")
        cursor = stop
    if cursor != size:
        raise ValueError("Safetensors has trailing or unreferenced payload bytes")
    return sorted(tensors, key=lambda x: x["name"]), size


def hash_tensor(path: Path, tensor: dict) -> str:
    digest = hashlib.sha256()
    remaining = tensor["nbytes"]
    with path.open("rb") as f:
        f.seek(tensor["offset"])
        while remaining:
            block = f.read(min(BLOCK, remaining))
            if not block:
                raise ValueError("truncated tensor payload: " + tensor["name"])
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def tensor_blocks(path: Path, tensor: dict):
    remaining = tensor["nbytes"]
    with path.open("rb") as f:
        f.seek(tensor["offset"])
        while remaining:
            block = f.read(min(BLOCK, remaining))
            if not block:
                raise ValueError("truncated tensor payload: " + tensor["name"])
            remaining -= len(block)
            yield block


def load_rfs2(root: Path):
    # Keep main and QOPT modules isolated: both intentionally use the package name rfs2.
    for name in list(sys.modules):
        if name == "rfs2" or name.startswith("rfs2."):
            del sys.modules[name]
    root_text = str(root.resolve())
    sys.path.insert(0, root_text)
    try:
        writer_module = importlib.import_module("rfs2.writer")
        reader_module = importlib.import_module("rfs2.reader")
        return writer_module.RFS2Writer, reader_module.RFS2Reader
    except Exception:
        sys.path.remove(root_text)
        raise


def run_case(root: Path, model: dict, tensors: list[dict], source_hashes: dict,
             mode: str, trial: int, output_dir: Path) -> dict:
    Writer, Reader = load_rfs2(root)
    writer_params = inspect.signature(Writer).parameters
    reader_params = inspect.signature(Reader).parameters

    chunk_bytes = BLOCK if "_1m" in mode else 4 * MIB
    deflate_level = int(mode.rsplit("_level", 1)[1]) if "_level" in mode else 6
    kwargs = {"max_chunk_bytes": chunk_bytes, "deflate_level": deflate_level}
    codec = "deflate"
    if mode.startswith(("qopt", "candidate")):
        workers = 1 if "serial" in mode else 4
        if "parallel_workers" in writer_params:
            kwargs["parallel_workers"] = workers
        if "max_pending_chunks" in writer_params:
            kwargs["max_pending_chunks"] = 8 if workers > 1 else 1
        if "paged_index" in writer_params:
            kwargs["paged_index"] = mode.startswith("qopt_v21")
        codec = "auto" if "auto" in mode else "deflate"

    reader_kwargs = {}
    if "parallel_workers" in reader_params:
        reader_kwargs["parallel_workers"] = 4
    if "max_pending_chunks" in reader_params:
        reader_kwargs["max_pending_chunks"] = 8

    archive = output_dir / f"{model['label']}.{mode}.trial{trial}.rfs2"
    archive.unlink(missing_ok=True)
    logical_bytes = sum(t["nbytes"] for t in tensors)

    process_cpu_start = time.process_time()
    start = time.perf_counter()
    writer = Writer(
        archive,
        model_metadata={
            "benchmark": "RFS2_CROSS_BRANCH_REAL_WEIGHT_AUDIT",
            "source_model": model["label"],
            "source_sha256": model["sha256"],
            "implementation": mode,
        },
        **kwargs,
    )
    try:
        with writer:
            for tensor in tensors:
                writer.add_tensor_stream(
                    tensor["name"],
                    tensor_blocks(model["path"], tensor),
                    dtype=tensor["dtype"],
                    shape=tensor["shape"],
                    codec=codec,
                )
            writer.finalize()
    finally:
        try:
            writer.close()
        except Exception:
            pass
    write_seconds = time.perf_counter() - start
    write_cpu_seconds = time.process_time() - process_cpu_start
    archive_bytes = archive.stat().st_size
    archive_sha = sha256_file(archive)

    integrity_start = time.perf_counter()
    read_cpu_start = time.process_time()
    with Reader(archive, **reader_kwargs) as reader:
        reader.verify_integrity()
    integrity_seconds = time.perf_counter() - integrity_start

    restore_start = time.perf_counter()
    verified = 0
    with Reader(archive, **reader_kwargs) as reader:
        if set(reader.tensors) != set(source_hashes):
            raise RuntimeError(f"{mode}: tensor inventory differs from source")
        for tensor in tensors:
            digest = hashlib.sha256()
            byte_count = 0
            for block in reader.iter_tensor_chunks(tensor["name"]):
                digest.update(block)
                byte_count += len(block)
            if byte_count != tensor["nbytes"] or digest.hexdigest() != source_hashes[tensor["name"]]:
                raise RuntimeError(f"{mode}: exact tensor restore failed: {tensor['name']}")
            verified += 1
    restore_seconds = time.perf_counter() - restore_start
    read_cpu_seconds = time.process_time() - read_cpu_start

    result = {
        "model": model["label"],
        "mode": mode,
        "trial": trial,
        "format_version": "2.1" if mode.startswith("qopt_v21") else "2.0",
        "logical_bytes": logical_bytes,
        "archive_bytes": archive_bytes,
        "compression_ratio": archive_bytes / logical_bytes if logical_bytes else 0,
        "size_saving_percent": 100.0 * (1.0 - archive_bytes / logical_bytes) if logical_bytes else 0,
        "write_seconds": write_seconds,
        "write_cpu_seconds": write_cpu_seconds,
        "write_mib_s": logical_bytes / MIB / write_seconds,
        "integrity_seconds": integrity_seconds,
        "restore_seconds": restore_seconds,
        "read_cpu_seconds": read_cpu_seconds,
        "restore_mib_s": logical_bytes / MIB / restore_seconds,
        "archive_sha256": archive_sha,
        "verified_tensors": verified,
        "all_tensors_exact": verified == len(tensors),
        "codec": codec,
        "chunk_bytes": chunk_bytes,
        "deflate_level": deflate_level,
        "writer_workers": kwargs.get("parallel_workers", 1),
        "paged_index": kwargs.get("paged_index", False),
    }
    archive.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--qopt-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--model", action="append", nargs=3,
                        metavar=("LABEL", "PATH", "SHA256"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least one")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    models = []
    for label, source, expected_sha in args.model:
        path = Path(source)
        tensors, file_bytes = read_safetensors(path, expected_sha)
        model = {
            "label": label, "path": path, "sha256": expected_sha.lower(),
            "file_bytes": file_bytes,
        }
        hashes = {t["name"]: hash_tensor(path, t) for t in tensors}
        models.append((model, tensors, hashes))

    cases = [
        ("main_v20_deflate_4m", args.main_root),
        ("main_v20_deflate_1m", args.main_root),
        ("qopt_v20_deflate_serial_4m", args.qopt_root),
        ("qopt_v20_deflate_parallel_4m", args.qopt_root),
        ("qopt_v20_auto_parallel_4m", args.qopt_root),
        ("qopt_v21_auto_parallel_4m", args.qopt_root),
        ("candidate_v20_deflate_serial_4m", args.candidate_root),
        ("candidate_v20_deflate_parallel_4m", args.candidate_root),
        ("candidate_v20_auto_parallel_4m", args.candidate_root),
        ("candidate_v20_auto_parallel_1m", args.candidate_root),
        ("candidate_v20_deflate_parallel_1m_level1", args.candidate_root),
        ("candidate_v20_deflate_parallel_1m_level3", args.candidate_root),
        ("candidate_v20_deflate_parallel_1m_level6", args.candidate_root),
        ("candidate_v20_deflate_parallel_1m_level9", args.candidate_root),
    ]
    rng = random.Random(20270102)
    results = []
    for model, tensors, hashes in models:
        print(f"MODEL {model['label']} source_sha256={model['sha256']} "
              f"tensors={len(tensors)} bytes={model['file_bytes']}", flush=True)
        for trial in range(1, args.repeats + 1):
            order = list(cases)
            rng.shuffle(order)
            for mode, root in order:
                print(f"RUN {model['label']} {mode} trial={trial}", flush=True)
                row = run_case(root, model, tensors, hashes, mode, trial, args.output_dir)
                results.append(row)
                print("RESULT " + json.dumps(row, sort_keys=True), flush=True)

    summary = {}
    for model, _, _ in models:
        summary[model["label"]] = {}
        for mode, _ in cases:
            rows = [r for r in results if r["model"] == model["label"] and r["mode"] == mode]
            summary[model["label"]][mode] = {
                "trials": len(rows),
                "median_archive_bytes": median(r["archive_bytes"] for r in rows),
                "median_write_seconds": median(r["write_seconds"] for r in rows),
                "median_restore_seconds": median(r["restore_seconds"] for r in rows),
                "median_write_mib_s": median(r["write_mib_s"] for r in rows),
                "median_restore_mib_s": median(r["restore_mib_s"] for r in rows),
                "all_tensors_exact": all(r["all_tensors_exact"] for r in rows),
            }
    report = {
        "schema": "RFS2-CROSS-BRANCH-REAL-WEIGHT-AUDIT-2",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "methodology": {
            "models": "Official Safetensors files pinned by full-file SHA-256.",
            "chunk_bytes": "1 MiB or 4 MiB as declared per run",
            "repeats": args.repeats,
            "order": "Deterministically randomized implementation order per trial.",
            "write_timer": "Writer init through archive finalize; source tensor streaming included.",
            "restore_timer": "Integrity scan and full tensor reconstruction are separate; restore timer hashes every reconstructed tensor against source bytes.",
            "main": "Current main RFS2 v2.0, serial DEFLATE level 6; both 1 MiB and production-default 4 MiB chunk sizes.",
            "qopt_v20_serial": "QOPT snapshot, RFS2 v2.0, serial DEFLATE level 6, 4 MiB chunks.",
            "qopt_v20_parallel": "QOPT snapshot, RFS2 v2.0, four bounded encode/decode workers, DEFLATE level 6, 4 MiB chunks.",
            "qopt_v20_auto": "QOPT snapshot, RFS2 v2.0, four bounded workers and adaptive RAW/DEFLATE, 4 MiB chunks.",
            "qopt_v21_auto": "QOPT snapshot, RFS2 v2.1 paged index, four bounded encode/decode workers and adaptive RAW/DEFLATE, 4 MiB chunks.",
            "candidate": "Mainline-based RFS2 v2.0 candidate, bounded parallel encode/decode, pread positional reads, global Reader admission limit, strict JSON metadata and adaptive RAW/DEFLATE.",
            "deflate_level_sweep": "Candidate, four workers, 1 MiB chunks, DEFLATE levels 1, 3, 6 and 9; two repeats per real checkpoint.",
            "limitations": "Warm OS page cache after first pass; two trials; this is storage round-trip, not model inference or training.",
        },
        "summary": summary,
        "runs": results,
    }
    report_path = args.output_dir / "rfs2_cross_branch_real_weight_audit.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"REPORT {report_path}", flush=True)


if __name__ == "__main__":
    main()
