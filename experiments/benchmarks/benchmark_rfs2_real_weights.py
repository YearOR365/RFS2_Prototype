#!/usr/bin/env python3
"""Lossless benchmark of real SmolLM2 Safetensors checkpoint weights."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, struct, tempfile, time, zlib
from collections import Counter
from pathlib import Path
from typing import Any, Iterator
import sys
import numpy as np

# Direct script execution places the benchmark directory, not repo root, on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rfs2 import RFS2Reader, RFS2Writer, RFSRF2Reader, RFSRF2Writer
from rfs2.fractal_discovery import DiscoveryConfig

MIB = 1024 * 1024
CHUNK = 1024 * 1024
LEAF = 1024 * 1024
ZLIB_MAGIC = b"R2REALZ1"
DTYPES = {
    "BOOL": np.dtype("?"), "U8": np.dtype("u1"), "I8": np.dtype("i1"),
    "U16": np.dtype("<u2"), "I16": np.dtype("<i2"), "BF16": np.dtype("<u2"),
    "F16": np.dtype("<f2"), "U32": np.dtype("<u4"), "I32": np.dtype("<i4"),
    "F32": np.dtype("<f4"), "U64": np.dtype("<u8"), "I64": np.dtype("<i8"),
    "F64": np.dtype("<f8"),
}


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * MIB), b""):
            h.update(b)
    return h.hexdigest()


def parse_safetensors(path: Path, label: str, expected_hash: str) -> dict[str, Any]:
    file_hash = hash_file(path)
    if file_hash != expected_hash:
        raise ValueError(f"{label} SHA-256 mismatch: {file_hash}")
    size = path.stat().st_size
    with path.open("rb") as f:
        nraw = f.read(8)
        if len(nraw) != 8:
            raise ValueError("Truncated Safetensors header")
        n = struct.unpack("<Q", nraw)[0]
        if n <= 0 or n > min(size - 8, 100 * MIB):
            raise ValueError(f"Invalid Safetensors header size: {n}")
        header_raw = f.read(n)
        if len(header_raw) != n:
            raise ValueError("Truncated Safetensors JSON header")
    header = json.loads(header_raw.decode("utf-8"))
    data_offset = 8 + n
    records = []
    for name, desc in header.items():
        if name == "__metadata__":
            continue
        dtype = str(desc["dtype"])
        shape = [int(x) for x in desc["shape"]]
        offsets = desc["data_offsets"]
        if dtype not in DTYPES or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"Unsupported descriptor for {label}/{name}")
        start, stop = offsets
        expected = int(np.prod(shape, dtype=np.int64)) * DTYPES[dtype].itemsize
        if start < 0 or stop < start or stop - start != expected or data_offset + stop > size:
            raise ValueError(f"Invalid tensor offsets/shape for {label}/{name}")
        records.append({
            "model": label, "tensor_name": name, "name": label + "/" + name,
            "dtype": dtype, "shape": shape, "raw_bytes": expected,
            "absolute_offset": data_offset + start, "length": stop - start,
        })
    ranges = sorted((x["absolute_offset"], x["absolute_offset"] + x["length"], x["name"]) for x in records)
    cursor = data_offset
    for start, end, name in ranges:
        if start != cursor:
            raise ValueError(f"Safetensors has gap/overlap at {name}")
        cursor = end
    if cursor != size:
        raise ValueError("Safetensors has unreferenced/trailing payload bytes")
    return {"label": label, "path": str(path), "file_bytes": size,
            "sha256": file_hash, "tensors": sorted(records, key=lambda x: x["tensor_name"])}


def raw_blocks(model: dict[str, Any], tensor: dict[str, Any], block_bytes: int = 4 * MIB) -> Iterator[bytes]:
    remaining = tensor["length"]
    with Path(model["path"]).open("rb") as f:
        f.seek(tensor["absolute_offset"])
        while remaining:
            b = f.read(min(block_bytes, remaining))
            if not b:
                raise ValueError("Unexpected EOF at " + tensor["name"])
            remaining -= len(b)
            yield b


def source_tensor_hash(model: dict[str, Any], tensor: dict[str, Any]) -> str:
    h = hashlib.sha256()
    count = 0
    for b in raw_blocks(model, tensor):
        h.update(b)
        count += len(b)
    if count != tensor["raw_bytes"]:
        raise ValueError("Tensor byte-count mismatch: " + tensor["name"])
    return h.hexdigest()


def verify_hash(actual: str, expected: str, label: str) -> None:
    if actual != expected:
        raise RuntimeError(f"Lossless verification failed for {label}")


def load_array(model: dict[str, Any], tensor: dict[str, Any]) -> np.ndarray:
    raw = b"".join(raw_blocks(model, tensor, max(tensor["raw_bytes"], 1)))
    view = np.frombuffer(raw, dtype=DTYPES[tensor["dtype"]]).reshape(tuple(tensor["shape"]))
    return np.array(view, copy=True, order="C")


def exact_matches(base: dict[str, Any], instruct: dict[str, Any]) -> dict[str, int]:
    right = {x["tensor_name"]: x for x in instruct["tensors"]}
    compared = matches = matched_bytes = 0
    for x in base["tensors"]:
        y = right.get(x["tensor_name"])
        if y is None or x["shape"] != y["shape"] or x["dtype"] != y["dtype"]:
            continue
        compared += 1
        if x["sha256"] == y["sha256"]:
            matches += 1
            matched_bytes += x["raw_bytes"]
    return {"comparable_tensor_names": compared, "identical_whole_tensors": matches,
            "identical_tensor_bytes_per_checkpoint": matched_bytes}


def run_zlib(models: list[dict[str, Any]], outdir: Path) -> dict[str, Any]:
    records = [t for m in models for t in m["tensors"]]
    model_by_label = {m["label"]: m for m in models}
    out = outdir / "real_weights.zlib"
    start = time.perf_counter()
    with out.open("wb") as target:
        target.write(ZLIB_MAGIC)
        target.write(struct.pack("<I", len(records)))
        for t in records:
            meta = json.dumps({k: t[k] for k in ("name", "dtype", "shape", "raw_bytes", "sha256")},
                              sort_keys=True, separators=(",", ":")).encode()
            with tempfile.TemporaryFile(mode="w+b") as packed:
                encoder = zlib.compressobj(6)
                for b in raw_blocks(model_by_label[t["model"]], t):
                    packed.write(encoder.compress(b))
                packed.write(encoder.flush())
                packed_size = packed.tell()
                target.write(struct.pack("<IQ", len(meta), packed_size))
                target.write(meta)
                packed.seek(0)
                while True:
                    b = packed.read(4 * MIB)
                    if not b:
                        break
                    target.write(b)
        target.flush()
        os.fsync(target.fileno())
    write_s = time.perf_counter() - start

    start = time.perf_counter()
    with out.open("rb") as source:
        if source.read(8) != ZLIB_MAGIC or struct.unpack("<I", source.read(4))[0] != len(records):
            raise RuntimeError("zlib reference header mismatch")
        for t in records:
            sizes = source.read(12)
            if len(sizes) != 12:
                raise RuntimeError("Truncated zlib record")
            meta_len, packed_len = struct.unpack("<IQ", sizes)
            meta = json.loads(source.read(meta_len).decode())
            decoder = zlib.decompressobj()
            digest = hashlib.sha256()
            raw_len = remaining = 0
            remaining = packed_len
            while remaining:
                b = source.read(min(4 * MIB, remaining))
                if not b:
                    raise RuntimeError("Truncated zlib payload")
                remaining -= len(b)
                decoded = decoder.decompress(b)
                digest.update(decoded)
                raw_len += len(decoded)
            decoded = decoder.flush()
            digest.update(decoded)
            raw_len += len(decoded)
            if meta["name"] != t["name"] or raw_len != t["raw_bytes"]:
                raise RuntimeError("zlib record inventory/length mismatch")
            verify_hash(digest.hexdigest(), t["sha256"], t["name"])
        if source.read(1):
            raise RuntimeError("zlib file has trailing bytes")
    read_s = time.perf_counter() - start
    raw = sum(t["raw_bytes"] for t in records)
    size = out.stat().st_size
    return {"file_bytes": size, "write_seconds": round(write_s, 3),
            "read_seconds": round(read_s, 3),
            "write_mib_s": round(raw / MIB / write_s, 2),
            "read_mib_s": round(raw / MIB / read_s, 2),
            "raw_to_file_ratio": round(raw / size, 4), "round_trip_verified": True}


def run_rfs2(models: list[dict[str, Any]], outdir: Path, codec: str, paged: bool, *, parallel_workers: int | None = None) -> dict[str, Any]:
    records = [t for m in models for t in m["tensors"]]
    raw = sum(t["raw_bytes"] for t in records)
    label = (
        "rfs2_v21_auto_serial"
        if paged and parallel_workers == 1
        else ("rfs2_v21_auto" if paged else "rfs2_v20_" + codec)
    )
    out = outdir / (label + ".rfs2")
    start = time.perf_counter()
    with RFS2Writer(out, max_chunk_bytes=CHUNK, deflate_level=6, paged_index=paged,
        parallel_workers=parallel_workers,
        model_metadata={"benchmark": "real-smollm2-135m", "source_models": [m["label"] for m in models],
                        "source_sha256": {m["label"]: m["sha256"] for m in models}}) as w:
        writer_workers = w.parallel_workers
        for m in models:
            for t in m["tensors"]:
                w.add_tensor_stream(t["name"], raw_blocks(m, t), dtype=t["dtype"],
                                    shape=t["shape"], codec=codec)
        w.finalize()
    write_s = time.perf_counter() - start

    start = time.perf_counter()
    with RFS2Reader(out, parallel_workers=parallel_workers) as reader:
        reader_workers = reader.parallel_workers
        if set(reader.tensors) != {t["name"] for t in records}:
            raise RuntimeError("RFS2 tensor inventory mismatch")
        for t in records:
            h = hashlib.sha256()
            count = 0
            for b in reader.iter_tensor_chunks(t["name"]):
                h.update(b)
                count += len(b)
            if count != t["raw_bytes"]:
                raise RuntimeError("RFS2 tensor byte-count mismatch")
            verify_hash(h.hexdigest(), t["sha256"], t["name"])
        read_s = time.perf_counter() - start
        footer_start = time.perf_counter()
        reader.verify_integrity()
        footer_s = time.perf_counter() - footer_start
        chunk_refs = sum(len(t["chunks"]) for t in reader.tensors.values())
        chunk_count = int(reader.header.get("chunk_count", -1))
        data_bytes = int(reader.header["data_size"])
        index_bytes = int(reader.header["index_size"])
    size = out.stat().st_size
    return {"file_bytes": size, "data_bytes": data_bytes, "index_bytes": index_bytes,
            "chunk_count": chunk_count, "tensor_chunk_references": chunk_refs,
            "duplicate_chunk_references": max(0, chunk_refs - chunk_count),
            "write_seconds": round(write_s, 3), "read_seconds": round(read_s, 3),
            "footer_sha256_seconds": round(footer_s, 3),
            "write_mib_s": round(raw / MIB / write_s, 2),
            "read_mib_s": round(raw / MIB / read_s, 2),
            "writer_workers": writer_workers, "reader_workers": reader_workers,
            "raw_to_file_ratio": round(raw / size, 4), "round_trip_verified": True}


def run_rfsrf2(models: list[dict[str, Any]], outdir: Path) -> dict[str, Any]:
    records = [t for m in models for t in m["tensors"]]
    raw = sum(t["raw_bytes"] for t in records)
    out = outdir / "real_weights.rfsrf2"
    cfg = DiscoveryConfig(
        max_blocks=32768, max_block_bytes=LEAF, max_total_input_bytes=2 * 1024 * MIB,
        max_approximate_block_bytes=LEAF, max_candidates_per_target=4,
        max_total_candidates=10000, max_bucket_entries_per_target=512,
        max_index_entries=200000, max_pair_evaluations=2048,
        max_pair_raw_bytes=256 * MIB, allow_approximate=False,
        include_non_saving=True, cross_group_search=True, compression_level=6,
    )
    start = time.perf_counter()
    with RFSRF2Writer(out, version="weights", object_id="HuggingFaceTB/SmolLM2-135M-family",
        leaf_bytes=LEAF, deflate_level=6, discovery_config=cfg,
        model_metadata={"benchmark": "real-smollm2-135m-cross-checkpoint",
          "base_sha256": models[0]["sha256"], "instruct_sha256": models[1]["sha256"],
          "tensor_order": ["base", "instruct"]}) as w:
        # All base blocks precede Instruct blocks to preserve acyclic source ordering.
        for m in models:
            for t in m["tensors"]:
                w.add_tensor(t["name"], load_array(m, t), dtype=t["dtype"])
        build = w.finalize()
    write_s = time.perf_counter() - start

    start = time.perf_counter()
    with RFSRF2Reader(out, verify_footer=False, cache_bytes=64 * MIB) as reader:
        if len(reader.tensors) != len(records):
            raise RuntimeError("RFSRF2 tensor inventory mismatch")
        for t in records:
            restored = reader.read_tensor("weights", t["name"])
            payload = np.ascontiguousarray(restored).tobytes(order="C")
            if len(payload) != t["raw_bytes"]:
                raise RuntimeError("RFSRF2 tensor byte-count mismatch")
            verify_hash(hashlib.sha256(payload).hexdigest(), t["sha256"], t["name"])
        read_s = time.perf_counter() - start
        footer_start = time.perf_counter()
        reader.verify_footer()
        footer_s = time.perf_counter() - footer_start
    size = out.stat().st_size
    keys = ("payload_bytes", "manifest_bytes", "container_overhead_bytes",
            "leaf_node_count", "split_node_count", "ref_node_count",
            "selected_domain_ref_count", "zero_residual_domain_ref_count",
            "exact_residual_domain_ref_count", "standalone_block_count",
            "discovery_candidate_count", "encoder_candidate_cost_probe_count")
    return {"file_bytes": size, "payload_bytes": int(build["payload_bytes"]),
        "write_seconds": round(write_s, 3), "read_seconds": round(read_s, 3),
        "footer_sha256_seconds": round(footer_s, 3),
        "write_mib_s": round(raw / MIB / write_s, 2),
        "read_mib_s": round(raw / MIB / read_s, 2),
        "raw_to_file_ratio": round(raw / size, 4),
        "graph_stats": {k: build.get(k) for k in keys},
        "discovery_pair_evaluation_budget": cfg.max_pair_evaluations,
        "discovery_pair_raw_bytes_budget": cfg.max_pair_raw_bytes,
        "discovery_max_candidates_per_target": cfg.max_candidates_per_target,
        "round_trip_verified": True}


def render(report: dict[str, Any]) -> str:
    raw = report["logical_tensor_bytes"]
    src = report["source_files_total_bytes"]
    lines = ["# RFS2 real-weight benchmark — SmolLM2-135M", "",
        f'- Commit: {report["environment"]["github_sha"]}',
        f'- CPU: {report["environment"]["cpu_model"]}',
        f'- Python {report["environment"]["python"]}; NumPy {report["environment"]["numpy"]}',
        f'- Logical tensor data: {raw / MIB:.2f} MiB across {report["tensor_count"]} tensors.',
        f'- Original Safetensors files: {src / MIB:.2f} MiB total.', "",
        "These are real public SmolLM2 weights downloaded from official Hugging Face repositories. SHA-256 is checked against published digests before parsing. All tests are lossless; BF16 is treated as raw 16-bit bit patterns.",
        "", "| Method | Archive size | Ratio vs raw tensor bytes | Write MiB/s | Read MiB/s | Footer SHA-256 |",
        "|---|---:|---:|---:|---:|---:|"]
    for key, title in (("zlib6", "Independent zlib 6 per tensor"),
        ("rfs2_v20_raw", "RFS2 v2.0 RAW"), ("rfs2_v20_auto", "RFS2 v2.0 auto"),
        ("rfs2_v21_auto", "RFS2 v2.1 auto, paged index"),
        ("rfs2_v21_auto_serial", "RFS2 v2.1 auto, serial workers=1"),
        ("rfsrf2", "RFSRF2 cross-checkpoint graph")):
        v = report["methods"].get(key)
        if not v:
            continue
        footer = v.get("footer_sha256_seconds")
        footer_text = "n/a" if footer is None else f"{footer:.2f}s"
        lines.append(f'| {title} | {v["file_bytes"]/MIB:.2f} MiB | {v["raw_to_file_ratio"]:.3f}x | {v["write_mib_s"]:.1f} | {v["read_mib_s"]:.1f} | {footer_text} |')
    lines += ["", "## Parallel worker comparison", "",
        "- The RFS2 v2.1 automatic-worker run is compared with the same full checkpoint archive using one worker.",
        "- Both runs must pass exact per-tensor SHA-256 restoration and footer verification.",
        f'- Writer: {report["methods"]["rfs2_v21_auto_serial"]["write_mib_s"]:.1f} MiB/s (1 worker) → {report["methods"]["rfs2_v21_auto"]["write_mib_s"]:.1f} MiB/s ({report["methods"]["rfs2_v21_auto"]["writer_workers"]} workers).',
        f'- Reader: {report["methods"]["rfs2_v21_auto_serial"]["read_mib_s"]:.1f} MiB/s (1 worker) → {report["methods"]["rfs2_v21_auto"]["read_mib_s"]:.1f} MiB/s ({report["methods"]["rfs2_v21_auto"]["reader_workers"]} workers).',
        ""]
    exact = report["cross_checkpoint_exact_tensor_matches"]
    lines += ["", "## Cross-checkpoint overlap", "",
        f'- Comparable tensor names/schemas: {exact["comparable_tensor_names"]}.',
        f'- Whole tensors with identical bytes: {exact["identical_whole_tensors"]}.',
        f'- Bytes in identical whole tensors on one checkpoint side: {exact["identical_tensor_bytes_per_checkpoint"]/MIB:.2f} MiB.',
        "", "## Graph statistics", "",
        f'- RFS2 auto duplicate chunk references: {report["methods"]["rfs2_v20_auto"]["duplicate_chunk_references"]}.',
        f'- RFSRF2: {json.dumps(report["methods"]["rfsrf2"]["graph_stats"], sort_keys=True)}'
            if "rfsrf2" in report["methods"] else f'- RFSRF2 omitted: {report.get("rfsrf2_omitted", "not run")}',
        "", "## Limits", "",
        "- The base and Instruct checkpoint are two fine-tuning stages from one 135M-parameter family. Both namespaces are stored in one RFS2 archive. RFSRF2 stores one graph snapshot with both namespaces ordered base-first; this tests cross-tensor references across checkpoints, not two independently selectable RFSRF2 versions.",
        "- zlib is run independently per tensor. Safetensors source file size includes original headers; tensor-byte ratios use logical tensor payload bytes.",
        "- CPU-only. No model inference, GPU throughput, or model-quality tests are included.", ""]
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--instruct", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--base-sha256", required=True)
    p.add_argument("--instruct-sha256", required=True)
    p.add_argument("--skip-rfsrf2", action="store_true",
                   help="Run the real-weight RFS2/zlib benchmark only; omit the slower graph pass.")
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    models = [parse_safetensors(a.base, "base", a.base_sha256),
              parse_safetensors(a.instruct, "instruct", a.instruct_sha256)]
    if {t["tensor_name"] for t in models[0]["tensors"]} != {t["tensor_name"] for t in models[1]["tensors"]}:
        raise ValueError("Base and Instruct tensor-name inventories differ")
    for m in models:
        for t in m["tensors"]:
            t["sha256"] = source_tensor_hash(m, t)
    logical = sum(t["raw_bytes"] for m in models for t in m["tensors"])
    source_bytes = sum(m["file_bytes"] for m in models)
    exact = exact_matches(models[0], models[1])
    dtypes = Counter(t["dtype"] for m in models for t in m["tensors"])
    report = {
        "schema": "RFS2-REAL-WEIGHTS-BENCHMARK-V1",
        "environment": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "github_sha": os.environ.get("GITHUB_SHA", "local"),
            "runner": platform.platform(),
            "cpu_model": next((x.split(":", 1)[1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.lower().startswith("model name")), platform.processor() or "unknown"),
            "python": platform.python_version(), "numpy": np.__version__,
        },
        "sources": [{"model_id": "HuggingFaceTB/SmolLM2-135M" if m["label"]=="base"
            else "HuggingFaceTB/SmolLM2-135M-Instruct", "file_bytes": m["file_bytes"],
            "sha256": m["sha256"], "tensor_count": len(m["tensors"]),
            "logical_tensor_bytes": sum(t["raw_bytes"] for t in m["tensors"])} for m in models],
        "logical_tensor_bytes": logical, "source_files_total_bytes": source_bytes,
        "tensor_count": sum(len(m["tensors"]) for m in models),
        "dtype_counts": dict(sorted(dtypes.items())),
        "cross_checkpoint_exact_tensor_matches": exact, "methods": {},
    }
    print("Starting independent zlib baseline", flush=True)
    report["methods"]["zlib6"] = run_zlib(models, a.output_dir)
    print("Completed zlib baseline", flush=True)
    print("Starting RFS2 v2.0 RAW", flush=True)
    report["methods"]["rfs2_v20_raw"] = run_rfs2(models, a.output_dir, "raw", False)
    print("Completed RFS2 v2.0 RAW", flush=True)
    print("Starting RFS2 v2.0 auto", flush=True)
    report["methods"]["rfs2_v20_auto"] = run_rfs2(models, a.output_dir, "auto", False)
    print("Completed RFS2 v2.0 auto", flush=True)
    print("Starting RFS2 v2.1 paged auto", flush=True)
    report["methods"]["rfs2_v21_auto"] = run_rfs2(models, a.output_dir, "auto", True)
    print("Completed RFS2 v2.1 paged auto", flush=True)
    print("Starting RFS2 v2.1 paged auto serial worker control", flush=True)
    report["methods"]["rfs2_v21_auto_serial"] = run_rfs2(
        models, a.output_dir, "auto", True, parallel_workers=1
    )
    print("Completed RFS2 v2.1 paged auto serial worker control", flush=True)
    if a.skip_rfsrf2:
        report["rfsrf2_omitted"] = "Skipped by command-line option; RFS2 and zlib full-checkpoint results remain complete."
    else:
        print("Starting bounded RFSRF2 graph build", flush=True)
        report["methods"]["rfsrf2"] = run_rfsrf2(models, a.output_dir)
        print("Completed RFSRF2 graph build", flush=True)
    (a.output_dir / "rfs2_real_weights_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    (a.output_dir / "rfs2_real_weights_results.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
