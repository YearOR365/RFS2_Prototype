#!/usr/bin/env python3
"""Validate the experimental native palette codec on four independent real models."""
from __future__ import annotations

import argparse
import collections
import json
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rfs2_codec_search as search  # noqa: E402

baseline = search.baseline
MIB = search.MIB


def slug(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-._")
    if not value:
        raise ValueError("model label has no safe filename characters")
    return value.lower()


def validate_model(path: Path, label: str, expected_sha: str) -> dict[str, Any]:
    model = baseline.parse_safetensors(path, label, expected_sha)
    for tensor in model["tensors"]:
        tensor["sha256"] = baseline.source_tensor_hash(model, tensor)
    return model


def benchmark_native_parallelism(
    model: dict[str, Any],
    block_words: int,
    *,
    sample_limit_bytes: int = 64 * MIB,
) -> dict[str, Any]:
    """Compare native single-worker and automatic parallel C++ kernels on real weights."""
    original_workers = search.NATIVE_ACTIVE_WORKERS
    serial_encode_seconds = 0.0
    parallel_encode_seconds = 0.0
    serial_decode_seconds = 0.0
    parallel_decode_seconds = 0.0
    sample_bytes = 0
    sample_chunks = 0
    parallel_workers = 1
    try:
        for tensor in model["tensors"]:
            for raw in baseline.raw_blocks(model, tensor, block_bytes=4 * MIB):
                if sample_bytes >= sample_limit_bytes:
                    break
                search.set_native_worker_count(1)
                start = time.perf_counter()
                serial_encoded = search.native_encode_stream(raw, block_words)
                serial_encode_seconds += time.perf_counter() - start

                parallel_workers = search.set_native_worker_count(0)
                start = time.perf_counter()
                parallel_encoded = search.native_encode_stream(raw, block_words)
                parallel_encode_seconds += time.perf_counter() - start
                if serial_encoded != parallel_encoded:
                    raise RuntimeError(
                        f"{model['label']}: native output differs between serial and parallel workers"
                    )

                search.set_native_worker_count(1)
                start = time.perf_counter()
                serial_decoded = search.native_decode_stream(serial_encoded, len(raw))
                serial_decode_seconds += time.perf_counter() - start

                parallel_workers = search.set_native_worker_count(0)
                start = time.perf_counter()
                parallel_decoded = search.native_decode_stream(parallel_encoded, len(raw))
                parallel_decode_seconds += time.perf_counter() - start
                if serial_decoded != raw or parallel_decoded != raw:
                    raise RuntimeError(
                        f"{model['label']}: native parallel kernel failed exact decode"
                    )

                sample_bytes += len(raw)
                sample_chunks += 1
            if sample_bytes >= sample_limit_bytes:
                break
    finally:
        search.set_native_worker_count(original_workers)

    if sample_bytes == 0:
        raise RuntimeError(f"{model['label']}: no source bytes available for native scaling test")
    serial_encode_rate = sample_bytes / MIB / serial_encode_seconds if serial_encode_seconds else 0.0
    parallel_encode_rate = sample_bytes / MIB / parallel_encode_seconds if parallel_encode_seconds else 0.0
    serial_decode_rate = sample_bytes / MIB / serial_decode_seconds if serial_decode_seconds else 0.0
    parallel_decode_rate = sample_bytes / MIB / parallel_decode_seconds if parallel_decode_seconds else 0.0
    return {
        "sample_bytes": sample_bytes,
        "sample_mib": sample_bytes / MIB,
        "sample_chunks": sample_chunks,
        "serial_workers": 1,
        "parallel_workers": parallel_workers,
        "serial_encode_mib_s": serial_encode_rate,
        "parallel_encode_mib_s": parallel_encode_rate,
        "encode_speedup": parallel_encode_rate / serial_encode_rate if serial_encode_rate else 0.0,
        "serial_decode_mib_s": serial_decode_rate,
        "parallel_decode_mib_s": parallel_decode_rate,
        "decode_speedup": parallel_decode_rate / serial_decode_rate if serial_decode_rate else 0.0,
        "bit_exact": True,
    }


def run_one(model: dict[str, Any], root: Path, *, block_words: int) -> dict[str, Any]:
    label = model["label"]
    outdir = root / slug(label)
    outdir.mkdir(parents=True, exist_ok=True)

    logical_bytes = sum(t["raw_bytes"] for t in model["tensors"])
    tensor_count = len(model["tensors"])
    native_parallel_scaling = benchmark_native_parallelism(model, block_words)
    dtype_histogram = dict(sorted(collections.Counter(
        t["dtype"] for t in model["tensors"]
    ).items()))
    dtype_bytes: dict[str, int] = {}
    for tensor in model["tensors"]:
        dtype_bytes[tensor["dtype"]] = dtype_bytes.get(tensor["dtype"], 0) + tensor["raw_bytes"]

    print(f"MODEL {label}: {logical_bytes / MIB:.2f} MiB, {tensor_count} tensors", flush=True)

    print(f"RUN {label} RFS2 AUTO", flush=True)
    auto = baseline.run_rfs2([model], outdir, "auto", True)
    (outdir / "rfs2_v21_auto.rfs2").unlink(missing_ok=True)
    if not auto.get("round_trip_verified"):
        raise RuntimeError(f"{label}: AUTO roundtrip was not verified")

    print(f"RUN {label} DEFLATE codec microbenchmark", flush=True)
    deflate = search.benchmark_deflate_auto_codec([model])

    name = f"palette_native_{block_words}"
    print(f"RUN {label} {name}", flush=True)
    palette = search.run_custom(
        [model], outdir, name=name, kind="lane", block_words=block_words,
        use_b1=False, native_decode=True, native_encode=True,
    )
    if not palette.get("bit_exact_roundtrip") or not palette.get("footer_verified"):
        raise RuntimeError(f"{label}: native palette exact verification failed")

    print(f"RUN {label} palette_native_262144", flush=True)
    alternate = search.run_custom(
        [model], outdir, name="palette_native_262144", kind="lane",
        block_words=262144, use_b1=False, native_decode=True, native_encode=True,
    )
    if not alternate.get("bit_exact_roundtrip") or not alternate.get("footer_verified"):
        raise RuntimeError(f"{label}: alternate palette exact verification failed")

    return {
        "label": label,
        "source_sha256": model["sha256"],
        "source_file_bytes": model["file_bytes"],
        "logical_bytes": logical_bytes,
        "logical_mib": logical_bytes / MIB,
        "tensor_count": tensor_count,
        "dtype_histogram": dtype_histogram,
        "dtype_bytes": dtype_bytes,
        "native_parallel_scaling": native_parallel_scaling,
        "auto": auto,
        "deflate_codec": deflate,
        "palette_primary": palette,
        "palette_alternate": alternate,
        "archive_saving_vs_auto_percent": (
            1.0 - palette["archive_bytes"] / auto["file_bytes"]
        ) * 100.0,
        "archive_saving_vs_auto_mib": (
            auto["file_bytes"] - palette["archive_bytes"]
        ) / MIB,
        "speedups_vs_auto": {
            "write": palette["write_mib_s"] / auto["write_mib_s"],
            "read": palette["read_mib_s"] / auto["read_mib_s"],
        },
        "speedups_codec_vs_deflate": {
            "encode": palette["encode_mib_s_including_b1"] / deflate["encode_mib_s"],
            "decode": palette["decode_mib_s_including_b1"] / deflate["effective_decode_mib_s"],
        },
        "all_four_speed_conditions_vs_auto": (
            palette["write_mib_s"] > auto["write_mib_s"]
            and palette["read_mib_s"] > auto["read_mib_s"]
            and palette["encode_mib_s_including_b1"] > deflate["encode_mib_s"]
            and palette["decode_mib_s_including_b1"] > deflate["effective_decode_mib_s"]
        ),
        "all_archives_bit_exact": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs=3, action="append", required=True,
                        metavar=("LABEL", "SAFETENSORS_PATH", "SHA256"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--native-kernel", type=Path, required=True)
    parser.add_argument("--native-workers", type=int, default=0)
    parser.add_argument("--block-words", type=int, default=524288)
    args = parser.parse_args()

    if args.block_words < 1:
        raise ValueError("--block-words must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    search.load_native_decoder(args.native_kernel, workers=args.native_workers)
    search.verify_codec_selftests()

    labels = [x[0] for x in args.model]
    if len(labels) != 4 or len(set(labels)) != 4:
        raise ValueError("exactly four unique model labels are required")

    started = time.perf_counter()
    results = []
    for label, file_name, expected_sha in args.model:
        model = validate_model(Path(file_name), label, expected_sha.lower())
        results.append(run_one(model, args.output_dir, block_words=args.block_words))

    auto_total_bytes = sum(x["auto"]["file_bytes"] for x in results)
    palette_total_bytes = sum(x["palette_primary"]["archive_bytes"] for x in results)
    logical_total_bytes = sum(x["logical_bytes"] for x in results)
    all_conditions = all(x["all_four_speed_conditions_vs_auto"] for x in results)
    report = {
        "schema": "RFS2-FOUR-ARCHITECTURE-VALIDATION-V1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": platform.python_version(),
            "numpy": search.np.__version__,
            "platform": platform.platform(),
            "cpu": next((
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ), "unknown"),
        },
        "block_words_primary": args.block_words,
        "block_words_alternate": 262144,
        "model_count": len(results),
        "logical_bytes_total": logical_total_bytes,
        "auto_archive_bytes_total": auto_total_bytes,
        "palette_archive_bytes_total": palette_total_bytes,
        "aggregate_archive_saving_vs_auto_percent": (
            1.0 - palette_total_bytes / auto_total_bytes
        ) * 100.0,
        "aggregate_archive_saving_vs_auto_mib": (
            auto_total_bytes - palette_total_bytes
        ) / MIB,
        "all_four_speed_conditions_on_every_model": all_conditions,
        "models_passing_all_four_speed_conditions": sum(
            1 for x in results if x["all_four_speed_conditions_vs_auto"]
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "results": results,
        "methodology": {
            "model_selection": "Four unrelated architecture families: BERT encoder, GPT-2 decoder-only, GPT-NeoX/Pythia decoder-only, and T5 encoder-decoder.",
            "archive_scope": "Each model is benchmarked independently in its own complete native RFS2 v2.1 archive; no cross-model deduplication can inflate results.",
            "primary_method": "The original RFS2 experimental byte-lane palette with native C++ encode and decode, 1 MiB inner block geometry by default.",
            "alternate_method": "The same native codec with 512 KiB inner blocks, to check geometry sensitivity.",
            "baselines": "Fresh native RFS2 v2.1 AUTO archive on the same runner, plus a separate in-memory DEFLATE codec benchmark on the exact same model file.",
            "validation": "Whole source Safetensors SHA-256 pinned; every tensor SHA-256 checked after restoration; native archive integrity footer verified.",
            "speed_rule": "A model passes only if full archive write and read both exceed its fresh AUTO values, and codec encode/decode both exceed the same-file DEFLATE microbenchmark.",
        },
    }

    json_path = args.output_dir / "rfs2_four_architectures_results.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rows = [
        "| Model | Logical MiB | Tensors | AUTO MiB | New MiB | Size saved | Encode speedup | Decode speedup | Write speedup | Read speedup | All 4? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for item in results:
        p = item["palette_primary"]
        a = item["auto"]
        ec = item["speedups_codec_vs_deflate"]
        ea = item["speedups_vs_auto"]
        rows.append(
            f"| {item['label']} | {item['logical_mib']:.2f} | {item['tensor_count']} | "
            f"{a['file_bytes']/MIB:.2f} | {p['archive_mib']:.2f} | "
            f"{item['archive_saving_vs_auto_percent']:.2f}% | "
            f"{ec['encode']:.2f}x | {ec['decode']:.2f}x | "
            f"{ea['write']:.2f}x | {ea['read']:.2f}x | "
            f"{'YES' if item['all_four_speed_conditions_vs_auto'] else 'NO'} |"
        )

    scaling_rows = [
        "| Model | Workers (1 → auto) | Sample MiB | Encode MiB/s (1 → auto) | Encode speedup | Decode MiB/s (1 → auto) | Decode speedup |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        s = item["native_parallel_scaling"]
        scaling_rows.append(
            f"| {item['label']} | {s['serial_workers']} → {s['parallel_workers']} | "
            f"{s['sample_mib']:.1f} | {s['serial_encode_mib_s']:.1f} → {s['parallel_encode_mib_s']:.1f} | "
            f"{s['encode_speedup']:.2f}x | {s['serial_decode_mib_s']:.1f} → "
            f"{s['parallel_decode_mib_s']:.1f} | {s['decode_speedup']:.2f}x |"
        )

    alt_rows = [
        "| Model | Primary archive MiB | Alternate 512 KiB MiB | Primary write MiB/s | Alternate write MiB/s | Primary read MiB/s | Alternate read MiB/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        p, alt = item["palette_primary"], item["palette_alternate"]
        alt_rows.append(
            f"| {item['label']} | {p['archive_mib']:.2f} | {alt['archive_mib']:.2f} | "
            f"{p['write_mib_s']:.1f} | {alt['write_mib_s']:.1f} | "
            f"{p['read_mib_s']:.1f} | {alt['read_mib_s']:.1f} |"
        )

    lines = [
        "# RFS2 native palette validation: four additional architectures",
        "",
        f"- Models: {len(results)}; aggregate logical data: {logical_total_bytes/MIB:.2f} MiB.",
        f"- Aggregate AUTO archive: {auto_total_bytes/MIB:.2f} MiB.",
        f"- Aggregate palette archive: {palette_total_bytes/MIB:.2f} MiB.",
        f"- Aggregate saving vs AUTO: {report['aggregate_archive_saving_vs_auto_percent']:.2f}% ({report['aggregate_archive_saving_vs_auto_mib']:.2f} MiB).",
        f"- Models satisfying all four speed conditions: {report['models_passing_all_four_speed_conditions']}/4.",
        "- Every model was independently archived; no cross-model references or cross-model deduplication.",
        "- All source whole-file hashes, restored tensor hashes, and archive footers were verified.",
        "",
        "## Primary method versus per-model baselines",
        "",
        *rows,
        "",
        "## Internal block-size sensitivity",
        "",
        *alt_rows,
        "",
        "## Native C++ kernel worker scaling",
        "",
        *scaling_rows,
        "",
        "- Per-model sample: up to 64 MiB from pinned Safetensors tensors, processed in 4 MiB source blocks.",
        "- Serial (1 worker) and automatic native worker modes must produce byte-identical encoded streams and exact restored bytes.",
        "- Timings include the ctypes buffer handoff and native encode/decode call; they exclude archive I/O.",
        "",
        "## Model inventory",
        "",
    ]
    for item in results:
        lines.extend([
            f"### {item['label']}",
            "",
            f"- Source SHA-256: {item['source_sha256']}",
            f"- Source file: {item['source_file_bytes']/MIB:.2f} MiB",
            f"- Dtypes: {json.dumps(item['dtype_histogram'], sort_keys=True)}",
            f"- Data bytes by dtype: {json.dumps(item['dtype_bytes'], sort_keys=True)}",
            "- Exact tensor restoration: passed",
            "",
        ])
    lines.extend([
        "## Interpretation",
        "",
        "- The four models are measured independently, not combined into one archive.",
        "- Encode/decode speedups compare the new codec against an in-memory DEFLATE baseline on the same file.",
        "- Write/read speedups compare complete native RFS2 archive paths on the same runner.",
        "- Random-access probes use warm page cache; no cold-cache or inference performance is claimed.",
        "- This remains an experimental codec; no production RFS2 source module is modified.",
        "",
        "## Environment",
        "",
        f"- CPU: {report['environment']['cpu']}",
        f"- Python {report['environment']['python']}; NumPy {report['environment']['numpy']}",
        "",
    ])
    md_path = args.output_dir / "rfs2_four_architectures_results.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(md_path.read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
