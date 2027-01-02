from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, TypeVar

from rfs2.codecs import get_codec
from rfs2.reader import RFS2Reader
from rfs2.writer import RFS2Writer

T = TypeVar("T")
MIB = 1024 * 1024


def timed(function: Callable[[], T]) -> tuple[T, float, float]:
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    value = function()
    return value, time.perf_counter() - wall_start, time.process_time() - cpu_start


def make_payloads(size: int) -> dict[str, bytes]:
    noise = random.Random(20270102).randbytes(size)
    pattern = (b"RFS2-HEL-checkpoint-weight-" * ((size // 27) + 1))[:size]
    mixed = noise[: size // 2] + pattern[: size - size // 2]
    return {"noise": noise, "repeated": pattern, "mixed": mixed}


def request_cold_cache(path: Path) -> str:
    """Request cache eviction and state the actual mechanism used.

    Linux drop_caches is system-wide and may be denied in hosted CI. The
    posix_fadvise fallback is advisory and is never reported as verified cold.
    Windows cache eviction is intentionally not claimed by this harness.
    """
    if sys.platform == "linux":
        try:
            os.sync()
            subprocess.run(
                ["sudo", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=10,
            )
            return "linux_drop_caches_command_succeeded"
        except (OSError, subprocess.SubprocessError):
            pass

    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(
                descriptor, 0, 0, os.POSIX_FADV_DONTNEED
            )
            return "posix_fadvise_dontneed_best_effort"
        except OSError:
            return "cache_eviction_unavailable"
        finally:
            os.close(descriptor)

    return "unsupported"


def stream_file(path: Path) -> int:
    total = 0
    with path.open("rb", buffering=0) as source:
        while True:
            block = source.read(MIB)
            if not block:
                break
            total += len(block)
    return total


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(MIB), b""):
            digest.update(block)
    return digest.hexdigest()


def codec_rows(payloads: dict[str, bytes]) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for payload_name, raw in payloads.items():
        codecs = [("raw", 0)] + [("deflate", level) for level in (0, 1, 3, 6, 9)]
        for codec_name, level in codecs:
            codec = get_codec(codec_name)
            encoded, encode_wall, encode_cpu = timed(lambda: codec.encode(raw, level))
            decoded, decode_wall, decode_cpu = timed(
                lambda: codec.decode(encoded, len(raw), len(raw))
            )
            if decoded != raw:
                raise RuntimeError(f"codec mismatch: {payload_name}/{codec_name}/{level}")
            results.append(
                {
                    "kind": "codec",
                    "payload": payload_name,
                    "codec": codec_name,
                    "level": level,
                    "raw_bytes": len(raw),
                    "encoded_bytes": len(encoded),
                    "ratio": len(encoded) / max(1, len(raw)),
                    "encode_wall_s": encode_wall,
                    "encode_cpu_s": encode_cpu,
                    "encode_mib_s": len(raw) / MIB / max(encode_wall, 1e-12),
                    "decode_wall_s": decode_wall,
                    "decode_cpu_s": decode_cpu,
                    "decode_mib_s": len(raw) / MIB / max(decode_wall, 1e-12),
                    "exact": True,
                }
            )
    return results


def storage_rows(payloads: dict[str, bytes]) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    selected = (
        ("noise", "raw"),
        ("noise", "deflate"),
        ("noise", "auto"),
        ("repeated", "deflate"),
        ("repeated", "auto"),
        ("mixed", "auto"),
    )
    for payload_name, codec in selected:
        raw = payloads[payload_name]
        for workers in (1, 4):
            with tempfile.TemporaryDirectory(prefix="rfs2-codec-io-") as directory:
                archive = Path(directory) / "checkpoint.rfs2"

                def add_tensor() -> None:
                    with RFS2Writer(
                        archive,
                        max_chunk_bytes=MIB,
                        deflate_level=6,
                        parallel_workers=workers,
                        max_pending_chunks=max(2, workers * 2),
                    ) as writer:
                        writer.add_tensor_stream(
                            "weights",
                            (raw[offset : offset + MIB] for offset in range(0, len(raw), MIB)),
                            dtype="U8",
                            shape=[len(raw)],
                            codec=codec,
                        )
                        writer.finalize()

                _, write_wall, write_cpu = timed(add_tensor)
                archive_bytes = archive.stat().st_size

                with RFS2Reader(
                    archive,
                    parallel_workers=workers,
                    max_pending_chunks=max(2, workers * 2),
                ) as reader:
                    cache_raw_method = request_cold_cache(archive)
                    raw_io_bytes, raw_io_wall, raw_io_cpu = timed(
                        lambda: stream_file(archive)
                    )
                    if raw_io_bytes != archive_bytes:
                        raise RuntimeError("sequential archive read returned wrong byte count")

                    cache_decode_method = request_cold_cache(archive)
                    restored, read_first_wall, read_first_cpu = timed(
                        lambda: reader.read_tensor("weights")
                    )
                    if restored != raw:
                        raise RuntimeError(f"RFS2 restore mismatch: {payload_name}/{codec}/{workers}")

                    _, read_warm_wall, read_warm_cpu = timed(
                        lambda: reader.read_tensor("weights")
                    )
                    _, integrity_wall, integrity_cpu = timed(reader.verify_integrity)

                    if reader.verify_all()["ok"] is not True:
                        raise RuntimeError("verify_all did not succeed")

                results.append(
                    {
                        "kind": "rfs2_storage",
                        "payload": payload_name,
                        "codec": codec,
                        "workers": workers,
                        "raw_bytes": len(raw),
                        "archive_bytes": archive_bytes,
                        "write_total_wall_s": write_wall,
                        "write_total_cpu_s": write_cpu,
                        "write_mib_s": len(raw) / MIB / max(write_wall, 1e-12),
                        "sequential_archive_read_wall_s": raw_io_wall,
                        "sequential_archive_read_cpu_s": raw_io_cpu,
                        "sequential_archive_read_mib_s": raw_io_bytes / MIB / max(raw_io_wall, 1e-12),
                        "sequential_archive_read_bytes": raw_io_bytes,
                        "first_restore_wall_s": read_first_wall,
                        "first_restore_cpu_s": read_first_cpu,
                        "warm_restore_wall_s": read_warm_wall,
                        "warm_restore_cpu_s": read_warm_cpu,
                        "container_integrity_wall_s": integrity_wall,
                        "container_integrity_cpu_s": integrity_cpu,
                        "cache_control_before_raw_read": cache_raw_method,
                        "cache_control_before_first_restore": cache_decode_method,
                        "cold_read_claim": (
                            "kernel_cache_drop_requested"
                            if cache_decode_method == "linux_drop_caches_command_succeeded"
                            else "not_verified"
                        ),
                        "exact": True,
                        "archive_sha256": file_sha256(archive),
                    }
                )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Separate RFS2 codec CPU costs from archive write/read costs."
    )
    parser.add_argument("--size-mib", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("rfs2-codec-io-benchmark.json"))
    args = parser.parse_args()
    if args.size_mib < 1 or args.size_mib > 256:
        parser.error("--size-mib must be between 1 and 256")

    payloads = make_payloads(args.size_mib * MIB)
    rows = codec_rows(payloads) + storage_rows(payloads)
    report = {
        "schema": "rfs2-codec-io-benchmark-v1",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "payload_size_mib": args.size_mib,
        "cache_note": (
            "The Linux kernel drop_caches command, when successful, requests a "
            "system-wide page-cache eviction. posix_fadvise is advisory. On "
            "Windows cache eviction is unsupported here; first_restore is not "
            "labelled cold. This is a CI benchmark, not a target-NVMe guarantee."
        ),
        "all_exact": all(row.get("exact") is True for row in rows),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "rows": len(rows),
        "all_exact": report["all_exact"],
        "platform": report["platform"],
        "payload_size_mib": args.size_mib,
        "cold_read_claims": sorted({
            str(row.get("cold_read_claim", "codec-only"))
            for row in rows
        }),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
