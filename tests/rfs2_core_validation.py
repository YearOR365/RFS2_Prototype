"""Focused tests and a small benchmark for the base RFS2 container."""
from __future__ import annotations

import json
import os
import random
import tempfile
import time
import unittest
from pathlib import Path

from rfs2.reader import RFS2Reader
from rfs2.writer import RFS2Writer


class RFS2CoreTests(unittest.TestCase):
    def _write(self, path: Path, payload: bytes, *, codec: str = "raw",
               chunk_bytes: int = 16, dtype: str = "U8") -> None:
        writer = RFS2Writer(path, max_chunk_bytes=chunk_bytes,
                            model_metadata={"test": True, "label": "RFS2 core"})
        try:
            writer.add_tensor("payload", payload, dtype=dtype,
                              shape=[len(payload)], codec=codec)
            writer.finalize()
        finally:
            writer.close()

    def test_round_trip_raw_and_deflate_streams(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "roundtrip.rfs2"
            raw_payload = bytes(range(251)) * 9
            stream_payload = bytes((i * 17 + 3) % 256 for i in range(160))
            writer = RFS2Writer(path, max_chunk_bytes=24,
                                model_metadata={"purpose": "round-trip"})
            try:
                writer.add_tensor("raw", raw_payload, dtype="U8",
                                  shape=[len(raw_payload)], codec="raw")
                writer.add_tensor_stream(
                    "streamed",
                    [stream_payload[:13], stream_payload[13:77],
                     stream_payload[77:]],
                    dtype="U8",
                    shape=[len(stream_payload)],
                    codec="deflate",
                )
                writer.finalize()
            finally:
                writer.close()

            with RFS2Reader(path) as reader:
                self.assertEqual(reader.read_tensor("raw"), raw_payload)
                self.assertEqual(reader.read_tensor("streamed"), stream_payload)
                self.assertEqual(b"".join(reader.iter_tensor_chunks("streamed")),
                                 stream_payload)
                self.assertEqual({x["name"] for x in reader.list_tensors()},
                                 {"raw", "streamed"})
                report = reader.verify_all()
                self.assertTrue(report["ok"])
                self.assertEqual(report["tensor_count"], 2)
                self.assertGreater(report["chunk_count"], 2)

    def test_identical_chunks_are_deduplicated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dedup.rfs2"
            payload = b"ABCDABCD"
            self._write(path, payload, chunk_bytes=4, codec="raw")
            with RFS2Reader(path) as reader:
                self.assertEqual(reader.read_tensor("payload"), payload)
                report = reader.verify_all()
                self.assertEqual(report["chunk_count"], 1)
                self.assertEqual(report["tensor_raw_bytes_including_references"],
                                 len(payload))

    def test_failed_stream_rolls_back_and_writer_can_continue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollback.rfs2"
            writer = RFS2Writer(path, max_chunk_bytes=2)
            try:
                with self.assertRaises(ValueError):
                    writer.add_tensor_stream(
                        "bad", [b"ABCD"], dtype="U8", shape=[5], codec="raw"
                    )
                writer.add_tensor("good", b"xyz", dtype="U8",
                                  shape=[3], codec="raw")
                writer.finalize()
            finally:
                writer.close()
            with RFS2Reader(path) as reader:
                self.assertEqual(reader.read_tensor("good"), b"xyz")
                self.assertEqual(reader.verify_all()["chunk_count"], 2)

    def test_body_and_chunk_hashes_detect_data_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt-data.rfs2"
            self._write(path, b"integrity-check-123456", chunk_bytes=64)
            with RFS2Reader(path) as reader:
                data_offset = reader.header["data_offset"]
            with path.open("r+b") as handle:
                handle.seek(data_offset)
                first = handle.read(1)
                handle.seek(data_offset)
                handle.write(bytes([first[0] ^ 0x01]))
            with RFS2Reader(path) as reader:
                with self.assertRaises(ValueError):
                    reader.read_tensor("payload")
                with self.assertRaises(ValueError):
                    reader.verify_integrity()

    def test_header_crc_detects_header_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt-header.rfs2"
            self._write(path, b"header-check", chunk_bytes=8)
            with path.open("r+b") as handle:
                handle.seek(84)  # CRC32 field in the fixed 96-byte header
                first = handle.read(1)
                handle.seek(84)
                handle.write(bytes([first[0] ^ 0x01]))
            with self.assertRaisesRegex(ValueError, "CRC32"):
                RFS2Reader(path)

    @unittest.expectedFailure
    def test_default_reader_accepts_chunks_emitted_by_configured_writer(self) -> None:
        # Known compatibility gap: Writer permits >64 MiB chunks, while the
        # default Reader limit is 64 MiB. Kept as an expected failure so CI
        # makes the mismatch visible without hiding it.
        chunk_size = 64 * 1024 * 1024 + 1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "large-chunk.rfs2"
            payload = bytes(chunk_size)
            self._write(path, payload, chunk_bytes=chunk_size, codec="raw")
            with RFS2Reader(path) as reader:
                self.assertEqual(len(reader.read_tensor("payload")), chunk_size)


def run_benchmark() -> dict:
    size = 8 * 1024 * 1024
    rng = random.Random(20261229)
    payloads = {
        "compressible": b"A" * size,
        "incompressible": rng.randbytes(size),
    }
    results = {
        "environment": {
            "python": os.sys.version.split()[0],
            "platform": os.sys.platform,
            "payload_bytes": size,
            "chunk_bytes": 1024 * 1024,
        },
        "cases": [],
    }

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for label, payload in payloads.items():
            for codec in ("raw", "deflate"):
                archive = root / f"{label}-{codec}.rfs2"
                writer = RFS2Writer(archive, max_chunk_bytes=1024 * 1024,
                                    model_metadata={"benchmark": label})
                t0 = time.perf_counter()
                try:
                    writer.add_tensor("weights", payload, dtype="U8",
                                      shape=[len(payload)], codec=codec)
                    writer.finalize()
                finally:
                    writer.close()
                write_seconds = time.perf_counter() - t0

                with RFS2Reader(archive) as reader:
                    t0 = time.perf_counter()
                    restored = reader.read_tensor("weights")
                    read_seconds = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    verified = reader.verify_integrity()
                    verify_seconds = time.perf_counter() - t0
                if restored != payload or not verified:
                    raise RuntimeError(f"Benchmark verification failed: {label}/{codec}")

                archive_bytes = archive.stat().st_size
                results["cases"].append({
                    "data": label,
                    "codec": codec,
                    "archive_bytes": archive_bytes,
                    "ratio_archive_to_payload": round(archive_bytes / len(payload), 4),
                    "write_seconds": round(write_seconds, 4),
                    "read_seconds": round(read_seconds, 4),
                    "container_verify_seconds": round(verify_seconds, 4),
                    "write_mib_s": round(len(payload) / (1024 * 1024) /
                                         max(write_seconds, 1e-9), 2),
                    "read_mib_s": round(len(payload) / (1024 * 1024) /
                                        max(read_seconds, 1e-9), 2),
                })

            plain = root / f"{label}.bin"
            t0 = time.perf_counter()
            plain.write_bytes(payload)
            plain_write = time.perf_counter() - t0
            t0 = time.perf_counter()
            plain_read = plain.read_bytes()
            plain_read_seconds = time.perf_counter() - t0
            if plain_read != payload:
                raise RuntimeError(f"Plain-file baseline failed: {label}")
            results["cases"].append({
                "data": label,
                "codec": "plain-file-baseline",
                "archive_bytes": plain.stat().st_size,
                "ratio_archive_to_payload": 1.0,
                "write_seconds": round(plain_write, 4),
                "read_seconds": round(plain_read_seconds, 4),
                "container_verify_seconds": None,
                "write_mib_s": round(size / (1024 * 1024) /
                                     max(plain_write, 1e-9), 2),
                "read_mib_s": round(size / (1024 * 1024) /
                                    max(plain_read_seconds, 1e-9), 2),
            })

    output = json.dumps(results, indent=2, sort_keys=True)
    target = os.environ.get("RFS2_BENCHMARK_OUT")
    if target:
        Path(target).write_text(output + "\n", encoding="utf-8")
    print(output)
    return results


if __name__ == "__main__":
    import sys

    if "--benchmark" in sys.argv:
        run_benchmark()
    else:
        unittest.main(verbosity=2)
