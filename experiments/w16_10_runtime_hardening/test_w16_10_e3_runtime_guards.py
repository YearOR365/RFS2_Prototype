from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfs2 import w16_9_gpu_integrity_runtime as w169


class W16E3RuntimeGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="rfs2_e3_sidecar_guard_")
        self.sidecar_path = Path(self.temp.name) / "cached.rfsih"
        self.sidecar_path.write_bytes(b"cached-sidecar-placeholder")
        self.graph_footer = "a" * 64
        self.expected_hashes = {"weight": "b" * 64}
        self.chunk_bytes = 64
        self.digest_blob = bytes(range(96))
        self.manifest = {
            "format": "RFS-TARGET-CHUNK-SHA256",
            "version": 1,
            "graph_footer_sha256": self.graph_footer,
            "target_version": "target",
            "chunk_bytes": self.chunk_bytes,
            "tensor_count": 1,
            "total_chunk_count": 3,
            "digest_blob_bytes": len(self.digest_blob),
            "tensors": {
                "weight": {
                    "tensor_sha256": self.expected_hashes["weight"],
                    "tensor_bytes": 130,
                    "digest_offset": 0,
                    "chunk_count": 3,
                }
            },
        }

    def tearDown(self):
        self.temp.cleanup()

    def _validate(self, manifest=None, digest_blob=None):
        with patch.object(
            w169,
            "_read_sidecar",
            return_value=(
                self.manifest if manifest is None else manifest,
                self.digest_blob if digest_blob is None else digest_blob,
            ),
        ):
            return w169._validate_cached_sidecar(
                self.sidecar_path,
                graph_footer=self.graph_footer,
                target_version="target",
                chunk_bytes=self.chunk_bytes,
                expected_hashes=self.expected_hashes,
            )

    def test_supported_chunk_sizes_and_invalid_values(self):
        self.assertEqual(w169.DEFAULT_CHUNK_BYTES, 4 * 1024)
        for value in (64, 128, 4 * 1024, 16 * 1024, 1024 * 1024):
            with self.subTest(value=value):
                self.assertEqual(w169._validate_chunk_bytes(value), value)
        too_large_aligned = ((w169.MAX_SHA256_CHUNK_BYTES // 64) + 1) * 64
        for value in (0, 1, 63, 65, True, too_large_aligned):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    w169._validate_chunk_bytes(value)

    def test_expected_chunk_count_uses_overflow_safe_ceiling(self):
        cases = ((1, 64, 1), (64, 64, 1), (65, 64, 2),
                 (128, 64, 2), (129, 64, 3), (1024, 256, 4))
        for size, chunk, expected in cases:
            with self.subTest(size=size, chunk=chunk):
                self.assertEqual(w169._expected_chunk_count(size, chunk), expected)
        max_signed_tensor_bytes = (1 << 63) - 1
        self.assertEqual(
            w169._expected_chunk_count(max_signed_tensor_bytes, 64),
            1 + ((max_signed_tensor_bytes - 1) // 64),
        )

    def test_empty_tensor_is_rejected_before_chunk_hashing(self):
        with self.assertRaisesRegex(ValueError, "empty tensors"):
            w169._expected_chunk_count(0, 64)
        with self.assertRaisesRegex(ValueError, "empty tensors"):
            w169._chunk_sha256_list(memoryview(b""), 64)

    def test_graph_hash_lookup_reuses_a_verified_reader_without_reopening(self):
        graph_path = Path(self.temp.name) / "shared-reader.rfsrf"
        graph_path.write_bytes(b"graph fixture" + (b"f" * 32))

        class ExistingReader:
            def __init__(self):
                self.path = graph_path
                self._file = graph_path.open("rb")
                self._footer_verified = True
                self.versions = {"target": {}}
                self.tensors = {
                    "weight": {
                        "sha256": {"target": "c" * 64},
                        "shape": [2, 4],
                        "dtype": "F32",
                    }
                }
                self.closed = False

            def close(self):
                self.closed = True
                self._file.close()

        reader = ExistingReader()
        try:
            with patch.object(
                w169.recursive_family,
                "RFSRecursiveFamilyReader",
                side_effect=AssertionError("sidecar must not open another graph Reader"),
            ):
                hashes, schemas, footer = w169._graph_expected_tensor_hashes(
                    graph_path, "target", reader=reader
                )
            self.assertEqual(hashes, {"weight": "c" * 64})
            self.assertEqual(schemas["weight"], {"shape": [2, 4], "dtype": "F32"})
            self.assertEqual(footer, (b"f" * 32).hex())
            self.assertFalse(reader.closed, "the caller owns and must close the shared Reader")
        finally:
            reader.close()

    def test_shared_graph_reader_must_have_verified_footer(self):
        graph_path = Path(self.temp.name) / "unverified-reader.rfsrf"
        graph_path.write_bytes(b"graph fixture" + (b"f" * 32))

        class UnverifiedReader:
            path = graph_path
            _footer_verified = False
            versions = {"target": {}}
            tensors = {}

        with self.assertRaisesRegex(ValueError, "must have verified the archive footer"):
            w169._graph_expected_tensor_hashes(
                graph_path, "target", reader=UnverifiedReader()
            )

    def test_exact_packed_sidecar_is_accepted(self):
        accepted = self._validate()
        self.assertIsNotNone(accepted)
        self.assertEqual(len(accepted[1]), 96)

    def test_malformed_digest_tables_are_rejected(self):
        mutations = {
            "wrong chunk count": lambda m, b: m["tensors"]["weight"].update(chunk_count=2),
            "gapped offset": lambda m, b: m["tensors"]["weight"].update(digest_offset=32),
            "wrong tensor byte count": lambda m, b: m["tensors"]["weight"].update(tensor_bytes=0),
            "wrong total chunks": lambda m, b: m.update(total_chunk_count=2),
            "wrong declared digest bytes": lambda m, b: m.update(digest_blob_bytes=95),
            "trailing digest bytes": lambda m, b: b + b"x",
            "truncated digest bytes": lambda m, b: b[:-1],
        }
        for label, mutate in mutations.items():
            with self.subTest(case=label):
                manifest = {
                    **self.manifest,
                    "tensors": {
                        name: dict(record)
                        for name, record in self.manifest["tensors"].items()
                    },
                }
                blob = self.digest_blob
                result = mutate(manifest, blob)
                if isinstance(result, bytes):
                    blob = result
                self.assertIsNone(self._validate(manifest, blob))

    def test_sidecar_footer_detects_accidental_corruption(self):
        path = Path(self.temp.name) / "written.rfsih"
        w169._write_sidecar(path, self.manifest, self.digest_blob)
        data = bytearray(path.read_bytes())
        data[-1] ^= 0x01
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "footer SHA-256 mismatch"):
            w169._read_sidecar(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
