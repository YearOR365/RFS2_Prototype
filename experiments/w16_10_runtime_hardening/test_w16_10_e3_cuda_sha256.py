from __future__ import annotations

import hashlib
import unittest

import numpy as np
import torch
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rfs2 import w16_9_gpu_integrity_runtime as w169


@unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
class W16E3CudaSHA256Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extension = w169._load_cuda_sha256_backend()
        if cls.extension is None:
            raise RuntimeError(
                "W16.9 CUDA SHA-256 extension did not compile/load or failed its "
                f"SHA-256('abc') self-test: {w169._EXTENSION_ERROR}"
            )
        torch.cuda.synchronize()

    @staticmethod
    def _cuda_bytes(payload: bytes) -> torch.Tensor:
        host = np.frombuffer(payload, dtype=np.uint8).copy()
        return torch.from_numpy(host).to(device="cuda", non_blocking=False)

    def _assert_chunks_match_cpu(self, payload: bytes, chunk_bytes: int) -> None:
        source = self._cuda_bytes(payload)
        actual = self.extension.sha256_chunks(source, chunk_bytes)
        expected = b"".join(
            hashlib.sha256(payload[offset:offset + chunk_bytes]).digest()
            for offset in range(0, len(payload), chunk_bytes)
        )
        self.assertEqual(actual.device.type, "cuda")
        self.assertEqual(actual.dtype, torch.uint8)
        self.assertTrue(actual.is_contiguous())
        self.assertEqual(tuple(actual.shape), (len(expected) // 32, 32))
        torch.cuda.synchronize()
        # This readback is only the 32-byte digest per chunk in a unit test.
        # Production W16.9 compares digest matrices on-device.
        self.assertEqual(actual.detach().cpu().numpy().tobytes(), expected)

    def test_known_answer_abc(self):
        self._assert_chunks_match_cpu(b"abc", 64)

    def test_sha256_padding_boundaries(self):
        for length in (1, 55, 56, 63, 64, 65, 119, 120, 127, 128, 129):
            with self.subTest(length=length):
                payload = bytes((index * 37 + 11) & 0xFF for index in range(length))
                self._assert_chunks_match_cpu(payload, 64)

    def test_multiple_independent_chunks_and_partial_tail(self):
        payload = bytes((index * 29 + 7) & 0xFF for index in range(16 * 1024 + 137))
        self._assert_chunks_match_cpu(payload, 16 * 1024)

    def test_multiple_chunk_sizes(self):
        payload = bytes((index * 13 + 3) & 0xFF for index in range(1024 + 19))
        for chunk_bytes in (64, 128, 256, 1024):
            with self.subTest(chunk_bytes=chunk_bytes):
                self._assert_chunks_match_cpu(payload, chunk_bytes)

    def test_rejects_empty_input(self):
        source = torch.empty((0,), dtype=torch.uint8, device="cuda")
        with self.assertRaises(RuntimeError):
            self.extension.sha256_chunks(source, 64)

    def test_rejects_invalid_chunk_sizes(self):
        source = self._cuda_bytes(b"rfs2-e3-invalid-chunk-test")
        for chunk_bytes in (0, 1, 63, 65, 127):
            with self.subTest(chunk_bytes=chunk_bytes):
                with self.assertRaises(RuntimeError):
                    self.extension.sha256_chunks(source, chunk_bytes)

    def test_rejects_non_contiguous_input(self):
        source = torch.zeros((8, 8), dtype=torch.uint8, device="cuda").t()
        self.assertFalse(source.is_contiguous())
        with self.assertRaises(RuntimeError):
            self.extension.sha256_chunks(source, 64)

    def test_rejects_non_uint8_input(self):
        source = torch.zeros((128,), dtype=torch.int32, device="cuda")
        with self.assertRaises(RuntimeError):
            self.extension.sha256_chunks(source, 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
