from __future__ import annotations

import copy
import tempfile
import unittest
import sys
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rfs2.recursive_family import RFSRecursiveFamilyWriter
from w16_10_serving_generation_isolation import ServingArtifact, ServingGenerationRuntime
from w16_10_torch_executor_integration import TorchExecutorKernel
from w16_10_e2_gpu_accelerated_bridge import (
    RFS2E2BackendUnavailable,
    build_rfs2_e2_target_generation,
)


class W16E3StrictSHA256IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; the E3 runner must not skip strict integration.")
        from rfs2 import w16_9_gpu_integrity_runtime as w169
        extension = w169._load_cuda_sha256_backend()
        if extension is None:
            raise RuntimeError(
                "W16.9 CUDA SHA-256 extension unavailable: "
                f"{w169._EXTENSION_ERROR}"
            )
        torch.cuda.synchronize()

    def setUp(self):
        torch.manual_seed(20261218)
        self.temp = tempfile.TemporaryDirectory(prefix="rfs2_w16_10_e3_strict_")
        self.root = Path(self.temp.name)
        self.base_model = torch.nn.Linear(2048, 2048, bias=False).eval()
        self.target_model = copy.deepcopy(self.base_model).eval()
        with torch.no_grad():
            flat = self.target_model.weight.reshape(-1)
            flat[::64].add_(0.125)

        self.archive = self.root / "e3_strict_family.rfsrf"
        with RFSRecursiveFamilyWriter(
            self.archive,
            base_version="base",
            target_version="target",
            leaf_bytes=1024 * 1024,
            codec_search="sampled",
        ) as writer:
            writer.add_tensor_pair(
                "weight",
                np.asarray(self.base_model.weight.detach().numpy(), dtype="<f4", order="C"),
                np.asarray(self.target_model.weight.detach().numpy(), dtype="<f4", order="C"),
            )
            summary = writer.finalize()
        if int(summary.get("target_xor_leaf_count", 0)) <= 0:
            raise AssertionError("E3 strict fixture must contain recursive XOR leaves")

        self.target_safetensors = self.root / "target.safetensors"
        save_file(
            {"weight": self.target_model.weight.detach().cpu().contiguous()},
            str(self.target_safetensors),
        )

    def tearDown(self):
        self.temp.cleanup()

    def _new_runtime(self, resident):
        return ServingGenerationRuntime(
            ServingArtifact(
                version="base",
                model=resident,
                executor=TorchExecutorKernel(
                    lambda model, cache, inputs: model(inputs),
                    label="base",
                ),
                kv_cache_factory=list,
                fingerprint="e3-strict-base",
            )
        )

    @staticmethod
    def _executor_factory(module, version):
        return TorchExecutorKernel(
            lambda live_model, cache, inputs: live_model(inputs),
            label=version,
        )

    def test_strict_missing_extension_fails_closed_without_publishing(self):
        from rfs2 import w16_9_gpu_integrity_runtime as w169

        resident = copy.deepcopy(self.base_model).cuda().eval()
        base_before = {
            name: parameter.detach().cpu().clone()
            for name, parameter in resident.named_parameters()
        }
        runtime = self._new_runtime(resident)
        try:
            with patch.object(w169, "_load_cuda_sha256_backend", return_value=None):
                with self.assertRaises(RFS2E2BackendUnavailable) as raised:
                    build_rfs2_e2_target_generation(
                        runtime,
                        self.archive,
                        base_version="base",
                        target_version="target",
                        executor_factory=self._executor_factory,
                        backend="w16_9_gpu_sha256",
                        decode_workers=2,
                        verify_all_archive_versions=True,
                        target_safetensors_path=self.target_safetensors,
                    )
                self.assertIn("W16.9 CUDA SHA-256 extension", str(raised.exception))
            self.assertEqual(runtime.active_version, "base")
            for name, parameter in resident.named_parameters():
                torch.testing.assert_close(
                    parameter.detach().cpu(), base_before[name], rtol=0, atol=0
                )
        finally:
            runtime.close()

    def test_corrupt_gpu_chunk_digest_rolls_back_and_keeps_base_active(self):
        from rfs2 import w16_9_gpu_integrity_runtime as w169

        resident = copy.deepcopy(self.base_model).cuda().eval()
        base_before = {
            name: parameter.detach().cpu().clone()
            for name, parameter in resident.named_parameters()
        }
        runtime = self._new_runtime(resident)
        try:
            with patch.object(
                w169, "_verify_gpu_chunk_hashes", return_value={"matched": False}
            ):
                with self.assertRaisesRegex(ValueError, "GPU target chunk SHA-256 mismatch"):
                    build_rfs2_e2_target_generation(
                        runtime,
                        self.archive,
                        base_version="base",
                        target_version="target",
                        executor_factory=self._executor_factory,
                        backend="w16_9_gpu_sha256",
                        decode_workers=2,
                        verify_all_archive_versions=True,
                        target_safetensors_path=self.target_safetensors,
                    )
            self.assertEqual(runtime.active_version, "base")
            self.assertEqual(len(runtime._records), 1)
            for name, parameter in resident.named_parameters():
                torch.testing.assert_close(
                    parameter.detach().cpu(), base_before[name], rtol=0, atol=0
                )
            self.assertNotIn("weight", w169._HASH_METRICS)
            torch.cuda.synchronize()
        finally:
            runtime.close()

    def test_w16_9_strict_gpu_sha256_applies_and_publishes_without_target_d2h(self):
        resident = copy.deepcopy(self.base_model).cuda().eval()
        base_before = {
            name: parameter.detach().cpu().clone()
            for name, parameter in resident.named_parameters()
        }
        runtime = ServingGenerationRuntime(
            ServingArtifact(
                version="base",
                model=resident,
                executor=TorchExecutorKernel(
                    lambda model, cache, inputs: model(inputs),
                    label="base",
                ),
                kv_cache_factory=list,
                fingerprint="e3-strict-base",
            )
        )

        def executor_factory(module, version):
            return TorchExecutorKernel(
                lambda live_model, cache, inputs: live_model(inputs),
                label=version,
            )

        try:
            result = build_rfs2_e2_target_generation(
                runtime,
                self.archive,
                base_version="base",
                target_version="target",
                executor_factory=executor_factory,
                backend="w16_9_gpu_sha256",
                decode_workers=2,
                verify_all_archive_versions=True,
                target_safetensors_path=self.target_safetensors,
            )

            self.assertEqual(result.backend_requested, "w16_9_gpu_sha256")
            self.assertEqual(result.backend_selected, "w16_9_gpu_sha256")
            self.assertIsNone(result.backend_fallback_reason)
            self.assertEqual(runtime.active_version, "target")
            self.assertTrue(result.oracle_compare_report["ok"])
            self.assertEqual(
                result.oracle_compare_report["comparison"],
                "byte_exact_candidate_vs_w16_5_oracle",
            )

            verification = result.apply_report["w16_9_verification"]
            self.assertEqual(verification["backend"], "custom_cuda_sha256_chunks")
            self.assertTrue(verification["all_parameters_integrity_verified"])
            self.assertEqual(verification["gpu_chunk_verified_parameter_count"], 1)
            self.assertEqual(verification["cpu_full_sha_verified_parameter_count"], 0)
            self.assertGreater(verification["sidecar_tensor_count"], 0)
            self.assertTrue(verification["sidecar_graph_reader_reused"])
            self.assertTrue(verification["sidecar_graph_footer_verified"])
            self.assertEqual(verification["target_tensor_data_d2h_bytes"], 0)

            tensor_reports = result.apply_report.get("tensor_reports", [])
            self.assertEqual(len(tensor_reports), 1)
            tensor_report = tensor_reports[0]
            self.assertTrue(str(tensor_report.get("parameter_device", "")).startswith("cuda"))
            self.assertTrue(tensor_report.get("target_chunk_sha256_verified_after_gpu_xor"))
            self.assertGreater(tensor_report.get("target_chunk_sha256_count", 0), 0)
            self.assertEqual(tensor_report.get("device_to_host_bytes"), 0)
            self.assertFalse(tensor_report.get("target_sha256_directly_recomputed_after_gpu_xor"))

            sidecar = Path(result.w16_9_sidecar_path or "")
            self.assertTrue(sidecar.is_file(), "W16.9 chunk-hash sidecar was not persisted")

            candidate = runtime._records[result.generation_id].artifact.model
            self.assertIsNot(candidate, resident)
            self.assertTrue(all(p.device.type == "cuda" for p in candidate.parameters()))
            for name, parameter in resident.named_parameters():
                torch.testing.assert_close(
                    parameter.detach().cpu(), base_before[name], rtol=0, atol=0
                )
            torch.cuda.synchronize()
        finally:
            runtime.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
