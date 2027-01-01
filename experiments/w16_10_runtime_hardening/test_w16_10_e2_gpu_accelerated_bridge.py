from __future__ import annotations

import copy
import json
import tempfile
import unittest
import sys
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from safetensors.torch import save_file

from rfs2.recursive_family import RFSRecursiveFamilyWriter
from rfs2 import w16_9_gpu_integrity_runtime as w169
from w16_10_serving_generation_isolation import ServingArtifact, ServingGenerationRuntime
from w16_10_torch_executor_integration import TorchExecutorKernel
import w16_10_e2_gpu_accelerated_bridge as e2_bridge
from w16_10_e2_gpu_accelerated_bridge import (
    RFS2E2BackendUnavailable,
    build_rfs2_e2_target_generation,
    verify_pinned_e2_sources,
)


class TinyProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(2048, 2048, bias=False)

    def forward(self, value):
        return self.proj(value)


def _np32(tensor):
    return np.asarray(tensor.detach().cpu().numpy(), dtype="<f4", order="C")


def _make_archive(path: Path, base_model, target_model):
    with RFSRecursiveFamilyWriter(
        path,
        base_version="base",
        target_version="target",
        leaf_bytes=1 * 1024 * 1024,
        codec_search="sampled",
    ) as writer:
        base_params = dict(base_model.named_parameters())
        target_params = dict(target_model.named_parameters())
        if set(base_params) != set(target_params):
            raise AssertionError("test model schemas differ")
        for name in sorted(base_params):
            writer.add_tensor_pair(name, _np32(base_params[name]), _np32(target_params[name]))
        summary = writer.finalize()
        if int(summary.get("target_xor_leaf_count", 0)) <= 0:
            raise AssertionError("CUDA fixture must contain at least one recursive XOR leaf")
        return summary


def _artifact(version, model):
    executor = TorchExecutorKernel(
        lambda live_model, cache, inputs: live_model(inputs),
        label=version,
    )
    return ServingArtifact(
        version=version,
        model=model,
        executor=executor,
        kv_cache_factory=list,
        fingerprint="test:" + version,
    )


class RFS2E2AcceleratedBridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261218)
        self.temp = tempfile.TemporaryDirectory(prefix="rfs2_w16_10_e2_")
        self.root = Path(self.temp.name)
        self.base_model = TinyProjection().eval()
        self.target_model = copy.deepcopy(self.base_model).eval()
        with torch.no_grad():
            flat = self.target_model.proj.weight.reshape(-1)
            flat[::64].add_(0.125)
        self.archive = self.root / "tiny_family.rfsrf"
        _make_archive(self.archive, self.base_model, self.target_model)
        self.target_safetensors = self.root / "target.safetensors"
        save_file(
            {name: value.detach().cpu().contiguous() for name, value in self.target_model.state_dict().items()},
            str(self.target_safetensors),
        )

    def tearDown(self):
        self.temp.cleanup()

    def _build(self, backend, model=None, **kwargs):
        resident = model if model is not None else copy.deepcopy(self.base_model).eval()
        runtime = ServingGenerationRuntime(_artifact("base", resident))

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
                backend=backend,
                decode_workers=2,
                verify_all_archive_versions=True,
                target_safetensors_path=self.target_safetensors,
                **kwargs,
            )
            return runtime, result, resident
        except Exception:
            runtime.close()
            raise

    def test_e2_source_bundle_matches_all_exact_pins(self):
        report = verify_pinned_e2_sources()
        self.assertTrue(report["ok"])
        e1_manifest_path = Path(__file__).with_name("w16_10_e1_source_pins.json")
        e1_manifest = json.loads(e1_manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(
            report["e1"]["source_count"], len(e1_manifest["sha256"])
        )
        self.assertEqual(report["e1"]["sha256"], e1_manifest["sha256"])
        self.assertEqual(report["source_count"], 4)

        # E3's W16.9 hardening is accepted only through its separate exact pin.
        overlay_name = "rfs2/w16_9_gpu_integrity_runtime.py"
        overlay = report["e3_compatible_overlays"][overlay_name]
        self.assertEqual(overlay["e3_hardened_sha256"], report["sha256"][overlay_name])
        self.assertNotEqual(overlay["e2_baseline_sha256"], overlay["e3_hardened_sha256"])

        # A W16.9 file that matches neither the historical E2 pin nor the E3
        # pin must still fail closed; this guards against a permissive bypass.
        original_hash = e2_bridge._sha256_file

        def unpinned_w16_9_hash(path):
            if Path(path).as_posix().endswith(overlay_name):
                return "0" * 64
            return original_hash(path)

        with mock.patch.object(e2_bridge, "_sha256_file", side_effect=unpinned_w16_9_hash):
            with self.assertRaisesRegex(Exception, "sha256_mismatch"):
                e2_bridge.verify_pinned_e2_sources()

    def test_w16_6_pinned_pipeline_matches_w16_5_oracle_and_publishes_private_target(self):
        base = copy.deepcopy(self.base_model).eval()
        before = {name: value.detach().clone() for name, value in base.named_parameters()}
        runtime, result, resident = self._build("w16_6_pinned", model=base)
        try:
            self.assertEqual(result.backend_selected, "w16_6_pinned")
            self.assertEqual(runtime.active_version, "target")
            self.assertTrue(result.oracle_compare_report["ok"])
            self.assertEqual(result.oracle_compare_report["comparison"], "byte_exact_candidate_vs_w16_5_oracle")
            for name, value in resident.named_parameters():
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
            candidate = runtime._records[result.generation_id].artifact.model
            self.assertIsNot(candidate, resident)
        finally:
            runtime.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
    def test_w16_7_gpu_strict_xor_matches_w16_5_oracle(self):
        base = copy.deepcopy(self.base_model).cuda().eval()
        before = {name: value.detach().cpu().clone() for name, value in base.named_parameters()}
        runtime, result, resident = self._build("w16_7_gpu_strict", model=base)
        try:
            self.assertEqual(result.backend_selected, "w16_7_gpu_strict")
            self.assertEqual(runtime.active_version, "target")
            self.assertTrue(result.oracle_compare_report["ok"])
            self.assertGreater(int(result.apply_report.get("gpu_xor_tensor_count", 0)), 0)
            self.assertTrue(all(p.device.type == "cuda" for p in runtime._records[result.generation_id].artifact.model.parameters()))
            for name, value in resident.named_parameters():
                torch.testing.assert_close(value.detach().cpu(), before[name], rtol=0, atol=0)
            torch.cuda.synchronize()
        finally:
            runtime.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
    def test_w16_8_gpu_resident_provenance_matches_oracle_without_target_readback(self):
        base = copy.deepcopy(self.base_model).cuda().eval()
        before = {name: value.detach().cpu().clone() for name, value in base.named_parameters()}
        runtime, result, resident = self._build("w16_8_gpu_provenance", model=base)
        try:
            self.assertEqual(result.backend_selected, "w16_8_gpu_provenance")
            self.assertEqual(runtime.active_version, "target")
            self.assertTrue(result.oracle_compare_report["ok"])
            gpu_reports = [
                item for item in result.apply_report.get("tensor_reports", [])
                if str(item.get("parameter_device", "")).startswith("cuda")
            ]
            self.assertTrue(gpu_reports)
            self.assertTrue(all(int(item.get("device_to_host_bytes", -1)) == 0 for item in gpu_reports))
            self.assertTrue(all(item.get("target_integrity_chain_verified") is True for item in gpu_reports))
            for name, value in resident.named_parameters():
                torch.testing.assert_close(value.detach().cpu(), before[name], rtol=0, atol=0)
            torch.cuda.synchronize()
        finally:
            runtime.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
    def test_w16_9_auto_fallback_is_explicit_and_strict_mode_fails_closed(self):
        base = copy.deepcopy(self.base_model).cuda().eval()
        previous_error = w169._EXTENSION_ERROR
        with mock.patch.object(w169, "_load_cuda_sha256_backend", return_value=None):
            w169._EXTENSION_ERROR = "forced unavailable for deterministic fallback test"
            runtime, result, resident = self._build(
                "w16_9_auto",
                model=base,
            )
        try:
            self.assertEqual(result.backend_selected, "w16_7_gpu_strict")
            self.assertTrue(result.backend_fallback_reason)
            self.assertTrue(result.oracle_compare_report["ok"])
        finally:
            runtime.close()
            w169._EXTENSION_ERROR = previous_error

        strict_base = copy.deepcopy(self.base_model).cuda().eval()
        strict_runtime = ServingGenerationRuntime(_artifact("base", strict_base))

        def executor_factory(module, version):
            return TorchExecutorKernel(
                lambda live_model, cache, inputs: live_model(inputs),
                label=version,
            )

        previous_error = w169._EXTENSION_ERROR
        try:
            with mock.patch.object(w169, "_load_cuda_sha256_backend", return_value=None):
                w169._EXTENSION_ERROR = "forced unavailable for fail-closed test"
                with self.assertRaises(RFS2E2BackendUnavailable):
                    build_rfs2_e2_target_generation(
                        strict_runtime,
                        self.archive,
                        base_version="base",
                        target_version="target",
                        executor_factory=executor_factory,
                        backend="w16_9_gpu_sha256",
                        decode_workers=2,
                        target_safetensors_path=self.target_safetensors,
                    )
            self.assertEqual(strict_runtime.active_version, "base")
        finally:
            w169._EXTENSION_ERROR = previous_error
            strict_runtime.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
