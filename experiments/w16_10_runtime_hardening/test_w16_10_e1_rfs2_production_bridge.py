from __future__ import annotations

import copy
import json
import tempfile
import unittest
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from rfs2.recursive_family import RFSRecursiveFamilyWriter
from w16_10_serving_generation_isolation import ServingArtifact, ServingGenerationRuntime
from w16_10_torch_executor_integration import TorchExecutorKernel, TorchRequestExecutor
from w16_10_e1_rfs2_production_bridge import (
    RFS2BaseMutationError,
    RFS2ModelArchiveSchemaError,
    build_rfs2_target_generation,
    verify_pinned_rfs2_sources,
)


class TinyProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 3, bias=True)

    def forward(self, value):
        return self.proj(value)


def _np32(tensor):
    return np.asarray(tensor.detach().cpu().numpy(), dtype="<f4", order="C")


def _make_archive(path: Path, base_model, target_model):
    with RFSRecursiveFamilyWriter(
        path,
        base_version="base",
        target_version="target",
        leaf_bytes=16,
        codec_search="sampled",
    ) as writer:
        base_params = dict(base_model.named_parameters())
        target_params = dict(target_model.named_parameters())
        if set(base_params) != set(target_params):
            raise AssertionError("test model schemas differ")
        for name in sorted(base_params):
            writer.add_tensor_pair(name, _np32(base_params[name]), _np32(target_params[name]))
        return writer.finalize()


def _artifact(version, model):
    kernel = TorchExecutorKernel(
        lambda live_model, cache, inputs: live_model(inputs),
        label=version,
    )
    return ServingArtifact(
        version=version,
        model=model,
        executor=kernel,
        kv_cache_factory=list,
        fingerprint="test:" + version,
    )


class RFS2ProductionBridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261218)
        self.temp = tempfile.TemporaryDirectory(prefix="rfs2_w16_10_e1_")
        self.root = Path(self.temp.name)
        self.base_model = TinyProjection().eval()
        self.target_model = copy.deepcopy(self.base_model).eval()
        with torch.no_grad():
            self.target_model.proj.weight.add_(0.125)
            self.target_model.proj.bias.sub_(0.25)
        self.archive = self.root / "tiny_family.rfsrf"
        _make_archive(self.archive, self.base_model, self.target_model)

    def tearDown(self):
        self.temp.cleanup()

    def _build(self, runtime, archive=None, target_executor_factory=None):
        def executor_factory(model, version):
            if target_executor_factory is not None:
                return target_executor_factory(model, version)
            return TorchExecutorKernel(
                lambda live_model, cache, inputs: live_model(inputs),
                label=version,
            )

        return build_rfs2_target_generation(
            runtime,
            archive or self.archive,
            base_version="base",
            target_version="target",
            executor_factory=executor_factory,
            decode_workers=2,
            verify_all_archive_versions=True,
        )

    def test_source_bundle_matches_exact_pins(self):
        report = verify_pinned_rfs2_sources()
        self.assertTrue(report["ok"])
        manifest_path = Path(__file__).with_name("w16_10_e1_source_pins.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(report["source_count"], len(manifest["sha256"]))
        self.assertEqual(report["sha256"], manifest["sha256"])

    def test_real_rfsrf_build_publishes_private_target_and_preserves_base(self):
        base_before = {
            name: value.detach().clone()
            for name, value in self.base_model.named_parameters()
        }
        inputs = torch.tensor([[1.0, -2.0, 0.5, 3.0]], dtype=torch.float32)
        expected_target_output = self.target_model(inputs)

        base_artifact = _artifact("base", self.base_model)
        runtime = ServingGenerationRuntime(base_artifact)
        try:
            base_output = TorchRequestExecutor(runtime).run(inputs)
            torch.testing.assert_close(base_output, self.base_model(inputs))

            result = self._build(runtime)

            self.assertEqual(result.generation_id, 1)
            self.assertEqual(runtime.active_version, "target")
            self.assertEqual(result.parameter_count, 2)
            self.assertEqual(result.apply_report["loaded_parameter_tensors"], 2)
            self.assertTrue(result.archive_report["ok"])
            self.assertEqual(len(result.target_parameter_sha256), 2)
            self.assertTrue(result.source_pin_report["ok"])

            target_output = TorchRequestExecutor(runtime).run(inputs)
            torch.testing.assert_close(target_output, expected_target_output)
            for name, value in self.base_model.named_parameters():
                torch.testing.assert_close(value, base_before[name])
            self.assertIsNot(
                runtime._records[result.generation_id].artifact.model,
                self.base_model,
            )
            self.assertIsNot(
                runtime._records[result.generation_id].artifact.executor,
                base_artifact.executor,
            )
        finally:
            runtime.close()

    def test_wrong_resident_base_rejects_target_and_keeps_base_serving(self):
        wrong_base = copy.deepcopy(self.base_model)
        with torch.no_grad():
            wrong_base.proj.weight[0, 0].add_(1.0)
        runtime = ServingGenerationRuntime(_artifact("base", wrong_base))
        try:
            with self.assertRaisesRegex(ValueError, "base SHA-256 mismatch"):
                self._build(runtime)
            self.assertEqual(runtime.active_version, "base")
            inputs = torch.ones((1, 4), dtype=torch.float32)
            output = TorchRequestExecutor(runtime).run(inputs)
            torch.testing.assert_close(output, wrong_base(inputs))
        finally:
            runtime.close()

    def test_footer_corruption_rejects_target_and_keeps_base_serving(self):
        corrupt = self.root / "corrupt_footer.rfsrf"
        payload = bytearray(self.archive.read_bytes())
        payload[-1] ^= 0x01
        corrupt.write_bytes(payload)
        runtime = ServingGenerationRuntime(_artifact("base", self.base_model))
        try:
            with self.assertRaisesRegex(ValueError, "footer SHA-256 mismatch"):
                self._build(runtime, archive=corrupt)
            self.assertEqual(runtime.active_version, "base")
            output = TorchRequestExecutor(runtime).run(torch.zeros((1, 4)))
            torch.testing.assert_close(output, self.base_model(torch.zeros((1, 4))))
        finally:
            runtime.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
    def test_cuda_real_rfsrf_target_apply_builds_private_cuda_generation(self):
        base_cuda = copy.deepcopy(self.base_model).cuda().eval()
        expected_cuda = copy.deepcopy(self.target_model).cuda().eval()
        runtime = ServingGenerationRuntime(_artifact("base", base_cuda))
        try:
            result = self._build(runtime)
            self.assertEqual(runtime.active_version, "target")
            target_artifact = runtime._records[result.generation_id].artifact
            self.assertTrue(all(p.device.type == "cuda" for p in target_artifact.model.parameters()))
            inputs = torch.tensor([[1.0, -2.0, 0.5, 3.0]], device="cuda")
            actual = TorchRequestExecutor(runtime).run(inputs)
            torch.testing.assert_close(actual, expected_cuda(inputs))
            torch.cuda.synchronize()
        finally:
            runtime.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
