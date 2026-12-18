"""W16.10-E real PyTorch Module and Transformers DynamicCache integration tests."""
import copy
import unittest

try:
    import torch
    from transformers.cache_utils import DynamicCache
    DEPENDENCY_ERROR = None
except Exception as exc:  # pragma: no cover - reported as an explicit skip
    torch = None
    DynamicCache = None
    DEPENDENCY_ERROR = f"{type(exc).__name__}: {exc}"

from w16_10_serving_generation_isolation import (
    ServingArtifact,
    ServingGenerationRuntime,
    VerificationFailed,
)
from w16_10_torch_executor_integration import (
    ModelSchemaMismatch,
    SharedTensorStorage,
    TorchExecutorKernel,
    TorchRequestExecutor,
    RequestCleanupError,
    UnsupportedAsyncResult,
    assert_private_torch_module,
    build_target_generation,
)


@unittest.skipIf(torch is None or DynamicCache is None, f"PyTorch/Transformers unavailable: {DEPENDENCY_ERROR}")
class TorchExecutorIntegrationTests(unittest.TestCase):
    def make_model(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(2, 2, bias=False)
                self.register_buffer("scale", torch.ones(2))

            def forward(self, inputs, cache):
                kv = inputs.reshape(1, 1, 1, 2)
                cache.update(kv, kv, 0)
                return self.proj(inputs) * self.scale

        torch.manual_seed(7)
        return TinyModel()

    def make_artifact(
        self,
        version,
        model=None,
        forward_fn=None,
        disposed=None,
        dispose_cache=None,
    ):
        model = self.make_model() if model is None else model
        if forward_fn is None:
            forward_fn = lambda live_model, cache, inputs: live_model(inputs, cache)
        return ServingArtifact(
            version=version,
            model=model,
            executor=TorchExecutorKernel(forward_fn, label=version),
            kv_cache_factory=DynamicCache,
            fingerprint="test-sha256:" + version,
            dispose_model=(
                (lambda value: disposed.append(value)) if disposed is not None else None
            ),
            dispose_cache=dispose_cache,
        )

    def build_target(self, runtime, target_version="target", verify=None, forward_fn=None):
        def builder(base, version):
            target_model = copy.deepcopy(base.model)
            with torch.no_grad():
                target_model.proj.weight.add_(2.0)
            return self.make_artifact(
                version, model=target_model, forward_fn=forward_fn
            )

        verifier = verify or (lambda base, candidate, report: report["ok"] is True)
        return build_target_generation(runtime, target_version, builder, verifier)

    def test_real_dynamic_cache_is_request_local_and_forward_is_inference_only(self):
        seen_caches = []
        inference_modes = []

        def forward(model, cache, inputs):
            seen_caches.append(cache)
            inference_modes.append(torch.is_inference_mode_enabled())
            return model(inputs, cache)

        runtime = ServingGenerationRuntime(
            self.make_artifact("base", forward_fn=forward)
        )
        adapter = TorchRequestExecutor(runtime)
        try:
            inputs = torch.tensor([[1.0, 2.0]])
            first = adapter.run(inputs)
            second = adapter.run(inputs)
            self.assertEqual(tuple(first.shape), (1, 2))
            self.assertEqual(tuple(second.shape), (1, 2))
            self.assertIsNot(seen_caches[0], seen_caches[1])
            self.assertTrue(all(inference_modes))
            self.assertIsInstance(seen_caches[0], DynamicCache)
            self.assertIsInstance(seen_caches[1], DynamicCache)
            self.assertEqual(adapter.snapshot()["requests_completed"], 2)
        finally:
            runtime.close()

    def test_target_model_is_deep_copied_and_backing_storage_is_private(self):
        base_model = self.make_model()
        target_model = copy.deepcopy(base_model)
        report = assert_private_torch_module(base_model, target_model)
        self.assertTrue(report["ok"])
        self.assertEqual(report["shared_storage_count"], 0)
        self.assertGreater(report["tensor_state_count"], 0)

        runtime = ServingGenerationRuntime(self.make_artifact("base", base_model))
        try:
            generation_id = self.build_target(runtime)
            self.assertEqual(generation_id, 1)
            self.assertEqual(runtime.active_version, "target")
            self.assertTrue(
                assert_private_torch_module(
                    base_model,
                    runtime._records[generation_id].artifact.model,
                )["ok"]
            )
        finally:
            runtime.close()

    def test_shared_parameter_storage_is_rejected_even_for_distinct_modules(self):
        runtime = ServingGenerationRuntime(self.make_artifact("base"))
        try:
            def builder(base, version):
                candidate_model = copy.deepcopy(base.model)
                candidate_model.proj.weight = torch.nn.Parameter(
                    base.model.proj.weight.detach().view_as(base.model.proj.weight)
                )
                return self.make_artifact(version, model=candidate_model)

            with self.assertRaises(SharedTensorStorage):
                build_target_generation(
                    runtime, "bad-target", builder, lambda *_: True
                )
            self.assertEqual(runtime.active_version, "base")
            result = TorchRequestExecutor(runtime).run(torch.tensor([[1.0, 2.0]]))
            self.assertEqual(tuple(result.shape), (1, 2))
        finally:
            runtime.close()

    def test_shared_buffer_storage_is_rejected(self):
        base_model = self.make_model()
        target_model = copy.deepcopy(base_model)
        target_model.scale = base_model.scale.view_as(base_model.scale)
        with self.assertRaises(SharedTensorStorage):
            assert_private_torch_module(base_model, target_model)

    def test_model_schema_mismatch_is_rejected(self):
        base_model = self.make_model()
        target_model = copy.deepcopy(base_model)
        target_model.proj = torch.nn.Linear(2, 3, bias=False)
        with self.assertRaises(ModelSchemaMismatch):
            assert_private_torch_module(base_model, target_model)

    def test_stream_holds_old_generation_until_stream_close(self):
        disposed = []

        def streaming_forward(model, cache, inputs):
            yield model(inputs, cache)
            yield model(inputs, cache)

        runtime = ServingGenerationRuntime(
            self.make_artifact(
                "base", forward_fn=streaming_forward, disposed=disposed
            )
        )
        adapter = TorchRequestExecutor(runtime)
        try:
            inputs = torch.tensor([[1.0, 2.0]])
            old_stream = adapter.run(inputs)
            self.assertEqual(runtime.snapshot()["generations"][0].request_leases, 1)
            first_old = next(old_stream)
            self.assertEqual(tuple(first_old.shape), (1, 2))

            self.build_target(runtime)
            self.assertEqual(runtime.active_version, "target")
            self.assertEqual(disposed, [], "old model retired while stream still held it")

            target_result = adapter.run(inputs)
            self.assertEqual(tuple(target_result.shape), (1, 2))
            self.assertEqual(len(disposed), 0)

            old_stream.close()
            self.assertEqual(len(disposed), 1)
            self.assertEqual(adapter.snapshot()["requests_completed"], 1)
            self.assertEqual(adapter.snapshot()["requests_cancelled"], 1)
        finally:
            runtime.close()

    def test_verifier_must_return_literal_true(self):
        runtime = ServingGenerationRuntime(self.make_artifact("base"))
        try:
            with self.assertRaises(VerificationFailed):
                self.build_target(
                    runtime,
                    verify=lambda _base, _candidate, _report: 1,
                )
            self.assertEqual(runtime.active_version, "base")
        finally:
            runtime.close()

    def test_builder_failure_keeps_base_active(self):
        runtime = ServingGenerationRuntime(self.make_artifact("base"))
        try:
            def broken_builder(_base, _version):
                raise OSError("injected Target builder failure")

            with self.assertRaisesRegex(OSError, "injected"):
                build_target_generation(
                    runtime, "target", broken_builder, lambda *_: True
                )
            self.assertEqual(runtime.active_version, "base")
        finally:
            runtime.close()

    def test_cache_cleanup_failure_retains_pin_until_adapter_retry(self):
        failures = [True]

        def dispose_cache(_cache):
            if failures[0]:
                failures[0] = False
                raise OSError("injected DynamicCache cleanup failure")

        runtime = ServingGenerationRuntime(
            self.make_artifact("base", dispose_cache=dispose_cache)
        )
        adapter = TorchRequestExecutor(runtime)
        try:
            with self.assertRaises(RequestCleanupError):
                adapter.run(torch.tensor([[1.0, 2.0]]))
            self.assertEqual(runtime.snapshot()["generations"][0].request_leases, 1)
            result = adapter.retry_cache_cleanup()
            self.assertEqual(result, {"retried": 1, "pending": 0})
            self.assertEqual(runtime.snapshot()["generations"][0].request_leases, 0)
            self.assertEqual(adapter.snapshot()["requests_completed"], 1)
        finally:
            runtime.close()

    def test_plain_coroutine_is_rejected_and_closed_without_leaking_lease(self):
        async def unsupported_async_forward(_model, _cache, _inputs):
            return None

        runtime = ServingGenerationRuntime(
            self.make_artifact("base", forward_fn=unsupported_async_forward)
        )
        adapter = TorchRequestExecutor(runtime)
        try:
            with self.assertRaises(UnsupportedAsyncResult):
                adapter.run(torch.tensor([[1.0, 2.0]]))
            self.assertEqual(runtime.snapshot()["generations"][0].request_leases, 0)
            self.assertEqual(adapter.snapshot()["requests_failed"], 1)
        finally:
            runtime.close()



    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "CUDA device unavailable; CPU PyTorch CI covers the shared test suite",
    )
    def test_cuda_generation_runs_real_forward_with_cuda_dynamic_cache(self):
        device = torch.device("cuda:0")
        seen_caches = []
        seen_devices = []

        def forward(model, cache, inputs):
            seen_caches.append(cache)
            seen_devices.append((inputs.device.type, next(model.parameters()).device.type))
            return model(inputs, cache)

        base_model = self.make_model().to(device)
        runtime = ServingGenerationRuntime(
            self.make_artifact("base", model=base_model, forward_fn=forward)
        )
        adapter = TorchRequestExecutor(runtime)
        try:
            inputs = torch.tensor([[1.0, 2.0]], device=device)
            base_logits = adapter.run(inputs)
            self.assertEqual(base_logits.device.type, "cuda")
            self.assertEqual(seen_devices[-1], ("cuda", "cuda"))
            self.assertIsInstance(seen_caches[-1], DynamicCache)
            self.assertEqual(seen_caches[-1].key_cache[0].device.type, "cuda")

            # Keep the observer callback on both generations so this test can
            # verify request-local DynamicCache identity across publication.
            generation_id = self.build_target(
                runtime, "target-cuda", forward_fn=forward
            )
            self.assertEqual(generation_id, 1)
            target_logits = adapter.run(inputs)
            self.assertEqual(target_logits.device.type, "cuda")
            self.assertEqual(seen_devices[-1], ("cuda", "cuda"))
            self.assertIsNot(seen_caches[0], seen_caches[1])
            self.assertFalse(torch.allclose(base_logits, target_logits))
        finally:
            runtime.close()

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "CUDA device unavailable; CPU PyTorch CI covers the shared test suite",
    )
    def test_cuda_stream_keeps_old_generation_live_after_target_publish(self):
        device = torch.device("cuda:0")
        disposed = []

        def streaming_forward(model, cache, inputs):
            yield model(inputs, cache)
            yield model(inputs, cache)

        base_model = self.make_model().to(device)
        runtime = ServingGenerationRuntime(
            self.make_artifact(
                "base", model=base_model,
                forward_fn=streaming_forward, disposed=disposed,
            )
        )
        adapter = TorchRequestExecutor(runtime)
        try:
            inputs = torch.tensor([[1.0, 2.0]], device=device)
            old_stream = adapter.run(inputs)
            first = next(old_stream)
            self.assertEqual(first.device.type, "cuda")
            self.assertEqual(runtime.snapshot()["generations"][0].request_leases, 1)

            self.build_target(runtime, "target-cuda")
            torch.cuda.synchronize(device)
            self.assertEqual(runtime.active_version, "target-cuda")
            self.assertEqual(disposed, [])

            second_old = next(old_stream)
            self.assertEqual(second_old.device.type, "cuda")
            self.assertEqual(disposed, [])

            target_logits = adapter.run(inputs)
            self.assertEqual(target_logits.device.type, "cuda")
            old_stream.close()
            torch.cuda.synchronize(device)
            self.assertEqual(len(disposed), 1)
        finally:
            runtime.close()

if __name__ == "__main__":
    unittest.main(verbosity=2)
