"""Generation Executor adapter probes plus the full W16.10-D prototype suite."""
import argparse
import json
import sys
import threading
import unittest
from concurrent.futures import Future
from datetime import datetime, timezone
from pathlib import Path

from test_w16_10_d_transaction_coordinator import D09Tests, D10Tests, D11Tests
from test_w16_10_d12_d14_retirement_idempotency import D12Tests, D14Tests
from w16_10_d_transaction_coordinator_prototype import Coordinator
from w16_10_executor_generation_adapter import (
    ExecutorAdapterError,
    GenerationExecutorAdapter,
)


def publish(coordinator, version, payload):
    tx = coordinator.begin(version, expected=coordinator.active.generation_id)
    coordinator.prepare(tx)
    coordinator.attach(tx, payload, cleanup=lambda _: None)
    coordinator.ready(tx)
    return coordinator.commit(tx)


class ExecutorAdapterTests(unittest.TestCase):
    def test_sync_request_keeps_one_generation_across_concurrent_publication(self):
        coordinator = Coordinator("base", {"p1": "base-p1", "p2": "base-p2"})
        entered = threading.Event()
        release = threading.Event()
        results = []
        errors = []

        def execute(generation):
            first = generation.payload["p1"]
            entered.set()
            if not release.wait(5):
                raise AssertionError("request continuation timed out")
            second = generation.payload["p2"]
            return {
                "generation_id": generation.generation_id,
                "version": generation.version_id,
                "params": (first, second),
            }

        adapter = GenerationExecutorAdapter(coordinator, execute)

        def request():
            try:
                results.append(adapter.run())
            except BaseException as exc:
                errors.append(f"{type(exc).__name__}: {exc}")

        thread = threading.Thread(target=request)
        thread.start()
        self.assertTrue(entered.wait(5))

        publish(coordinator, "target", {"p1": "target-p1", "p2": "target-p2"})
        retired = coordinator.retirement_snapshot()
        self.assertEqual(retired[0]["active_leases"], 1)
        self.assertFalse(retired[0]["retirement_ready"])

        release.set()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(results, [{
            "generation_id": 0,
            "version": "base",
            "params": ("base-p1", "base-p2"),
        }])
        self.assertTrue(coordinator.retirement_snapshot()[0]["retirement_ready"])
        self.assertEqual(adapter.stats(), {
            "requests_started": 1,
            "requests_completed": 1,
            "requests_failed": 0,
            "requests_cancelled": 0,
            "active_requests": 0,
            "active_by_generation": {},
        })

    def test_request_started_after_publication_uses_target_generation(self):
        coordinator = Coordinator("base", {"weight": "base"})
        adapter = GenerationExecutorAdapter(
            coordinator,
            lambda generation: (generation.generation_id, generation.version_id, generation.payload["weight"]),
        )
        publish(coordinator, "target", {"weight": "target"})
        self.assertEqual(adapter.run(), (1, "target", "target"))
        self.assertEqual(adapter.stats()["requests_completed"], 1)
        self.assertEqual(adapter.stats()["active_requests"], 0)

    def test_streaming_iterator_keeps_lease_until_exhaustion(self):
        coordinator = Coordinator("base", {"first": "base-1", "second": "base-2"})

        def execute(generation):
            yield generation.version_id
            yield generation.payload["second"]

        adapter = GenerationExecutorAdapter(coordinator, execute)
        stream = adapter.run()
        self.assertEqual(next(stream), "base")
        publish(coordinator, "target", {"first": "target-1", "second": "target-2"})
        self.assertEqual(coordinator.retirement_snapshot()[0]["active_leases"], 1)
        self.assertEqual(next(stream), "base-2")
        with self.assertRaises(StopIteration):
            next(stream)
        self.assertTrue(stream.closed)
        self.assertTrue(coordinator.retirement_snapshot()[0]["retirement_ready"])
        self.assertEqual(adapter.stats()["requests_completed"], 1)
        self.assertEqual(adapter.stats()["active_requests"], 0)

    def test_explicit_stream_close_releases_lease_and_counts_cancellation(self):
        coordinator = Coordinator("base", {"token": "base"})
        adapter = GenerationExecutorAdapter(
            coordinator,
            lambda generation: iter((generation.version_id, generation.payload["token"], "more")),
        )
        stream = adapter.run()
        self.assertEqual(next(stream), "base")
        publish(coordinator, "target", {"token": "target"})
        self.assertEqual(coordinator.retirement_snapshot()[0]["active_leases"], 1)
        stream.close()
        self.assertTrue(coordinator.retirement_snapshot()[0]["retirement_ready"])
        stats = adapter.stats()
        self.assertEqual(stats["requests_cancelled"], 1)
        self.assertEqual(stats["requests_completed"], 0)
        self.assertEqual(stats["active_requests"], 0)

    def test_future_is_resolved_before_generation_lease_is_released(self):
        coordinator = Coordinator("base", {"weights": "base"})
        future = Future()
        entered = threading.Event()
        results = []
        errors = []

        def execute(generation):
            entered.set()
            return future

        adapter = GenerationExecutorAdapter(coordinator, execute)

        def request():
            try:
                results.append(adapter.run())
            except BaseException as exc:
                errors.append(f"{type(exc).__name__}: {exc}")

        thread = threading.Thread(target=request)
        thread.start()
        self.assertTrue(entered.wait(5))
        publish(coordinator, "target", {"weights": "target"})
        self.assertEqual(coordinator.retirement_snapshot()[0]["active_leases"], 1)
        future.set_result(("completed-on", "base"))
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(results, [("completed-on", "base")])
        self.assertTrue(coordinator.retirement_snapshot()[0]["retirement_ready"])
        self.assertEqual(adapter.stats()["requests_completed"], 1)
        self.assertEqual(adapter.stats()["active_requests"], 0)

    def test_iterator_exception_releases_lease_and_is_counted(self):
        coordinator = Coordinator("base", {"token": "base"})
        def broken(generation):
            yield generation.payload["token"]
            raise RuntimeError("injected stream failure")
        adapter = GenerationExecutorAdapter(coordinator, broken)
        stream = adapter.run()
        self.assertEqual(next(stream), "base")
        publish(coordinator, "target", {"token": "target"})
        self.assertEqual(coordinator.retirement_snapshot()[0]["active_leases"], 1)
        with self.assertRaisesRegex(RuntimeError, "injected stream failure"):
            next(stream)
        self.assertTrue(stream.closed)
        self.assertTrue(coordinator.retirement_snapshot()[0]["retirement_ready"])
        self.assertEqual(adapter.stats()["requests_failed"], 1)
        self.assertEqual(adapter.stats()["active_requests"], 0)

    def test_executor_exception_releases_lease_and_is_counted(self):
        coordinator = Coordinator("base", {"weights": "base"})
        def fail(_generation):
            raise ValueError("injected executor exception")
        adapter = GenerationExecutorAdapter(coordinator, fail)
        with self.assertRaisesRegex(ValueError, "injected executor exception"):
            adapter.run()
        publish(coordinator, "target", {"weights": "target"})
        self.assertTrue(coordinator.retirement_snapshot()[0]["retirement_ready"])
        stats = adapter.stats()
        self.assertEqual(stats["requests_failed"], 1)
        self.assertEqual(stats["active_requests"], 0)

    def test_unawaited_coroutine_is_rejected_and_closed_without_leaking_lease(self):
        coordinator = Coordinator("base", {"weights": "base"})
        async def async_executor(_generation):
            return "not-awaited"
        adapter = GenerationExecutorAdapter(coordinator, async_executor)
        with self.assertRaises(ExecutorAdapterError):
            adapter.run()
        publish(coordinator, "target", {"weights": "target"})
        self.assertTrue(coordinator.retirement_snapshot()[0]["retirement_ready"])
        self.assertEqual(adapter.stats()["requests_failed"], 1)
        self.assertEqual(adapter.stats()["active_requests"], 0)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()

    suite = unittest.TestSuite()
    for cls in (D09Tests, D10Tests, D11Tests, D12Tests, D14Tests, ExecutorAdapterTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))

    def flatten(node):
        for item in node:
            if isinstance(item, unittest.TestSuite):
                yield from flatten(item)
            else:
                yield item

    tests = list(flatten(suite))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    failed_ids = {test.id() for test, _ in result.failures + result.errors}
    report = {
        "stage": "W16.10-D_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "stdlib_only": True,
            "isolated_experiment": True,
            "production_runtime_modified": False,
            "w16_5_to_w16_9_integrated": False,
            "real_torch_executor_tested": False,
            "serving_inference_atomicity_claimed": False,
            "published_payloads_must_be_immutable": True,
            "reader_file_cursor_concurrency_tested": False,
            "sync_inference_lease_scope_tested": True,
            "streaming_lease_scope_tested": True,
            "future_completion_lease_scope_tested": True,
            "durable_exactly_once_across_restart": False,
        },
        "tests": {
            test.id(): {"status": "FAIL" if test.id() in failed_ids else "PASS"}
            for test in tests
        },
        "test_count": result.testsRun,
        "failure_count": len(result.failures),
        "error_count": len(result.errors),
        "overall_status": (
            "PASS_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE"
            if result.wasSuccessful()
            else "FAIL_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE"
        ),
        "exit_code": 0 if result.wasSuccessful() else 1,
    }

    args.report_dir.mkdir(parents=True, exist_ok=True)
    path = args.report_dir / (
        "w16_10_executor_generation_lease_adapter_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + ".json"
    )
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report: {path}")
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(run())
