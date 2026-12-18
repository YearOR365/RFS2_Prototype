"""Concurrency and lifecycle probes for serving-generation isolation."""
import threading
import unittest
from w16_10_serving_generation_isolation import (
    BuildCancelled, CacheAlias, ServingArtifact, ServingError,
    ServingGenerationRuntime, StaleBase, VerificationFailed,
)


def artifact(version, model=None, executor=None, disposed=None, cache_factory=None):
    return ServingArtifact(
        version=version,
        model=model if model is not None else object(),
        executor=executor if executor is not None else object(),
        kv_cache_factory=cache_factory or dict,
        fingerprint="sha256:" + version,
        dispose_model=(lambda value: disposed.append(value)) if disposed is not None else None,
    )


def publish(runtime, version, disposed=None, **kw):
    ticket = runtime.begin_build(version)
    return ticket.publish(artifact(version, disposed=disposed, **kw), lambda _: True)


class ServingIsolationTests(unittest.TestCase):
    def setUp(self):
        self.disposed = []
        self.runtime = ServingGenerationRuntime(artifact("base", disposed=self.disposed))

    def tearDown(self):
        self.runtime.close()

    def test_request_pins_old_generation_across_publish(self):
        old = self.runtime.acquire_request()
        new_id = publish(self.runtime, "target")
        self.assertEqual(new_id, 1)
        self.assertEqual(self.runtime.active_version, "target")
        self.assertEqual(self.disposed, [])
        self.assertEqual(old.artifact.version, "base")
        old.close()
        self.assertEqual(len(self.disposed), 1)
        self.assertEqual(self.runtime.snapshot()["generations"][0].generation_id, 1)

    def test_request_after_publish_gets_target(self):
        publish(self.runtime, "target")
        with self.runtime.acquire_request() as lease:
            self.assertEqual((lease.generation_id, lease.artifact.version), (1, "target"))

    def test_each_request_gets_distinct_cache(self):
        a = self.runtime.acquire_request()
        b = self.runtime.acquire_request()
        self.assertIsNot(a.kv_cache, b.kv_cache)
        a.close(); b.close()

    def test_cache_singleton_is_rejected(self):
        shared = {}
        rt = ServingGenerationRuntime(artifact("base", cache_factory=lambda: shared))
        first = rt.acquire_request()
        try:
            with self.assertRaises(CacheAlias):
                rt.acquire_request()
        finally:
            first.close(); rt.close()

    def test_cache_singleton_reuse_across_generations_is_rejected(self):
        class Cache:
            pass
        shared = Cache()
        rt = ServingGenerationRuntime(artifact("base", cache_factory=lambda: shared))
        first = rt.acquire_request(); first.close()
        publish(rt, "target", cache_factory=lambda: shared)
        with self.assertRaises(CacheAlias):
            rt.acquire_request()
        rt.close()

    def test_verifier_must_return_literal_true(self):
        disposed = []
        ticket = self.runtime.begin_build("target")
        candidate = artifact("target", disposed=disposed)
        with self.assertRaises(VerificationFailed):
            ticket.publish(candidate, lambda _: 1)
        self.assertEqual(self.runtime.active_version, "base")
        self.assertEqual(len(disposed), 1)

    def test_verifier_exception_keeps_base(self):
        ticket = self.runtime.begin_build("target")
        with self.assertRaisesRegex(ValueError, "verify"):
            ticket.publish(artifact("target"), lambda _: (_ for _ in ()).throw(ValueError("verify")))
        self.assertEqual(self.runtime.active_version, "base")

    def test_builder_pin_protects_base_while_another_target_publishes(self):
        first = self.runtime.begin_build("target-a")
        second = self.runtime.begin_build("target-b")
        first.publish(artifact("target-a"), lambda _: True)
        self.assertEqual(self.disposed, [])
        with self.assertRaises(StaleBase):
            second.publish(artifact("target-b"), lambda _: True)
        self.assertEqual(len(self.disposed), 1)

    def test_two_publishers_cas_only_one_wins(self):
        a = self.runtime.begin_build("a"); b = self.runtime.begin_build("b")
        successes, failures = [], []
        barrier = threading.Barrier(2)
        def run(ticket, name):
            barrier.wait()
            try: successes.append(ticket.publish(artifact(name), lambda _: True))
            except StaleBase: failures.append(name)
        t1 = threading.Thread(target=run, args=(a, "a"))
        t2 = threading.Thread(target=run, args=(b, "b"))
        t1.start(); t2.start(); t1.join(3); t2.join(3)
        self.assertFalse(t1.is_alive() or t2.is_alive())
        self.assertEqual(len(successes), 1)
        self.assertEqual(len(failures), 1)

    def test_target_cannot_reuse_base_model(self):
        base = self.runtime.acquire_request()
        ticket = self.runtime.begin_build("target")
        disposed = []
        candidate = artifact("target", model=base.artifact.model, disposed=disposed)
        with self.assertRaisesRegex(ServingError, "private model"):
            ticket.publish(candidate, lambda _: True)
        self.assertEqual(disposed, [], "alias rejection must not dispose the live Base model")
        base.close()

    def test_target_cannot_reuse_base_executor(self):
        base = self.runtime.acquire_request()
        ticket = self.runtime.begin_build("target")
        disposed = []
        candidate = artifact("target", executor=base.artifact.executor, disposed=disposed)
        with self.assertRaisesRegex(ServingError, "private model"):
            ticket.publish(candidate, lambda _: True)
        self.assertEqual(disposed, [], "alias rejection must not dispose a live generation")
        base.close()

    def test_cancelled_build_rejects_late_candidate_and_cleans_it(self):
        disposed = []
        ticket = self.runtime.begin_build("target")
        ticket.cancel()
        with self.assertRaises(BuildCancelled):
            ticket.publish(artifact("target", disposed=disposed), lambda _: True)
        self.assertEqual(len(disposed), 1)
        self.assertEqual(self.runtime.active_version, "base")

    def test_stale_base_refuses_new_build(self):
        publish(self.runtime, "target")
        with self.assertRaises(StaleBase):
            self.runtime.begin_build("other", expected_generation_id=0)

    def test_retirement_cleanup_failure_is_retryable(self):
        calls, fail = [], [True]
        initial = self.runtime._records[0].artifact
        def cleanup(model):
            calls.append(model)
            if fail[0]:
                fail[0] = False
                raise OSError("injected cleanup")
        self.runtime._records[0].artifact = ServingArtifact(
            initial.version, initial.model, initial.executor, initial.kv_cache_factory,
            initial.fingerprint, dispose_model=cleanup)
        publish(self.runtime, "target")
        self.assertTrue(self.runtime.snapshot()["generations"][0].cleanup_pending)
        self.assertEqual(self.runtime.retry_retirement()["retired"], 1)
        self.assertEqual(len(calls), 2)

    def test_cache_cleanup_error_keeps_request_pin_until_retry(self):
        fail = [True]
        def bad_cleanup(_):
            if fail[0]:
                fail[0] = False
                raise OSError("cache close")
        initial = self.runtime._records[0].artifact
        self.runtime._records[0].artifact = ServingArtifact(
            initial.version, initial.model, initial.executor, initial.kv_cache_factory,
            initial.fingerprint, dispose_model=initial.dispose_model, dispose_cache=bad_cleanup)
        lease = self.runtime.acquire_request()
        publish(self.runtime, "target")
        with self.assertRaisesRegex(OSError, "cache close"):
            lease.close()
        self.assertFalse(lease.closed)
        self.assertEqual(self.runtime.snapshot()["generations"][0].request_leases, 1)
        self.assertEqual(self.disposed, [])
        lease.close()
        self.assertTrue(lease.closed)
        self.assertEqual(len(self.disposed), 1)
    def test_close_rejects_new_requests_and_defers_disposal_until_lease_close(self):
        disposed = []
        lease = self.runtime.acquire_request()
        initial = self.runtime._records[0].artifact
        self.runtime._records[0].artifact = ServingArtifact(
            initial.version, initial.model, initial.executor, initial.kv_cache_factory,
            initial.fingerprint, dispose_model=lambda m: disposed.append(m))
        self.runtime.close()
        self.assertEqual(disposed, [])
        with self.assertRaises(Exception):
            self.runtime.acquire_request()
        lease.close()
        self.assertEqual(len(disposed), 1)

    def test_build_pin_prevents_base_retirement_until_cancel(self):
        disposed = []
        initial = self.runtime._records[0].artifact
        self.runtime._records[0].artifact = ServingArtifact(
            initial.version, initial.model, initial.executor, initial.kv_cache_factory,
            initial.fingerprint, dispose_model=lambda m: disposed.append(m))
        ticket = self.runtime.begin_build("stale")
        publish(self.runtime, "winner")
        self.assertEqual(disposed, [])
        ticket.cancel()
        self.assertEqual(len(disposed), 1)

    def test_staging_cleanup_failure_is_retained_and_retryable(self):
        calls, fail = [], [True]
        def cleanup(model):
            calls.append(model)
            if fail[0]:
                fail[0] = False
                raise OSError("stage cleanup")
        ticket = self.runtime.begin_build("target")
        candidate = ServingArtifact("wrong", object(), object(), dict, "x", dispose_staging=cleanup)
        with self.assertRaises(ValueError):
            ticket.publish(candidate, lambda _: True)
        self.assertEqual(self.runtime.snapshot()["staging_cleanup_pending"], 1)
        self.assertEqual(self.runtime.retry_staging_cleanup()["cleaned"], 1)
        self.assertEqual(len(calls), 2)

    def test_concurrent_readers_never_mix_generation_payload(self):
        failures, stop = [], threading.Event()
        published = []
        def reader():
            try:
                for _ in range(60):
                    with self.runtime.acquire_request() as lease:
                        version = lease.artifact.version
                        pair = (lease.artifact.fingerprint, version)
                        if pair != ("sha256:" + version, version):
                            failures.append(pair)
            except Exception as exc:
                failures.append(str(exc))
        threads = [threading.Thread(target=reader) for _ in range(6)]
        for t in threads: t.start()
        for i in range(8):
            publish(self.runtime, "v" + str(i))
            published.append(self.runtime.active_version)
        for t in threads: t.join(5)
        self.assertTrue(all(not t.is_alive() for t in threads))
        self.assertEqual(failures, [])
        self.assertEqual(published[-1], self.runtime.active_version)

    def test_cancel_does_not_release_base_until_builder_worker_drains(self):
        ticket = self.runtime.begin_build("target")
        entered, release = threading.Event(), threading.Event()
        errors = []
        def worker():
            try:
                with ticket.work() as base:
                    self.assertEqual(base.version, "base")
                    entered.set()
                    self.assertTrue(release.wait(5))
                    with self.assertRaises(BuildCancelled):
                        ticket.checkpoint()
            except BaseException as exc:
                errors.append(exc)
        thread = threading.Thread(target=worker)
        thread.start()
        self.assertTrue(entered.wait(5))
        publish(self.runtime, "winner")
        ticket.cancel()
        self.assertEqual(self.disposed, [])
        release.set()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(self.disposed), 1)
        with self.assertRaises(BuildCancelled):
            ticket.publish(artifact("target"), lambda _: True)

    def test_runtime_close_drains_builder_worker_before_base_disposal(self):
        ticket = self.runtime.begin_build("target")
        entered, release = threading.Event(), threading.Event()
        thread = threading.Thread(target=lambda: self._hold_build_worker(ticket, entered, release))
        thread.start()
        self.assertTrue(entered.wait(5))
        self.runtime.close()
        self.assertEqual(self.disposed, [])
        release.set()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(self.disposed), 1)

    @staticmethod
    def _hold_build_worker(ticket, entered, release):
        with ticket.work():
            entered.set()
            if not release.wait(5):
                raise AssertionError("builder drain timed out")

    def test_cancel_during_target_verification_retains_base_pin(self):
        ticket = self.runtime.begin_build("target")
        candidate = artifact("target")
        entered, release = threading.Event(), threading.Event()
        outcomes = []
        def verifier(_):
            entered.set()
            self.assertTrue(release.wait(5))
            return True
        def publisher():
            try:
                ticket.publish(candidate, verifier)
                outcomes.append("published")
            except BuildCancelled:
                outcomes.append("cancelled")
        thread = threading.Thread(target=publisher)
        thread.start()
        self.assertTrue(entered.wait(5))
        ticket.cancel()
        publish(self.runtime, "winner")
        self.assertEqual(self.disposed, [])
        release.set()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(outcomes, ["cancelled"])
        self.assertEqual(self.runtime.active_version, "winner")
        self.assertEqual(len(self.disposed), 1)

    def test_ticket_context_cancels_on_exception(self):
        with self.assertRaisesRegex(RuntimeError, "builder"):
            with self.runtime.begin_build("target"):
                raise RuntimeError("builder")
        self.assertEqual(self.runtime.snapshot()["active_builds"], 0)

    def test_generation_model_executor_are_private(self):
        old = self.runtime.acquire_request()
        publish(self.runtime, "target")
        new = self.runtime.acquire_request()
        self.assertIsNot(old.artifact.model, new.artifact.model)
        self.assertIsNot(old.artifact.executor, new.artifact.executor)
        old.close(); new.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
