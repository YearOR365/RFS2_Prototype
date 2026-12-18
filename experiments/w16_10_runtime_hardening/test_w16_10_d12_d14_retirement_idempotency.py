"""D12/D14 probes; also reruns all D09/D10/D11 coordinator prototype tests."""
import argparse
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

from test_w16_10_d_transaction_coordinator import D09Tests, D10Tests, D11Tests
from w16_10_d12_d14_retirement_idempotency import (
    CoordinatorD12D14,
    TransactionIdCollision,
)


class D12Tests(unittest.TestCase):
    def ready_tx(self, coordinator, target="target", expected=0, retire_cleanup=None,
                 txid=None, fingerprint=None):
        tx = coordinator.begin(
            target,
            expected=expected,
            transaction_id=txid,
            request_fingerprint=fingerprint,
        )
        coordinator.prepare(tx)
        coordinator.attach(
            tx,
            {"weights": target},
            cleanup=lambda _: None,
            retire_cleanup=retire_cleanup,
        )
        coordinator.ready(tx)
        return tx

    def test_cleanup_failure_after_commit_keeps_target_active_and_retry_succeeds(self):
        attempts = []
        def cleanup(payload):
            attempts.append(payload)
            if len(attempts) == 1:
                raise OSError("injected post-commit cleanup failure")

        c = CoordinatorD12D14("base", "base", initial_retire_cleanup=cleanup)
        tx = self.ready_tx(c, retire_cleanup=lambda _: None)
        result = c.commit(tx)

        self.assertTrue(result.cleanup_pending)
        self.assertIn("injected post-commit cleanup failure", result.cleanup_warning)
        self.assertEqual(c.active.version_id, "target")
        self.assertEqual(c.commit_count, 1)
        self.assertEqual(
            c.retirement_snapshot(),
            [{
                "generation_id": 0,
                "version_id": "base",
                "active_leases": 0,
                "retirement_ready": True,
                "cleanup_attempts": 1,
                "cleanup_error": "OSError: injected post-commit cleanup failure",
                "cleanup_in_progress": False,
                "cleanup_pending": True,
            }],
        )

        retry = c.retry_pending_cleanup()
        self.assertEqual(retry[0]["status"], "cleaned")
        self.assertEqual(attempts, ["base", "base"])
        self.assertEqual(c.retirement_snapshot(), [])
        self.assertEqual(c.active.version_id, "target")
        self.assertEqual(c.commit_count, 1)

        # The idempotent commit response is immutable: cleanup retry does not
        # cause another commit or change the result returned for the original call.
        self.assertIs(c.commit(tx), result)
        self.assertEqual(c.commit_count, 1)
        self.assertEqual(c.retry_pending_cleanup(), [])

    def test_cleanup_waits_for_old_generation_lease_then_retires(self):
        cleaned = []
        c = CoordinatorD12D14("base", "base", initial_retire_cleanup=cleaned.append)
        lease = c.acquire_active_generation()
        self.assertEqual(lease.generation.version_id, "base")

        tx = self.ready_tx(c, retire_cleanup=cleaned.append)
        result = c.commit(tx)
        self.assertTrue(result.cleanup_pending)
        self.assertIn("active_leases=1", result.cleanup_warning)
        self.assertEqual(cleaned, [])
        self.assertEqual(c.active.version_id, "target")
        self.assertEqual(c.retirement_snapshot()[0]["active_leases"], 1)

        lease.close()
        pending = c.retry_pending_cleanup()
        self.assertEqual(pending[0]["status"], "cleaned")
        self.assertEqual(cleaned, ["base"])
        self.assertEqual(c.retirement_snapshot(), [])
        self.assertEqual(c.active.version_id, "target")
        self.assertEqual(c.commit_count, 1)

    def test_retirement_without_external_cleanup_is_removed(self):
        c = CoordinatorD12D14("base", "base")
        tx = self.ready_tx(c, retire_cleanup=None)
        result = c.commit(tx)
        self.assertFalse(result.cleanup_pending)
        self.assertIsNone(result.cleanup_warning)
        self.assertEqual(c.retirement_snapshot(), [])
        self.assertEqual(c.commit_count, 1)


class D14Tests(unittest.TestCase):
    def test_duplicate_commit_returns_original_result_without_second_publish(self):
        c = CoordinatorD12D14("base", "base")
        txid = "client-request-0001"
        tx = c.begin(
            "target",
            expected=0,
            transaction_id=txid,
            request_fingerprint="sha256:target-manifest-A",
        )
        self.assertEqual(
            c.begin(
                "target",
                expected=0,
                transaction_id=txid,
                request_fingerprint="sha256:target-manifest-A",
            ),
            tx,
        )
        c.prepare(tx)
        c.attach(tx, {"weights": "target"}, cleanup=lambda _: None)
        c.ready(tx)

        first = c.commit(tx)
        second = c.commit(tx)
        self.assertIs(first, second)
        self.assertEqual(first.generation_id, 1)
        self.assertEqual(first.commit_count, 1)
        self.assertFalse(first.cleanup_pending)
        self.assertEqual(c.active.version_id, "target")
        self.assertEqual(c.commit_count, 1)

    def test_concurrent_duplicate_commit_returns_one_stored_result(self):
        c = CoordinatorD12D14("base", "base")
        tx = c.begin(
            "target",
            expected=0,
            transaction_id="concurrent-duplicate-commit",
            request_fingerprint="sha256:target",
        )
        c.prepare(tx)
        c.attach(tx, {"weights": "target"}, cleanup=lambda _: None)
        c.ready(tx)

        gate = __import__("threading").Barrier(3)
        results = []
        errors = []
        def contender():
            gate.wait(5)
            try:
                results.append(c.commit(tx))
            except BaseException as exc:
                errors.append(f"{type(exc).__name__}: {exc}")

        a = __import__("threading").Thread(target=contender)
        b = __import__("threading").Thread(target=contender)
        a.start()
        b.start()
        gate.wait(5)
        a.join(5)
        b.join(5)
        self.assertFalse(a.is_alive())
        self.assertFalse(b.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertIs(results[0], results[1])
        self.assertEqual(c.commit_count, 1)
        self.assertEqual(c.active.generation_id, 1)

    def test_explicit_transaction_id_requires_request_fingerprint(self):
        c = CoordinatorD12D14("base", "base")
        with self.assertRaises(ValueError):
            c.begin("target", expected=0, transaction_id="missing-fingerprint")
        self.assertEqual(c.active.version_id, "base")
        self.assertEqual(c.commit_count, 0)

    def test_same_transaction_id_with_different_request_fingerprint_is_rejected(self):
        c = CoordinatorD12D14("base", "base")
        txid = "client-request-collision"
        c.begin(
            "target",
            expected=0,
            transaction_id=txid,
            request_fingerprint="sha256:target-A",
        )
        with self.assertRaises(TransactionIdCollision):
            c.begin(
                "target",
                expected=0,
                transaction_id=txid,
                request_fingerprint="sha256:target-B",
            )
        self.assertEqual(c.active.version_id, "base")
        self.assertEqual(c.commit_count, 0)

    def test_same_transaction_id_with_different_target_or_base_is_rejected(self):
        c = CoordinatorD12D14("base", "base")
        txid = "client-request-target-base-collision"
        c.begin(
            "target-A",
            expected=0,
            transaction_id=txid,
            request_fingerprint="same-payload-token",
        )
        with self.assertRaises(TransactionIdCollision):
            c.begin(
                "target-B",
                expected=0,
                transaction_id=txid,
                request_fingerprint="same-payload-token",
            )
        with self.assertRaises(TransactionIdCollision):
            c.begin(
                "target-A",
                expected=1,
                transaction_id=txid,
                request_fingerprint="same-payload-token",
            )
        self.assertEqual(c.active.version_id, "base")
        self.assertEqual(c.commit_count, 0)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()

    suite = unittest.TestSuite()
    for cls in (D09Tests, D10Tests, D11Tests, D12Tests, D14Tests):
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
        "stage": "W16.10-D_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "stdlib_only": True,
            "isolated_experiment": True,
            "production_runtime_modified": False,
            "w16_5_to_w16_9_integrated": False,
            "serving_inference_atomicity_claimed": False,
            "published_payloads_must_be_immutable": True,
            "reader_file_cursor_concurrency_tested": False,
            "d12_cleanup_retry_prototype": True,
            "d14_process_local_idempotency_only": True,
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
            "PASS_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE"
            if result.wasSuccessful()
            else "FAIL_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE"
        ),
        "exit_code": 0 if result.wasSuccessful() else 1,
    }

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / (
        "w16_10_d09_d10_d11_d12_d14_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + ".json"
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report: {report_path}")
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(run())
