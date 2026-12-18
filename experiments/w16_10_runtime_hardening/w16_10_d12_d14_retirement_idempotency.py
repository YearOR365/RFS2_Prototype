"""D12/D14 extension for the isolated W16.10-D coordinator prototype.

This module layers post-commit retirement and process-local idempotency over the
D09/D10/D11 coordinator. It is experimental and is not production integrated.
"""
from dataclasses import dataclass
from typing import Any, Callable, Optional
from uuid import uuid4

from w16_10_d_transaction_coordinator_prototype import (
    Coordinator,
    _Tx,
    State,
    TxError,
    SwitchCancelled,
    StaleGeneration,
)


class TransactionIdCollision(TxError):
    """An idempotency key was reused for a different request fingerprint."""


@dataclass(frozen=True)
class CommitOutcome:
    transaction_id: str
    generation_id: int
    version_id: str
    commit_count: int
    cleanup_pending: bool
    cleanup_warning: Optional[str] = None


class CoordinatorD12D14(Coordinator):
    """Coordinator prototype with lease-aware retirement and idempotent commit.

    request_fingerprint must bind all request inputs that identify the requested
    Target representation (for example, Base generation + target version + target
    archive/manifest digest). The default fingerprint covers expected generation
    and version only; callers with content-addressable payloads should pass a digest.
    """

    def __init__(
        self,
        version: str,
        payload: Any = None,
        initial_retire_cleanup: Optional[Callable[[Any], None]] = None,
    ):
        super().__init__(version, payload)
        self._generation_cleanup: dict[int, Optional[Callable[[Any], None]]] = {
            0: initial_retire_cleanup
        }
        self._tx_retire_cleanup: dict[str, Optional[Callable[[Any], None]]] = {}
        self._request_fingerprints: dict[str, str] = {}
        self._commit_outcomes: dict[str, CommitOutcome] = {}
        self._commit_in_progress: set[str] = set()
        self._retirement_attempts: dict[int, int] = {}
        self._retirement_errors: dict[int, str] = {}
        self._retirement_in_progress: set[int] = set()

    def begin(
        self,
        target: str,
        expected: Optional[int] = None,
        transaction_id: Optional[str] = None,
        request_fingerprint: Optional[str] = None,
    ) -> str:
        if not target:
            raise ValueError("target version is required")
        with self._cv:
            expected_id = self._active.generation_id if expected is None else expected
            txid = f"rfs2-tx-{uuid4().hex}" if transaction_id is None else transaction_id
            if not isinstance(txid, str) or not txid.strip():
                raise ValueError("transaction_id must be a non-empty string")
            if transaction_id is not None and request_fingerprint is None:
                raise ValueError("explicit transaction_id requires a content/request fingerprint")
            if request_fingerprint is not None and (
                not isinstance(request_fingerprint, str) or not request_fingerprint.strip()
            ):
                raise ValueError("request_fingerprint must be a non-empty string when supplied")
            fingerprint = f"generation={expected_id};target={target};request={request_fingerprint or ''}"
            if txid in self._tx:
                previous = self._request_fingerprints[txid]
                if previous != fingerprint:
                    raise TransactionIdCollision(
                        f"transaction id {txid!r} already belongs to a different request"
                    )
                existing = self._tx[txid]
                if existing.state in {State.CANCELLED, State.FAILED}:
                    raise TxError(f"transaction {txid!r} is terminal: {existing.state.value}")
                return txid
            self._tx[txid] = _Tx(txid, expected_id, target)
            self._request_fingerprints[txid] = fingerprint
            return txid

    def attach(
        self,
        txid: str,
        payload: Any,
        cleanup: Optional[Callable[[Any], None]] = None,
        retire_cleanup: Optional[Callable[[Any], None]] = None,
    ):
        super().attach(txid, payload, cleanup)
        with self._cv:
            self._tx_retire_cleanup[txid] = retire_cleanup

    def abort(self, txid: str, reason: str = "cancelled"):
        result = super().abort(txid, reason)
        with self._cv:
            self._tx_retire_cleanup.pop(txid, None)
        return result

    def commit(self, txid: str) -> CommitOutcome:
        # Duplicate callers for one transaction wait for the first commit's
        # post-publication cleanup attempt and then receive the exact same result.
        with self._cv:
            while txid in self._commit_in_progress:
                self._cv.wait()
            cached = self._commit_outcomes.get(txid)
            if cached is not None:
                return cached

            t = self._get(txid)
            if t.cancelled or t.state in {
                State.CANCEL_REQUESTED,
                State.ABORTING,
                State.CANCELLED,
            }:
                raise SwitchCancelled(txid, "commit_arbitration")
            if t.state != State.READY or t.workers:
                raise TxError("transaction is not commit-ready")
            if self._active.generation_id != t.expected:
                raise StaleGeneration(
                    f"expected={t.expected}, active={self._active.generation_id}"
                )

            old = self._active
            new_id = old.generation_id + 1
            new_payload = t.staging
            new_cleanup = self._tx_retire_cleanup.pop(txid, None)

            # The publication and cleanup ownership transfer are in the same
            # critical section, so a subsequent commit cannot retire this
            # generation before its cleanup callback is registered.
            self._active = type(old)(new_id, t.target, new_payload)
            self._retired[old.generation_id] = old
            self._generation_cleanup[new_id] = new_cleanup
            self._commits += 1
            commit_number = self._commits
            t.staging = None
            t.cleanup = None
            t.state = State.COMMITTED
            self._commit_in_progress.add(txid)

        # User/native cleanup never runs while holding the publication lock.
        try:
            retirement = self._try_retire(old.generation_id)
            outcome = CommitOutcome(
                transaction_id=txid,
                generation_id=new_id,
                version_id=t.target,
                commit_count=commit_number,
                cleanup_pending=retirement["pending"],
                cleanup_warning=retirement.get("warning"),
            )
        except Exception as exc:
            # Publication has already happened. Never raise a cleanup exception
            # as though the commit had failed; keep the generation tracked.
            warning = f"post-commit cleanup coordinator error: {type(exc).__name__}: {exc}"
            outcome = CommitOutcome(
                transaction_id=txid,
                generation_id=new_id,
                version_id=t.target,
                commit_count=commit_number,
                cleanup_pending=True,
                cleanup_warning=warning,
            )
            with self._cv:
                self._retirement_errors[old.generation_id] = warning
        finally:
            with self._cv:
                # outcome is assigned in both normal and exceptional cleanup paths
                if "outcome" in locals():
                    self._commit_outcomes[txid] = outcome
                self._commit_in_progress.discard(txid)
                self._cv.notify_all()

        return outcome

    def _try_retire(self, generation_id: int) -> dict[str, Any]:
        with self._cv:
            generation = self._retired.get(generation_id)
            if generation is None:
                return {"generation_id": generation_id, "pending": False, "status": "already_retired"}
            leases = self._lease_counts.get(generation_id, 0)
            if leases:
                return {
                    "generation_id": generation_id,
                    "pending": True,
                    "status": "waiting_for_leases",
                    "warning": f"retirement deferred: active_leases={leases}",
                }
            if generation_id in self._retirement_in_progress:
                return {
                    "generation_id": generation_id,
                    "pending": True,
                    "status": "cleanup_in_progress",
                    "warning": "retirement cleanup is already in progress",
                }
            cleanup = self._generation_cleanup.get(generation_id)
            if cleanup is None:
                self._retired.pop(generation_id, None)
                self._generation_cleanup.pop(generation_id, None)
                self._retirement_errors.pop(generation_id, None)
                self._retirement_attempts.pop(generation_id, None)
                return {"generation_id": generation_id, "pending": False, "status": "retired_no_external_cleanup"}
            self._retirement_in_progress.add(generation_id)

        try:
            cleanup(generation.payload)
        except Exception as exc:
            warning = f"{type(exc).__name__}: {exc}"
            with self._cv:
                self._retirement_in_progress.discard(generation_id)
                self._retirement_attempts[generation_id] = self._retirement_attempts.get(generation_id, 0) + 1
                self._retirement_errors[generation_id] = warning
                self._cv.notify_all()
            return {
                "generation_id": generation_id,
                "pending": True,
                "status": "cleanup_failed",
                "warning": warning,
            }

        with self._cv:
            self._retirement_in_progress.discard(generation_id)
            self._retired.pop(generation_id, None)
            self._generation_cleanup.pop(generation_id, None)
            self._retirement_errors.pop(generation_id, None)
            self._retirement_attempts.pop(generation_id, None)
            self._cv.notify_all()
        return {"generation_id": generation_id, "pending": False, "status": "cleaned"}

    def retry_pending_cleanup(self, generation_id: Optional[int] = None) -> list[dict[str, Any]]:
        with self._cv:
            ids = (
                [generation_id]
                if generation_id is not None
                else sorted(self._retired.keys())
            )
        return [self._try_retire(gid) for gid in ids]

    def retirement_snapshot(self):
        with self._cv:
            rows = []
            for gid, generation in sorted(self._retired.items()):
                leases = self._lease_counts.get(gid, 0)
                rows.append(
                    {
                        "generation_id": gid,
                        "version_id": generation.version_id,
                        "active_leases": leases,
                        "retirement_ready": leases == 0,
                        "cleanup_attempts": self._retirement_attempts.get(gid, 0),
                        "cleanup_error": self._retirement_errors.get(gid),
                        "cleanup_in_progress": gid in self._retirement_in_progress,
                        "cleanup_pending": True,
                    }
                )
            return rows

    def transaction_fingerprint(self, txid: str) -> str:
        with self._cv:
            self._get(txid)
            return self._request_fingerprints[txid]
