# W16.10-D — D12/D14 retirement cleanup and idempotent commit prototype

**Status:** IMPLEMENTED IN ISOLATED STDLIB PROTOTYPE / USER RUN REQUIRED / NOT PRODUCTION INTEGRATED  
**Branch:** rfs2/w16-10-d-fault-hardening

## 1. Purpose

This increment extends the D09/D10/D11 transaction coordinator prototype with:
- D12: lease-aware retirement of a previously active generation, post-commit cleanup warning, retained cleanup record, and explicit cleanup retry;
- D14: process-local idempotent commit replay and transaction-ID collision rejection, including mandatory content fingerprint when the caller supplies an ID.

It does not change the previously tested base coordinator module. The extension is implemented in w16_10_d12_d14_retirement_idempotency.py as CoordinatorD12D14.

## 2. D12 semantics implemented

A generation can carry an optional retirement callback when it is published. On a new commit:

1. Under the coordinator lock, the complete Target generation is published with a single pointer replacement.
2. The old generation is moved to the retired registry, preserving its cleanup callback.
3. Commit count increments once and transaction state becomes COMMITTED.
4. The coordinator lock is released.
5. Old-generation cleanup is attempted only if its generation lease count is zero.

If cleanup fails:
- active Target remains active;
- commit count remains unchanged;
- the old generation and cleanup callback remain tracked;
- the error and attempt count appear in retirement_snapshot();
- the initial CommitOutcome reports cleanup_pending=true and a warning;
- retry_pending_cleanup() can retry the cleanup without repeating commit.

If old-generation leases remain, cleanup is deferred. After leases close, the caller invokes retry_pending_cleanup(). The queue is retained until cleanup succeeds or the generation has no external cleanup callback and has no remaining leases.

Cleanup callbacks run outside the publication lock. The active pointer is never moved back due to a post-commit cleanup exception.

## 3. D14 semantics implemented

begin() accepts an optional caller-supplied transaction_id. A caller-supplied transaction ID requires a non-empty request_fingerprint; the fingerprint binds expected Base generation, Target version, and the content/manifest digest supplied by the caller.

The stored fingerprint binds:
- expected Base generation ID;
- Target version ID;
- caller-provided content/request fingerprint (mandatory with an explicit transaction ID; should include manifest/archive digest and other material request inputs).

Rules:
- Same transaction ID + same fingerprint: return the existing transaction ID.
- Same transaction ID + different Base, Target, or request fingerprint: raise TransactionIdCollision.
- First successful commit stores one immutable CommitOutcome.
- Repeated commit(transaction_id) returns the same stored result and does not publish again or increment commit count.
- Concurrent duplicate commit callers wait for the first commit's initial post-commit cleanup attempt and receive the same stored result.

Durability boundary: transaction registry and idempotency records are process-local. This does not claim exactly-once semantics across process restart/crash. A persisted transaction journal is required for that.

## 4. Tests

The combined probe reruns the prior D09/D10/D11 suite and adds D12/D14 tests.

D12:
- cleanup failure immediately after publication leaves Target active and returns cleanup warning; retry succeeds without a second commit;
- old generation cleanup waits until its lease is released, then retry succeeds;
- generation with no external cleanup callback is removed when no lease remains.

D14:
- duplicate commit returns the same stored object/result and commit count remains 1;
- concurrent duplicate commit callers receive one stored result and publish once;
- same transaction ID with different request fingerprint is rejected;
- same transaction ID with different Target or expected Base generation is rejected.

Expected combined total: 19 test methods (D09 3 + D10 3 + D11 5 + D12 3 + D14 5).

## 5. Run

Use:

experiments/w16_10_runtime_hardening/RUN_W16_10_D_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE.bat

The BAT downloads commit-pinned copies of:
- D09/D10/D11 base coordinator and tests;
- D12/D14 extension;
- combined test/report runner.

The JSON report is written under:

experiments/w16_10_runtime_hardening/reports/

Expected prototype status:

PASS_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE

## 6. Scope limits

- Standard-library CPU prototype only; no CUDA, production .rfsrf Reader/Writer, PyTorch executor, or live inference path.
- No W16.5–W16.9 integration or production-source modification.
- Generation payload/tensor immutability is still a caller contract; no deep-freeze or copy-on-write enforcement exists.
- D11 Reader concurrency remains untested; file cursor/LRU/stats need a separate lock or per-transaction Reader.
- D12 retirement queue is in-memory and retry is explicit; no background janitor or durable retry journal.
- D14 is process-local; no cross-restart exactly-once claim.
- This does not establish serving-level atomic inference visibility.

Even after a prototype PASS, production acceptance requires a reviewed adapter that makes the Executor consume an immutable GenerationLease for the full inference request, plus GPU/on-disk and parity/concurrency tests. D09–D14 remain unaccepted for production until then.


## User Windows run result — D09/D10/D11/D12/D14: PASS

User JSON timestamp: 2026-12-18T07:53:49.072075+00:00. Result: `PASS_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE`; 19 tests, 0 failures, 0 errors, exit code 0.

- **D09:** abort drains active worker leases before staging release; cancel checkpoints preserve Base; cleanup failure fails closed and retains staging reference.
- **D10:** cancel/commit arbitration passes cancel-wins, commit-wins and barrier-driven contention.
- **D11:** one of two same-Base switch requests wins CAS; generation lease pins old version through publication; reader lease remains on one generation; stale request can rebase; concurrent lease close is idempotent.
- **D12:** post-commit cleanup failure leaves Target active and records retryable cleanup state; cleanup waits for old-generation lease release; explicit retry succeeds without a second commit.
- **D14:** duplicate commit returns one stored result (including concurrent duplicate callers); commit count stays one; transaction-ID reuse with missing fingerprint, changed fingerprint, changed Target or changed Base is rejected.

The report explicitly scopes this to an isolated standard-library CPU prototype: no production source changes, no W16.5–W16.9 integration, no CUDA/archive/inference path, no serving atomicity claim, no concurrent Reader file-cursor/cache test, and no durable exactly-once across process restart. Published payloads remain caller-required to be immutable.

**Prototype matrix status:** D09/D10/D11/D12/D14 are now USER-WINDOWS-PASS at prototype level. Production acceptance remains open pending a reviewed Executor adapter that pins one immutable generation lease for the entire inference request, plus actual runtime/Reader concurrency and GPU/on-disk parity tests.


## User Windows run result — D09/D10/D11/D12/D14: PASS

User report timestamp: 2026-12-18T07:53:49.072075+00:00. Overall status: \`PASS_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE\`; **19 tests, zero failures, zero errors, exit code 0** on the target Windows/Python 3.11.9 environment.

- **D09:** abort drains active worker leases before staging release; cancellation checkpoints preserve Base; cleanup failure fails closed and retains staging reference.
- **D10:** cancel/commit arbitration passes cancel-wins, commit-wins and barrier contention.
- **D11:** exactly one of two same-Base switch requests commits; old generation stays pinned while leased; a reader lease observes one stable generation across publication; stale request can rebase; concurrent lease close is idempotent.
- **D12:** post-commit cleanup failure keeps Target active and records retryable cleanup state; cleanup waits for old-generation lease release; retry succeeds without a second commit.
- **D14:** duplicate commit (including concurrent callers) returns the one stored outcome; commit count remains one; explicit transaction IDs require a fingerprint; reuse with a changed fingerprint, Target or Base is rejected.

Scope is explicitly standard-library CPU prototype only. Production source was not modified; W16.5–W16.9 are not integrated; no CUDA/archive/real inference path or serving-level atomicity was tested; concurrent Reader file-cursor/cache access was not tested; idempotency is process-local and not durable across restart. Published generation payloads remain caller-required to be immutable.

**Status:** D09/D10/D11/D12/D14 are USER-WINDOWS-PASS at isolated prototype level. Production acceptance remains OPEN pending an Executor integration that pins one immutable generation for the full inference request, plus real Runtime/Reader concurrency, GPU/on-disk and inference-parity validation.
