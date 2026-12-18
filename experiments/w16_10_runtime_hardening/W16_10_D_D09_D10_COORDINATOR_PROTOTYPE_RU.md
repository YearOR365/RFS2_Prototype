# W16.10-D — D09/D10 isolated transaction coordinator prototype

**Status:** PROTOTYPE IMPLEMENTED / HOST CPU TESTS PASS / USER WINDOWS PROTOTYPE PASS / NOT INTEGRATED  
**Branch:** \`rfs2/w16-10-d-fault-hardening\`  
**Production scope:** no W16.5–W16.9 production source was changed.

## 1. Why this is isolated

The repository branch contains the W16.10-D audit, plans, and experiment harnesses, but the runtime package files under \`rfs2/\` are not present in this branch tree. The user's local W16.5–W16.9 runtime sources are evidenced by source hashes in previous reports, but are not available here as tracked files to patch and review.

Therefore this increment adds a standalone standard-library prototype under \`experiments/w16_10_runtime_hardening/\`. It is an executable design probe for cancellation and commit arbitration, **not a production runtime integration** and not proof of serving/inference atomicity.

## 2. Prototype files

- \`w16_10_d_transaction_coordinator_prototype.py\` — process-local coordinator, generation pointer, transaction state, cancellation checkpoints, work leases, abort/drain, staging cleanup, and atomic pointer publication.
- \`test_w16_10_d_transaction_coordinator.py\` — deterministic CPU tests and JSON report writer.
- \`RUN_W16_10_D_D09_D10_COORDINATOR_PROTOTYPE.bat\` — Windows runner using the project's W16 Python interpreter and commit-pinned downloads.

The prototype uses only Python standard-library modules; it does not import PyTorch, CUDA, NumPy, or production RFS2 modules.

## 3. D09 behavior represented

- Cancellation is accepted only before commit; after a committed state it is reported as too late.
- Checkpoints are available after Target decode, Delta apply, and integrity verification before commit.
- A work lease counts operations that may still touch private staging. Cancellation blocks new leases.
- Abort first prevents publication, then waits for in-flight work leases to drain, then calls the staging cleanup function.
- If staging cleanup fails, the transaction enters \`FAILED\`, retains its staging reference for diagnosis, and does not publish Target.
- Tested invariants: Base generation remains the exact same published object; commit count stays zero; no worker remains active; staging is released exactly once on successful abort.

## 4. D10 behavior represented

\`cancel()\` and \`commit()\` use the same coordinator condition lock. The first operation to acquire the lock and commit its state transition wins:

- Cancel wins: the transaction becomes \`CANCEL_REQUESTED\`; commit raises \`SwitchCancelled\`; abort cleans staging; Base remains active and commit count stays zero.
- Commit wins: a single generation pointer is replaced; commit count increments once; later cancellation returns \`TOO_LATE\`.

A barrier-driven contention test releases cancellation and commit contenders together, without sleep-based race timing. Either winner is permitted, but the result must be internally consistent and exactly one terminal outcome must occur.

## 5. Host test evidence

The isolated probe was run in the authoring environment with Python **3.13.5**:

- Python compilation: PASS.
- D09 cancellation at all three checkpoints: PASS.
- D09 worker drain before staging release: PASS.
- D09 cleanup failure fails closed and retains staging reference: PASS.
- D10 cancel-wins ordering: PASS.
- D10 commit-wins ordering: PASS.
- D10 barrier contention: PASS over 16 independent coordinator instances.

Result: \`PASS_D09_D10_COORDINATOR_PROTOTYPE\`, 6/6 test methods, zero failures/errors, exit code 0.

This was initial authoring-host prototype evidence. The user subsequently ran the BAT in the target Windows/Python 3.11.9 environment; the successful run is recorded below. This remains prototype-only evidence, not production runtime integration.

## 6. Explicit limitations

This prototype does not yet provide:

- integration with W16.5–W16.9 parameter apply / GPU kernels / Reader;
- immutable tensor storage enforcement or copy-on-write staging;
- model executor generation leases, inference snapshot pinning, or safe retirement after readers finish;
- process-persistent transaction journal or exactly-once semantics across restart;
- concurrent Reader seek/read/cache synchronization;
- D11 concurrent switch policy, D12 post-commit retirement queue, or D14 duplicate-commit policy;
- validation that the real executor reads one generation consistently instead of mutable PyTorch parameters individually.

In particular, an atomic pointer update in this standalone object does **not** make an existing mutable PyTorch module generation-atomic. Production integration requires the executor to pin a generation lease for each inference request and consume only that immutable generation view.

D09 and D10 must remain **NOT ACCEPTED for production** until the prototype has passed the user's Windows run and the design has been integrated into a reviewed serving/runtime boundary with additional GPU/on-disk/parity tests.

## 7. Run on the Windows development machine

Run:

\`experiments/w16_10_runtime_hardening/RUN_W16_10_D_D09_D10_COORDINATOR_PROTOTYPE.bat\`

Expected report folder:

\`experiments/w16_10_runtime_hardening/reports/\`

Expected prototype status:

\`PASS_D09_D10_COORDINATOR_PROTOTYPE\`

A prototype PASS is not a full W16.10-D acceptance and does not mark serving-runtime D09/D10 complete.

## 8. Source and scope integrity

- No production W16.5–W16.9 file was modified.
- No user checkpoint or archive was opened or modified.
- No CUDA device was required.
- \`main\` was not changed.
- This increment is confined to the W16.10-D experiment branch.


## User Windows run result — 2026-12-18 07:38 UTC

**USER RUN COMPLETE — D09/D10 isolated coordinator prototype: PASS.** JSON timestamp: \`2026-12-18T07:38:32.098588+00:00\`; test_count 6, failure_count 0, error_count 0, exit_code 0.

Environment: user's Windows development environment with Python 3.11.9 (the BAT uses the pinned W16 venv interpreter). All six methods passed:
- D09 abort waits for active worker lease before staging cleanup;
- D09 cancellation at decode/apply/integrity checkpoints preserves the Base generation and releases staging;
- D09 cleanup failure fails closed and retains the staging reference;
- D10 barrier contention remains linearizable;
- D10 cancel-wins ordering;
- D10 commit-wins ordering.

Scope reported by the harness: stdlib-only, isolated experiment; production runtime unchanged; no W16.5–W16.9 integration; no serving inference atomicity claim. This closes **prototype compatibility validation only**. Production D09/D10 remain NOT ACCEPTED pending a real executor/generation boundary and reviewed integration.


## User Windows validation — PASS

User report timestamp: 2026-12-18T07:38:32.098588+00:00. Result: PASS_D09_D10_COORDINATOR_PROTOTYPE; 6 tests, zero failures, zero errors, exit code 0.

The report confirms stdlib-only isolated execution, no production source changes, no W16.5–W16.9 integration, and no serving inference atomicity claim. This resolves the Windows/Python 3.11.9 compatibility prerequisite for the isolated D09/D10 prototype only.
