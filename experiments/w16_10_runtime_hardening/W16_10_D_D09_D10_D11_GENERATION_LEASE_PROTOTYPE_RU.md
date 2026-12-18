# W16.10-D — D09/D10/D11 generation lease prototype

**Status:** D09/D10 Windows prototype PASS; D11 prototype IMPLEMENTED / USER RUN REQUIRED; NOT INTEGRATED  
**Branch:** `rfs2/w16-10-d-fault-hardening`

## 1. User-run D09/D10 evidence

The user ran `RUN_W16_10_D_D09_D10_COORDINATOR_PROTOTYPE.bat` on 2026-12-18T07:38:32.098588+00:00:

- `PASS_D09_D10_COORDINATOR_PROTOTYPE`
- 6 tests, 0 failures, 0 errors, exit code 0.
- D09 cancel checkpoints, worker drain, staging cleanup and cleanup failure behavior passed.
- D10 cancel-wins, commit-wins and barrier race passed.
- The report explicitly confirms stdlib-only isolated scope; no production runtime modification, no W16.5–W16.9 integration, and no serving inference atomicity claim.

This is Windows/Python 3.11.9 compatibility evidence for the isolated prototype, not production acceptance.

## 2. D11 prototype delta

The coordinator prototype now adds:

- `acquire_active_generation()` returning a context-managed `GenerationLease`;
- lease accounting by generation ID;
- a retired-generation registry which keeps old generation handles reachable after publication;
- read-only retirement snapshots exposing active lease counts and whether an old generation is eligible for retirement;
- compare-and-swap behavior through `expected_generation_id`: two requests based on generation N cannot both publish; the second commit sees `StaleGeneration`.

The old generation is retained in the retired registry even after its active lease count becomes zero. D12, not this D11 slice, will own actual destruction, cleanup retry, warning reporting, and removal from the registry.

## 3. D11 tests added

The updated CPU probe adds five D11 cases:

1. Two simultaneous switch requests with the same expected Base generation: exactly one commits, the other is rejected as stale and its staging is aborted/cleaned.
2. A lease acquired on Base stays pinned after Target publication; it becomes retirement-ready only after lease release.
3. A reader thread sees the same Base generation before and after a concurrent Target publication while holding its lease.
4. A stale request can be explicitly rebuilt against the newly active generation and committed as the next generation.
5. Two threads closing the same lease cannot decrement the generation lease count twice.

The D09/D10 six tests remain in the same suite. Expected total is 11 methods. The updated Windows runner is:

`RUN_W16_10_D_D09_D10_D11_GENERATION_LEASE_PROTOTYPE.bat`

**D11 is not yet a PASS.** This new revision has not been executed in the user's Windows environment; the updated BAT must be run and its JSON report reviewed.

## 4. Important correctness contract

A lease pins a generation object, but the prototype cannot deep-freeze arbitrary payloads, PyTorch tensors, or storage. Published payloads are therefore caller-required to be immutable. The executor must access weights through the leased generation and must not consult mutable shared module Parameters midway through an inference request.

The prototype also does not test concurrent Reader file cursor / LRU / stats operations. D11 production integration must either serialize composite Reader operations or use an independent Reader per transaction. The current reader worker path alone does not establish concurrent Reader safety.

## 5. Scope and non-claims

- No W16.5–W16.9 source module was modified or integrated.
- No CUDA kernel, archive, or inference engine is exercised.
- This is process-local CPU prototype behavior; it is not a serving-runtime atomicity proof.
- Generation retirement is only tracked, not destroyed. D12 is still open.
- Duplicate-commit idempotency D14 is still open.
- D11 remains NOT ACCEPTED until the user-run 11-test report passes and the executor/Reader integration boundary is designed and tested.


## User Windows run result — D09/D10/D11: PASS

User JSON timestamp: 2026-12-18T07:44:26.280963+00:00. Result: \`PASS_D09_D10_D11_COORDINATOR_PROTOTYPE\`; 11 tests, 0 failures, 0 errors, exit code 0.

- D09: abort drains active worker before staging release; cancel checkpoints preserve Base; cleanup failure fails closed and retains staging reference.
- D10: barrier race linearizable; both cancel-wins and commit-wins paths pass.
- D11: only one of two same-Base concurrent switch requests commits; old generation remains pinned while leased; reader lease observes one stable generation across publication; stale request rebases explicitly; concurrent lease close is idempotent.

Scope is explicitly stdlib-only and isolated: no W16.5–W16.9 integration, no production runtime modification, no serving inference atomicity claim, no concurrent Reader file cursor test. Published payloads must remain immutable by caller contract. D12 cleanup manager is not yet implemented.

D09/D10/D11 prototype compatibility validation is now complete on the user's Windows/Python 3.11.9 environment. Production/executor acceptance remains open.


## User Windows run result — D09/D10/D11: PASS

User JSON timestamp: 2026-12-18T07:44:26.280963+00:00. Result PASS_D09_D10_D11_COORDINATOR_PROTOTYPE; 11 tests, zero failures/errors, exit code 0.

D09 covers cancellation checkpoints, worker drain before staging release, and fail-closed cleanup failure. D10 covers both cancel/commit winners and barrier race. D11 covers one winner among same-Base concurrent switch requests, Base generation pinning while leased, stable reader snapshot across publication, explicit stale request rebase, and thread-safe concurrent idempotent lease close.

This is an isolated stdlib prototype PASS only. It does not establish production Executor integration, immutable tensor enforcement, or concurrent Reader I/O. D12/D14 are now the next isolated prototype increment and remain USER RUN REQUIRED.
