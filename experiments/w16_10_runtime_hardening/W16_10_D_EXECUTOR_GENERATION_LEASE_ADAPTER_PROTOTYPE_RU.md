# W16.10-D — Request-scoped Executor GenerationLease adapter prototype

**Status:** USER-RUN PASS — 27/27 (2026-12-18T08:02:06.866976Z) / ISOLATED STDLIB PROTOTYPE / NOT PRODUCTION INTEGRATED  
**Branch:** rfs2/w16-10-d-fault-hardening

## 1. Purpose

D09/D10/D11/D12/D14 transaction-coordinator prototype passed on the user's Windows/Python 3.11.9 environment (19/19). This increment adds the next isolated boundary: one inference request consumes one specific model generation from beginning to end. The combined 27-test suite has now passed on the user's machine.

This increment adds a generic request-scoped adapter around the prototype Coordinator. It does not bind to the real PyTorch Executor or modify W16.5–W16.9.

## 2. Adapter contract

Module: \`w16_10_executor_generation_adapter.py\`

Class: \`GenerationExecutorAdapter\`

The executor callback has the signature:

\`\`\`python
executor_fn(generation: Generation, *args, **kwargs) -> result
\`\`\`

At request start, the adapter acquires one active GenerationLease and captures the associated immutable Generation handle. The callback receives that exact generation. It must read weights/model/storage only from that generation and must not re-read Coordinator.active or mutate a shared active PyTorch module.

Lease lifetime:
- A normal synchronous result releases the lease only after the executor callback returns.
- A \`concurrent.futures.Future\` result is resolved with \`Future.result()\` before the lease is released.
- An iterator result is wrapped in \`LeasedResultIterator\`; the lease remains active until iterator exhaustion, exception, or explicit \`close()\`. The wrapper also provides context-manager support and best-effort cleanup if abandoned.
- Native awaitables are rejected and their coroutine object is closed; an async Executor requires a separate async adapter that holds the lease across \`await\`.

Adapter counters expose requests started/completed/failed/cancelled and active request counts by generation.

## 3. Acceptance probes

The combined probe reruns all 19 D09/D10/D11/D12/D14 tests and adds eight Executor adapter tests:
1. synchronous inference keeps old Base generation through a concurrent Target publication (the two parameters observed before/after publication remain from the same generation);
2. a new request after publication sees Target;
3. a token-stream iterator keeps the lease until exhaustion;
4. explicit stream close releases the lease and records cancellation;
5. a Future retains the lease until its result resolves;
6. synchronous Executor exception releases the lease and is counted;
7. iterator exception releases the lease and is counted;
8. unsupported awaitable is rejected without leaking the lease.

Expected suite size: **27 test methods**.

User-run report: `2026-12-18T08:02:06.866976+00:00`, `PASS_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE`, 27 tests, 0 failures, 0 errors, exit code 0. All 19 D09–D14 tests and all 8 adapter tests passed.

Runner:
\`RUN_W16_10_D_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE.bat\`

JSON report:
\`experiments/w16_10_runtime_hardening/reports/\`

Expected stage:
\`W16.10-D_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE\`

Expected status:
\`PASS_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE\`

## 4. Critical production integration requirement

The adapter protects the request's selection of a Generation object. It does not make a mutable model immutable.

The W16.2 source snapshot currently on the repository's main branch contains \`_load_model_from_recursive_graph()\`, which iterates model parameters and performs \`parameter.copy_()\` sequentially into one existing model instance. That loader is an offline/diagnostic transition path; it is not safe as a concurrent serving publication boundary. A request lease around the same object would still observe in-place mutation.

Production design must therefore choose one of:
- **Per-generation model/executor instance:** construct and fully load a private Target model, verify every tensor/integrity token, then publish a handle to that completed model. Existing readers retain the old instance through their leases.
- **Immutable storage view / copy-on-write:** executor parameter reads resolve through one pinned immutable storage view, and Target writes cannot mutate storage referenced by older generations.

Applying W16.7 tiled XOR to parameters already visible to active requests is not acceptable for atomic inference visibility. The apply/verify path must write only to private staging, and only the fully verified generation may be published.

The original W16.2 file is available in the repository snapshot:
\`W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt\` (main branch), entry \`rfs2\\w16_2_recursive_runtime.py\`.

## 5. Additional integration blockers

- The experimental D fault branch does not track the full \`rfs2/\` runtime package as individual source files; the runtime source is present in a historical source snapshot and on the user's local project. No production adapter patch can be reviewed safely against a current tracked W16.5–W16.9 tree from this branch.
- Published payload immutability is a caller contract in this prototype; PyTorch tensors/modules are not deep-frozen or hashed on each request.
- The real Recursive Family Reader still needs either a lock around compound file cursor/seek/read/cache/stats operations or one independent Reader per transaction. The current tests do not exercise shared Reader concurrency.
- The adapter tests use synthetic Python payloads and callbacks, not real Pythia/Ministral model forwards, CUDA kernels, KV cache, or model-generation storage.
- Process-local D14 idempotency is not durable across restart.

## 6. Scope and status

No production source, local model checkpoint, archive, or \`main\` branch was modified. The current work adds only an isolated experiment module, tests, BAT runner and documentation.

D09/D10/D11/D12/D14 remain PASS at isolated prototype level based on the user's 19/19 Windows report. The Executor GenerationLease adapter is now PASS at isolated prototype level based on the user's 27/27 Windows report. This does not certify production serving-level atomic inference: no real PyTorch Executor, immutable tensor storage, concurrent Reader I/O, CUDA forward, KV-cache behavior, or model-generation retirement was tested. Production acceptance remains NOT ACCEPTED until the actual Executor and Reader are integrated with immutable per-generation storage and validated with real inference/parity and concurrency tests.


## 7. Next boundary — current local Executor inventory

The available main-branch source snapshot is a diagnostic W16.2/W15.12 path, not a general serving Executor. Its loader sequentially mutates one existing model with `parameter.copy_()`. A request lease around that same mutable model cannot prevent mixed-version observations. A read-only local source inventory runner has therefore been prepared:

`RUN_W16_10_D_EXECUTOR_SOURCE_INVENTORY.bat`

It inventories the user's current source tree, checks pinned W16.5–W16.9 hashes, and reports candidate inference/Executor entrypoints, model mutation sites, and Reader I/O calls. It does not import RFS2, execute CUDA/model code, or modify source. Production integration design must use that exact local inventory rather than assuming the historical W16.2 diagnostic runner is the serving entrypoint.
