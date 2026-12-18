# W16.10-F — durable / multi-process serving hardening

**Статус:** архитектурный проект; production multi-process coordinator ещё не реализован.  
**Родительский проверенный baseline:** `ead2e3445d43fd3577d946353aab3aa90cbb2c8988301bb1e7bda160f9aa6561`.  
**Baseline branch:** `rfs2/w16-10-e2-verified-baseline`.  
**Рабочая ветка:** `rfs2/w16-10-f-serving-hardening`.

## 1. Зачем нужен отдельный этап

Текущий E2 доказал локальный build/publish внутри одного процесса. В `ServingGenerationRuntime` active generation, request leases, build pins, cancellation и cleanup retry защищены in-process Condition/Lock и памятью текущего интерпретатора.

Эти механизмы не являются межпроцессной синхронизацией. После рестарта состояние исчезает; два процесса могут иметь разные active generation; локальный счётчик request leases одного worker не показывает наличие живых запросов в другом. Поэтому E2 не следует объявлять multi-process serving runtime.

F не переписывает и не ослабляет проверенные E2 инварианты. Он добавляет durable control plane и worker lifecycle вокруг immutable model generations.

## 2. Целевые инварианты

1. **Immutable published generation.** Ни один опубликованный model tensor, executor или cache не меняется на месте.
2. **Private staging.** Любая новая Target строится вне active generation; OOM/fault не разрешает in-place fallback.
3. **Single authoritative active pointer.** Для каждой deployment scope/device pool существует одно durable значение active generation + monotonically increasing epoch.
4. **CAS publication.** Publish возможен только если active generation и epoch совпадают с pinned Base, на котором построен Candidate.
5. **Worker convergence.** Worker принимает generation только после проверки manifest/artifact hashes и успешной загрузки в свой device context.
6. **Lease-safe retirement.** Старое поколение удаляется только после drain всех запросов/streams/build pins во всех worker processes, которые могли его использовать.
7. **Crash-safe recovery.** Потеря coordinator/worker не приводит к публикации непроверенного Candidate или преждевременному освобождению ресурсов.
8. **Fencing.** Смена владельца build/publish lease увеличивает epoch/fencing token; запоздавший worker не может опубликовать результат старого build.
9. **Fail closed.** Невозможность доказать активный epoch, worker heartbeat/lease state или integrity artifact останавливает publish/retire, а не угадывает безопасное состояние.
10. **Observability.** Любое состояние build, publish, request lease, cleanup и retirement можно восстановить по журналу и метрикам.

## 3. Рекомендуемая первая deployment область

### F1 — один Windows host, один GPU pool

Начать с одного host, а не сразу с distributed cluster.

Рекомендуемая абстракция:
- durable generation catalog с транзакционным compare-and-swap;
- immutable artifact directory keyed by content hash;
- worker registry/heartbeat;
- build coordinator с lease/fencing token;
- локальный worker adapter, который загружает generation отдельно в собственный CUDA context.

Для single-host prototype можно оценить SQLite WAL как durable catalog/CAS, а locking abstraction изолировать интерфейсом. Для multi-host SQLite не использовать как shared coordination protocol; там нужен серверный transactional store (например, PostgreSQL) или согласованный distributed coordination service. Выбор backend — отдельное ADR после измерения lock, recovery и filesystem semantics Windows.

Не использовать обычный JSON pointer как единственный lock/CAS. Atomic rename может быть частью artifact publication, но не заменяет координационную транзакцию и fencing.

## 4. Durable data model

Минимальные сущности:

### Deployment
- deployment_id;
- active_generation_id;
- active_epoch;
- catalog schema version;
- updated_at.

### Generation
- generation_id;
- parent_generation_id;
- model/version identifier;
- artifact URI/path;
- artifact SHA-256;
- model schema fingerprint;
- RFS archive SHA-256;
- backend and integrity report;
- state: STAGING / VERIFIED / ACTIVE / RETIRING / RETIRED / FAILED;
- created_at and verified_at.

### Build
- build_id;
- pinned_base_generation_id and pinned_base_epoch;
- target version;
- owner worker/coordinator ID;
- fencing token;
- state and last durable checkpoint;
- cancellation flag;
- failure code and cleanup state.

### Worker
- worker_id and process incarnation UUID;
- host/device identity;
- loaded_generation_id and loaded_epoch;
- heartbeat sequence/time;
- per-generation request lease counts;
- last acknowledged publish epoch;
- health / startup / draining state.

### Request lease
- request_id;
- worker incarnation;
- generation_id/epoch;
- started_at;
- lease status and expiration/heartbeat.
- For streaming requests include stream identity and explicit close/completion status.

Worker request leases may be maintained locally for fast per-token updates, but retirement requires a reliable aggregation protocol. A worker crash must be distinguishable from a slow worker; heartbeat expiry and fencing must be explicit, not an arbitrary sleep.

## 5. Build and activation state machine

`CREATED → PREPARING → VERIFIED → ACTIVATING → ACTIVE → RETIRING → RETIRED`

Failure route:

`PREPARING/VERIFIED/ACTIVATING → ABORTING → FAILED`

Rules:
- Candidate artifact is written to a unique staging location.
- Artifact bytes and manifest are fsynced/verified before catalog can mark VERIFIED.
- Build owner holds a renewable build lease with fencing token.
- Before activation, coordinator performs durable CAS against (Base generation, Base epoch, fencing token).
- No stale builder may activate after a newer build or recovery took ownership.
- On CAS success, deployment active generation and epoch change in one transaction.
- Workers observe the new epoch, load/verify their generation, then ACK.
- Rollout policy defines whether activation waits for all required workers to ACK, whether unhealthy workers are removed from service, and whether rollback is allowed.
- Old generation remains RETIRING until all eligible worker processes report zero local request/build/stream leases for it and are fenced from acquiring new leases.
- Only then may model artifacts be unlinked; failed cleanup remains durable and retryable.

Define the exact linearization point for request acquisition: a request must pin a generation that was active at the acquisition point and must keep it until sync/async/stream completion or confirmed cancellation.

## 6. Worker and CUDA lifecycle

- Windows worker creation must use explicit process start semantics; each process initializes its own CUDA runtime/context after process start.
- Do not inherit/use a live CUDA context across process creation.
- Each worker must load/validate its own model generation; do not assume PyTorch model tensors are safely shared across processes.
- KV cache remains request-local and generation-local.
- Streaming iterator/async request holds lease until actual completion/close; rejected or unknown awaitables cannot release the lease early.
- GPU stream synchronization must complete before candidate/old-generation memory retirement.
- Track allocated/reserved VRAM per generation and per worker.
- Limit concurrent staging builds per physical GPU; default first implementation: at most one Target build per GPU.
- Preflight memory budget for Base, Candidate, CPU Oracle, KV caches, extension workspaces and allocator reserve.
- OOM causes build abort and staging cleanup; never mutate active Base to save memory.
- If hardware cannot keep old and new generations resident simultaneously, define an explicit drain/reload deployment mode. Do not silently break request leases.

## 7. Recovery and failure matrix

Inject process termination at every durable boundary:

1. before staging directory creation;
2. during artifact write;
3. after artifact write but before hash/manifest verification;
4. after VERIFIED but before activation CAS;
5. immediately before/after active pointer CAS;
6. after CAS but before worker notifications;
7. after one worker ACK and before remaining ACKs;
8. while old generation has active streaming requests;
9. after all leases drain but before artifact cleanup;
10. during cleanup retry;
11. coordinator restart while a worker holds an old build lease;
12. stale worker resumes after fencing token has advanced.

For every case prove:
- exactly one authoritative active generation;
- no unverified artifact becomes active;
- stale builder cannot publish;
- no generation with live request leases is disposed;
- orphan staging is discoverable and idempotently cleanable;
- Base remains recoverable if Target activation fails.

## 8. Test progression

### F0 — state-machine model and contract tests
- durable catalog CAS;
- generation transition validation;
- fencing token stale-write rejection;
- worker heartbeat expiry semantics;
- request/stream lease accounting;
- idempotent cleanup and replay.

### F1 — one-host multi-process tests (CPU first)
- 2+ worker processes racing for publication;
- duplicate build requests and stale Base;
- worker restart/rejoin;
- coordinator crash/recovery;
- delayed ACK and worker drain;
- stream lease surviving generation switch;
- Windows process locking and filesystem durability tests.

### F2 — CUDA worker integration
- independent CUDA initialization per worker;
- per-worker model generation verification;
- GPU stream drain before retirement;
- VRAM pressure and failed staging cleanup;
- actual GTX 1650 test with conservative single-GPU worker count.

### F3 — rollout / rollback / operations
- readiness and liveness state;
- deploy/activate/rollback command protocol;
- durable audit event log;
- metrics and alert thresholds;
- orphan artifact garbage collection;
- controlled shutdown and restart.

## 9. Required metrics

- active_generation_id and active_epoch;
- generation state counts;
- build duration by phase and backend;
- build owner/fencing token/lease age;
- worker heartbeat age and acknowledged epoch;
- requests and streams per generation;
- oldest lease age;
- cleanup pending count and retry count;
- staging bytes, artifact bytes, RAM/VRAM allocated/reserved;
- publish CAS conflict count;
- rollback count and failure reason;
- stale-worker write rejection count.

No generation should be deleted solely because it is old by wall-clock age.

## 10. Acceptance criteria

F is complete only when:
- [ ] E2 baseline commit remains unchanged and is still runnable.
- [ ] active generation + epoch are durable and transactional.
- [ ] two or more processes cannot publish from the same stale Base.
- [ ] fencing prevents stale builder activation after coordinator recovery.
- [ ] request and stream leases survive generation switch correctly.
- [ ] old generation retirement waits for all workers/leases to drain.
- [ ] coordinator restart reconstructs authoritative state.
- [ ] worker crash is recovered without false lease release.
- [ ] fault injection at every listed boundary preserves invariants.
- [ ] CUDA contexts are initialized per worker; no context inheritance assumption.
- [ ] VRAM/OOM faults abort private staging without touching active Base.
- [ ] full Windows logs, CPU multiprocess suite and CUDA integration suite are retained.

## 11. Explicitly out of scope

- W16.9 CUDA SHA-256 implementation (separate E3 branch).
- Changing RFS archive format.
- In-place Base mutation.
- Multi-host deployment before F1 single-host protocol passes.
- Changes to `main`, D, E, E1 or E2 baseline.
