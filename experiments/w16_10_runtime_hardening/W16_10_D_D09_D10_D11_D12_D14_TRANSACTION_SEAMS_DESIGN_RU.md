# W16.10-D — D09/D10/D11/D12/D14: design transaction seams

**Статус:** DESIGN PROPOSAL; D09/D10/D11 ISOLATED PROTOTYPE WINDOWS PASS; D12/D14 ISOLATED PROTOTYPE IMPLEMENTED / USER RUN REQUIRED; PRODUCTION INTEGRATION NOT ACCEPTED  
**Ветка:** `rfs2/w16-10-d-fault-hardening`  
**Scope:** transaction cancellation, commit arbitration, concurrent switch requests, cleanup-after-commit и duplicate commit.

Этот документ фиксирует минимальные seams, которые необходимо реализовать до подготовки PASS-capable fault probes для D09/D10/D11/D12/D14. Это проектное предложение, а не утверждение, что описанные API уже существуют.

## 1. Текущие факты и ограничения

По source audit и имеющимся user-run evidence:

- W16.5/W16.6/W16.7/W16.8 выполняют применение на уровне отдельных параметров. D-B-01 добавил model-level reverse rollback для диагностического apply path; он восстанавливает параметры после частичного commit, но сам по себе не обеспечивает атомарную видимость для параллельных inference readers.
- Текущий runner — синхронный диагностический путь, а не serving Runtime с единым `active_version` pointer / immutable model-generation handle.
- Публичного cancellation API, общей точки commit, transaction ID/counter и общего lock/CAS для публикации версии пока нет.
- W16.7–W16.9 используют module-global instrumentation/patch state; параллельные вызовы нельзя считать безопасными без отдельного аудита и изоляции этого состояния.
- Reader не синхронизирует общий file cursor, LRU и stats для независимых одновременных операций. Обычный decoder worker path читает encoded payload в parent thread последовательно; этот факт не доказывает безопасность нескольких конкурентных Reader consumers.
- D04–D06 и D01–D03/D07/D08 имеют user-run PASS evidence. Эти результаты не закрывают serving-level concurrency или atomic publication.

Главный architectural gap: **rollback после частичного изменения параметров не равен атомарной публикации версии**. D09–D12/D14 требуют отдельного transaction coordinator и чёткого active-generation contract.

## 2. Целевой контракт

1. **Single active generation:** в каждый момент у модели есть один опубликованный generation handle.
2. **Snapshot reads:** inference/request reader получает один generation lease в начале операции и использует только его до конца запроса.
3. **Private preparation:** decode/apply/integrity работают над Target staging, не меняя опубликованный Base generation.
4. **Linearizable cancellation/commit:** отмена и commit конкурируют в одной критической секции; ровно один исход выигрывает.
5. **Compare-and-swap publication:** commit разрешён, только если active generation всё ещё совпадает с generation, на котором строилась транзакция.
6. **Exactly-once commit effect:** один transaction ID может увеличить generation/commit counter не более одного раза.
7. **Post-commit cleanup separation:** cleanup failure не отменяет уже опубликованный Target; он фиксируется как pending cleanup/warning.
8. **Lease-aware retirement:** старый generation/storage нельзя освобождать, пока его ещё держат читатели.
9. **Fail closed:** integrity, allocation, I/O и rollback failures не переводятся в успешную публикацию.

## 3. Предлагаемая минимальная модель

### 3.1 Immutable generation handle

Концептуальный объект:

```python
ModelGeneration(
    generation_id: int,
    version_id: str,
    weights: WeightStorageView,
    integrity_state: IntegrityState,
)
```

`WeightStorageView` ссылается на immutable tensor storage. Общие Base/REF storage могут переиспользоваться через ownership/refcount; изменяемые Target tensors живут в отдельном staging/storage. Не следует выполнять in-place XOR над единственными буферами, которые уже видны inference readers.

Публикуется один pointer/reference на `ModelGeneration`, а не серия независимых `Parameter.copy_()` операций. Executor adapter обязан зафиксировать generation lease на весь inference request. Обычный PyTorch module, который читает набор mutable Parameter объектов без общего snapshot contract, нельзя автоматически считать generation-atomic.

### 3.2 Transaction record

```python
SwitchTransaction(
    transaction_id: str,
    expected_generation_id: int,
    target_version_id: str,
    state: TransactionState,
    cancel_requested: bool,
    staging: StagedGeneration | None,
    commit_result: CommitResult | None,
)
```

Предлагаемые состояния:

- `CREATED`
- `PREPARING`
- `READY_TO_COMMIT`
- `COMMITTING`
- `COMMITTED`
- `CANCELLED`
- `ABORTED`
- `FAILED`
- `POISONED` (только когда staging/rollback state нельзя безопасно доверять)

Допустимые переходы должны быть централизованы в coordinator, а не распределены по W16.5–W16.9 helpers.

### 3.3 Предлагаемые интерфейсы (names are provisional)

```python
begin_switch(target_version, expected_generation_id) -> transaction_id
prepare_switch(transaction_id) -> READY_TO_COMMIT
request_cancel(transaction_id) -> CANCEL_ACCEPTED | TOO_LATE | ALREADY_TERMINAL
commit_switch(transaction_id) -> CommitResult
abort_switch(transaction_id, reason) -> AbortResult
acquire_active_generation() -> GenerationLease
get_transaction_status(transaction_id) -> TransactionSnapshot
retry_pending_cleanup(transaction_id) -> CleanupResult
```

Это API proposal, не существующие функции. Низкоуровневые W16.5–W16.9 алгоритмы остаются отдельным слоем исполнения операций над staging.

## 4. Единая commit/cancel arbitration point

Commit coordinator должен иметь один lock (или доказуемый CAS primitive) для проверки и изменения transaction state + active generation pointer.

Под lock выполняются только короткие операции:
- проверить transaction state = `READY_TO_COMMIT`;
- проверить `cancel_requested == false`;
- проверить `active_generation_id == expected_generation_id`;
- проверить duplicate/idempotency record;
- выставить новый active generation pointer;
- увеличить generation/commit counter ровно один раз;
- зафиксировать `COMMITTED` и immutable commit result.

Нельзя держать этот lock во время disk reads, leaf decode, CUDA kernels, hashing или host staging.

### D09 — Cancellation до commit

Cancellation checkpoints нужны после decode, после apply, после integrity и непосредственно перед переходом в commit coordinator.

Ожидаемое поведение:
- `request_cancel` до commit arbitration atomically помечает request cancelled;
- текущая подготовка прекращается на ближайшем safe checkpoint;
- staging освобождается/отцепляется;
- active generation и Base storage не меняются;
- transaction заканчивается `CANCELLED` или `ABORTED`, commit count остаётся 0;
- последующий обычный switch проходит успешно.

D09 нельзя считать полностью доказанным, если cancellation лишь ставит флаг, но worker futures продолжают обращаться к staging после возврата из abort. Abort обязан дождаться/закрыть все операции, владеющие staging.

### D10 — Cancellation/commit boundary

D10 использует barriers/events, не sleep-based race.

Два детерминированных исхода:
1. Cancel приобретает arbitration lock первым: transaction становится terminal-cancelled; commit отклонён; active Base; commit count 0.
2. Commit приобретает lock первым: Target pointer опубликован; commit count 1; cancellation отвечает `TOO_LATE`/terminal; активная версия остаётся Target.

Не допускается состояние, в котором cancellation возвращает ACCEPTED, но Target всё равно публикуется. Commit result и cancel result должны отражать один и тот же linearization order.

### D14 — Duplicate commit

`transaction_id` — idempotency key. Первый commit сохраняет результат в transaction record. Повторный вызов:
- с тем же transaction ID и тем же request payload возвращает сохранённый результат как `ALREADY_COMMITTED`/idempotent replay;
- с тем же ID, но другим target/base payload отвергается как ID collision;
- не меняет active generation повторно и не увеличивает counter.

Тест должен повторить commit до и после получения terminal status. Scope первой реализации — process-local coordinator; durable exactly-once после process crash не заявлять без persisted transaction journal.

## 5. D11 — конкурентные switch requests

Каждая транзакция фиксирует `expected_generation_id` при старте. Для двух параллельных requests A и B, созданных на generation N:
- один из них может опубликовать N+1;
- второй после проверки CAS получает `STALE_BASE_GENERATION` и не публикует свой Target поверх более новой версии;
- клиент может явно повторить второй запрос на новой базе после revalidation.

Альтернатива — сериализованная очередь switch requests с повторной проверкой expected generation после dequeue. Не принимать решение о policy молча: выбрать optimistic CAS или FIFO serialization и закрепить контракт в тестах.

Обязательные проверки:
- ровно один допустимый commit для двух requests с одинаковым expected generation;
- проигравший request не меняет active generation/commit count;
- snapshot lease, взятый до переключения, остаётся согласованным до release;
- следующий запрос на уже активной версии проходит;
- никакого overlap по module-global monkeypatch/instrumentation state.

Отдельно закрыть Reader concurrency: либо сериализовать составные seek/read/cache/stats операции Reader lock, либо выделять независимый Reader на transaction. Один file cursor нельзя одновременно использовать из нескольких потоков без синхронизации. Worker decode pool не является доказательством безопасности общего Reader.

## 6. D12 — Cleanup после commit

Retire/cleanup начинается только после публикации Target. Ошибка освобождения старого generation:
- не двигает active pointer назад;
- не уменьшает commit count;
- не инвалидирует уже committed Target;
- создаёт `cleanup_pending=true` и структурированный cleanup warning/error;
- оставляет old generation tracked, пока retry cleanup не завершится и все leases не будут освобождены.

Рекомендуемый результат операции: `COMMITTED_WITH_CLEANUP_WARNING`, если commit успешен, но cleanup отложен. Отдельная cleanup retry не повторяет commit и не меняет активную версию.

Нужно различать:
- cleanup staging после abort (обязательная очистка, иначе resource leak);
- retire old generation после commit (ошибка не откатывает commit);
- cleanup Reader/worker handles (должен иметь явный lifecycle и наблюдаемый outcome).

## 7. Deterministic fault points и acceptance matrix

Fault hooks должны быть opt-in, располагаться только в test adapter и не менять production defaults.

| Case | Injection point | Required outcome |
|---|---|---|
| D09-A | cancel after decode | CANCELLED; Base active; commit count 0; staging released |
| D09-B | cancel after apply | CANCELLED; Base active; no worker touches staging after abort |
| D09-C | cancel after integrity, before arbitration | CANCELLED; Base active; commit count 0 |
| D10-A | barrier: cancel wins arbitration | Base active; cancel accepted; commit count 0 |
| D10-B | barrier: commit wins arbitration | Target active; cancel too late; commit count 1 |
| D11-A | two requests on same expected generation | one winner; stale loser rejected or explicitly queued/revalidated |
| D11-B | leased reader during publication | reader sees one stable generation, never mixed parameters |
| D12-A | cleanup error immediately after commit | Target remains active; commit count 1; cleanup warning/pending record |
| D12-B | cleanup retry | retired resource released; no second commit |
| D14-A | repeat same commit | same result; commit count remains 1 |
| D14-B | same ID, different payload | collision rejected; active generation unchanged |

Для каждого сценария сохранять JSON:
- transaction IDs и expected/actual generation IDs;
- fault point и ordering of synchronization events;
- transaction state до/после;
- active generation/version;
- commit counter;
- Base/Target integrity sentinels;
- staging bytes/allocation count and retirement queue;
- active generation lease count;
- worker/future counts;
- cleanup pending/error;
- контрольный switch/inference parity после fault.

Минимум 3 детерминированных repetitions для обычных путей; race order задаётся barriers, не вероятностью.

## 8. Implementation order

1. **Define serving boundary and generation lease.** До кода решить, какой executor объект получает immutable generation snapshot. Не объявлять atomic inference visibility на основе одиночного pointer, если executor читает mutable parameters отдельно.
2. **Add transaction coordinator/state machine.** Включить transaction IDs, state transitions, expected-generation guard и structured result; пока без async API.
3. **Implement D09 cancel checkpoints + abort drain.** На этой стадии доказать cleanup staging и Base preservation.
4. **Implement D10 arbitration + D14 idempotent commit.** Они используют одну точку linearization; counter и stored result принадлежат coordinator.
5. **Implement D11 concurrency policy.** Выбрать CAS или FIFO, убрать unsafe shared mutable instrumentation из transaction scope; separately serialize Reader compound I/O/cache operations or use one Reader per transaction.
6. **Implement D12 retire queue and cleanup retry.** Cleanup outcome отдельно от commit result.
7. **Add fault adapters/probes.** Сначала CPU state-machine tests, затем GPU/on-disk integration, потом executor snapshot/reader concurrency validation.
8. **Acceptance.** После каждой fault injection выполнить normal switch and inference parity; только затем рассматривать production adoption отдельным commit/PR.

## 9. Out of scope / explicit non-claims

- Этот документ не реализует serving Runtime, cancellation, locks, transaction IDs, active pointer или cleanup queue.
- D-B-01 reverse rollback не доказывает отсутствие mixed-version reads для concurrent inference.
- Process-local idempotency не обещает exactly-once across restart/crash.
- Deterministic allocation injection не является испытанием физического VRAM exhaustion.
- D04 dispatch-boundary fault после extension KAT не является тестом native illegal memory access / CUDA context loss.
- D09/D10/D11/D12/D14 остаются **NOT IMPLEMENTED / NOT TESTED** до реализации API и прохождения соответствующих probes.
- Ветка `main` не является целью этого этапа; production changes принимаются только отдельной проверяемой работой.

## 10. Связанные материалы

- [W16.10-D fault hardening design](../../W16_10_D_FAULT_HARDENING_DESIGN_RU.md)
- [W16.10-D source audit](../../W16_10_D_SOURCE_AUDIT_RU.md)
- [D04–D06 fault probe and user results](W16_10_D_D04_D05_D06_FAULT_PROBES_RU.md)
- [RFS2 Master Roadmap](../../../RFS2_MASTER_ROADMAP_RU.md)


## 11. Progress update — D09/D10 prototype added

The first implementation slice for D09/D10 now exists as an isolated standard-library prototype:
- \`w16_10_d_transaction_coordinator_prototype.py\`
- \`test_w16_10_d_transaction_coordinator.py\`
- \`RUN_W16_10_D_D09_D10_COORDINATOR_PROTOTYPE.bat\`
- \`W16_10_D_D09_D10_COORDINATOR_PROTOTYPE_RU.md\`

Host-side tests on Python 3.13.5 passed 6/6. The prototype covers cancel checkpoints, worker drain before staging cleanup, fail-closed cleanup error, both commit/cancel orderings, and a barrier-driven contention test. It remains isolated from W16.5–W16.9; user's Windows/Python 3.11.9 validation and serving/executor integration are still required. Production D09/D10 remain NOT ACCEPTED. D11/D12/D14 remain NOT IMPLEMENTED / NOT TESTED.


## 12. Implementation progress — D09/D10 Windows validation and D11 generation leases

### D09/D10 Windows prototype validation

User-run JSON on 2026-12-18T07:38:32.098588+00:00: \`PASS_D09_D10_COORDINATOR_PROTOTYPE\`, 6/6 methods, zero failures/errors, exit code 0 on the target Windows/Python 3.11.9 environment. This validates only the isolated stdlib prototype; it is not production D09/D10 acceptance.

### D11 prototype increment

The isolated coordinator module now has:
- process-local generation lease accounting;
- one expected-generation compare-and-swap guard for competing switch commits;
- a retired-generation registry which keeps old generation handles reachable until lease count is zero;
- an explicit retirement snapshot for observability.

Five D11 CPU tests have been added: exactly one winner for two competing requests based on the same generation; old generation retained while a lease is active; a reader lease observes the same generation across concurrent publication; and explicit stale-request rebase onto the newly active generation.

Runner: \`RUN_W16_10_D_D09_D10_D11_GENERATION_LEASE_PROTOTYPE.bat\`. Expected suite size: 11 test methods total (D09/D10 six + D11 five).

**D11 status: IMPLEMENTED IN ISOLATED PROTOTYPE / USER RUN REQUIRED / NOT ACCEPTED.** D11 has not yet been executed on the user's Windows environment. Published payload immutability is a caller contract only; the prototype does not freeze PyTorch tensors, integrate an executor lease, or test concurrent Reader file cursor/cache operations. The retired registry only tracks eligible generations; D12 must implement actual cleanup, retry, and warning semantics. D14 idempotent commit remains unimplemented.


D11 implementation detail: GenerationLease now protects its one-time close transition with a per-lease lock. The D11 suite includes two concurrent close callers and requires only one generation lease decrement. Runner pin updated to the same commit containing both the coordinator and tests.


## 13. User Windows run result — D09/D10/D11: PASS

User JSON timestamp: 2026-12-18T07:44:26.280963+00:00. The D09/D10/D11 generation-lease prototype completed 11/11 tests with zero failures/errors and exit code 0.

Validated:
- D09 cancellation checkpoints, worker drain before staging cleanup, and fail-closed cleanup error;
- D10 cancel/commit linearization in both explicit winner paths and a barrier contention run;
- D11 expected-generation CAS (one of two same-base requests wins), old-generation lease retention, stable reader snapshot across pointer publication, stale request rebase, and thread-safe idempotent lease close.

This closes only the isolated stdlib prototype test layer. The report explicitly says no production source change, no W16.5–W16.9 integration, no inference atomicity claim, and no concurrent Reader file cursor/cache test. Published payload immutability remains a caller contract. D12 cleanup/retirement and D14 idempotency are the next prototype increments; serving/executor integration is still required for production acceptance.


## 14. D12/D14 implementation increment — prototype prepared

Added:
- experiments/w16_10_runtime_hardening/w16_10_d12_d14_retirement_idempotency.py
- experiments/w16_10_runtime_hardening/test_w16_10_d12_d14_retirement_idempotency.py
- experiments/w16_10_runtime_hardening/RUN_W16_10_D_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE.bat
- experiments/w16_10_runtime_hardening/W16_10_D_D12_D14_RETIREMENT_IDEMPOTENCY_PROTOTYPE_RU.md

The combined runner re-executes D09/D10/D11 and adds D12 lease-aware retirement cleanup/retry plus D14 process-local idempotent commit and ID collision rejection. Expected total is 19 CPU test methods. The BAT downloads four source/test files from a fixed commit and writes JSON into the existing reports directory.

D12/D14 status: IMPLEMENTED IN ISOLATED PROTOTYPE / USER RUN REQUIRED / NOT ACCEPTED. No local or target-Windows PASS is claimed yet. No production modules or main were changed.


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
