# RFS2 Family Graph / HEL Compute — implementation status

**Branch:** feature/rfs2-family-compute-graph-2026-12-26  
**Status:** implementation baseline in progress; not production-certified.  
**Tests:** none created or executed in this implementation pass, as requested.

This document supersedes the earlier next-boundary wording in RFS2_FAMILY_COMPUTATION_GRAPH_RU.md where the corresponding components below have since been implemented.

## 1. Implemented code layers

| File | Current implementation |
|---|---|
| rfs2/family_graph.py | Versioned sidecar RFS2-FAMILY-GRAPH schema; typed data and compute nodes; typed edge semantics; separate data-lineage and compute/control DAG checks; SHA-256 envelope; atomic save/load; graph revision fork. |
| rfs2/family_catalog.py | Immutable multi-revision catalog per family; parent lineage validation; graph file URI/hash pinning; candidate/validated/published/deprecated lifecycle; explicit validation gates; active revision and rollback. |
| rfs2/family_providers.py | Lazy tensor views for .rfsrf, standard .rfs2, and existing .rfs2 RFS2-FAMILY-XOR; block iteration; SHA/schema checks; pooled archive readers; RFSRF leaf and RFS2 Base/Delta physical chunk read/memory accounting; first-open RFS2 body integrity check is request-deadline/read/memory-budget aware and failed readers are closed before caching. Custom RFSRF reader factories must accept the request context, expose context-aware read methods, and return a closeable reader. RFSRF row-block providers reserve up to three concurrent block-sized allocations (recursive leaf/intermediate/final block) against the shared request memory budget and adjust to the actual emitted block size only after applying this concurrency factor. |
| rfs2/reader.py | Container body SHA-256 verification is block-based (4 MiB blocks by default) and accepts request ExecutionContext for cancellation, physical read budgets and memory reservation before each block; the 4096-read default permits roughly 16 GiB of full-body verification before the caller needs to raise max_data_reads. |
| rfs2/streaming_ops.py | Bounded row-block iteration and streaming `W @ x` over lazy `.rfsrf`, `.rfs2` and Family XOR views; CPU NumPy reference kernel with vector/output/intermediate/scratch reservations, optional output sink, trusted accelerator callback and a ready Family Graph executor factory. The callback owns internal accelerator allocation/stream synchronization and must enforce its own device-memory limits; HEL reservations remain declared estimates, not measured VRAM. |
| rfs2/blob_provider.py | Allowlisted local blob reader/writer for artifact, token, context, KV-cache and generic state references; bounded reads; hash verification; atomic writes. |
| rfs2/builtin_providers.py | Registration bundle for rfsrf, rfs2, rfs2_family_xor, and optional allowlisted blob provider. |
| rfs2/agent_registry.py | Immutable agent versions, provenance, per-call and resident memory estimates, validation evidence, publish/deprecate/reject/rollback lifecycle; atomic JSON persistence. |
| rfs2/agent_graph.py | Adds an active published agent as an expert node in a new Family Graph revision and attaches explicit ROUTES_TO edges. |
| rfs2/moe.py | Deterministic capability/quality/latency/memory/cost/reliability router with hard eligibility filters and top-k selection. |
| rfs2/compute_runtime.py | Explicit executor/provider registries; bounded work-first fork/join for independent CONTROL and selected ROUTES_TO branches; configurable request max_parallelism; single-flight execution for shared DAG dependencies; request-shared node/call/read/write/router-candidate/trace/wall-time/estimated-memory budgets; resident model/expert weights reserved once per executor across reasoning/critic phases, including router aggregation callbacks, per-call working sets released after execution; declared read/write-resource hazard detection (write↔read and write↔write) with sequential fallback; executor/provider callback concurrency gates; stable node-grouped result/trace ordering; fail-fast cancellation and worker join; MoE expert memory filtering includes both estimates; pre-read archive/blob memory reservations; lazy physical-block read accounting; bounded metadata-only trace. |
| rfs2/hel_memory.py | Reference-only working/episodic/semantic/skill memory catalog; owner scopes; provenance; explicit promotion; working-memory TTL; atomic persistence. |
| rfs2/learning_pipeline.py | Provenance/license-purpose gated training; separate held-out evaluation sources with disjoint IDs and content SHA-256; six required validation gates; candidate creation without automatic publication. |
| hel/controller.py | Request-scoped HEL controller with bounded reasoning → critic → refine cycles over acyclic graph entrypoints; one shared execution budget across phases and input/memory/context refs; memory recall; optional explicit episodic output reference. |
| hel/improvement.py | Owner-scoped failure ledger; stores compact critic/quality/source refs plus the last 128 metadata-only execution trace events; aggregates repeated capability failures into SkillProposal; never trains or publishes automatically. |

| hel/backends/transformers.py | Local-only Hugging Face causal-LM/tokenizer adapter; hash-pinned explicit artifact manifest; safetensors-only weights; local_files_only and trust_remote_code=False; CPU/CUDA device selection, token/context contract validation, immutable execution-profile pin (device, generation defaults, prompt/output caps, optional prompt-builder SHA), generation limits and request deadline stopping. No model weights are bundled. |
| hel/runtime.py | Unified application facade for graph/agent/serving, providers/executors, tokenizers/modalities, learning, memory/context/KV-cache and local Transformers binding; checkpoint barrier quiesces active requests for cross-catalog saves; metadata-only runtime status with active-generation readiness and exact tokenizer SHA/vocabulary checks; local model rebind compares immutable execution profile and model contract; managed backend shutdown. |
| rfs2/__init__.py, hel/__init__.py | Lazy public RFS2 exports and HEL package entry point. |

## 2. Data providers and reference contracts

Provider identifiers:

- rfsrf — .rfsrf Recursive Family archives. References use the logical tensor key and selected family version. Full tensors can stream as blocks; rectangular regions can be addressed through metadata.region as [[start, stop], ...].
- rfs2 — ordinary .rfs2 archives. Use version="archive" and the physical tensor key.
- rfs2_family_xor — existing .rfs2 RFS2-FAMILY-XOR archives. version must equal the manifest's base or target version. Target is reconstructed from bytewise Base XOR Delta using chunk-boundary alignment; identical Base/Target SHA-256 references are served directly from Base without requiring a physical Delta tensor.
- blob — optional local file objects beneath explicitly configured roots. Use for binary token streams, context segments, model/agent artifacts, KV-cache snapshots or generic state. Blob root allowlisting is mandatory.

Example installation:

~~~python
from rfs2.compute_runtime import DataProviderRegistry
from rfs2.builtin_providers import BuiltInFamilyProviders

providers = BuiltInFamilyProviders(
    archive_roots=["D:/HEL/models", "D:/HEL/checkpoints"],
    blob_roots=["D:/HEL/data", "D:/HEL/artifacts"]
)
data_registry = providers.register(DataProviderRegistry())
# Keep providers alive while requests can read from these archives.
~~~

The archive providers require archive_roots; relative archive URIs resolve beneath the first configured root, and absolute URIs must remain inside one configured root. The blob provider is not automatically enabled unless blob_roots is supplied. Relative blob URIs resolve beneath the first configured root; absolute URIs must still fall inside one configured root.

## 3. Agent growth path

The implemented candidate path is:

1. TrainingSource describes source identity, URI, SHA-256, license and permitted purposes. Training is rejected unless a source explicitly permits training or fine_tuning.
2. Application registers a trusted trainer callback and evaluator callback by ID.
3. LearningPipeline.create_candidate() runs the trainer and evaluator callbacks, stores artifact URI/hash, source lineage and report, then creates a candidate version and records the six validation gates: provenance, schema, held-out quality, regression, safety and resource budget.
4. Only a candidate with all gates passing becomes validated.
5. publish_candidate() is an explicit separate call. It does not happen inside candidate creation.
6. add_published_agent_to_graph() forks a graph revision and connects the active published expert to the chosen router nodes.

The callbacks are trusted application code registered in process memory; callback identifiers in graph/catalog metadata never trigger imports or arbitrary execution.

## 4. HEL control loop

HELController.process() accepts a HELTask, a reasoning graph entrypoint and an optional critic entrypoint.

For each bounded cycle it:
1. gathers matching episodic/semantic/skill memory references within the task's owner scope;
2. invokes the reasoning entrypoint, optionally with MoE routing;
3. sends the candidate output to a separately registered critic entrypoint;
4. reads the critic's accepted, quality_score and feedback fields;
5. stops on acceptance or at the configured reasoning-step limit.

The graph itself remains acyclic. Reflection is an outer controller loop, not a cycle in the compute DAG. Optional episodic memory insertion stores only a supplied remember_output_ref; it does not copy an answer into model weights or silently persist raw chat data.

## 5. Meaningful limits still open

These are the next implementation layers, not evidence that the current contracts are broken:

- The production deployment's exact HEL model weights, tokenizer and modality-specific encoders/decoders are not bundled. A local-only Transformers causal-LM adapter is now provided for verified safetensors artifacts; model-specific prefill/decode optimizations, target-model architecture support and hardware-specific kernels still require integration.
- A concrete model-quality critic/evaluator and task-specific held-out datasets; current registries only supply the trusted callback interfaces.
- Tokenizer-aware token store and source-offset context compaction; the blob provider supplies byte addressing but not semantic token/context policies.
- Backend integration for real KV tensor payload layout, efficient read/write lifecycle and measured cache resource accounting. Compatibility fingerprints, immutable snapshot metadata, prefix/position checks and process-local leases are already implemented.
- Learned MoE gating; current routing is deterministic and interpretable.
- Hardware-measured process RAM/CUDA VRAM accounting. The bounded branch scheduler is implemented, but reservations remain request-scoped declared estimates rather than allocator telemetry.
- Fully parallel I/O inside provider-returned lazy iterators remains provider-specific; built-in providers maintain their own reader/cache synchronization. Custom executor/provider callbacks are serialized by default and must opt into `max_concurrency > 1` only when their implementation is thread-safe.
- Distributed catalog CAS/fencing, cross-process locks, multi-host request lease recovery, fencing epochs and crash recovery. Generation pinning, lease renewal, draining and rollback are implemented only within the single HEL process.
- Persistent blob lifecycle: object versioning, retention, garbage collection, encryption policy and multi-process locks.
- Model/agent training infrastructure itself: datasets, optimizers, checkpoints, training jobs and evaluator implementation are registered integrations, not implemented model-training algorithms in this layer.

The current working-memory limit counts declared estimates and active execution reservations; it does not measure process RAM or CUDA VRAM. The provider pool and lease coordination are process-local. HELRuntime schema-v2 checkpoints store agent, FamilyGraph, memory, context, improvement, serving and KV snapshot metadata plus MoE route weights: files are staged under a new snapshot directory, hashed, and made current by one atomic runtime_state.json replacement. A checkpoint barrier prevents new requests from entering and waits for active requests to drain before snapshotting all catalogs. Startup validates the manifest, every file hash and pinned graph/agent/generation links. Application-owned Python executor/provider callbacks are re-registered after HELRuntime construction; their availability is enforced during graph activation and before every request dispatch. Schema-v1 checkpoints are migrated; if they contain serving generations, callers must supply the original MoE RouteWeights because v1 did not pin them. A failed commit leaves the previous checkpoint pointer intact and places the current runtime in fail-closed mode. The previous committed manifest is atomically retained as `runtime_state.previous.json` before the current pointer is replaced; restore validates the current manifest first and falls back to the previous manifest if the current one is corrupt. Snapshot directory/file symlinks are rejected; garbage collection of older checkpoints only runs when snapshot, current-manifest and backup-manifest directory-entry durability is confirmed (including write-through rename on supported Windows systems). Where that guarantee is unavailable, old checkpoints are retained rather than risking deletion of the last-good snapshot. Request leases are process-local and not restored. Python executor/provider handlers, tokenizer backends, modality adapters, trainers and evaluators are application-owned callbacks and must be re-registered after every process start; they are not deserialized from checkpoint metadata. HELRuntime exposes facade methods for agent, graph, serving, memory, context and KV-cache lifecycle; use those rather than mutating internal catalog objects directly. HELRuntime.close() waits for in-flight requests to finish their final checkpoint before closing managed model backends and archive/blob providers. Do not describe this branch as production-ready until the relevant integration and operational gates have been completed.

## 6. Scope of this pass

No tests were added or run. This status is a source-level implementation inventory only. Дальнейшая очередность работ закреплена в разделе 13. Создание и запуск тестов отложены по прямому указанию пользователя; до отдельного разрешения тесты не добавлять и не запускать.


## 7. HEL model, modalities, KV-cache and serving continuation

Additional implementation modules added after the initial status snapshot:

| File | Current implementation |
|---|---|
| hel/model_adapter.py | ModelContract pins model/version, tokenizer ID/version/artifact SHA-256/vocab size, KV compatibility, modality adapter manifest and exact named tensor bindings; ModelExecutorAdapter creates model_executor/READS edges and registers a trusted backend handler. |
| hel/modalities.py | Registry and pipeline for text, image, audio, video, document and structured modalities. Built-in UTF-8 text boundary adapter; other preprocessors/renderers are explicit backend integrations. |
| hel/kv_cache.py | KV-cache compatibility pins model/architecture, tokenizer ID/version/artifact SHA-256/vocab size, KV layout, RoPE, dtype and adapter set; immutable snapshots, prefix/position checks, renewable owner-scoped leases and SHA-256 persistence under state_dir; live leases are not restored. |
| hel/serving.py | Immutable serving generations, route-policy hash, validation gates, atomic activation, renewable request leases, draining, retirement, rollback and SHA-256 persistence under state_dir; leases are not restored. |
| hel/service.py | End-to-end HEL service: generation lease, allowlisted graph path, graph SHA/family/revision validation, model-contract/router/agent pin checks, HEL execution and lease release. |
| hel/controller.py | Optional modality preparation/rendering, explicit TTL-scoped working-memory reference, long-term memory recall, bounded reasoning/critic loop and generation-pinned agent versions. |

### Pinned-version behavior

New requests route only to active published agent versions. Requests already pinned to an older serving generation can continue to use an older agent version only when it is retained as deprecated and its original validation gates remain passing. The compute runtime receives the generation's exact agent version map; unlisted experts are not eligible in that request.

### Remaining integration work

The local Transformers adapter can load a deployer's verified local safetensors causal-LM artifacts and tokenizer without network downloads or remote custom code; `register_local_transformers_model()` rebinds the persisted immutable model_executor node after restart without changing its FamilyGraph revision. The repository still does not bundle model weights/tokenizer vocabulary, trained specialists, or modality encoder/decoder artifacts. Model-specific kernels, learned MoE gating, training/evaluation jobs and quality datasets remain application integrations.

Distributed serving coordination, durable multi-process AgentCatalog/KV-cache/ServingRegistry, learned MoE gating, actual training algorithms, evaluator datasets and hardware measured memory/VRAM accounting remain further integration layers.

No tests were added or run, as requested.

## 11. Final request-path wiring in this implementation pass

- rfs2/compute_runtime.py now resolves external input/memory/context references through the same provider allowlist as graph READS edges. Executors receive request-scoped services through ExecutionContext.services. The runtime emits bounded metadata-only node/data/route/failure trace events; `stream_linear()` enables row-block matrix operations directly over lazy storage views.
- rfs2/family_catalog.py stores immutable graph revisions, parent lineage, graph file hash/URI, candidate/validation/publication state and active family head. HELService requires the serving revision to be published or retained for an already pinned generation.
- hel/serving.py and hel/kv_cache.py expose lease renewal. Long-running model backends should call ExecutionContext.check_deadline() at safe checkpoints to renew serving leases and observe cancellation; KV-cache leases are renewed explicitly through KVCacheCatalog.
- hel/controller.py composes ContextCatalog packs, lazy data views for task refs, memory refs and context segments, TTL-scoped working state, total request call/time budgets, and pinned agent versions for both reasoning and critic calls. Rejected requests with explicit required capabilities append metadata-only failure signals to the ImprovementPlanner; repeated gaps can be proposed for a new specialist.
- hel/service.py validates model contract hash and modalities, graph catalog publication/retention state, route policy, reasoning entrypoint reachability to the selected router, pinned agent artifact/executor identity, and ROUTES_TO reachability before dispatch.
- Serving generations now pin `route_policy_sha256`, derived from all matching router node configs and normalized MoE runtime weights; a policy ID cannot silently keep its identity after `top_k`, constraints or scoring weights change.
- hel/runtime.py commits agent, FamilyGraph, long-term memory, context, improvement, KV-cache snapshot and serving-generation catalogs as one manifest-committed checkpoint; it validates file hashes and graph/agent/generation links on restore, reports missing application-owned providers, checks executor/provider/writer/tokenizer-hash/vocabulary/modality bindings on activation and dispatch, exposes active-generation readiness plus missing/invalid dependencies, persists MoE route weights and can add a published agent into a new graph revision.
- hel/model_adapter.py includes the KV-cache compatibility fingerprint and modality adapter manifest in the model contract hash, and checks known input-plus-context token counts against the model context window.
- hel/modalities.py freezes only the input/output modality adapter identities pinned by each successful model contract, while allowing other modalities to be registered for subsequent models. hel/tokenizers.py treats each tokenizer ID/version as immutable and rebind requires the exact tokenizer artifact hash and vocabulary size.

KVCacheCatalog and HELServingRegistry are in-process registries. Within HELRuntime their snapshot/generation metadata is committed with the complete runtime checkpoint under state_dir; direct catalog mutations outside the runtime facade require an explicit runtime.save_persistent_state(). Live request leases remain process-local and are cleared on restart. There is no distributed fencing, persistent multi-host lease store or multi-process coordinator in this implementation pass.

FamilyGraphCatalog revisions and the active pointer are included in the same HELRuntime checkpoint as agent and serving metadata. Request serving verifies catalog URI/hash and permits deprecated revisions only for already pinned generations.

## 12. Deployment and shutdown coordination

`HELRuntime` serializes graph/agent/serving publication and rollback through one deployment lock. It exposes `route_policy_sha256()` so deployment metadata uses the exact fingerprint checked by HELService. New serving generations are validated against the current published Family Graph head, model contract, route reachability and active agent versions before activation. In-flight requests keep their serving lease and may complete on retained deprecated graph/agent versions.

`HELRuntime.close()` blocks new requests/configuration mutations, waits for in-flight requests and deployment transitions, saves persistent catalogs and closes archive/blob readers. Request-scoped provider/KV/serving operations are protected by request lifecycle; direct access to exposed internal catalogs should be avoided for offline mutations—use the HELRuntime wrapper methods.



## 13. Зафиксированная очередность продолжения работ

**Актуальность:** 2026-12-27  
**Рабочая ветка:** `feature/rfs2-family-compute-graph-2026-12-26`  
**Общий статус:** implementation baseline; production acceptance не заявляется. `main` этой работой не изменяется.

Эта очередь является рабочим порядком продолжения. Не перескакивать к следующему этапу, пока предыдущий не завершён и не подтверждён.

| Порядок | Этап | Реальное состояние реализации | Что ещё требуется |
|---|---|---|---|
| 1 | Persistence/recovery и HELRuntime | **Реализация основного механизма в исходниках завершена.** Есть manifest-committed checkpoint, согласование с активными запросами, SHA-256, current/previous manifest, fail-closed recovery, проверки путей/ссылок/лимитов, фасад HELRuntime и cross-catalog integrity validation. | Не переписывать заново. Остаётся эксплуатационное подтверждение реального сохранения/перезапуска/восстановления на целевом окружении. В этой работе оно не выполнялось; production acceptance не заявляется. |
| 2 | RFS2 compute-layer | **Основной функциональный слой и bounded parallel branch execution реализованы в исходниках.** Есть Family Graph/catalog, providers RFSRF/RFS2/Family XOR, streaming ops, ComputeRuntime, request-shared budgets, ограниченное fork/join для независимых control/MoE-ветвей, single-flight общих узлов, callback concurrency gates, MoE routing, Agent Registry и learning pipeline contracts. | Не создавать эти компоненты повторно. Остаются интеграционное подтверждение и границы из раздела 5: аппаратная телеметрия RAM/VRAM, distributed coordination и дальнейшие оптимизации. MoE пока детерминированный, не обучаемый. |
| 3 | Реальная модель и специалисты — только после этапов 1 и 2 | Есть local-only Transformers causal-LM adapter, hash-pinned manifest, safetensors-only загрузка и интерфейсы регистрации trainer/evaluator. | Подключить фактический комплект модели/tokenizer, зарегистрировать реальные экспертные реализации, затем провести обучение и независимую оценку на непересекающемся held-out наборе. |

### Входные условия этапа 3

- Модель: `config.json`, все файлы `*.safetensors` (и `model.safetensors.index.json`, если веса шардированы), фактически используемые tokenizer-файлы и сведения о происхождении модели.
- Обучающие данные: URI/файлы, SHA-256, источник, лицензия и явное разрешение на `training` или `fine_tuning`.
- Независимая оценка: отдельный набор с непересекающимися идентификаторами и содержимым, SHA-256, источником, лицензией и разрешением на `evaluation` или `validation`.
- Реальные trainer/evaluator callbacks и отчёт обучения/оценки. Наличие интерфейсов в `learning_pipeline.py` само по себе не означает, что оптимизатор, обучение или оценщик уже реализованы.

До получения перечисленных артефактов не создавать фиктивную модель, фиктивных специалистов или синтетические результаты обучения; не запускать обучение на неподтверждённых данных. Кандидат специалиста не публиковать автоматически: публикация остаётся отдельным явным действием после прохождения validation gates.

### Ограничения текущей отметки

- Тесты в этой работе не создавались и не запускались по указанию пользователя. Следовательно, эта запись не является отметкой PASS и не заменяет будущую проверку.
- Наличие реализации в feature-ветке не означает её слияния в `main`.
- Локальные веса модели, tokenizer, обучающие и независимые оценочные данные в репозитории не заявлены как доступные артефакты.


## 14. Read-only аудит реализации и следующий шаг

**Аудит исходников:** 2026-12-27  
**Режим:** только чтение GitHub; LocalBridge не использовался; тесты не создавались и не запускались.

Проверены ключевые пути и сигнатуры в следующих файлах:

- `hel/runtime.py`: инициализация/restore, `_resolve_runtime_manifest()`, `_resolve_runtime_state_source()`, `_validate_restored_state_integrity()`, `_save_persistent_state()`, `_commit_persistent_state()`, `runtime_status()`, `close()`.
- `rfs2/compute_runtime.py`: `execute()`, `_run_node()`, `_run_executor()`, `_require_published_agent()`, `_run_router()`.
- `rfs2/family_graph.py`, `rfs2/family_catalog.py`, `rfs2/family_providers.py`: graph schema/validation, revisions and publication gates, allowlisted lazy providers and block reads.

**Вывод аудита:** предыдущая оценка была слишком осторожной в описании уже написанной реализации. Основные механизмы Persistence/Recovery/HELRuntime и ядро RFS2 Compute действительно присутствуют в коде. Повторно создавать или переписывать их без конкретного дефекта не следует. При этом source review подтверждает наличие кода, но не доказывает поведение на целевой машине после реального перезапуска или при аппаратной нагрузке.

### Следующий шаг — строго по очереди

1. **Этап 1 — Persistence/Recovery и HELRuntime:** исходная реализация уже находится в коде. Осталось эксплуатационное подтверждение сохранения, перезапуска и восстановления на целевом окружении. До такого подтверждения production acceptance не заявляется. Тесты в рамках этой работы не запускаются.
2. **Этап 2 — RFS2 Compute Layer:** bounded parallel branch execution теперь реализован в `ComputeGraphRuntime` (детали — раздел 15). Следующая работа здесь — интеграционная проверка на целевом окружении и последующее закрытие оставшихся ограничений из раздела 5. Не переписывать готовый scheduler без воспроизводимого дефекта.
3. **Этап 3 — реальная модель и специалисты:** только после завершения и подтверждения предыдущих двух этапов — комплект модели/tokenizer, реальные эксперты, обучение и независимая оценка по входным условиям раздела 13.

Этот раздел фиксирует порядок и состояние исходников, а не заявление о прохождении эксплуатационных проверок. Тесты не создавались и не запускались; локальные команды не выполнялись.


## 15. Ограниченное параллельное исполнение ComputeRuntime

**Реализация в исходниках:** добавлена в feature-ветке; эксплуатационное подтверждение пока отсутствует.

- `ExecutionBudget.max_parallelism` задаёт request-local предел параллельности; значение по умолчанию — 4, минимальное допустимое значение — 1.
- `ComputeGraphRuntime` применяет work-first fork/join к независимым control dependencies и к экспертам, выбранным MoE Router. Дополнительный worker создаётся только при неблокирующем получении слота из общего на запрос semaphore. Вложенные fork-группы используют тот же semaphore, поэтому предел не умножается с глубиной рекурсии и не требует worker-pool threads, ожидающих вложенные futures.
- Общие DAG dependencies защищены single-flight: один поток исполняет узел, остальные ожидают тот же результат или ту же ошибку. Это предотвращает повторный запуск общего upstream-узла и ложное распознавание такого случая как цикла; циклы текущего thread recursion stack по-прежнему завершаются ошибкой.
- Перед параллельным запуском sibling-ветвей scheduler анализирует достижимые `READS/WRITES/PRODUCES` по control- и routing-рёбрам. Конфликт `write↔write` или `write↔read` по объявленному ключу ресурса `provider + uri + key + version` приводит к последовательному исполнению этой группы в стабильном порядке; read↔read остаётся параллельным. В trace не записывается URI. Это сравнение объявленных ссылок, а не универсальная канонизация файловых URI: пользовательский provider отвечает за алиасы одного физического объекта. Внешние обращения, не описанные рёбрами графа, этим анализом не обнаруживаются. **Важно:** последовательность sibling-ветвей сама по себе не задаёт producer→consumer semantics. Направление control edge: `source` зависит от `target`, то есть runtime сначала исполняет target. Если чтение обязано увидеть результат конкретной записи, добавьте `graph.add_edge("DEPENDS_ON", reader_node_id, writer_node_id)` — consumer/reader зависит от producer/writer. Не создавайте обратное ребро. Без явной зависимости scheduler предотвращает одновременный конфликт, но не выводит смысловой порядок из URI или node ID.
- Вызовы зарегистрированных executor/provider callbacks ограничены отдельными gates. По умолчанию `max_concurrency=1`; приложение может увеличить его при регистрации через HELRuntime только для проверенно потокобезопасного callback. Вызовы одного executor ID или provider ID иначе сериализованы.
- Общие request counters и reservations остаются в thread-safe `ExecutionBudgetState`; счётчики вызовов/чтений/записей/Router candidates/trace не должны обходить бюджет из-за конкурентного обновления.
- Результаты узлов возвращаются с отсортированными node IDs. Финальный trace группируется в стабильном порядке по node ID с сохранением локального порядка событий внутри каждого узла; это намеренно не является глобальной временной шкалой конкурентных событий.
- При первой ошибке новые ветви больше не запускаются; активные worker threads получают отмену на ближайшей проверке `ExecutionContext.check_deadline()`, а вызывающий поток дожидается их завершения перед возвратом. Python не может принудительно прервать произвольный callback, который игнорирует deadline/cancellation; такие callbacks должны периодически проверять request context. Уже выполненные внешние записи не являются транзакционно откатываемыми.
- Это bounded concurrent execution, не distributed scheduling и не measured hardware resource telemetry. RAM/VRAM лимиты по-прежнему используют заявленные оценки.

**Проверки:** только read-only review исходников и Git diff. Тесты не создавались и не запускались, LocalBridge не использовался, локальные файлы не изменялись.


## 16. Протокол эксплуатационного подтверждения Persistence/Recovery

Подготовлен операционный протокол для целевого хоста: docs/architecture/HEL_RUNTIME_OPERATIONAL_ACCEPTANCE_RU.md. Он описывает реальный цикл сохранения, полного завершения первого OS-процесса, восстановления во втором процессе, повторной регистрации application-owned callbacks и сверки pinned state/readiness. Это инструкция для deployment acceptance, а не тестовый набор.

**Фактический результат на текущем шаге:** процедура на целевом хосте не выполнялась. Нет доступа к процессу HEL и его persistent filesystem через GitHub; поэтому checkpoint/restart/recovery PASS не заявляется. Этап 1 остаётся открытым до заполнения evidence формы данными целевого окружения. Тесты не создавались и не запускались. Destructive recovery drill с повреждением current manifest не выполняется на production и требует отдельного согласования.
