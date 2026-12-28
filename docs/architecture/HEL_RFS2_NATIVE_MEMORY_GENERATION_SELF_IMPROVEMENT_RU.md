# HEL — RFS2-native динамическая память, генерация и самоулучшение

**Статус:** архитектурное решение и первая реализация RFS2-native storage substrate. Модуль `rfs2/hel_native_store.py` добавляет immutable tensor revisions и встроенный FamilyGraph. Semantic graph schema, DG4 migration, native trainer, generative Executor и self-improvement runtime ещё не переведены; это не заявление о завершённой реализации. DG4 checkpoint и SQLite source сохраняются как legacy migration source до подтверждённой миграции.

## 1. Обязательное архитектурное решение

С этого этапа **никакое долговременное состояние HEL не записывается в SQLite**.

Каноническая персистентная память HEL хранится в RFS2:
- параметры и веса генеративного Executor;
- динамические domain/concept/relation/composite payloads;
- контекст, episodic evidence и адресуемые фрагменты источников;
- обучающие наблюдения и sparse relation parameters;
- конфигурация, optimizer/training state, RNG state и resume cursor;
- версия модели, provenance, source hashes и lineage;
- состояние кандидатов самоулучшения и результаты их независимой оценки.

Допустимы только восстанавливаемые непостоянные рабочие структуры: RAM caches, временные массивы, bounded read caches и worker-local scratch. Они не являются источником истины. SQLite не применяется как canonical store, checkpoint format, worker seed, долговременный event log или база для восстановления модели.

Исходный обучающий корпус остаётся внешним immutable source dataset; его содержимое и происхождение связываются с модельными RFS2-ревизиями по SHA-256 и source refs. Это не означает обязательного копирования всего корпуса в каждый checkpoint.

## 2. Основание в существующем RFS2

Каноническая формула проекта:

**Archive хранит. Family связывает версии. Reader/Runtime выборочно читает, декодирует и обновляет. Executor исполняет. Backend ускоряет вычисления. Planner выбирает представление по общей стоимости.**

Уже существующий модуль RFS2 предоставляет:
- RFS2Writer.add_tensor_stream() — потоковая запись tensor payloads;
- chunked archive с manifest, индексом и integrity hashes;
- RFS2Reader.iter_tensor_chunks() и read_chunk() — потоковое и адресное чтение chunks;
- RFS2Reader.verify_integrity() / verify_all() — integrity gates;
- codecs RAW/DEFLATE;
- FamilyGraph для связей data refs и compute refs;
- typed Family Compute Graph и registered Executor/DataProvider boundaries;
- ExecutionBudget и runtime memory accounting.

RFS2Writer выполняет content-exact dedup chunks внутри одного создаваемого архива по SHA-256 raw bytes и codec. Это не гарантирует автоматическую дедупликацию между разными .rfs2 файлами; межархивное повторное использование должно идти по явно поддержанным Family/Recursive Family references и точному контракту идентичности.

В текущем формате .rfs2 payloads физически представлены именованными tensors. Reader понимает формат контейнера, descriptors, chunks и codecs, но не исполняет произвольный semantic graph, записанный JSON-полем. HEL Executor интерпретирует типизированные HEL payloads по своей версионированной схеме.

Не изменять семантику .rfsrf REF: это exact object/leaf reuse, а не семантическая близость и не DOMAIN_REF. Не добавлять DOMAIN_REF, TRANSFORM или semantic Concept nodes в существующий RFSRF1 без новой versioned schema и Reader.

## 3. Почему DG 0.4 остановлена как storage architecture

В DG 0.4:
1. Активный semantic graph и relation parameters находятся в domain_graph.sqlite3.
2. Каждый worker получает собственную seed SQLite DB. Таблица feature_weights не копируется, но копируются большая часть domains, surface index, senses, composites и candidate tables.
3. Worker создаёт новые локальные context/member/edge/provenance/event rows.
4. Один serial canonical SQLite reducer поштучно переносит содержимое shard DB в центральную DB.
5. Checkpoint делает SQLite backup в полный .snapshot.sqlite3, после чего вся DB помещается в один U8 tensor одного .rfs2.
6. Resume восстанавливает этот U8 tensor обратно в SQLite.

Поэтому .rfs2 сейчас — упаковка snapshot, а не активный canonical object store. Это противоречит требованию RFS2-native хранения HEL.

DG 0.4 больше не использовать для нового долговременного обучения. Существующая latest.rfs2 и SQLite DB сохраняются как legacy state до завершения экспорта и проверки.

## 4. Подтверждённая причина раздувания диска

Инвентаризация владельца показала:
- domain_graph.sqlite3: 8.155 GiB;
- latest.rfs2: 2.188 GiB;
- восемь одинаковых по размеру worker-файлов: примерно 1.137 GiB каждый, суммарно ~9.096 GiB;
- каталог experiments: 23.87 GiB.

Восемь больших worker-файлов согласуются с DG 0.4 seed builder: один worker seed DB на каждого из восьми workers. Они содержат повторную копию значительной части graph indexes/dictionaries. Незавершённые worker shards остаются в .work после прерванной партии, чтобы дать возможность recovery.

Итого только основная SQLite DB, archive и восемь worker copies занимают около 19.439 GiB. Ещё около 4.43 GiB внутри experiments требуют точного untruncated inventory: другие worker shards, сохранённые workdirs, архивы или промежуточные outputs.

Корень всего проекта ещё больше: кроме 23.87 GiB experiments, инвентаризация показала две Python-среды (.venv ~3.41 GiB и .venv-hel311 ~3.15 GiB) и tools ~2.14 GiB. Эти среды и CUDA DLLs не являются памятью HEL. Не удалять их автоматически: активная среда проекта — .venv-hel311, но зависимости старой .venv и версий tools сначала нужно проверить.

## 5. Почему маленький корпус порождает гигантское состояние

DG 0.4 материализует из каждого токена несколько сущностей:
- исходный surface member;
- выбранный base_unit member;
- рекурсивный unit member;
- context/evidence records;
- OBSERVES / PRECEDES / composition edges;
- relation feature observations для нескольких dyadic distances;
- pair candidates/observations и sense candidate occurrences/provenance.

К этому добавляются доменные записи и secondary indexes. Следовательно, объём графа — не объём исходного текста; это развернутая событийная база с многократным усилением числа строк.

Целевая HEL должна разделять:
- исходное evidence — уникальный источник и адресуемый byte span;
- derived observations — компактные агрегаты с точной ссылкой на evidence;
- reusable domain payload — только если он обоснован повторяемостью и описанием стоимости;
- learned parameters — только реальные trainable states;
- indexes — производные, пересобираемые из RFS2 payloads.

Не сохранять три копии token identity для каждого слова, если одну canonical occurrence record можно адресовать ролями и relation arrays. Не создавать отдельную долговременную строку на каждый промежуточный шаг агрегации, когда достаточно chunk-level агрегатов с provenance.

Удаление evidence не является default optimization. Оригинальные source refs, byte offsets и минимальные доказательства происхождения сохраняются. Уменьшается дублирующая материализация производных записей, а не уникальные свидетельства.

## 6. Целевая физическая организация RFS2

Данные HEL записываются как версионированные tensor objects, сгруппированные в именованные логические shards. Все durable payloads находятся в .rfs2; FamilyGraph содержит typed version/dependency refs, а его manifest/каталог может быть материализован из RFS2 revision artifact.

### 6.1 Domain graph payloads

Для каждого immutable graph segment:
- graph.nodes.id — стабильные domain IDs;
- graph.nodes.kind — type IDs;
- graph.nodes.flags — lifecycle/status flags;
- graph.nodes.label_offsets + graph.nodes.labels_utf8 — labels без повторения длинных строк в каждой relation;
- graph.edges.src, graph.edges.dst, graph.edges.kind, graph.edges.role, graph.edges.weight — типизированные adjacency columns;
- graph.composites.left, graph.composites.right, graph.composites.output, graph.composites.depth — recursive composition rules;
- graph.index.* — sorted/CSR-style lookup indexes, адресуемые по chunk/segment;
- graph.manifest — schema version, record counts, source revision, exact payload hashes и codec declarations.

Конкретные dtype/shape/packing фиксируются versioned HEL graph schema до реализации. Не хранить все таблицы как одну SQLite image или один непрозрачный blob, если их можно представить самостоятельными адресуемыми RFS2 tensors.

### 6.2 Evidence и контекст

- оригинальные UTF-8 bytes / token sequence slices — addressable U8 payloads;
- source identity, source SHA-256, license/attribution, language и split — provenance metadata;
- paragraph/sentence/token byte spans — compact offset tensors;
- occurrence → domain/sense refs — integer arrays;
- contexts связываются с источниками и сегментами через typed IDs/refs, а не копируют текст в каждую запись;
- частичное чтение идёт через нужные RFS2 chunks, а не материализацию всех строк.

### 6.3 Sparse relation parameters

Параметр relation хранится в columnar tensors:
- source domain ID;
- role ID;
- feature domain ID;
- weight;
- positive/negative counts или masses;
- optimizer state, если выбранный optimizer его требует.

Ключи сортируются детерминированно. Worker contributions сначала агрегируются по ключу внутри своего локального batch, а не создают отдельный persistent event row на каждое повторение. Источник/подтверждение сохраняется в компактных evidence refs и source-level counts.

### 6.4 Генеративный Executor

Параметры генератора и его состояние хранятся как отдельные именованные RFS2 tensors:
- param.*;
- optimizer.* при наличии optimizer state;
- state.rng.*;
- state.training.*;
- model.config и typed compute manifest;
- tokenizer/byte encoding revision и data source hashes.

Ни .pt, ни .sqlite3, ни ad hoc checkpoint sidecar не могут быть единственным источником истины для trained weights или resume state. Экспорт в сторонний формат допускается только как производный interoperability artifact, не canonical state.

## 7. Incremental RFS2 write path

Текущий Writer создаёт immutable archive; произвольного in-place append в середину готового .rfs2 нет. Поэтому обучение использует append-by-revision:

1. Текущая активная revision состоит из неизменяемых RFS2 segments и FamilyGraph refs.
2. Worker читает frozen revision через read-only RFS2Reader, загружает только нужные chunks/subgraphs в ограниченный working set.
3. Worker накапливает bounded arrays/columnar deltas и пишет собственный временный .rfs2 shard; он не клонирует базовую память.
4. Coordinator проверяет schema, checksums, source provenance, domain ID ranges, candidate validity и resource limits.
5. Coordinator объединяет отсортированные worker deltas через batched/k-way merge в новый RFS2 revision/segment; не переносит миллионы Python rows поштучно.
6. FamilyGraph новой revision ссылается на прежние неизменяемые segments и новые payloads. Parent revision не переписывается.
7. Новый archive/Family revision проходит integrity и semantic schema gates.
8. Active generation pointer публикуется атомарно только после успешной проверки.
9. Старые revisions остаются доступны для pinning/rollback. Compaction и garbage collection — отдельные операции по reachability/retention policy.

Worker scratch может быть временным RFS2 artifact, но только в отдельном scratch path. Успешные shard artifacts либо входят в новую Family revision, либо удаляются после проверки коммита. Незавершённые shards имеют manifest статуса и могут быть переиспользованы только после полной валидации входного queue hash и shard completion.

## 8. Workers и память

Запрещается создавать полный seed graph copy в каждом worker.

Worker input:
- URI и immutable revision ID исходного RFS2 archive/family;
- frozen graph/schema revision;
- bounded document/span batch;
- локальный compact delta accumulator;
- output RFS2 shard path.

Общие неизменяемые файлы читаются несколькими процессами как read-only source. ОС может совместно кэшировать файловые страницы; Python не создаёт независимую копию всего graph. Worker не строит graph-sized Python dict. Любые локальные caches имеют явный максимальный размер и включены в memory budget.

Resource planner обязан учитывать:
- worker private bytes / peak RSS измеренные по той же нагрузке;
- shared mapped/read-only bytes отдельно от private memory;
- Python object overhead и temporary arrays;
- RFS2 decode buffers;
- per-worker delta buffer;
- coordinator merge workspace;
- CUDA context, temporary tensors и VRAM;
- safety reserve и текущую занятость системы.

SQLite cache_size не является оценкой полного worker memory. Resource admission использует наблюдаемые per-worker peaks и bounded allocation sizes, а не base_db_size / 8 с искусственным потолком.

## 9. Скорость обучения

Главные узкие места DG 0.4:
1. Python per-token SQL reads/writes и множество secondary indexes;
2. дублирующая materialization токеновых context_members и graph edges;
3. отдельный worker seed DB на каждого процесса;
4. serial reducer с Python row-by-row upserts;
5. полная SQLite backup и последующая упаковка всей базы в каждый checkpoint;
6. загрузка всех composites в Python dict при каждом предложении — устранена в hotfix ветке bounded lookup cache.

Целевой fast path:
- потоковая токенизация/наблюдение;
- векторизованные и batch-level aggregations;
- bounded in-memory active subgraph;
- sorted columnar RFS2 shard writes;
- batched merges по sorted IDs;
- sparse parameter updates по уникальным relation keys одного batch;
- GPU только для реальных dense/sparse numerical kernels, а не ради записи/чтения архива;
- checkpoints как новые небольшие RFS2 deltas, без повторного копирования полной памяти.

Метрики обязательны: documents/s, tokens/s, unique relation updates/s, worker private peak bytes, shared read working set, reducer throughput, bytes written per source MB, RFS2 metadata overhead, cold/warm read amplification, checkpoint latency и VRAM peak. Worker count не увеличивается, если это снижает total throughput из-за memory/IO contention.

## 10. Генерация — обязательная способность HEL

HEL должна генерировать новые последовательности, а не только возвращать найденные предложения или выбирать PRECEDES links из evidence.

В репозитории есть отдельный эксперимент HEL Fractal 0.2 200M:
- raw UTF-8 byte autoregressive objective;
- next_byte_logits;
- next-byte sampling;
- модельные параметры и RNG в именованных RFS2 tensor objects.

Его checkpoint path лучше соответствует RFS2-native принципу, но модель фиксирует width=4080 и context_bytes=256, обучение/качество/peak VRAM на GTX 1650 не подтверждены. Это полезный генеративный Executor baseline, не полная dynamic-growth architecture.

DG 0.5 graph-link continuation показал несвязные продолжения и **не является конечным HEL generator**. Его нельзя считать достаточной языковой моделью.

Целевой HEL generation stack:
1. context resolver формирует релевантный подграф/последовательность, сохраняя неоднозначность и provenance;
2. trainable generative Executor оценивает следующее слово/byte/domain action по контексту;
3. decoder генерирует новые tokens/bytes с контролем EOS, пунктуации, повторов и контекстных ограничений;
4. critic проверяет связность, соответствие контексту, grounding и неопределённость;
5. retrieval/evidence используются для grounding, но generated continuation не является копированием retrieval result;
6. генераторные параметры и generation lineage хранятся только в RFS2.

Фиксированная byte-level Fractal 0.2 может оставаться специализированным trainable decoder для базового запуска, но динамическая HEL должна в перспективе использовать variable-shape recursive domains/context and bounded execution budgets, а не превращать width и context_bytes этой модели в глобальные ограничения HEL.

## 11. Самоулучшение — контролируемый lifecycle

В vision HEL цель — проверяемый цикл гипотеза → проверка → коррекция → новая ревизия. Самоулучшение не равно бесконтрольной мутации опубликованных параметров или накоплению произвольных новых доменов.

Новый цикл:
1. Observe: зарегистрировать ошибку, неопределённость, новый опыт или низкое качество генерации.
2. Analyze: локализовать residual/error в generation, context resolution, memory graph или Executor.
3. Discover: выявить повторяемую структуру/причину и оценить novelty, evidence independence и полную стоимость.
4. Propose: сформировать isolated candidate — graph delta, operator/payload delta, decoder training candidate или новый expert.
5. Train: использовать только разрешённые source data с provenance/license, held-out split и reproducible config.
6. Critic / Validate: независимые quality gates по RU/EN/ZH, generation, retrieval/grounding, regression, safety и resource budget.
7. Commit: кандидат пишет новые RFS2 payloads и получает новую Family revision, не перезаписывая активную.
8. Publish: активируется только после полного gate; иначе candidate остаётся quarantined/unpublished.
9. Rollback: предыдущая revision сохраняется и может быть восстановлена.

В существующем rfs2/learning_pipeline.py уже есть каркас controlled candidate lifecycle с required gates provenance/schema/held-out quality/regression/safety/resource budget. Он ожидает доверенные train/evaluate callbacks и не публикует кандидаты автоматически. Это каркас, который нужно соединить с HEL generative Executor и RFS2 data revisions, а не готовый self-training system.

rfs2/hel_memory.py — reference-only in-memory catalog ссылок на data refs; он не является физическим persistent store для weights/raw context. Его можно использовать как логическую границу каталога, но durable catalog/payloads должны быть восстановимы из RFS2 artifacts.

hel/experimental_core_starter__rfs2_adapter.py прямо обозначен как placeholder. Его нельзя считать рабочей интеграцией.

## 12. Миграция уже накопленного состояния DG 0.4

Миграция — read-only export из старого источника, не продолжение его SQLite training path.

1. Зафиксировать последнюю успешно закоммиченную DG4 revision: batch 3, global queue cursor 25/57.
2. Сохранить latest.rfs2, FamilyGraph metadata, manifest, dataset queue hash и исходные corpus refs.
3. Не импортировать batch 4 worker .work содержимое как canonical memory: batch 4 не был закоммичен. Оно только scratch и должно быть отдельно inventory/reusable-work validated.
4. Открыть legacy SQLite в read-only режиме как migration source.
5. Потоково выгрузить canonical domains, composites, relation weights, source refs, evidence spans, contexts и relations в typed RFS2 shards с counts/hash.
6. Построить sorted indexes/adjacency indexes из этих payloads.
7. Сверить старые/новые row counts, source hashes, parameter keys, graph reachability и выборочные inspect/retrieval results.
8. Записать migration report и новую FamilyGraph revision, ссылающуюся на все RFS2 artifacts.
9. Повторно открыть новую revision только через RFS2 Reader/HEL Executor, проверить integrity/schema и resumable cursor.
10. Только после подтверждения migration acceptance можно архивировать/удалять SQLite legacy artifacts и worker scratch по отдельной безопасной процедуре.

До завершения migration старая SQLite DB — единственный legacy export source. Её не удалять и не запускать над ней VACUUM.

## 13. Правила пространства на диске

- Canonical weights/state/memory: только .rfs2 payloads + versioned FamilyGraph references.
- Worker output: RFS2 delta shards, bounded scratch; ни одной full seed copy.
- Checkpoint: incremental RFS2 revision; никакого SQLite image tensor.
- Derived indexes: regenerable from RFS2 and either retained as compact RFS2 index tensors or rebuilt into bounded RAM cache.
- Stale worker scratch: удалять только после проверки, что его revision не закоммичена и source queue позволяет детерминированно пересобрать delta.
- Legacy SQLite: read-only migration source until acceptance, then archived outside active HEL data path.
- Не удалять пользовательские checkpoint, source data, .work, model environments и DLL вручную без инвентаризации и подтверждения назначений.

## 14. Реализационные этапы и acceptance gates

### N0 — freeze legacy DG4
- прекратить новые training commits через SQLite-canonical path;
- сохранить последнюю успешную DG4 checkpoint и source corpus;
- inventory всех .work / .preserved и временных файлов.

**Gate:** точная последняя committed revision и полный source provenance известны.

### N1 — initial RFS2-native storage substrate
- добавлен `rfs2/hel_native_store.py`: `RFS2HelStore` и потоковый `TensorPayload`;
- каждая запись создаёт immutable revision archive; существующая revision не перезаписывается;
- FamilyGraph envelope хранится внутри RFS2 как отдельный U8 tensor, без JSON sidecar и внешнего HEAD-файла;
- cumulative `tensor_heads` разрешает неизменённые тензоры напрямую из родительских архивов, без копирования payload;
- integrity проверяется до публикации revision; ссылки проверяют URI, dtype, shape и SHA-256;
- старый DG4 CLI entrypoint остановлен, чтобы случайно не запустить новую SQLite-canonical тренировку;
- это storage primitive, а не готовая HEL graph schema, migration или training runtime.

**Gate:** локальная проверка round-trip/целостности и нагрузочная оценка должны быть выполнены отдельно; до этого runtime acceptance не заявляется.

### N2 — RFS2 HEL graph schema + reader
- versioned typed payload schema;
- variable-shaped domain/edge/parameter/evidence arrays;
- selective chunk/index access;
- no SQLite persistence.

**Gate:** round-trip exactness, integrity, unknown schema fail-closed и bounded read memory.

### N3 — RFS2 worker delta path
- immutable shared RFS2 base;
- no worker seed database copy;
- local bounded columnar observation buffers and RFS2 delta shards;
- sorted/batched coordinator merge;
- resource telemetry based on private peak memory.

**Gate:** все workers consume identical frozen revision; deterministic delta merge; failed shard не меняет active revision; measured memory no longer scales as N × seed graph size.

### N4 — migration DG4
- export/verify graph and weights from legacy checkpoint;
- preserve evidence/provenance;
- FamilyGraph lineage and rollback.

**Gate:** graph statistics, hashes, source references and retrieval parity are verified against legacy source for the defined migration scope.

### N5 — RFS2-native generative Executor
- integrate/reuse Fractal 0.2 autoregressive objective and generation where applicable;
- separate trainable weights/state as RFS2 tensors;
- variable graph/context resolver integration;
- native generation and independent evaluation.

**Gate:** reproducible train/resume/generate using only RFS2 checkpoint state; held-out generation metrics and qualitative review.

### N6 — controlled self-improvement
- integrate error/residual analysis, semantic discovery, candidate creation, held-out evaluation and Family revision publication;
- reuse controlled learning lifecycle contracts from rfs2/learning_pipeline.py;
- rollback and candidate quarantine.

**Gate:** a candidate cannot replace active HEL without all required gates; no regression on protected RU/EN/ZH/generation/retrieval suites.

### N7 — performance and storage planner
- measured cost model for chunk size, codec, segmenting, active working set and compaction;
- no fixed global model width/layer count/vocabulary/context cap in Dynamic Growth architecture;
- budgets constrain each execution, not model structure.

**Gate:** measured reduction in bytes per source MB, worker private peak, training wall-time and checkpoint overhead without evidence loss or quality regression.

## 15. Non-goals / claims not allowed

- Do not claim DG4 already performed general Russian language learning or self-improvement.
- Do not claim DG5 graph-link continuation is a capable language generator.
- Do not claim Fractal 0.2 training/quality/GTX1650 peak VRAM passed before actual local evidence.
- Do not treat all RFS2 references as semantic DOMAIN_REF or assume unsupported Reader behavior.
- Do not remove evidence solely to shrink files.
- Do not mutate active HEL parameters on the basis of its own generated text without independent validation.
- Do not call a design, static review, or code presence a passing runtime/performance acceptance.

**Главная цель:** HEL — генеративная саморазвивающаяся когнитивная система; RFS2 — её canonical storage/versioning/runtime substrate. Данные и веса должны расти как проверяемые, адресуемые и версионируемые RFS2 objects, а не как размножающиеся строки и копии SQLite.
