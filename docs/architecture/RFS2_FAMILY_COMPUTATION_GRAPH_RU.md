# RFS2 Family Graph: объединение графа данных и графа вычислений

**Статус:** первая реализация контракта в feature-ветке. Это инженерная реализация базового графового слоя, а не утверждение о production-ready distributed runtime.

## 1. Архитектурное решение

RFS2 Family Graph должен связывать две семантики в одной семейной модели:

1. **Data Graph** — идентичность, версии, происхождение и адресация данных. Рекурсивное восстановление существующих .rfsrf архивов продолжает использовать операции split, leaf, xor, ref.
2. **Compute Graph** — операции, агенты, эксперты, маршрутизаторы, модельные executors и зависимости между ними.

Это один семейный граф и общий контракт family_id / revision / provenance, но не один набор операций. Data Graph не начинает исполнять агента, а Compute Graph не интерпретирует xor как вычислительную команду.

Новая реализация находится в rfs2/family_graph.py. Она хранит **типизированные ссылки на данные** и вычислительный граф в версии манифеста RFS2-FAMILY-GRAPH. Физическое дерево split/leaf/xor/ref остаётся внутри своего .rfsrf архива и доступно через зарегистрированный data provider. Формат RFSRF1 не изменяется.

## 2. Состав общей графовой модели

### Узлы данных

| Тип | Что адресует |
|---|---|
| tensor_ref | Тензор/веса в архиве или другом provider |
| artifact_ref | Внешний артефакт агента, модели или адаптера |
| token_ref | Точную последовательность token IDs / token bytes |
| context_ref | Блок или фрагмент контекста |
| kv_cache_ref | Версионируемое состояние KV-cache |
| state_ref | Другие сериализуемые состояния и результаты вычислений |

Ссылка содержит provider, URI, ключ, версию, тип данных, опциональные dtype/shape/SHA-256, признаки записи, metadata и provenance. Data provider — явный адаптер приложения; граф не открывает произвольные URI самостоятельно.

### Вычислительные узлы

| Тип | Назначение |
|---|---|
| operation | Детерминированная операция/шаг обработки |
| agent | Версионируемый специализированный агент HEL |
| expert | Эксперт, доступный для MoE-маршрутизации |
| router | Выбор одного или нескольких экспертов |
| model_executor | Исполнитель модели или backend |

У вычислительного узла есть executor_id, версия, capabilities, config, resource estimates и provenance. Для agent/expert также хранятся agent_id, agent_version, lifecycle state, quality score и необязательный hash артефакта.

executor_id — идентификатор реализации, заранее зарегистрированной приложением. Он не является Python import path и не исполняется динамически из JSON.

## 3. Типизированные связи и направление

| Связь | Направление | Семантика |
|---|---|---|
| DATA_DERIVES_FROM | data → data | Производный data resource ссылается на источник |
| DATA_VERSION_OF | data → data | Версия/представление относится к исходному ресурсу |
| READS | compute → data | Вычислительный узел читает ресурс |
| WRITES | compute → data | Вычислительный узел записывает ресурс |
| PRODUCES | compute → data | Вычислительный узел создаёт ресурс/артефакт |
| DEPENDS_ON | compute → compute | Узел-источник зависит от узла-цели |
| CALLS | compute → compute | Узел вызывает другой узел |
| HANDOFF_TO | compute → compute | Передача управления |
| ROUTES_TO | router → agent/expert | Узел является кандидатом конкретного router |

Для control edge направление читается как «source зависит от target»: при выполнении source runtime сначала исполняет его control-зависимости из исходящих рёбер. Поэтому если reader должен увидеть результат writer, создавайте `graph.add_edge("DEPENDS_ON", reader_node_id, writer_node_id)` — потребитель зависит от производителя, а не наоборот. Само совпадение READS и WRITES data refs не создаёт причинно-следственную зависимость.

WRITES/PRODUCES допустимы только для data reference с writable=True. Исполнитель обязан вернуть ExecutionProduct с явным словарём записей по node ID; незаявленные записи запрещаются.

Для control edges и ROUTES_TO проверяется отсутствие циклов. Для связей происхождения данных проверяется отдельный DAG. Тем самым циклы в вычислительном управлении и циклы lineage не смешиваются.

## 4. Версии и сохранение Family Graph

Формат sidecar-манифеста:

- format = RFS2-FAMILY-GRAPH;
- schema_version = 1;
- family_id;
- revision;
- parent_revision;
- metadata;
- типизированные nodes и edges;
- SHA-256 канонического JSON manifest.

FamilyGraph.fork("r2") создаёт новую ревизию с parent_revision на предыдущую, копируя узлы и связи. Сохранение выполняется через временный файл и атомарную замену. load() проверяет SHA-256, формат и всю структурную семантику перед передачей графа runtime.

Версионирование sidecar graph не заменяет версионирование данных в .rfsrf; data reference явно включает собственную версию источника. Так связываются revisions graph, agent versions и data/archive versions.

## 5. Agent lifecycle и безопасное расширение системы

rfs2/agent_registry.py реализует неизменяемую идентичность agent_id@version и состояния:

candidate → validated → published → deprecated

Также возможен переход в rejected. Повторно использовать тот же ключ версии для другого артефакта нельзя.

add_candidate() требует artifact URI, SHA-256, executor ID, capabilities и provenance. record_validation() принимает внешний evidence envelope с шестью обязательными gates:

- provenance;
- schema;
- held_out_quality;
- regression;
- safety;
- resource_budget.

Все шесть должны иметь значение True, чтобы версия перешла в validated. При провале хотя бы одного gate версия получает rejected. publish() принимает только validated, а предыдущая активная версия того же агента переводится в deprecated. rollback() может снова активировать ранее опубликованную и прошедшую gates версию.

Каталог не обучает агента, не собирает данные и не создаёт validation evidence самостоятельно. Эти операции относятся к будущему HEL learning pipeline. Поля gates — контракт публикации; они не означают, что проверки уже выполнены в этой ветке.

Каталог синхронизирован только внутри процесса. JSON persistence атомарен на уровне файла, но это ещё не durable multi-process coordinator с CAS epoch/fencing. Для нескольких рабочих процессов потребуется отдельный serving catalog.

## 6. MoE routing

rfs2/moe.py содержит прозрачный deterministic baseline:

1. исключает версии, которые не published;
2. исключает недоступных экспертов;
3. проверяет все required capabilities;
4. применяет жёсткие ограничения latency, memory, cost, minimum quality и reliability;
5. рассчитывает взвешенный score по capability, quality, latency, memory, cost и reliability;
6. выбирает top_k с устойчивым детерминированным tie-break.

Это не обученная gating network. Весовые коэффициенты и политика маршрутизации заменяемы; обученный router может быть добавлен позже как отдельный зарегистрированный executor, не меняя контракт графа.

## 7. Compute runtime

rfs2/compute_runtime.py предоставляет:

- ExecutorRegistry — allowlist доверенных приложением функций;
- DataProviderRegistry — allowlist readers/writers для data providers;
- ComputeGraphRuntime — выполнение control dependencies и вычислительных узлов;
- ExecutionBudget — предел узлов, глубины, executor calls, wall time и оценочной working memory;
- ExecutionContext — request-scoped outputs, маршрутные решения, cancellation hook и usage metrics;
- ExecutionProduct — результат плюс явно объявленные записи в data resources.

Подпись executor handler:

    handler(ComputeRequest) -> result | ExecutionProduct

Runtime сначала валидирует граф, затем проходит зависимости и data reads, вызывает только заранее зарегистрированный executor и проверяет каждую запись по WRITES/PRODUCES. Для agent/expert требуется опубликованная активная версия в AgentCatalog; сверяются executor ID и, если указан, artifact SHA-256.

Для router разрешены только связанные через ROUTES_TO агенты/эксперты. Из них выбираются только активные опубликованные версии. Несколько выбранных экспертов исполняются последовательно. Если задан aggregation_executor_id, объединение результатов также производится только зарегистрированным executor. Иначе runtime возвращает outputs экспертов вместе с решением маршрутизатора.

### Ограничения первой реализации runtime

- Исполнение синхронное и последовательное; параллельный scheduler ещё не реализован.
- Data providers и executors — интеграционные точки приложения, а не встроенная реализация RFSRF/HEL adapters.
- Working-memory budget основан на оценках узлов и текущем стеке исполнения; это не измерение фактической RAM/VRAM процесса. Выходные объекты могут жить дольше резерва узла.
- Каталог агентов process-local; distributed locking, leases, request pinning и crash recovery сюда не входят.
- Runtime не запускает код из графа, не обучает модели и не меняет веса самостоятельно.
- Встроенный MoE router — deterministic baseline; нет learned routing policy или экспериментов с качеством.

Эти ограничения должны быть закрыты на следующих слоях HEL/RFS2 Runtime и Serving, а не маскироваться под возможности текущего графа.

## 8. Минимальный пример сборки графа

~~~python
from rfs2.family_graph import FamilyGraph

graph = FamilyGraph(
    family_id="hel-core",
    revision="r1",
    metadata={"system": "HEL", "purpose": "cognitive-compute-family"},
)

graph.add_data_ref(
    "weights.embed",
    provider="rfsrf",
    uri="models/hel/weights.rfsrf",
    key="model.embed_tokens.weight",
    version="base",
    data_kind="tensor",
    dtype="F16",
    shape=[32000, 2048],
)

graph.add_compute_node(
    "expert.reasoning.v1",
    node_type="expert",
    executor_id="hel.expert.reasoning",
    agent_id="reasoning",
    agent_version="1",
    capabilities=["reasoning", "planning"],
    status="published",
    quality_score=0.91,
    resources={
        "estimated_latency_ms": 180,
        "estimated_memory_bytes": 536870912,
        "cost_units": 1.0,
    },
)

graph.add_router_node(
    "router.cognition",
    top_k=2,
    routing={
        "required_capabilities": ["reasoning"],
        "max_latency_ms": 500,
        "max_memory_bytes": 2147483648,
        "min_quality": 0.75,
    },
)
graph.add_edge("ROUTES_TO", "router.cognition", "expert.reasoning.v1")
graph.add_edge("READS", "expert.reasoning.v1", "weights.embed")

graph.validate()
graph.save("hel.family-graph.json")
~~~

Перед исполнением агент должен существовать как активная опубликованная версия в AgentCatalog, его executor должен быть зарегистрирован в ExecutorRegistry, а provider rfsrf — в DataProviderRegistry.

## 9. Файлы первой реализации

| Файл | Ответственность |
|---|---|
| rfs2/family_graph.py | Типизированные узлы/связи, lineage, ревизии, JSON envelope, SHA-256, атомарное сохранение |
| rfs2/family_catalog.py | Immutable revisions per family, parent-lineage validation, validation gates, active head, publication/deprecation/rollback |
| rfs2/agent_registry.py | Версии агентов, validation evidence, публикация, deprecation и rollback |
| rfs2/moe.py | Детерминированная маршрутизация по capabilities/quality/resources |
| rfs2/compute_runtime.py | Исполнитель графа, registry, data providers, budgets и request context |
| rfs2/__init__.py | Ленивые импорты публичных компонентов |

Существующие rfs2/recursive_family.py, .rfsrf, .rfs2, .rfsrec и HEL-specific code path не переопределяются этой реализацией.

## 10. Реализация и следующая граница

В feature-ветке `feature/rfs2-family-compute-graph-2026-12-26` уже реализованы базовые интерфейсы и process-local integration path:

1. `RFSRFDataProvider`, `RFS2ArchiveDataProvider`, `RFS2FamilyXORDataProvider` и allowlisted blob provider дают ленивые tensor/blob views с hash/schema checks.
2. `ModelContract` / `ModelExecutorAdapter` связывают точные tensor parameter names с Family Graph data refs и доверенным backend callback.
3. `TokenizerRegistry`, `ModalityAdapterRegistry`, `ContextCatalog` и `KVCacheCatalog` фиксируют tokenizer identity, modality adapter manifest, token offsets/context budgets и KV compatibility/leases.
4. `AgentCatalog` / `LearningPipeline` разделяют training и held-out evaluation sources, требуют provenance и шесть acceptance gates, а публикацию выполняют только отдельной командой.
5. `MoERouter` / `ComputeGraphRuntime` выполняют budget-aware routing и явные executor calls по типизированному DAG.
6. `HELController` ведёт bounded reasoning → critic → refine loop поверх DAG; `HELService` / `HELServingRegistry` pin-ят generation, проверяют graph/model/agent identity и поддерживают drain/rollback.
7. `HELRuntime` собирает providers, catalogs, executors, model adapters, modality handlers, learning pipeline и serving facade в один application runtime.

Подробные модули, примеры и ограничения: [Implementation Status](RFS2_FAMILY_COMPUTATION_GRAPH_IMPLEMENTATION_STATUS_RU.md), [HEL Runtime Quickstart](HEL_RUNTIME_QUICKSTART_RU.md), [HEL Runtime Integration](HEL_RUNTIME_INTEGRATION_RU.md), [HEL Serving Lifecycle](HEL_SERVING_LIFECYCLE_RU.md).

Следующие реальные этапы — подключить целевой trained HEL model/backend и tokenizer artifacts; подключить image/audio/video/document encoder/decoder модели; реализовать фактические training/evaluation jobs и независимые quality datasets; добавить learned MoE gate, concurrent scheduler и measured RAM/VRAM accounting; затем distributed multi-process AgentCatalog/KV-cache/ServingRegistry с CAS/fencing, cross-process locks, lease renewal и crash recovery. HELRuntime уже объединяет local catalog metadata в один manifest-committed checkpoint.

Эта граница сохраняет ключевую идею: Family Graph — общая инфраструктура памяти и вычислений HEL, при этом data reconstruction и compute execution остаются отдельными типизированными доменами. Текущая ветка — реализация интеграционных контрактов и in-process baseline, не production certification. Тесты в этом implementation pass не добавлялись и не запускались.
