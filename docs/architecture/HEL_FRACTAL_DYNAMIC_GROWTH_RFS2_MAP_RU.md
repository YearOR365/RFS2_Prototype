# HEL Fractal Dynamic Growth — карта интеграции с RFS2

**Статус:** F1 — статическая карта; исходники только прочитаны.  
**Базовая ревизия:** feature/hel-fractal-training-prototype-2026-12-27, commit bc811c7204563936c0adabe86401a25e4cb34cf91c67dfa665f59c55b428fe37.  
**Дата:** 2026-12-27

## 1. Назначение

Документ фиксирует, где HEL Dynamic Growth должна использовать существующий RFS2, а где требуется новая реализация. Он предотвращает четыре архитектурные ошибки:

1. Запись произвольного JSON в metadata .rfs2 не делает его исполняемым графом.
2. Существующий .rfsrf REF не является DOMAIN_REF.
3. RFS2 Fractal Pattern Discovery для tensor blocks не является семантическим анализатором текста или понятий.
4. Family Compute Graph и когнитивный граф HEL не являются одним и тем же графом.

Карта статическая. Код не изменяется и ни один runtime path не объявляется готовым только потому, что его можно описать в manifest.

## 2. Слои и существующая реализация

### 2.1. RFS2 .rfs2 Archive

Основные файлы:

- rfs2/format.py
- rfs2/writer.py
- rfs2/reader.py
- rfs2/codecs.py

Точки входа и ограничения:

| Элемент | Существующее поведение | Роль для HEL Dynamic Growth |
|---|---|---|
| RFS2Writer | Пишет manifest, tensor descriptors, chunks и индекс; поддерживает tensor stream | Хранить переменные payloads доменов, параметров и checkpoints как поддерживаемые tensor objects |
| RFS2Writer._store_piece | Кодирует и дедуплицирует одинаковые физические pieces по ключу содержимого/codec | Использовать для физической дедупликации идентичных chunks; не объявлять это semantic reuse |
| RFS2Reader._load_metadata | Проверяет формат, manifest и tensor/chunk descriptors; в исследованной ревизии требуется format_version 2.0 | Читать и проверять payloads; не поручать старому Reader интерпретацию неизвестного графового языка |
| read_chunk / iter_tensor_chunks / read_tensor | Физическое чтение и декодирование chunks | Базовый путь чтения payloads; выборочное чтение не равно интерпретации семантического домена |

Manifest .rfs2 содержит модельные metadata, но RFS2Reader не превращает произвольное поле representation_graph в исполняемый RFS2 Compute Graph. Новая семантика требует отдельной версии и реализации, а не только дополнительного JSON.

Для первой версии HEL Dynamic Growth физические payloads доменов и параметров могут храниться как самостоятельные tensor objects с variable shape. Сам логический graph хранится отдельно, с версией и digest, пока не утверждён совместимый формат его размещения.

### 2.2. RFS Recursive Family Graph (.rfsrf)

Файл:

- rfs2/recursive_family.py

Формат, исследованный на базовой ревизии: RFSRF1 / FORMAT_VERSION=1.

Поддерживаемые операции:

- SPLIT — рекурсивно разбивает tensor region;
- LEAF — содержит самостоятельный encoded tile;
- XOR — восстанавливает target tile из base и bytewise XOR delta;
- REF — повторно использует идентичный leaf.

Точки расширения:

| Элемент | Действующая роль | Требование к HEL |
|---|---|---|
| RFSRecursiveFamilyWriter._build_pair_region | Рекурсивное разбиение Base/Target и выбор XOR или full leaf | Может служить основой физического version delta; не является semantic graph builder |
| _store_leaf | Кодирует leaf, сохраняет digest/CRC, создаёт REF при идентичном содержимом | Сохранить точное значение REF; не перегружать его смысловой близостью |
| _encode_leaf | Вызывает текущий lossless leaf codec | Кодировать самостоятельные payloads и exact residuals |
| RFSRecursiveFamilyReader._validate_manifest | Проверяет структуру и операции версии RFSRF1 | Неизвестные новые операции должны быть отклонены; расширение требует новой schema/version |
| _validate_node_dag | Проверяет зависимости и циклы | Основа для будущей проверки ацикличных data dependencies |
| _read_node_bytes | Диспетчеризация REF/LEAF/XOR/SPLIT и региональное восстановление | Естественная точка будущего reader extension, но DOMAIN_REF ещё не реализован |
| read_region_bytes / read_region | Выборочное восстановление региона | Важная основа будущего bounded region resolver |

**Запрет:** нельзя добавлять DOMAIN_REF, TRANSFORM или семантические Concept nodes в manifest RFSRF1 и считать, что старый Reader поймёт их. Для новой физической семантики нужна новая версия формата, валидатор и Reader с fail-closed поведением.

### 2.3. RFSREC W16.0

Файл:

- rfs2/w16_recursive_codec.py

Действующая работа: рекурсивное разбиение матричной области, выбор lossless leaf transforms и кодирование самого leaf. Имеются исследовательские low-rank probes.

Ограничение: трансформ внутри leaf не равен ссылке одного домена на другой. Это codec-функциональность, а не когнитивная память и не семантическая композиция HEL.

### 2.4. Fractal Pattern Discovery

Файл:

- rfs2/fractal_discovery.py

Ключевые элементы:

- FractalBlock — ограниченный регион тензора с dtype/shape/identity;
- DiscoveryConfig — лимиты поиска, fingerprints, размера кандидатов и бюджета;
- FractalPatternDiscoverer.discover — анализирует кандидатов source/target;
- iter_tensor_blocks / iter_safetensors_blocks — выделяют tensor regions для поиска.

Найденное фактическое состояние:

- report имеет status ANALYSIS_ONLY;
- источники упорядочены до target, чтобы предложенные зависимости оставались ацикличными;
- exact source/reference и exact XOR residual кандидаты могут получить признак encoder eligibility, но сам discovery не пишет архив;
- приблизительные residual варианты диагностические и не становятся автоматически encoder-ready;
- discovery не меняет тензоры и не исполняет операторы;
- DOMAIN_REF сам по себе не сокращает FLOPs и не доказывает ускорение;
- low-rank probe не вызывается основным Discovery API без отдельного CLI-параметра.

Это механизм F2 для **тензорных блоков весов**, а не механизм извлечения человеческих понятий. HEL Semantic Discovery должен быть отдельным Executor с другой входной сущностью: episode + context graph + semantic evidence. Он может заимствовать дисциплину cost/evidence/provenance из RFS2 discovery, но не переименовывать FractalBlock в Concept.

## 3. Family Graph и Compute Runtime

В исследованной feature-ревизии присутствуют:

- rfs2/family_graph.py
- rfs2/compute_runtime.py
- docs/architecture/RFS2_FAMILY_COMPUTATION_GRAPH_RU.md

Эти компоненты нельзя считать тождественными .rfsrf. Они связывают версионированный семейный граф, typed data refs и вычислительные узлы.

### 3.1. FamilyGraph

Изученные сущности и методы:

| Элемент | Назначение |
|---|---|
| GraphNode / GraphEdge | Типизированные узлы и связи |
| FamilyGraph.add_data_ref | Добавление data ref для tensor/artifact/token/context/KV-cache/state |
| add_compute_node | Добавление operation/model_executor/agent/expert с executor_id и config |
| add_edge | READS, WRITES, PRODUCES, DEPENDS_ON, CALLS и иные разрешённые типы |
| validate | Проверка структуры, ссылок, связей и ацикличности |
| save / load | Сохранение и проверка graph envelope |
| fork | Создание новой revision поверх предыдущей |

Data Graph и Compute Graph объединены семейным контрактом, но сохраняют разную семантику. Data refs не начинают исполняться как операции.

### 3.2. ComputeGraphRuntime

Изученные компоненты:

- ExecutorRegistry — allowlist доверенных функций;
- DataProviderRegistry — зарегистрированные providers для чтения/записи;
- ComputeGraphRuntime — выполнение control dependencies и вызовов;
- ExecutionBudget / ExecutionContext — бюджеты узлов, вызовов, data reads/writes, памяти и времени;
- request-scoped outputs и trace/provenance.

Runtime не должен исполнять код из JSON или автоматически изменять веса. Мутация модели — отдельный доверенный HEL Executor, который выдаёт предложение, валидирует его и публикует новую revision через контролируемый путь.

### 3.3. Применение в HEL

Планируемая связь:

1. HEL Cognitive Domain Graph хранится как отдельный версионированный artifact с SHA-256 и schema version.
2. FamilyGraph адресует этот artifact через уже предусмотренный typed artifact_ref/context_ref или другой утверждённый тип.
3. Variable-shaped tensor payloads и параметры доменов хранятся как поддерживаемые RFS2 tensor objects.
4. Compute nodes ссылаются на эти объекты через READS/WRITES/DEPENDS_ON и выполняются только зарегистрированными HEL executors.
5. Публикация новой версии графа и новых payloads должна быть атомарной на уровне HEL Runtime/Serving protocol.
6. Позже отдельная версия RFS2 Data Graph/.rfsrf может получить DOMAIN_REF semantics для междоменного восстановления, если будет выполнен полный F0/F1 contract и реализованы reader/writer.

Когнитивный граф не должен подменять physical archive graph. Family Compute Graph не должен содержать неограниченный список семантических утверждений без typed references к их источникам.

## 4. Целевое распределение ответственности

| Сущность | Где живёт | Кто интерпретирует |
|---|---|---|
| Сырые наблюдения | RFS2 artifact/tensor objects и Episode metadata | HEL Observation Executor |
| Концепты и семантические отношения | HEL Cognitive Domain Graph, версионированный artifact | HEL Semantic Resolver |
| Parameter payload домена | RFS2 tensor objects | HEL Model Executor |
| Идентичность и история версий данных | RFS2 Data/Family contracts | Reader / Family Runtime |
| Вычислительная зависимость | Family Compute Graph | ComputeGraphRuntime |
| Операционная логика | Registered executor implementation | ExecutorRegistry |
| Physical exact reuse | RFS2 chunks / RFSRF1 REF | соответствующий Reader |
| Междоменное восстановление через transform/residual | Только будущая versioned schema | будущий Fractal Data Resolver |
| Рабочий набор, cache, CPU/GPU dispatch | Runtime / Planner / Backend | зарегистрированные providers и executors |

## 5. Версионные и целостностные требования

Любой HEL domain artifact должен включать:

- format marker и schema_version;
- graph revision и parent_revision;
- стабильные domain_id и domain_revision;
- typed refs с object/version/tensor/region identity, если они относятся к tensor payload;
- SHA-256 для каждого content-addressed payload;
- schema и dtype/layout/shape там, где это применимо;
- transform id + version + входная/выходная schema;
- explicit exactness mode: EXACT или CONTROLLED_LOSS;
- residual format и error contract для CONTROLLED_LOSS;
- evidence refs и provenance для семантических доменов;
- lifecycle event и commit record.

Зависимости валидируются до публикации. Любой отсутствующий источник, digest mismatch, несовместимая schema, неподдерживаемая операция или цикл блокирует публикацию новой revision. Старый checkpoint остаётся доступен для rollback.

## 6. Путь реализации

### D0 — logical HEL graph, без новой физической семантики RFS2

Создать HEL-level versioned domain graph как отдельный artifact, использовать существующие типизированные refs и доверенные executors. Не менять RFSRF1 и .rfs2 manifest schema.

### D1 — variable payload store

Хранить параметрические домены как самостоятельные тензоры переменной формы в .rfs2. Дедупликация одинаковых chunks — физическая оптимизация, не доказательство семантического переиспользования.

### D2 — exact dependency support

До lossy режимов определить полный contract source identity, dependency DAG, integrity, region access, exact transform и exact residual. RFS2 Fractal Weights roadmap F0/F1 остаётся нормативной основой для этого направления.

### D3 — controlled-loss

Только после exact path определить низкоранговые, sparse и quantized payloads с отдельными error contracts. Когнитивная значимость и числовая ошибка не сводятся к одной метрике.

### D4 — native compute

L0: полная реконструкция; L1: выборочное decode/stream; L2: операции непосредственно над компактными refs/residuals. Это разные уровни. Нельзя называть L1 native compact compute.

### D5 — общий Runtime/Planner

HEL Runtime планирует стоимость хранения, чтения, decode, рабочих буферов, вычислений, ошибок и переключения версий. При отсутствии native kernel допустим явный L1 fallback.

## 7. Что уже есть и чего пока нет

| Возможность | Статус по исследованным исходникам |
|---|---|
| RFS2 .rfs2 tensor archive / strict Reader | Существующая реализация |
| RFSRF1 SPLIT/LEAF/XOR/REF | Существующая экспериментальная реализация |
| W16.0 recursive leaf codec | Экспериментальная реализация |
| Tensor Fractal Pattern Discovery | Реализован как ANALYSIS_ONLY |
| FamilyGraph typed data + compute graph | Реализован в исследованной feature-ревизии |
| ComputeGraphRuntime с allowlisted executors/providers | Реализован в исследованной feature-ревизии |
| Полный semantic graph HEL Dynamic Growth | Не реализован |
| Semantic Discovery по episode/context/relations | Не реализован |
| Автоматические birth/split/merge/prune транзакции HEL | Не реализованы |
| Универсальный DOMAIN_REF encoder/decoder в RFSRF1 | Не реализован |
| Native compute по произвольным компактным domain refs | Не реализован |
| Адаптивный HEL Runtime с проверенным lifecycle | Не завершён |

## 8. Запреты интеграции

- Не добавлять новые операции в RFSRF1 без новой версии и Reader.
- Не использовать REF для смыслового сходства.
- Не считать существующий FractalPatternDiscoverer semantic learner.
- Не помещать только JSON representation graph в .rfs2 и не заявлять, что Reader его исполняет.
- Не исполнять графовые узлы как произвольный код.
- Не смешивать семантические изменения с физическим сжатием без независимых контрактов.
- Не называть decode/stream native compute.
- Не считать уменьшение payload автоматическим ускорением inference.
- Не публиковать изменённую когнитивную revision до проверки provenance, целостности и rollback.

## 9. Вывод F1

RFS2 предоставляет нужные архитектурные точки разделения: Archive, Recursive Family, codecs, typed Family Graph, Executor registry, DataProvider registry и ExecutionBudget. Но существующий tensor-domain discovery и будущая семантическая система HEL решают разные задачи.

Самый безопасный первый путь — HEL-level domain graph + обычные поддерживаемые RFS2 payloads + registered HEL executors. Новая физическая DOMAIN_REF semantics остаётся отдельной RFS2 задачей с versioned format path. Это сохраняет согласованность с RFS2 без приписывания старым Reader/Writer возможностей, которых у них нет.
