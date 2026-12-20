# RFS2 — Recursive Fractal Storage 2
## Исследовательская концепция и сквозная дорожная карта

**Каноническое название:** **RFS2 — Recursive Fractal Storage 2**  
**Русское название:** «Рекурсивное фрактальное хранилище, второе поколение архитектуры».  
**Базовое имя архитектуры:** **RFS — Recursive Fractal Storage**.  
**Назначение документа:** зафиксировать исходную исследовательскую идею RFS2 и связать её с проверяемой последовательностью разработки.  
**Статус:** vision / research roadmap. Описанные направления — целевые области исследования, а не утверждение, что они уже реализованы.

---

## 1. Определение

**RFS2 (Recursive Fractal Storage 2) — второе поколение архитектуры рекурсивного фрактального хранения данных.**

- **R — Recursive:** рекурсивное.
- **F — Fractal:** фрактальное.
- **S — Storage:** хранилище.
- **2:** второе поколение архитектуры.

Мы разрабатываем **RFS (Recursive Fractal Storage)** — экспериментальную архитектуру для рекурсивного представления, сжатия, хранения, адресации, восстановления и использования данных, необходимых для работы моделей искусственного интеллекта.

Слово «фрактальное» описывает исследуемый принцип самоподобного многоуровневого представления: крупный объект состоит из областей, области — из подобластей, а листья могут независимо храниться, кодироваться, переиспользоваться и восстанавливаться. Это архитектурная метафора и принцип проектирования; математическую фрактальную размерность или строгую фрактальную геометрию не следует заявлять без отдельного определения и доказательства.

## 2. Центральная идея

Традиционный подход часто хранит каждую версию модели, каждый фрагмент контекста и каждое вычислительное состояние как самостоятельные, изолированные массивы данных.

RFS исследует альтернативу: представлять данные в виде **единого логического многоуровневого графа**. Его элементы могут содержать:
- базовые блоки данных;
- рекурсивные разбиения на независимо адресуемые области;
- ссылки на общие или повторяющиеся фрагменты;
- разницы между версиями;
- независимо восстанавливаемые участки;
- точные или приближённые представления с явно объявленными контрактами.

Единый граф — это прежде всего общая модель адресации, зависимостей и восстановления. Это **не требование** немедленно поместить все домены в один физический файл или заставить их использовать один codec. Для весов, текста, контекста и KV-cache могут потребоваться разные физические контейнеры, метаданные, политики и специализированные кодеки, совместимые с общей архитектурой.

**Ключевая гипотеза:** модельные веса, контекст, токены и вычислительные состояния можно представить в единой рекурсивной структуре, чтобы уменьшить избыточное хранение и перемещение данных, обеспечить выборочный доступ и в перспективе выполнять часть операций непосредственно над компактным представлением.

## 3. Жизненный цикл данных ИИ: пять исследовательских доменов

### 3.1. Веса моделей

Цель:
- хранить семейства родственных моделей и checkpoint без многократного дублирования;
- переиспользовать одинаковые блоки и фрагменты;
- представлять изменения версиями, ссылками и Delta;
- восстанавливать только нужные тензоры или области тензоров;
- передавать данные в Executor потоково, с контролем RAM/VRAM.

Текущая точка опоры — существующие RFS2 Archive, формат .rfsrf и W15/W16 Runtime. Они являются первым реализуемым доменом, но пока не покрывают весь замысел RFS.

### 3.2. Входящие данные и токены

Цель:
- представлять текстовые последовательности и token IDs как адресуемые сегменты;
- находить точные повторения, общие префиксы и повторяющиеся фрагменты;
- использовать рекурсивное разбиение и переиспользование сегментов;
- точно восстанавливать исходное содержимое и исходную последовательность токенов.

Обязательные метаданные: tokenizer identity/version, vocabulary/merges или ссылка на них, специальные токены, правила нормализации, исходная кодировка и границы сегментов. Token IDs нельзя интерпретировать без конкретного tokenizer contract.

Первый этап этого домена должен быть lossless: одна и та же последовательность входного текста и токенов должна восстанавливаться точно. Semantic compression — отдельный последующий режим, не замена точного хранения.

### 3.3. Контекст

Цель:
- хранить контекст и историю взаимодействия иерархически;
- разбивать длинные последовательности на адресуемые смысловые и структурные фрагменты;
- извлекать и раскрывать только нужные области;
- сохранять ссылки на исходные сообщения, документы, позиции и происхождение каждого фрагмента;
- поддерживать несколько представлений одного контекста: исходное, индексное, summary/semantic.

Summary или извлечённый semantic fragment не должен подменять оригинал. Для каждого производного фрагмента нужны provenance, связь с исходником и ясное указание, является ли он точной копией, индексом или lossy-представлением.

### 3.4. Вычислительные состояния

Исследовать рекурсивное хранение, сжатие и повторное использование:
- KV-cache;
- промежуточных tensor states;
- состояний prefill/decode;
- других повторно используемых данных вычислительного контура.

Для KV-cache обязательны точные условия совместимости: модель и её версия, слой, head layout, dtype, позиционные параметры/RoPE, attention masks, token prefix, batch semantics, adapter/LoRA и иные факторы, влияющие на состояние. Совпадения байтов недостаточно, если семантика состояния различается. Повторное использование между запросами разрешается только после доказательства совместимости и корректности.

### 3.5. Выполнение

Цель:
- создавать Runtime, способный адресно получать данные из рекурсивной структуры;
- декодировать только необходимые блоки/области;
- передавать их вычислителю потоково и по мере потребности;
- исследовать операции непосредственно над компактным представлением, не восстанавливая заранее всё хранилище;
- управлять CPU/GPU staging, cache, memory budget и жизненным циклом данных.

Здесь нужно различать два уровня:
1. **On-demand execution:** нужные блоки декодируются непосредственно перед использованием, без полной распаковки всего архива.
2. **Native operations on compressed representation:** отдельные операции выполняются над сжатым/структурированным представлением без полной реконструкции соответствующих данных.

Первый уровень значительно ближе к существующему Runtime. Второй — более дальняя исследовательская цель; он требует специальных algebraic/codec contracts и kernels. Нельзя называть обычный streaming decode «вычислением на сжатых данных».

## 4. Два режима представления

RFS рассматривает два принципиально разных режима.

### 4.1. Точное сжатие — LOSSLESS

Контракт:
- полная обратимость;
- точное восстановление исходных байтов, token IDs или другого исходного представления;
- сохранение dtype, shape, порядка, границ и обязательных metadata;
- integrity verification и однозначная идентификация версии источника.

Любая оптимизация считается lossless только если восстановленный объект точно совпадает с источником по заявленному контракту.

### 4.2. Семантическое сжатие — controlled-loss / semantic

Контракт:
- допускается контролируемое удаление или аппроксимация части информации;
- качество оценивается на уровне соответствующего домена и конечной задачи;
- профиль, ограничения, метрики ошибки и область применимости записываются явно;
- исходник, residual или точная ссылка на оригинал сохраняются там, где требуется возможность восстановления.

**Критически важное правило:** lossy semantic representation в общем случае не может гарантировать точное восстановление отброшенной информации. Если оригинал или достаточный residual сохранён, восстановление выполняется из него; если нет — система должна честно объявить, что доступно только приближённое/семантическое представление. Нельзя обещать полную обратимость для необратимого lossy-кодека.

Для разных доменов нужны разные quality gates: tensor/logit/task metrics для весов, exact text/token parity для точных текстовых данных, retrieval/grounding metrics для контекста, и output/attention/KV equivalence для вычислительных состояний.

## 5. Архитектурные слои RFS2

| Слой | Назначение |
|---|---|
| Logical Data Model | Единое понятие объектов, областей, версий, ссылок, происхождения и зависимостей |
| Recursive / Fractal Graph | Многоуровневая адресация, разбиение, общие узлы, листья и граф восстановления |
| Archive / Persistence | Физическое размещение, manifest, индексы, журнал, целостность и долговременное хранение |
| Codec Portfolio | LOSSLESS и явно объявленные controlled-loss представления |
| Family / Version Graph | Связи между версиями, Base/Delta/REF/FULL и общими частями |
| Domain Adapters | Model weights, token streams, context segments, KV-cache и другие типы данных |
| Reader / Runtime | Selective read, decode, cache, streaming, memory budget, transitions |
| Executor / Operators | Инференс, retrieval, attention и операции над обычными/компактными данными |
| Backend / Kernels | CPU/GPU реализации и специализированные fused operations |
| Planner / Policy | Выбор представления и пути доступа по полной стоимости и качеству |

Эта таблица — целевая декомпозиция, не перечень уже существующих модулей. Существующие .rfs2, .rfsrec и .rfsrf остаются отдельными артефактами и не становятся взаимозаменяемыми только потому, что подчиняются общей vision.

## 6. Связь с текущим проектом

### 6.1. Что уже есть

- .rfs2 — базовый контейнер/архив одного набора модельных тензоров.
- .rfsrec — экспериментальный recursive matrix codec W16.0.
- .rfsrf — экспериментальный **RFS Recursive Family Graph**, который соединяет shared Base/XOR с рекурсивным деревом листьев. Это имя расширения/формата, а не расшифровка RFS2.
- W15/W16 — фундамент Archive, Family, selective Reader и CPU/GPU data path.
- W16.10 — hardening, fault injection, Executor bridges и serving design.
- HEL 3B — конкретный Ministral Executor с собственным runtime и INT4 CUDA backend. HEL — пилотный потребитель RFS, а не вся архитектура RFS2.

### 6.2. Чего пока нельзя заявлять

Не считать реализованными только на основании этой vision:
- универсальный общий граф для всех типов данных;
- token/context store;
- cross-request KV-cache sharing;
- semantic compression с подтверждёнными quality guarantees;
- произвольные операции непосредственно на compressed representation;
- готовый unified planner;
- production multi-worker serving для всех доменов.

Каждое направление получает статус только по коду, контракту, тестам и воспроизводимым evidence.

## 7. Сквозная дорожная карта разработки

Порядок строится от проверяемого фундамента к новым доменам. HEL используется как первый реальный Executor и интеграционный пилот; это не ограничивает архитектуру только моделями.

### P0. Зафиксировать vision и язык архитектуры

Работы:
- использовать каноническую расшифровку RFS2: Recursive Fractal Storage 2;
- закрепить RFS как базовое имя архитектуры;
- отделять vision от реализованного current state;
- согласовать общую логическую модель объектов, сегментов, версий, references и provenance;
- зафиксировать термины lossless, controlled-loss, semantic representation, on-demand execution и native compressed operations.

**Gate:** новые документы и модули используют одну терминологию; гипотезы и реализованные гарантии визуально и текстово разделены.

### P1. Закрыть текущие W16.10 proof-of-concepts

Работы:
- завершить точную проверку D/E/E1/E2/E3 на соответствующих HEAD;
- привязать каждый PASS к commit SHA, среде, raw logs и test matrix;
- разделить synthetic fixtures, integration tests, hardware tests и serving acceptance;
- зафиксировать memory, rollback, integrity и concurrency limits.

**Gate:** current state доказуем и воспроизводим; прототипы не называются production-ready без полного acceptance.

### P2. Стабилизировать Archive и recursive graph contracts

Работы:
- versioned manifests и schema compatibility;
- identity/addressing для объектов, областей, листьев и ссылок;
- строгие semantics для SPLIT/LEAF/REF/FULL/XOR и их ограничений;
- graph validation, reachability, cycle/dependency checks;
- atomic writes, interrupted-write recovery, corruption behavior;
- chunk/tensor/object integrity и migration tooling.

**Gate:** независимый reader восстанавливает объекты по спецификации; повреждённые/неподдерживаемые объекты fail closed.

### P3. Развить Family Graph до N версий и ветвлений

Работы:
- incremental append versions;
- N-version и branching lineage;
- shared subgraphs и deduplication;
- cost-based выбор REF/DELTA/FULL;
- compaction и garbage collection по достижимости;
- multi-parent semantics только при ясном merge contract.

**Gate:** любая сохранённая версия независимо восстанавливается; GC не удаляет достижимые объекты; выигрыш сравнивается с independent checkpoints.

### P4. Завершить общий Reader / Runtime

Работы:
- selective region read и bounded decode queues;
- cache policy и memory accounting;
- CPU/GPU staging и transfer overlap;
- private candidate materialization, transactional transition и rollback;
- strict integrity и provenance modes с явными гарантиями;
- cancellation, OOM, CUDA failure и recovery.

**Gate:** читаются только нужные области; неуспешная операция не публикует частичное состояние; RAM/VRAM и read amplification измерены.

### P5. Универсальный Executor API и HEL pilot

Работы:
- formal adapter contract и Generation object;
- request pinning, stream leases, request-local KV-cache;
- подключить HEL сначала через LOSSLESS weights;
- parity по logits/generation, schema checks и safe version switching;
- затем отдельно добавить HEL INT4 profile и LoRA artifact compatibility.

**Gate:** HEL load/verify/publish/switch использует общий RFS Runtime; действующие запросы не смешивают версии; rollback доказан.

### P6. Token / Text Storage — точное представление последовательностей

Работы:
- logical object schema для raw text, token IDs и сегментов;
- tokenizer identity/version и metadata contract;
- recursive segmentation, repeated-fragment detection, prefix/segment reuse;
- exact reconstruction raw text и token sequence;
- random access к диапазонам токенов и потоковая выдача.

**Gate:** byte-exact text roundtrip и token-id exact parity на фиксированном tokenizer; адресный read подтверждён тестами; метаданные tokenizer обязательны.

### P7. Hierarchical Context Store

Работы:
- контекстные объекты с provenance, source offsets, timestamps и связи между сегментами;
- иерархические уровни: raw segments, indices, summaries и references;
- partial retrieval и selective expansion;
- versioning контекста и дедупликация повторов;
- запрет подмены оригинала summary.

**Gate:** любой summary/fragment прослеживается к источнику; извлечённые raw spans восстанавливаются; retrieval quality оценивается отдельно от exact storage.

### P8. KV-cache и reusable compute state

Работы:
- schema для cache blocks по model/layer/head/position/token-prefix/adapter/dtype;
- exact deduplication и segment addressing;
- safe reuse только при строгом compatibility match;
- исследовать lossless, затем controlled-loss cache compression;
- benchmark cache hit-rate, memory footprint, restore latency и output equivalence.

**Gate:** совместимость формализована; negative tests отвергают несовместимый cache; повторное использование не меняет заявленную семантику; quality thresholds заданы.

### P9. Semantic / controlled-loss compression по доменам

Работы:
- определить профили качества отдельно для weights, context, tokens и KV state;
- source/residual retention policy и provenance;
- аппроксимации, low-rank, quantized, sparse, semantic summaries — только как явные codec families;
- quality evaluation на tensor/logit/task/retrieval/generation уровнях;
- чёткий API для exact restore vs approximate reconstruction.

**Gate:** loss budget проверяется на соответствующей задаче; невозможность exact restore объявляется явно; качество не переносится между доменами без доказательств.

### P10. Операции над компактным представлением

Работы:
- начать с on-demand execution и streaming operators;
- определить операции, которые можно выполнить без полного восстановления целого объекта;
- исследовать algebraic/codec-aware kernels для отдельных преобразований;
- интегрировать selective gather, partial matrix/tile operators и специализированные CUDA kernels;
- измерять bytes decoded, bytes transferred, scratch memory и end-to-end latency.

**Gate:** доказано, что операция действительно избегает полной реконструкции соответствующего объекта; результат эквивалентен reference в рамках выбранного loss contract; есть реальный выигрыш по полной стоимости.

### P11. Unified Planner

Работы:
- cost model для storage, metadata, read amplification, decode, RAM/VRAM, transfer, compute и switch latency;
- выбор представления per object / region / workload;
- hardware/build-specific backend choice;
- учитывать loss budget, exactness, frequency of access и reuse probability;
- offline измерения перед автоматическим выбором; online adaptation — только после отдельной валидации.

**Gate:** planner выигрывает у фиксированного baseline по заранее выбранной метрике и не нарушает integrity/quality constraints.

### P12. Serving, productization и расширение

Работы:
- durable catalog и generation lifecycle;
- leases, fencing tokens, crash recovery и multi-worker consistency;
- единые CLI/API для create, inspect, verify, add-version, retrieve, restore, execute;
- clean installation, diagnostics, benchmark harness и compatibility matrix;
- reference integrations для HEL и других моделей/доменов.

**Gate:** воспроизводимый end-to-end workflow на чистой установке; crash/recovery и compatibility подтверждены; заявленные production guarantees имеют отдельные evidence.

## 8. Метрики — оценивать всю систему

| Домен | Точность / качество | Эффективность |
|---|---|---|
| Model weights | byte/tensor parity, logits, PPL/task quality | archive size, read/decode time, VRAM, switch latency |
| Tokens/text | byte-exact and token-id parity | storage per token, dedup ratio, range-read latency |
| Context | provenance correctness, retrieval/grounding quality | context bytes, expansion cost, retrieval latency |
| KV-cache | cache equivalence, output parity | hit rate, cache bytes, reuse latency, memory |
| Execution | reference equivalence under declared contract | decode/transfer/compute time, peak RAM/VRAM, end-to-end throughput |
| Platform | recovery and corruption guarantees | total lifecycle cost, operational complexity |

Базовые правила:
- baseline и RFS сравнивать на одинаковых данных, модели, оборудовании и workload;
- отдельно считать storage, decode, transfer, compute и end-to-end latency;
- не путать уменьшение архива с уменьшением VRAM или ускорением inference;
- не суммировать вложенные/параллельные timers как независимые затраты;
- повторять эксперименты и показывать распределения, а не только лучший запуск;
- сохранять exact source, residual и manifests там, где заявлена обратимость;
- тестовый PASS распространяется только на проверенную матрицу.

## 9. Архитектурные правила

1. RFS2 — архитектура данных и выполнения, а не только формат файла или квантователь.
2. Общая логическая модель не требует единственного физического архива для всех доменов.
3. .rfs2, .rfsrec и .rfsrf — разные существующие артефакты; не смешивать их контракты.
4. LOSSLESS и semantic controlled-loss никогда не маркируются одним контрактом.
5. Summary не заменяет исходный контекст; provenance обязателен.
6. Token IDs всегда связываются с конкретной версией tokenizer.
7. KV-cache нельзя переиспользовать без строгой совместимости модели, позиций и контекста.
8. Не называть streaming decode вычислением непосредственно на compressed representation.
9. Не обещать восстановление информации, удалённой lossy-кодеком, если оригинал/residual не сохранён.
10. Любой новый домен проходит собственные correctness, quality и performance gates.

## 10. Принцип реализации

**Не пытаться реализовать все домены сразу.** Сначала стабилизировать рекурсивный graph, Archive, Reader/Runtime и Executor contract на модельных весах. Затем расширять ту же логическую архитектуру на последовательности токенов, контекст и KV-cache. После появления точных базовых представлений исследовать controlled-loss compression и только затем — native operations над компактным представлением.

Так RFS2 будет развиваться как единая архитектура, но каждый её слой и домен останется проверяемым отдельно.
