# Архитектурная память RFS2 и HEL

**Дата фиксации:** 2026-12-18  
**Назначение:** долговременная точка восстановления контекста проекта и единый ориентир для последующих архитектурных обсуждений.  
**Статус:** архитектурная записка и план; не спецификация стабильного формата и не заявление о production-ready состоянии.

> Перед продолжением разработки использовать этот документ вместе с единым деревом `main`, затем сверить конкретные статусы с evidence и тестовыми отчётами. Исторические feature-ветки сохранены как provenance; `main` является канонической интегрированной точкой проекта. Этот файл сохраняет архитектурную модель и решения, а не заменяет тестовые отчёты.

---

## 1. Главная мысль проекта

**RFS2 (Recursive Fractal Storage 2) — второе поколение архитектуры рекурсивного фрактального хранения данных.** RFS предназначена для единого логического представления, сжатия, адресации, восстановления и использования данных ИИ: весов моделей, входящих данных и токенов, контекста, KV-cache и других вычислительных состояний. HEL — конкретный модельный Executor / приложение на базе Ministral 3B и первый пилотный потребитель этой архитектуры.

Это разные архитектурные уровни, а не два названия одной системы:

- **RFS2** задаёт общую архитектуру того, как данные ИИ — веса, токены, контекст и вычислительные состояния — рекурсивно представляются, адресуются, сжимаются, связываются, восстанавливаются и передаются в вычислительный контур.
- **HEL** отвечает за то, как конкретная модель Ministral 3B исполняет forward, attention, KV-cache, LoRA, sampling и генерацию.
- **CUDA backend** — низкоуровневый механизм ускорения отдельных операций Executor. Наличие CUDA kernel само по себе не доказывает корректность Archive, Family Graph или version transition.

Целевая идея: **HEL должен стать одним из Executors, управляемых общим RFS2 Runtime**, а не оставаться отдельным приложением с несвязанными механизмами загрузки и переключения весов.

Короткая формула:

**Archive хранит. Family связывает версии. Reader/Runtime выборочно читает, декодирует и обновляет. Executor исполняет. Backend ускоряет вычисления. Planner выбирает представление по общей стоимости.**

RFS2 не сводится к ZIP-архиватору, квантователю, формату файла или CUDA kernel.

---

## 2. Терминология и границы

| Слой | Ответственность |
|---|---|
| Container / Archive | Физический контейнер, manifest, индексы, chunks, адресация и integrity |
| Codec | RAW, DEFLATE, XOR/DELTA, REF/FULL, а в перспективе — явно описанные sparse/low-rank/quantized представления |
| Family Graph | Граф родственных версий, общих блоков, ссылок, Delta и правил восстановления |
| Reader / Runtime | Выборочное чтение, decode, cache, memory budget и CPU/GPU data path |
| Model Executor | Архитектура модели, слои, attention, KV-cache, LoRA, sampling, generation |
| Backend / Kernel | CUDA и другие низкоуровневые реализации вычислительных операций |
| Serving / Coordinator | Публикация поколений модели, request leases, безопасное переключение и retirement |

### 2.1 Не смешивать расширения

- **.rfs2** — контейнер / архив одной модели.
- **.rfsrec** — экспериментальный рекурсивный codec для матриц (W16.0).
- **.rfsrf** — экспериментальный Recursive Family Graph (W16.1+), представляющий семейство версий через узлы и зависимости: SPLIT, LEAF, XOR, FULL, REF.

Это разные артефакты и контракты. Они не взаимозаменяемы. Рекурсия — инструмент представления, который оправдан только при измеримой экономии с учётом метаданных, read amplification и decode cost.

### 2.2 LOSSLESS и INFERENCE

- **LOSSLESS** обязан восстанавливать исходные байты, dtype и shape согласно точному контракту. Никакого неявного изменения точности.
- **INFERENCE / lossy** может хранить приближённое представление, но manifest обязан явно объявлять codec, профиль, scaling/grouping и допуск ошибки. Проверяется не только tensor-level error, но и качество/поведение модели.
- Нельзя называть provenance-проверку прямой SHA-256 проверкой восстановленного GPU-тензора. Integrity modes и их гарантии должны быть названы раздельно.

---

## 3. Каноническое название, расшифровка и общий замысел RFS2

**RFS2 = Recursive Fractal Storage 2** — «Рекурсивное фрактальное хранилище, второе поколение архитектуры».

- R — Recursive: рекурсивное.
- F — Fractal: фрактальное.
- S — Storage: хранилище.
- 2 — второе поколение архитектуры.
- RFS — базовое имя архитектуры: Recursive Fractal Storage.

RFS — экспериментальная архитектура для рекурсивного представления, сжатия, хранения, адресации, восстановления и использования данных, нужных моделям ИИ. Её целевой принцип — единый логический многоуровневый граф, содержащий базовые блоки, рекурсивные разбиения, общие фрагменты, ссылки, различия версий и независимо восстанавливаемые области.

Задумка распространяется на весь жизненный цикл данных ИИ:
1. **Веса моделей:** семейства checkpoint, shared data, версии, Delta и выборочное восстановление.
2. **Входящие данные и токены:** адресуемые последовательности, повторяющиеся фрагменты и точное восстановление текста/token IDs.
3. **Контекст:** иерархические сегменты, частичное извлечение, раскрытие нужных областей и сохранение provenance.
4. **Вычислительные состояния:** исследование рекурсивного хранения/сжатия KV-cache и других intermediate states с безопасным повторным использованием.
5. **Выполнение:** Runtime, который получает нужные данные из рекурсивной структуры и в перспективе выполняет часть операций над компактным представлением без полной предварительной реконструкции хранилища.

Рассматриваются два разных контракта:
- **LOSSLESS:** точное и полностью обратимое восстановление исходных данных.
- **Semantic / controlled-loss:** контролируемое приближение или удаление информации, с качеством, проверяемым для конкретного домена. Точное восстановление возможно только если оригинал, достаточный residual или точная ссылка сохранены; необратимый lossy-кодек не может обещать вернуть удалённую информацию.

Единый граф — логическая архитектура адресации, ссылок и восстановления, а не требование немедленно уложить все типы данных в один физический файл или один codec. Весам, токенам, контексту и KV-cache могут потребоваться разные доменные адаптеры и форматы.

**Канонический источник полной vision и поэтапного плана:** [RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md](RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md).

### Разграничение с существующими форматами

- **.rfs2** — базовый контейнер/архив одного модельного объекта.
- **.rfsrec** — экспериментальный recursive matrix codec W16.0.
- **.rfsrf** — экспериментальный **RFS Recursive Family Graph** W16.1+, объединяющий shared Base/XOR и рекурсивное дерево листьев.
- **RFS2** — имя и поколение архитектуры; это не синоним расширения .rfsrf.

Исторические архивы подтвердили формулировку .rfsrf как **RFS Recursive Family Graph**, но не являются источником расшифровки RFS2. Каноническое определение RFS2 теперь зафиксировано владельцем проекта: **Recursive Fractal Storage 2**.

**Fractal** здесь обозначает исследуемый принцип рекурсивной самоподобной организации данных. Не следует заявлять математическую фрактальную размерность или строгую фрактальную геометрию без отдельной формализации.

---

## 4. Что такое HEL и что уже существует

HEL 3B — конкретный модельный стек на базе **Ministral 3B Instruct**, 14 слоёв.

Подтверждённая архитектурная схема HEL:

**RFS2 INT4 .rfs2 archive + отдельный SFT LoRA adapter → INT4 loader / RFS2MistralRuntime → RFS2MistralModel → KV-cache / model forward → RFS2TextGenerator → optional fused INT4 CUDA backend**

Особенности текущего пути:

- собственный single-model .rfs2 архив ministral-3b-int4.rfs2;
- groupwise symmetric INT4, group size 128;
- 129 logical tensors: 98 quantized INT4 projection matrices и 31 lossless tensor;
- packed uint8, signed two's-complement INT4, low nibble для чётного элемента и high nibble для нечётного; FP32 scales на группы;
- LoRA adapter является отдельным артефактом, не частью произвольного XOR packed INT4;
- RFS2MistralRuntime HEL — собственный runtime модели, не тот же объект, что общий rfs2/runtime.py / Recursive Family Reader;
- HEL сейчас использует single-model .rfs2, а не .rfsrf Family Graph; семейное version switching через общий RFS2 Runtime ещё не завершено.

CUDA линия HEL:

- fused INT4 Tile8 path ориентирован на NVIDIA SM75 / GTX 1650 и проверенные dtype/shape условия;
- fallback сохраняется для CPU, BF16, неподдерживаемого GPU, отключённого или недоступного extension;
- backward остаётся reference path, пока отдельная проверка не докажет иное;
- fused path opt-in через RFS2_USE_FUSED_INT4=1, default off;
- Tile16 — benchmark candidate, а не runtime dispatch по умолчанию;
- adaptive dispatch — offline hardware/build profile-specific выбор по измерениям, не online autotuner и не основание экстраполировать скорость на непроверенные контексты;
- LM Head Last Token Optimization сокращает работу LM head до последней позиции в inference/generation путях; training и публичный default full-logits API должны сохранять прежнюю семантику.

Пользовательские A/B результаты HEL, сохранённые в отчётах проекта, показывали сильный выигрыш fused INT4 на указанной GTX 1650 конфигурации. Это результаты конкретного стенда и параметров запуска, а не гарантия для любого GPU, модели или длины контекста. Отчёты и исходные параметры важнее округлённого speedup в обсуждении.

**Главное ограничение:** ускорение HEL не означает, что решены хранение и переходы между семействами моделей RFS2. И наоборот, успешный .rfsrf Reader не означает, что конкретный Executor уже умеет корректно выполнять модель Ministral.

---

## 5. Состояние общей линии RFS2

Ниже — архитектурная карта основных результатов W15/W16, не замена branch-specific доказательствам.

- **W15:** базовый archive/family путь, shared Base и lossless bytewise XOR Delta для пары версий, streaming/Reader.
- **W16.0:** рекурсивные codec-эксперименты и low-rank probe; low-rank probe не равен включённому production lossy codec.
- **W16.1:** экспериментальный .rfsrf Recursive Family Graph с SPLIT/LEAF, XOR/FULL/REF; исходный builder ограничен парой checkpoint и совместимой схемой tensor names/dtype/shape.
- **W16.2–W16.5:** Reader/runtime, resident update, sparse audit и adaptive Delta application с bounded decode queue.
- **W16.6–W16.8:** pinned transfer overlap, GPU Delta и GPU-resident tiled XOR pipeline.
- **W16.9:** GPU chunk integrity и проверка pipeline; provenance mode не следует называть прямым SHA-256 readback конечного GPU tensor.
- **W16.10:** hardening, fault injection, Executor integration, source-pinned GPU SHA, безопасное version publication и подготовка serving architecture.

В W16.9 зафиксирован Pythia-1.4B / GPT-NeoX тест на двух checkpoint, с коротким parity smoke на GTX 1650. Это подтверждает конкретную корректность тестового пути, но не performance win: graph cold-load был существенно медленнее прямого source load. Для долгосрочной оценки нужны одинаковые scopes, повторяемые замеры и раздельное отображение integrity cost.

### 5.1 Ветка W16.10 — важные границы доказательств

- **D Fault Hardening:** есть on-disk synthetic .rfsrf Writer → Reader → leaf decode → GPU XOR → injected fault → rollback → verify_all() evidence. Это сильная fault-injection проверка конкретного пути, но не доказательство полной production serving atomicity.
- **E-Torch:** прототип request-scoped Generation pinning и request-local DynamicCache/stream lease. Это integration seam; нужно различать CPU suite, CUDA-only skipped/failed fixtures и реальный production path.
- **E1:** подключение реального .rfsrf Reader/W16.5 apply к private Target PyTorch module с проверками и CAS publication. Synthetic model fixture не равен full-scale production Executor.
- **E2:** GPU accelerated bridge, private candidate плюс independent CPU oracle перед CAS publish. Process-local, возможны memory duplication/OOM; это не multi-process serving.
- **E3:** CUDA SHA source pin/extension integration. Последний известный commit после исправления source pin: 4410e21db658041394a192a77c5b805cd042fde5a695e8617a4462564c86f3f3. Предшествующий полный прогон 40/40 был на 16 KiB настройке; после выбора 4 KiB и более позднего source-pin patch полный suite на точном финальном HEAD не следует автоматически считать подтверждённым. Проверка исправленного HEAD/CІ должна быть отмечена отдельным evidence.
- **F:** multi-process serving design — проектирование durable catalog, CAS epoch/fencing, worker convergence, leases, retirement и recovery. Это design, а не реализованный coordinator.

Статусы нельзя повышать до DONE по факту наличия кода или документа. Указывать точный commit, среду, тестовый набор и известные ограничения.

---

## 6. Целевая архитектура: соединить RFS2 и HEL

Целевой путь:

**checkpoints / model artifacts → RFS2 Archive(s) → RFS Family Graph → Reader / Runtime → private Target Model → integrity + schema + parity gates → atomic Generation publication → pinned request-scoped Executor → lease drain → retirement of old Generation**

HEL встраивается в эту схему как один из Executors:

1. Family Runtime материализует private Target версии Ministral.
2. HEL adapter проверяет architecture config, tensor schema, dtype/shape, backing storage, INT4 metadata и связанные adapter artifacts.
3. Проверяется целостность и согласованная parity/quality политика.
4. Target публикуется как новая Generation только после всех gates.
5. Каждый запрос закрепляется за одной Generation и своим KV-cache.
6. Уже начавшийся stream продолжает использовать свою Generation до освобождения lease.
7. Старая Generation удаляется только после завершения всех её request/stream leases.

**Порядок интеграции важен:** сначала подключить HEL через LOSSLESS baseline и доказать точное восстановление. Лишь затем формализовать поддержку groupwise INT4 как отдельного явно объявленного representation profile. LoRA хранить/версионировать как отдельный artifact с явной совместимостью base-model version. Не применять обычный bytewise XOR к произвольной packed INT4 структуре без специфицированной семантики и тестов.

---

## 7. План разработки

План намеренно разделяет ближайшее завершение существующих proof-of-concept, расширение общей платформы и интеграцию HEL. Этапы ниже — последовательность, критерии перехода важнее календарных обещаний.

### P0. Терминология и архитектурная фиксация

**Цель:** согласовать понятия и не дать разным экспериментальным веткам разойтись по несовместимым контрактам.

Работы:
- подтвердить точную расшифровку и исходную задумку RFSR2;
- определить, является ли RFSR2 названием отдельного продукта, подсистемы, формата или концепции;
- зафиксировать границы RFS2 / RFSR2 / .rfs2 / .rfsrec / .rfsrf / HEL;
- обновить current-state status по каждой активной ветке с указанием HEAD SHA и evidence;
- определить один главный документ для архитектурных решений и один changelog принятых решений.

**Gate:** нет двусмысленных названий; каждое понятие имеет ответственность, владельца контракта и ссылки на реализацию/evidence.

### P1. Закрыть текущие W16.10 proof-of-concepts

**Цель:** привести D/E/E1/E2/E3 к точным, воспроизводимым acceptance statements.

Работы:
- завершить оставшиеся необходимые проверки E-Torch на поддерживаемой CUDA конфигурации, включая фикс observer/fixture;
- сверить E1/E2 на согласованном source HEAD, гарантии private candidate, независимом oracle и rollback;
- завершить E3 source pin / build / CI evidence на актуальном commit; не переносить результат предыдущего HEAD на последующий автоматически;
- сохранить raw logs, environment manifest, test matrix, commit SHA и сводку результатов;
- отделить synthetic test, model-scale integration, CUDA hardware test и serving acceptance.

**Gate:** каждый PASS привязан к точному commit и воспроизводимому отчёту; оставшиеся ограничения явно записаны; prototype не называется production-ready.

### P2. Зафиксировать стабильные контракты Archive / Codec / Family Graph

**Цель:** подготовить форматы к эволюции без случайного несовместимого изменения.

Работы:
- versioned manifest schema и правила backward/forward compatibility;
- формальные определения chunk identity, tensor identity, dtype/shape, alignment, endianness и codec parameters;
- явные semantics для FULL, REF, XOR, SPLIT, LEAF;
- проверка graph reachability, cycle/dependency constraints и corruption behavior;
- atomic writer, interrupted-write recovery и migration tooling;
- документированные различия LOSSLESS и INFERENCE.

**Gate:** независимый reader восстанавливает артефакты по спецификации; corrupt/unsupported versions fail closed; миграция старых архивов тестируется.

### P3. N-version / branching Family Graph

**Цель:** уйти от модели «только пара checkpoint» к практически полезному семейству версий.

Работы:
- incremental append версии без полной пересборки архива;
- N-version graph и branching lineage;
- multi-parent dependencies и однозначная семантика merge;
- cost-based выбор Delta vs FULL replacement;
- deduplication shared blocks across versions/branches;
- compaction, reachability-based garbage collection и сохранение старых версий;
- перенос недостающих chunks между хранилищами.

**Gate:** добавление версии инкрементально; любая сохранённая версия восстанавливается независимо; GC не удаляет достижимые данные; размер и стоимость decode сравниваются с независимыми checkpoint.

### P4. Runtime: selective read, memory budget и resident transition

**Цель:** сделать переход версий безопасным и предсказуемым на ограниченных RAM/VRAM.

Работы:
- formal Reader/Runtime API;
- bounded decode queue, cache policy и memory accounting;
- CPU/GPU staging и transfer overlap;
- integrity pipeline для chunk/tensor/archive;
- private Target materialization;
- transactional apply, rollback и last-good preservation;
- cancellation, CUDA failure и OOM paths;
- strict readback и provenance modes с чёткими гарантиями.

**Gate:** failed transition никогда не публикуется; Base остаётся пригодной; memory peaks и transfer traffic измеряются; результат сравнивается с independent reference.

### P5. Executor API и reference integrations

**Цель:** отвязать общий runtime от одной конкретной модельной архитектуры.

Работы:
- определить adapter contract: inspect schema, allocate private candidate, bind weights, validate, publish;
- стабилизировать GPT-NeoX/Pythia как reference Executor;
- formal Generation object и request-scoped pin;
- request-local KV-cache semantics;
- stream close/cancel/error lease release;
- backing-storage identity checks, tied/shared weights и buffer policy;
- сравнение прямой загрузки с RFS Runtime по одинаковому scope.

**Gate:** Executor может load → infer → switch → infer без скрытой порчи старой Generation; parity/integrity проходят; active requests не смешивают поколения.

### P6. Serving coordinator и durable lifecycle

**Цель:** перейти от process-local prototype к устойчивому serving lifecycle.

Работы:
- durable generation catalog;
- CAS epoch/fencing tokens;
- worker convergence and reconciliation;
- idempotent retry policy;
- lease-safe retirement;
- crash recovery и orphan cleanup;
- observability: active generation, pinned requests, old generation references, failures, recovery actions;
- сначала single-host/single-GPU-pool, затем расширение на несколько worker processes.

**Gate:** после crash/restart состояние восстанавливается однозначно; два worker не публикуют противоречивые поколения; старая Generation не удаляется до drain leases.

### P7. HEL Executor integration — сначала LOSSLESS

**Цель:** подключить HEL к общему Family Runtime без смешения его специфического кода с RFS2 core.

Работы:
- реализовать HEL Executor adapter к общему API;
- описать Ministral config, tensor schema, tied weights, buffers и runtime constraints;
- загрузить обычный LOSSLESS checkpoint через Family Runtime;
- выполнить parity по logits/generation и проверить KV-cache;
- осуществить version switch под активными request leases;
- сохранить существующий HEL path как baseline/fallback до завершения acceptance.

**Gate:** HEL использует общий путь load/verify/publish/switch; lossless tensor identity и model parity подтверждены; rollback и concurrent request semantics проверены.

### P8. HEL INT4 и LoRA как версионируемые representation artifacts

**Цель:** добавить lossy/specialized путь явно и безопасно, не нарушив базовые контракты.

Работы:
- formal INT4 manifest schema: group size, scale dtype, quantization range, packing order, padding, logical shape;
- version compatibility для quantized tensors;
- отдельная политика Delta для packed INT4: либо строго определённое reversible/quant-aware представление, либо FULL replacement; никаких неявных bytewise assumptions;
- LoRA adapter как отдельный artifact с base-model compatibility metadata;
- adapter stacking/enable-disable policy и порядок применения;
- quality budget: tensor reconstruction metrics + logits + generation/task evaluation;
- сохранить Tile8/fused backend как optional Executor backend с безопасным fallback;
- проверять backend compatibility отдельно от archive correctness.

**Gate:** archive integrity, representation correctness, model parity/quality и backend execution — отдельные PASS criteria; несовместимая base/adapter комбинация отвергается до публикации.

### P9. Performance planner и оптимизация общей стоимости

**Цель:** выбирать формат/codec/dispatch по полной стоимости, а не только минимальному размеру.

Работы:
- cost model: archive bytes, read amplification, decode time, RAM, VRAM, transfer, switch latency и inference overhead;
- per-tensor/per-layer representation policy;
- LOSSLESS и INFERENCE profiles;
- измеряемое сравнение RAW/DEFLATE/DELTA/REF/INT4 и будущих sparse/low-rank вариантов;
- hardware/build-specific kernel dispatch profiles;
- решения на основе repeated paired benchmarks, а не единичного прогона;
- quality guardrails для lossy representation.

**Gate:** выбранная стратегия имеет воспроизводимое преимущество по целевой метрике при сохранении заявленного integrity/quality contract.

### P10. Productization

**Цель:** превратить набор веток/экспериментов в воспроизводимый инструмент.

Работы:
- CLI/API: create, inspect, verify, compare, add-version, export, switch;
- schema migration, diagnostics и resumable writes;
- benchmark harness с raw + summary reports;
- clean install на Windows/Linux, CPU-only и CUDA;
- документация для разработчика Executor;
- минимальный reference app и examples;
- релизные артефакты, versioning и deprecation policy.

**Gate:** чистая установка и воспроизводимый end-to-end workflow без неописанных локальных файлов.

---

## 8. Метрики и правила принятия решений

Всегда измерять отдельно:

| Категория | Метрики |
|---|---|
| Storage | total bytes, payload bytes, metadata/index overhead, savings vs independent checkpoints |
| Read | cold/warm I/O, bytes read, read amplification, selected tensors/leaves |
| Decode | wall time, CPU time, CUDA event time, throughput |
| Memory | peak process RAM, peak VRAM, cache hit/miss, scratch/workspace peak |
| Version switch | end-to-end wall, Delta bytes, Base reads, transfer bytes, commit/rollback |
| Integrity | verified chunks/tensors, checks performed, strict readback/provenance mode, fallback count |
| Executor | prefill/decode latency, tokens/s, logits error, token parity, KV-cache correctness |
| Lossy quality | tensor error, logits drift, task metrics/perplexity and explicit quality budget |
| Reliability | fault cases, recovery state, corruption rejection, lease cleanup |

Правила:
- сравнивать одинаковые checkpoints, hardware, software stack и scopes;
- wall-clock и CUDA event durations показывать отдельно;
- cold-cache и warm-cache результаты не смешивать;
- nested/parallel timers не суммировать как независимое end-to-end время;
- повторять benchmark и показывать распределение/медиану;
- не менять default по одному измерению;
- тестовый PASS не экстраполировать за tested matrix;
- не ухудшать integrity/quality contract ради красивого benchmark.

---

## 9. Архитектурные запреты

1. Не сводить RFS2 к quantization engine, архиватору или CUDA runtime.
2. Не смешивать .rfs2, .rfsrec и .rfsrf.
3. Не считать HEL частью RFS2 core; HEL — Executor/application.
4. Не считать fused kernel доказательством корректности archive/family.
5. Не применять случайный XOR к packed INT4 без формального контракта.
6. Не встраивать LoRA в Base model bytes без явной versioning/compatibility policy.
7. Не называть synthetic fixture production integration.
8. Не объявлять prototype production-ready только по CPU suite или одному CUDA прогону.
9. Не принимать изменения формата без schema versioning, migration и compatibility tests.
10. Не смешивать название архитектуры RFS2 с именем формата .rfsrf или с обозначениями отдельных исследовательских веток.

---

## 10. Как использовать этот документ в будущих сессиях

При возвращении к проекту:

1. Прочитать эту архитектурную память целиком.
2. Проверить текущий HEAD нужной ветки; не считать SHA и статусы навечно актуальными.
3. Сопоставить новый код с правильным слоем: Archive, Codec, Family, Runtime, Executor, Backend или Serving.
4. Отделить факты, подтверждённые отчётами, от дизайна и гипотез.
5. Перед новым этапом записать: цель, baseline, область изменения, invariants, non-goals, test matrix, acceptance gate и rollback.
6. После этапа обновить current-state, ссылки на commits/reports, ограничения и следующий шаг.
7. Использовать RFS2 = Recursive Fractal Storage 2 как каноническое название; полную vision и сквозной roadmap сверять с RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md.

**Главное направление:** построить RFS2 как универсальную Recursive Fractal Storage архитектуру для весов моделей, входящих данных и токенов, контекста, KV-cache и выполнения; сначала стабилизировать Archive/Family/Reader/Runtime на модельных весах, затем подключить HEL как первый полноценный Executor и последовательно расширять домены. Специализированные INT4/CUDA пути остаются отдельными backend/representation слоями. Исследовательские цели никогда не смешиваются с уже доказанными реализациями.
