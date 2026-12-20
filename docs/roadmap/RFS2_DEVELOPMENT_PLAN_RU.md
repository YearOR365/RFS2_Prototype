# RFS2 — единый план разработки

> Каноническая архитектурная память: [RFS2_ARCHITECTURE_MEMORY_RU.md](../architecture/RFS2_ARCHITECTURE_MEMORY_RU.md). Полная vision и сквозной план по весам, токенам, контексту, KV-cache и выполнению: [RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md](../architecture/RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md).
**Дата актуализации:** 17 декабря 2026  
**Репозиторий:** `YearOR365/RFS2_Prototype`  
**Каноническая ветка проекта:** `main` (документ первоначально сформирован в `rfs2/master-roadmap`)  
**Назначение:** единая рабочая карта архитектуры, этапов, критериев готовности и текущих блокеров. Это живой документ: обновлять после каждого принятого этапа, не переписывая историю результатов.

---

## 1. Главная цель проекта

**RFS2 — Recursive Fractal Storage 2: второе поколение архитектуры рекурсивного фрактального хранения данных.** RFS — экспериментальная архитектура для рекурсивного представления, сжатия, хранения, адресации, восстановления и использования данных ИИ.

Полный исследовательский охват включает пять доменов: **веса моделей; входящие данные и токены; иерархический контекст; вычислительные состояния (включая KV-cache); выполнение и операции над компактным представлением.** Текущие W15/W16 достижения в первую очередь относятся к модельным весам, Archive/Family/Runtime. Остальные домены являются планом исследований и не должны описываться как уже реализованные.

**RFS2 — Recursive Fractal Storage 2 — архитектура рекурсивного фрактального хранения, адресации, восстановления и использования данных ИИ. Семейства модельных весов — первый реализуемый домен; токены, контекст, KV-cache и операции над компактным представлением входят в последующие исследовательские этапы.**

Для первого, модельно-весового домена RFS2 должна поддерживать следующий цикл:

1. Сохранить модель компактно и проверяемо.
2. Сохранить несколько родственных версий с повторным использованием общих данных.
3. Представить изменения между версиями как граф зависимостей и дельт.
4. Загружать только нужные данные и нужную версию, не перечитывая всё семейство.
5. Обновлять уже загруженную модель, используя общую базу и только необходимые изменения.
6. Исполнять модель через отдельный runtime/executor, не смешивая формат хранения с конкретной архитектурой модели или GPU backend.

Ключевой принцип: **формат, codec, family graph, runtime и model executor — разные слои системы с явными контрактами.** В более широкой vision эта логика распространяется также на token/text storage, hierarchical context, KV-cache и операции над компактным представлением; их проектирование и acceptance gates описаны в RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md.

## 2. Архитектура и терминология

### 2.1. RFS Archive — один объект модели

Задача: компактный, проверяемый и адресуемый контейнер одного checkpoint или набора тензоров.

Ответственность слоя:
- каталог тензоров, имена, dtype, shape и offsets;
- разбиение на блоки/листья и selective read;
- контроль целостности контейнера и его содержимого;
- отказ от опасной перезаписи по умолчанию;
- потоковая запись/чтение без обязательной материализации всего checkpoint в RAM.

Формат основного контейнера: **`.rfs2`**.

Codec — отдельный слой. RAW/DEFLATE и будущие трансформации, delta, sparse, low-rank или композиции должны иметь явно заданные параметры и контракты. Контейнер не должен быть жёстко привязан к одному codec или одному типу модели.

### 2.2. RFS Family — семейство версий

Задача: хранить не независимые полные копии, а граф родственных checkpoint-версий.

Основные идеи:
- общие блоки и листья должны переиспользоваться;
- изменения описываются зависимостями, ссылками и дельтами;
- граф поддерживает lineage: base → target, а в перспективе — несколько родителей, ветви и схождения;
- листья могут быть независимыми единицами чтения/проверки и использовать FULL, XOR/DELTA или REF;
- выбор способа представления должен учитывать размер, стоимость декодирования, чтения и обновления, а не стремиться к рекурсии ради рекурсии.

Текущий графовый формат: **`.rfsrf`**.

Экспериментальный рекурсивный codec W16.0: **`.rfsrec`**. Он не является синонимом `.rfsrf` и не должен подменять формат семейного графа.

### 2.3. RFS Runtime — загрузка и переход между версиями

Задача: использовать Archive и Family для реального управления весами модели.

Ответственность:
- чтение индекса/манифеста и selective decode;
- CPU/GPU memory planning и ограниченные кэши;
- загрузка Base;
- применение только необходимых Delta/REF/FULL изменений;
- повторное использование существующего model instance;
- безопасная фиксация Target после проверки;
- rollback при любой ошибке до публикации невалидной версии;
- измерение реальных end-to-end фаз, а не только времени CUDA kernel.

Runtime должен оставаться независимым от конкретного executor настолько, насколько это возможно. CUDA — backend исполнения отдельных операций, а не определение самого RFS2.

### 2.4. Model Executor — исполнение модели

Executor связывает runtime с конкретной архитектурой: например, GPT-NeoX/Pythia, Ministral или другой моделью.

Он отвечает за слои, attention, KV-cache, tokenizer/config и inference. Его прогресс не означает автоматически, что модель уже использует семейный формат `.rfsrf`.

---

## 3. Жёсткие технические контракты

### 3.1. Lossless

LOSSLESS обязан восстанавливать исходные данные точно:
- те же байты тензоров;
- те же dtype и shape;
- сохранение NaN/Inf, signed zero и специальных битовых паттернов;
- проверка checksum/hash источника и восстановленного содержимого;
- никаких скрытых преобразований точности.

### 3.2. Lossy / Inference

Lossy-профили — отдельный, явно маркированный контракт:
- codec и параметры точности указаны в метаданных;
- профиль не называется lossless;
- качество проверяется на выходе модели: logits, метрики задачи и/или согласованный inference acceptance;
- сравниваются размер, latency, throughput, RAM/VRAM и деградация качества.

Нельзя смешивать точное восстановление и допустимое приближение под одним статусом.

### 3.3. Integrity и commit

- Нельзя объявлять Target активным до успешного завершения обязательных проверок.
- Любой сбой во время Delta apply должен оставлять Base/последнюю подтверждённую версию пригодной либо восстанавливать её.
- GPU chunk SHA-256, CPU full-tensor SHA-256 и strict device readback — разные режимы; их гарантии надо обозначать точно.
- Нельзя утверждать, что целый тензор был хэширован на GPU, если проверялись отдельные чанки.
- Для каждого режима измерять D2H/H2D, RAM/VRAM и стоимость проверки.

---

## 4. Текущее состояние на 17.12.2026

Обозначения: **DONE** — подтверждено кодом/тестом/отчётом; **IN PROGRESS** — ведётся работа; **PENDING** — не принято; **EXPERIMENTAL** — исследовательская реализация, не production-контракт.

### 4.1. RFS Archive и семейные форматы

| Область | Статус | Подтверждённое состояние |
|---|---|---|
| Базовый `.rfs2` container | DONE | Каталог, потоковая запись/чтение, chunking, dedup, integrity и защита от случайной перезаписи покрыты тестами. |
| Family streaming | DONE | Base/Target streams, selective reads, corruption checks и точное roundtrip покрыты тестами. |
| `.rfsrec` W16.0 | EXPERIMENTAL | Рекурсивное представление/codec; не путать с семейным графом. |
| `.rfsrf` W16.1 | DONE | Recursive Family Graph; FULL/XOR/REF leaves, footer/leaf integrity, region reads, exact restore на поддерживаемой схеме. |
| W16.2+ graph runtime | DONE | Pythia/GPT-NeoX graph load, version switch и runtime integration развиты последующими этапами. |

### 4.2. Runtime W16.3–W16.9

Подтверждённый W16.9 baseline для Pythia-1.4B, GTX 1650, checkpoint step142000 → step143000:

| Метрика | Результат |
|---|---:|
| Архив `.rfsrf` | 4,184,279,149 bytes |
| Graph Base load | 26.907 s |
| Direct source load reference | 6.020 s |
| Target version switch | 11.012 s |
| Encoded Delta read | 1,752,466,697 bytes |
| Raw Delta decoded | 2,829,295,616 bytes |
| Delta decode wall | 5.859 s |
| GPU XOR tensors / CPU fallback tensors | 290 / 2 |
| GPU XOR pipeline wall | 0.633 s |
| Target data D2H during GPU-SHA mode | 0 bytes |
| Verified parameter tensors | 292 / 292 |
| Prompt/decode parity smoke check | PASS |

Пояснения:
- Время чтения payload является частью decode wall, не складывать его второй раз.
- GPU kernel time вложен в pipeline wall.
- Integrity mode W16.9 проверяет 290 GPU параметров по независимым 16-KiB SHA-256 chunks и два fallback-тензора полным CPU SHA-256. Это не canonical whole-tensor SHA-256, пересчитанный на GPU.
- Короткая parity-проверка — smoke test, не длинный performance benchmark.

### 4.3. W16.10 — текущее состояние

**W16.10-A: controlled worker screening — SCREENING COMPLETE / PASS.**  
**W16.10-A repeated policy comparison — COMPLETE / PASS.**  
**Рабочая policy для дальнейших W16.10-B измерений: auto. Глобальный default Runtime не менялся.**

Подтверждённая среда:
- Python 3.11.9;
- PyTorch 2.5.1+cu121 и CUDA runtime 12.1;
- CUDA Toolkit 12.1;
- MSVC Build Tools 2022 17.14.47 с `CL=/Zc:preprocessor`;
- GTX 1650, capability 7.5;
- GPU SHA-256 extension успешно собиралось и использовалось;
- 180 unit/regression tests прошли в исходном W16.10-A screening.

Исходный скрининг завершился PASS: шесть конфигураций auto/cold, auto/warm, workers 1/2/4/8. Он показал, что workers 1 и 2 существенно медленнее, workers 8 не дают выигрыша относительно 4, а auto и workers 4 близки. Это был предварительный screening, поэтому default не выбирался.

#### Повторный warm-cache protocol

Один прогревочный auto запуск (не включён в медианы), затем три auto и три workers=4 в чередующемся порядке. Все шесть measured запусков имели sidecar cache hit=true и завершились ok=true.

| Метрика | auto (n=3) | workers=4 (n=3) |
|---|---:|---:|
| Target switch median | **10.083339 s** | 10.298305 s |
| Target switch min–max | 9.958357–10.925017 s | 10.142131–10.752228 s |
| Delta decode wall median | **5.362080 s** | 5.560229 s |
| Payload read median (nested in decode) | 2.183354 s | **1.765754 s** |
| Graph load median | 25.664924 s | 25.701055 s |
| Full process elapsed median | 53.235029 s | 53.424476 s |

Auto имеет на 2.087% лучшую медиану Target switch относительно workers=4. Разрыв небольшой; считать его крупным преимуществом нельзя. Workers=4 показал меньшую медиану чтения payload, но большая общая Delta decode wall означает, что payload read не является единственной составляющей decode. Payload read — вложенная часть decode wall и не должна прибавляться к ней.

#### Integrity и parity

Во всех шести measured runs:
- все 292 параметра проверены;
- 290 параметров проверены GPU chunk SHA-256 по 147,650 чанкам × 16 KiB;
- 2 параметра прошли CPU full-SHA fallback;
- Target tensor data D2H = 0 bytes;
- prefill и decode max absolute error = 0.0;
- generated token IDs match = true, IDs = [13, 285, 253, 751];
- Target Base dependency nodes read = 0;
- max CUDA allocated = 2,559,967,744 bytes;
- итоговый validation_problems = [].

**Решение W16.10-A:** использовать auto как policy следующих измерений W16.10-B. Фиксированный workers=4 не продвигается. Глобальное поведение/default Runtime не меняется.

Подробные документы:
- [Исходный screening](../reports/w16_10/W16_10_A_SCREENING_RESULTS_RU.md).
- [Повторные измерения и решение](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2/w16-10-runtime-hardening/W16_10_A_REPEATED_POLICY_RESULTS_RU.md).
- [Полные исходные отчёты повторов на main](https://github.com/YearOR365/RFS2_Prototype/tree/main/repeat_20261217_181217).

**Следующий этап: W16.10-B phase timing и GPU-SHA vs strict-readback comparison. W16.10-C fault hardening остаётся после B.**

### Уточнение после source audit W16.10-B

Аудит snapshot [W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt](https://github.com/YearOR365/RFS2_Prototype/blob/main/W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt) выявил, что текущие 25–27 s graph_load.load_seconds не являются полной задержкой открытия/загрузки .rfsrf.

В w16_2_recursive_runtime.py reader создаётся с verify_footer=True до all_started. На этом этапе reader последовательно читает и хэширует все байты архива до 32-byte footer (~4.184 GB), парсит manifest и выполняет структурную проверку и DFS в _validate_node_dag. Затем выполняются source schema scans, graph/model schema check и preflight. Только после этого начинается elapsed_seconds; timer graph_load.load_seconds начинается ещё позже, внутри цикла загрузки 292 параметров. Следовательно, обе текущие величины исключают существенную часть startup.

W16.9 также предварительно создаёт sidecar reader с verify_footer=False; этот reader всё равно парсит manifest и валидирует DAG. Затем основной W16.2 reader повторяет manifest/DAG validation и выполняет footer scan. Имеется возможность убрать повторную validation через reader reuse, но только сохранив обязательную проверку footer до доверия к графу.

Внутри текущего Base tensor loop уже находятся recursive leaf I/O/traversal, DEFLATE/inverse-transform, leaf SHA-256 + CRC32, whole-tensor SHA-256, NumPy materialization и parameter.copy_. Один timer не позволяет определить долю каждого этапа.

Подробные выводы и план измерений: [W16_10_B_SOURCE_AUDIT_RU.md](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2/w16-10-runtime-hardening/W16_10_B_SOURCE_AUDIT_RU.md).

Подготовлен non-invasive profiling overlay и runner:
- [sitecustomize.py](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2/w16-10-runtime-hardening/experiments/w16_10_runtime_hardening/sitecustomize.py);
- [W16.10-B phase runner](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2/w16-10-runtime-hardening/experiments/w16_10_runtime_hardening/w16_10_b_phase_timing_runner.py).

Overlay активируется только в диагностическом subprocess, не меняет исходники Runtime, формат графа, веса, kernels или default. Runner выполняет auto primer + три warm auto trials, проверяет integrity/parity и публикует raw JSON/CSV. Пока runner не выполнен локально, W16.10-B execution status остаётся PENDING.


**Новый входной критерий W16.10-B:** измерить process wall и все ранее неучтённые open/footer/manifest/DAG/schema/preflight фазы; отделить их от Base tensor loop и post-load H2D. Footer verification нельзя отключать ради ускорения.


Уточнённая область W16.10-B после аудита полных JSON: Delta path уже содержит payload read/decode, Base copy/hash, CPU XOR, GPU XOR pipeline/device, target hash, commit, H2D/D2H и per-tensor timers. Не дублировать эти измерения без причины. Главный пробел — разложение Base graph_load.load_seconds на reader open/footer/manifest/index, encoded payload read, leaf decode/integrity, tensor assembly и отдельный GPU transfer. Сравнение с direct source loader нужно привести к одинаковому конечному device residency или явно разделить CPU/GPU режимы.

Подробный фазовый контракт: [W16_10_B_PHASE_TIMING_DESIGN_RU.md](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2/w16-10-runtime-hardening/W16_10_B_PHASE_TIMING_DESIGN_RU.md).

### 4.4. HEL 3B — отдельная executor-линия

HEL 3B — executor/backend эксперименты на Ministral 3B Instruct, а не сам RFS2 и пока не integration с `.rfsrf`.

Подтверждённое состояние:
- RFS2 INT4 groupwise archive для Ministral и отдельный LoRA adapter archive;
- CUDA SM75 fused groupwise INT4 path;
- Tile8 выбран и лучше Tile16 в проведённом сравнении;
- LM Head Last Token Optimization оставлен включённым после parity/A-B проверки;
- зафиксированы улучшения prefill/generation в локальных A/B испытаниях.

Будущее направление: интегрировать HEL/executor с RFS Runtime и семейными версиями без смешивания формата модели, executor и CUDA kernels. Интеграция HEL 3B с `.rfsrf` **ещё не выполнена**.

---

## 5. План разработки и контрольные этапы

Порядок отражает зависимости. Поздние этапы можно исследовать параллельно, но не объявлять готовыми до прохождения их gate-критериев.

### Этап 0. Архитектурная фиксация и совместимость

**Цель:** сохранить единые понятия и контракты.

Задачи:
- поддерживать раздельные спецификации Archive, Codec, Family, Runtime и Executor;
- фиксировать версии форматов, совместимость reader/writer и migration policy;
- вести тестовые fixtures и golden hashes;
- любое изменение формата сопровождать backward/forward compatibility решением.

**Gate:** новый разработчик может определить, какой слой отвечает за конкретную функцию, не смешивая `.rfs2`, `.rfsrec`, `.rfsrf` и executor.

### Этап 1. Archive hardening

**Цель:** довести single-model storage до надёжного базового слоя.

Задачи:
- стабилизировать header/catalog/index/footer и правила адресации;
- потоковая запись и selective read;
- проверка целостности контейнера и независимых блоков;
- zero-copy/mmap где это безопасно;
- codec registry с явными версиями и параметрами;
- безопасное поведение при truncated/corrupt archive и нехватке памяти.

**Gate:** lossless roundtrip на разных dtype/shape, включая специальные float значения; повреждения обнаруживаются; большие файлы обрабатываются потоково.

### Этап 2. Family Graph hardening

**Цель:** корректное хранение семейства и lineage нескольких версий.

Задачи:
- стабилизировать schema graph, version IDs, tensor map и leaf references;
- FULL/XOR/DELTA/REF selection с детерминированным planner;
- разрешение base/parent dependencies;
- локальная проверка листьев и целостности footer;
- cost model для размера, read/decode cost и переключения версии;
- позже: несколько родителей, branching/merge и graph GC.

**Gate:** каждая версия восстанавливается байт-в-байт; неверные ссылки и повреждённые листья отвергаются; зависимости графа однозначны.

### Этап 3. Runtime read path

**Цель:** загружать нужные данные без полного чтения семейства.

Задачи:
- быстрый индекс/manifest initialization;
- selective leaf/tensor/range reads;
- persistent archive readers;
- bounded CPU cache и понятные eviction metrics;
- memory planner для streaming workspace;
- backpressure и ограничение параллелизма.

**Gate:** измеряемое selective read, отсутствие лишнего чтения Base/Target payload, ограничение RAM и точный restore.

### Этап 4. Resident version transition

**Цель:** менять версию уже загруженной модели, а не создавать модель заново.

Задачи:
- trusted Base token и связь hash с resident storage/version;
- Delta leaf decode и verification;
- GPU tiled XOR и CPU fallback;
- pinned-host/H2D pipeline;
- атомарный commit Target;
- rollback при corruption, OOM, CUDA failure и прерывании;
- отсутствие Base dependency reads там, где resident Base уже проверен.

**Gate:** Target совпадает с source reference; при любом сбое Target не становится активным; Base сохраняется/восстанавливается; transfers и peak memory измеряются.

### Этап 5. Integrity modes

**Цель:** формализовать гарантии целостности и их стоимость.

Задачи:
- graph footer / manifest authentication;
- trusted Base verification;
- leaf CRC/SHA;
- GPU chunk SHA-256 backend;
- strict device readback control;
- CPU full-tensor SHA fallback;
- отчёт по verified tensors/chunks, D2H/H2D и времени.

**Gate:** режимы имеют недвусмысленные названия и документированные границы гарантии; нет скрытого ослабления integrity ради скорости.

### Этап 6. W16.10 runtime hardening и performance

**Цель:** превратить W16.9 демонстрацию в воспроизводимую, наблюдаемую и отказоустойчивую систему.

Порядок:
1. воспроизводимая сборка GPU SHA extension на согласованном toolchain — DONE на CUDA 12.1 + PyTorch cu121 + MSVC /Zc:preprocessor;
2. W16.10-A initial worker screening — PASS, все шесть запусков ok=true;
3. integrity/parity gate — PASS: 292/292 parameter integrity, logits max error 0, token match, Target tensor data D2H 0;
4. W16.10-A repeated warm-cache comparison — PASS: три auto и три workers=4, все шесть успешно;
5. выбрать рабочую policy для дальнейших измерений — DONE: auto имеет медиану Target switch 10.083339 s против 10.298305 s у workers=4 (2.087%); разрыв небольшой, поэтому Runtime global default не меняется;
6. W16.10-B phase instrumentation: независимые wall-clock границы, CPU phase durations и CUDA event durations;
7. W16.10-B integrity-mode comparison: GPU-SHA vs strict-readback, D2H/H2D/RAM/VRAM и parity;
8. W16.10-C fault injection: corrupt/missing Delta, bad Base token, footer mismatch, hash mismatch, CUDA failure, rollback/interruption.

**Gate:** W16.10-A завершён с ok=true на всех запусках, 292/292 integrity checks, exact smoke parity и сохранёнными summary/raw reports. W16.10-B должен публиковать неперекрывающиеся wall-clock границы и вложенные CPU/CUDA длительности отдельно. W16.10-C должен доказать, что failed Target никогда не становится активным.

**Текущий статус:** A — COMPLETE / PASS; B — NEXT; C — PENDING.
**Рабочая policy для B:** auto. Никакой глобальный worker default в Runtime не изменён.

### Этап 7. Multi-version family workflow

**Цель:** сделать семейство практичным для обновления, ветвления и обслуживания.

Задачи:
- incremental append новых версий;
- общий dedup между версиями/ветвями;
- multi-parent dependencies и merge;
- graph compaction и garbage collection;
- проверка достижимости/целостности всего графа;
- планировщик: хранить Delta или FULL replacement по полной стоимости;
- репликация и перенос только недостающих частей семейства.

**Gate:** добавление новой версии не требует переписывать всё семейство; старые версии продолжают восстанавливаться; GC не удаляет достижимые данные.

### Этап 8. Model Executor integration

**Цель:** сделать RFS Runtime полезным для реального inference, сохраняя разделение слоёв.

Порядок:
1. стабилизировать GPT-NeoX/Pythia integration как референс;
2. определить adapter API для архитектур и model configs;
3. поддержать runtime lifecycle: load → execute → switch version → execute;
4. KV-cache и model instance должны по возможности переживать версионный switch, если это семантически корректно;
5. отдельно измерять storage/runtime overhead и чистое inference время;
6. добавить другие архитектуры по adapter contract.

**Gate:** executor выдаёт parity с direct source model; switch не создаёт скрытую вторую копию всего model state; архитектурные ограничения явно проверяются.

### Этап 9. HEL 3B integration

**Цель:** соединить HEL 3B executor с RFS Archive/Family/Runtime.

Задачи:
- описать как Ministral checkpoint/INT4 representation и LoRA adapters представлены в RFS метаданных;
- определить связь adapter versions с base model versions;
- подключить HEL loader к RFS Runtime APIs, а не к собственным ad-hoc путям чтения;
- проверить безопасное применение версии/adapter changes;
- сохранить Tile8 и LM Head Last Token Optimization только при подтверждении parity и повторяемых A/B;
- тестировать prompt/prefill/decode на реальных входах отдельно от unit tests, не подменяя ими storage/runtime correctness.

**Gate:** HEL может загрузить модель и adapter из RFS-managed representation, выполнить inference, переключить поддерживаемую версию и пройти parity; все компоненты остаются логически разделёнными.

### Этап 10. Compression/representation planner

**Цель:** автоматически выбирать представление по общей стоимости, а не только максимальному сжатию.

Задачи:
- cost model: storage bytes, read amplification, decode CPU/GPU, RAM/VRAM, switch cost;
- профили LOSSLESS и INFERENCE;
- INT8/INT4/groupwise, sparse, low-rank, delta и composition candidates;
- sample/probe только как эвристика, с точной проверкой результата;
- per-tensor/per-layer policy;
- качество lossy профиля проверяется на выходах модели.

**Gate:** planner публикует выбранный codec и измеряемые основания; lossless остаётся точным; lossy имеет явный quality budget.

### Этап 11. Packaging и эксплуатации

**Цель:** сделать RFS2 воспроизводимым инструментом, а не набором экспериментов.

Задачи:
- CLI/API для create, inspect, verify, compare, add-version, switch-version, export;
- versioned schema и migration;
- resumable interrupted writes, recovery и diagnostics;
- benchmarking suite и машиночитаемые reports;
- Windows/Linux toolchain setup;
- documented CPU-only и CUDA backends;
- минимальный reference integration и примеры.

**Gate:** чистая установка, документированный workflow, проверка архива/семейства, воспроизводимые отчёты и понятные ошибки.

---

## 6. Метрики, которые отслеживаем всегда

| Категория | Обязательные метрики |
|---|---|
| Размер | archive bytes, payload bytes, metadata/index overhead, bytes saved vs independent checkpoints |
| Чтение | cold/warm I/O, bytes read, read amplification, selected leaves/tensors |
| Декодирование | decode wall, CPU time, GPU event time, throughput |
| Память | peak RAM, peak VRAM, cache hit/miss, workspace peak |
| Переход версии | end-to-end switch wall, Delta bytes, Base dependency reads, commit/rollback time |
| Integrity | verified tensors/chunks, hashes/CRC, D2H/H2D, fallback count |
| Исполнение | prefill/decode latency, tokens/s, logits error, token parity, KV-cache behavior |
| Качество | loss/perplexity/task metrics и согласованный quality budget для lossy профилей |
| Надёжность | fault cases passed, recovery state, corrupted bytes rejected |

Правила измерений:
- wall-clock и CUDA event durations показывать отдельно;
- nested/subphase timers не складывать повторно;
- cold cache и warm cache маркировать явно;
- одна попытка — screening, не статистически устойчивый результат;
- менять default только после повторов и parity/integrity checks.

## 7. Запреты на архитектурное смешение

1. Не называть RFS2 просто quantization engine или CUDA runtime.
2. Не считать `.rfsrec` и `.rfsrf` одним форматом.
3. Не считать HEL 3B частью RFS2 core.
4. Не считать наличие fused CUDA kernel доказательством корректности Archive/Family.
5. Не считать успешный roundtrip маленького теста доказательством производительности больших checkpoint.
6. Не ослаблять lossless/integrity контракты ради benchmark.
7. Не принимать worker/codec/memory default по одному прогону.
8. Не менять форматный контракт без versioning, tests и migration plan.

## 8. Рабочий процесс и фиксация решений

Для каждого следующего этапа обязательно сохранять:
- цель и гипотезу;
- область изменения (какой слой затрагивается);
- неизменяемые ограничения и non-goals;
- baseline и точные параметры эксперимента;
- полный raw report и краткий summary;
- unit/integration/integrity/parity результаты;
- список известных ограничений;
- принятое решение и обоснование;
- следующий этап и явные критерии входа/выхода.

Статус этапа меняется на DONE только по результату проверки, а не после написания кода или запуска команды.

Рабочие ветки держать отдельно до review. Roadmap-ветка является местом фиксации плана; её наличие не означает автоматического слияния в `main`.

## 9. Ближайший следующий шаг

**Сейчас: W16.10-B — phase timing и integrity-mode comparison.**

W16.10-A полностью закрыт. Повторная warm-cache серия подтвердила auto как рабочую policy дальнейших измерений: median Target switch 10.083 s против 10.298 s у workers=4. Разница небольшая (2.09%), поэтому Runtime global default не менялся.

План W16.10-B:
1. Сначала зафиксировать текущую структуру loader/reader и все существующие timers.
2. Определить единые start/end границы для Base graph open, footer/manifest/index initialization, Base leaf read/decode/materialization и Base→GPU transfer.
3. Отдельно инструментировать Target Delta payload I/O, leaf transform/decode, integrity, CPU fallback, pinned-host stage, H2D wall/CUDA event, GPU XOR event, GPU chunk SHA и commit.
4. Явно маркировать nested/overlapping timers; агрегаты per-tensor/worker не выдавать за end-to-end wall time.
5. Снять end-to-end wall и CPU/device durations отдельно на auto policy.
6. Выполнить GPU-SHA vs strict-readback control на одинаковом Base→Target переходе: integrity semantics, D2H/H2D, peak RAM/VRAM, switch wall и inference parity.

Ключевая исследовательская задача — объяснить разницу между ~25.7 s median graph load через .rfsrf и ~5.7–5.8 s direct source load. Не менять archive/family format и не ослаблять integrity ради ускорения.

Код instrumentation overlay и paired comparison runner подготовлены в ветке `rfs2/w16-10-runtime-hardening`; см. [W16_10_B_PHASE_TIMING_DESIGN_RU.md](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2/w16-10-runtime-hardening/W16_10_B_PHASE_TIMING_DESIGN_RU.md). Runner выполняет warm-up для обоих backend, затем три чередующиеся пары GPU-SHA/strict-readback. Acceptance backend-specific: GPU-SHA — 292/292 verified, Target data D2H=0 и sidecar cache hits; strict-readback — per-tensor full SHA-256 и Target D2H>0. Footer verification и inference parity обязательны в обоих режимах. Найденная ошибка прежнего общего D2H=0 критерия устранена до запуска контрольной серии.

**Результаты W16.10-B (2026-12-17):** measured comparison загружен в https://github.com/YearOR365/RFS2_Prototype/tree/main/integrity_comparison_20261217_210838. Три interleaved пары на backend, все 6/6 runs ok=true и timing_validation=PASS. GPU chunk-SHA: 292/292 integrity (290 GPU tensors / 147,650 chunks + 2 CPU full-SHA fallback), Target data D2H=0; strict-readback: direct Target SHA-256 для всех 292 параметров, Target D2H=2,417,205,248 bytes. Token/logits parity точные. Median Target switch 9.153 s GPU-SHA vs 9.870 s strict (7.27% быстрее); end-to-end parent subprocess wall различается только на 0.24%. Peak CUDA allocated одинаков.

Base profile: main reader/footer open около 3.7 s, footer SHA около 3.5 s на 4.184 GB; Base graph tensor loader около 25.0 s, GPU transfer около 0.6 s. Source Safetensors Base load около 5.7 s, но timed scope не включает тот же набор leaf/tensor/footer integrity work. Внутренние worker timers nested/parallel и не суммируются.

**Остался RAM telemetry follow-up:** первоначальная серия не содержит process peak Working Set. Preflight available RAM и host-stage peak не заменяют OS high-water metric. Новый overlay уже записывает Windows GetProcessMemoryInfo PeakWorkingSetSize/PeakPagefileUsage; выполнить один measured pair GPU/strict после warm-up для завершения memory comparison. Подробности: https://github.com/YearOR365/RFS2_Prototype/blob/rfs2/w16-10-runtime-hardening/W16_10_B_INTEGRITY_COMPARISON_RESULTS_RU.md.

**Текущий статус W16.10-B:** integrity comparison и reader/Base phase profile — PASS; process peak RAM comparison — PENDING. После этого этап W16.10-D fault hardening — NEXT.

W16.10-C — deferred parameter initialization — выполнен отдельной экспериментальной серией на Pythia-1.4B / GPT-NeoX в ветке rfs2/w16-10-runtime-hardening. Standard builder reference составил 55.122 s; candidate build median — 0.953 s; builder-only speedup — 57.83x, экономия — 98.27%. Проведены три измеряемых candidate run. Все прошли: 292/292 Base parameter hashes, 72/72 archived structural buffers с документированными точными dtype normalizations, 73/73 model buffers vs standard builder, Target integrity, D2H=0 и точный prefill/decode/token parity. Полный процесс всё ещё занимал 56.99–59.66 s: ускорение относится только к model construction, а не к полному archive load. Полный отчёт и raw reports: https://github.com/YearOR365/RFS2_Prototype/tree/main/model_init_20261217_201423.

W16.10-C принят как COMPLETE / PASS только для проверенной конфигурации. Он не включён в Runtime: экспериментальный global monkeypatch PyTorch initializers не годится как production API. Отдельный дизайн безопасного opt-in API с architecture adapter, meta parameter slots, eager buffers, tied-weight checks, integrity gate и atomic publication подготовлен в [W16_10_C_PARAMETER_INIT_API_DESIGN_RU.md](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2/w16-10-runtime-hardening/W16_10_C_PARAMETER_INIT_API_DESIGN_RU.md) в ветке rfs2/w16-10-runtime-hardening. Это design proposal, не реализованная возможность.

После B — W16.10-D fault hardening: corrupted/missing Delta, invalid Base trust token, footer/hash mismatch, CUDA failure, rollback failure и interrupted switch. Критерий: failed Target никогда не публикуется как active; подтверждённая Base/last-good version остаётся доступной.

**Статус:** W16.10-A initial screening и повторные измерения — COMPLETE / PASS; W16.10-C deferred parameter initialization — COMPLETE / PASS для Pythia-1.4B на протестированном окружении; W16.10-B — NEXT; W16.10-D fault hardening — PENDING.

---

## 10. Краткая формула проекта

**Archive хранит. Family связывает версии. Runtime выборочно загружает и обновляет. Executor исполняет. Planner выбирает представление по общей стоимости.**

Все оптимизации должны усиливать эту архитектуру, а не подменять её.
