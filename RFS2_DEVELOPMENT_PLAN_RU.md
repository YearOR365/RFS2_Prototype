# RFS2 — единый план разработки

**Дата актуализации:** 17 декабря 2026  
**Репозиторий:** `YearOR365/RFS2_Prototype`  
**Ветка этого документа:** `rfs2/master-roadmap`  
**Назначение:** единая рабочая карта архитектуры, этапов, критериев готовности и текущих блокеров. Это живой документ: обновлять после каждого принятого этапа, не переписывая историю результатов.

---

## 1. Главная цель проекта

**RFS2 — система компактного хранения, представления, версионирования, обновления и исполнения семейств нейросетевых моделей.**

Цель не сводится к квантованию, CUDA-ускорению или упаковке одного checkpoint. Важен полный жизненный цикл модели:

1. Сохранить модель компактно и проверяемо.
2. Сохранить несколько родственных версий с повторным использованием общих данных.
3. Представить изменения между версиями как граф зависимостей и дельт.
4. Загружать только нужные данные и нужную версию, не перечитывая всё семейство.
5. Обновлять уже загруженную модель, используя общую базу и только необходимые изменения.
6. Исполнять модель через отдельный runtime/executor, не смешивая формат хранения с конкретной архитектурой модели или GPU backend.

Ключевой принцип: **формат, codec, family graph, runtime и model executor — разные слои системы с явными контрактами.**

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

**W16.10-A: controlled decode-worker screening — SCREENING COMPLETE / PASS.**

Подтверждённая среда:
- Python 3.11.9;
- PyTorch 2.5.1+cu121 и CUDA runtime 12.1;
- CUDA Toolkit 12.1;
- MSVC Build Tools 2022 17.14.47 с `CL=/Zc:preprocessor`;
- GTX 1650, capability 7.5;
- GPU SHA-256 extension успешно собралось и использовалось во всех шести прогонах;
- `MAX_JOBS=1`, `TORCH_CUDA_ARCH_LIST=7.5`;
- 180 unit/regression tests прошли за 3.276 s.

Первоначальный blocker был устранён:
- CUDA 13.5/CCCL завершал компиляцию ошибкой MSVC C1189 из-за traditional preprocessor;
- рабочий screening выполнен на CUDA 12.1, согласованной с PyTorch cu121, и с `/Zc:preprocessor`.

Все шесть прогонов завершились `ok=true`:
- auto_cold_primer;
- auto_warm;
- workers_1;
- workers_2;
- workers_4;
- workers_8.

Итоги:
| Режим | Target switch | Delta decode wall |
|---|---:|---:|
| auto_cold_primer | 10.480 s | 5.180 s |
| auto_warm | **10.450 s** | 5.488 s |
| workers_1 | 22.358 s | 16.206 s |
| workers_2 | 14.343 s | 8.972 s |
| workers_4 | 10.694 s | 5.710 s |
| workers_8 | 10.771 s | 5.775 s |

Integrity/parity во всех шести прогонах:
- 290 параметров проверены GPU SHA-256 по 147,650 chunks × 16 KiB;
- 2 параметра прошли CPU full-SHA fallback;
- 292/292 параметра integrity verified;
- Target tensor data D2H = 0 bytes;
- prefill и decode max absolute error = 0.0;
- generated token IDs match = true;
- все отчёты содержат `ok=true`.

Интерпретация:
- единичный лучший результат показал auto warm (10.450 s);
- workers_4 близок (10.694 s, около 2.3% медленнее);
- workers_8 не быстрее workers_4;
- workers_1 и workers_2 заметно медленнее;
- большая часть decode tasks фактически использовала один worker; верхний предел влияет только на более крупные задачи;
- Graph Base load в этих прогонах занимал около 23.9–26.3 s и остаётся важным кандидатом для W16.10-B phase timing;
- sidecar preparation: 6.494 s cold, около 0.14–0.15 s warm.

**Worker default не меняется.** Одна screening-серия недостаточна для окончательного выбора. Следующий шаг — повторить auto и workers_4 минимум по три раза в одинаковом warm-cache protocol.

Подробный сохранённый разбор: [`W16_10_A_SCREENING_RESULTS_RU.md`](W16_10_A_SCREENING_RESULTS_RU.md).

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

**Цель:** превратить W16.9 демонстрацию в воспроизводимую систему измерений.

Порядок:
1. добиться воспроизводимой сборки GPU SHA extension на согласованном toolchain — DONE на CUDA 12.1 + PyTorch cu121 + MSVC `/Zc:preprocessor`;
2. выполнить W16.10-A: cold primer, warm auto, workers 1/2/4/8 — SCREENING PASS, все шесть запусков завершились успешно;
3. сверить integrity всех параметров, parity logits/tokens и D2H — PASS: 292/292 parameters, logits max error 0, token match, Target tensor data D2H 0;
4. повторить auto и workers_4 минимум по три раза с одинаковым warm-cache protocol — NEXT;
5. выбрать worker default только по повторяемым warm/cold measurements; до этого default не менять;
6. добавить W16.10-B phase timing без суммирования nested timers;
7. сравнить GPU-SHA и strict-readback режимы;
8. W16.10-C fault injection: corrupt/missing Delta, bad Base token, footer mismatch, hash mismatch, CUDA failure, rollback/interruption.

**Gate:** screening-прогоны завершены с `ok=true`, 292/292 parameter integrity checks, inference parity и сохранённым сводным отчётом; worker default принят только после повторных серий.

**Screening conclusion:** auto warm = 10.450 s target switch; fixed 4 = 10.694 s; fixed 8 = 10.771 s; fixed 1/2 существенно медленнее. Это предварительное сравнение, не смена default.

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

**Сейчас: повторная серия W16.10-A для подтверждения worker policy.**

1. Повторить auto (warm-cache) минимум три раза.
2. Повторить workers_4 минимум три раза при тех же входах, integrity backend, cache policy и RAM/VRAM reserves.
3. Сравнить median и разброс Target switch / Delta decode wall, одновременно проверяя 292/292 integrity, logits/token parity и Target tensor D2H=0.
4. Не менять worker default до завершения повторов.
5. Затем перейти к W16.10-B: отдельно инструментировать graph open/footer/index, Base decode/materialization, Base→GPU transfer, Delta I/O/decode, CPU fallback, GPU XOR, GPU chunk SHA, commit и end-to-end wall time.
6. После W16.10-B выполнить W16.10-C fault hardening.

**Статус:** W16.10-A screening завершён успешно; повторная серия и выбор worker default остаются PENDING. GPU SHA-256 extension собралось и работало на CUDA 12.1 + PyTorch cu121 + MSVC `/Zc:preprocessor`. Все 180 тестов и все шесть screening reports прошли.

---

## 10. Краткая формула проекта

**Archive хранит. Family связывает версии. Runtime выборочно загружает и обновляет. Executor исполняет. Planner выбирает представление по общей стоимости.**

Все оптимизации должны усиливать эту архитектуру, а не подменять её.
