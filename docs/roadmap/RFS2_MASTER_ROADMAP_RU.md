# RFS2 — Master Roadmap и Current State

> Каноническая архитектурная память: [RFS2_ARCHITECTURE_MEMORY_RU.md](../architecture/RFS2_ARCHITECTURE_MEMORY_RU.md). Полная vision и сквозной план по весам, токенам, контексту, KV-cache и выполнению: [RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md](../architecture/RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md). Правила структуры веток и хранения исходников/экспериментальных артефактов: [RFS2_REPOSITORY_HYGIENE_RU.md](../governance/RFS2_REPOSITORY_HYGIENE_RU.md).
> Для специализированной линии модельных весов см. [Fractal Core F0–F7 roadmap](RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md); он уточняет engineering sequence, не заменяя глобальный Master Roadmap или Research Vision.
**Версия документа:** 1.0  
**Дата фиксации:** 2026-12-17  
**Статус:** рабочая дорожная карта экспериментального проекта  
**Каноническая интегрированная ветка:** `main` (документ первоначально сформирован в `rfs2/master-roadmap`)

---

## 1. Главная цель проекта

**RFS2 — Recursive Fractal Storage 2: второе поколение архитектуры рекурсивного фрактального хранения данных.** RFS — экспериментальная архитектура для рекурсивного представления, сжатия, хранения, адресации, восстановления и использования данных ИИ.

Полный исследовательский охват включает пять доменов: **веса моделей; входящие данные и токены; иерархический контекст; вычислительные состояния (включая KV-cache); выполнение и операции над компактным представлением.** Текущие W15/W16 достижения в первую очередь относятся к модельным весам, Archive/Family/Runtime. Остальные домены являются планом исследований и не должны описываться как уже реализованные.

Цель не сводится к архивированию одного checkpoint или к квантованию весов. В первом, модельно-весовом домене RFS2 должна позволять:

1. хранить одну модель в проверяемом контейнере;
2. представлять несколько родственных checkpoint как семейство, переиспользуя общие данные;
3. адресно читать и декодировать необходимые области тензоров;
4. обновлять уже загруженную модель до другой версии, применяя только необходимые изменения;
5. управлять CPU/GPU-кэшами и потоками данных, не требуя безусловной полной распаковки архива в RAM/VRAM.

Для всей архитектуры гипотеза шире: веса, токены, контекст и вычислительные состояния можно представить как взаимосвязанные рекурсивные объекты с общей адресацией и выборочным восстановлением. Возможность выполнять операции непосредственно над компактным представлением — отдельная исследовательская цель. Каждое направление проверяется собственными correctness, quality и performance gates. Полная последовательность этапов приведена в RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md.

**RFS2 — не просто ZIP-архиватор, не только квантователь и не отдельный CUDA kernel.**

## 2. Термины и границы

Чтобы дальше не смешивать разные уровни архитектуры, фиксируем терминологию.

| Уровень | Ответственность |
|---|---|
| **Container / Archive** | Физический файл, manifest, индексы, адресация, целостность |
| **Codec** | Преобразование блока: RAW, DEFLATE, XOR/DELTA, далее — LOW-RANK, SPARSE, quantized и композиции |
| **Family Graph** | Связи между версиями, общие блоки, зависимости и способы восстановления |
| **Reader / Runtime** | Выборочное чтение, декодирование, кэширование, подача весов CPU/GPU |
| **Model Executor** | Исполнение самой нейросети: слои, attention, KV cache, LoRA, sampling |
| **Backend / Kernel** | Низкоуровневые операции исполнения, включая INT4 CUDA kernels |

### Важные различия форматов

- `.rfs2` — базовый контейнер одной модели.
- `.rfsrec` — экспериментальный формат W16.0 для рекурсивного кодирования матриц.
- `.rfsrf` — экспериментальный Recursive Family Graph W16.1 и последующих этапов.
- `.rfs2`, `.rfsrec` и `.rfsrf` нельзя считать взаимозаменяемыми. Нужны явно определённые версии формата, правила совместимости и миграции.

Рекурсия — механизм, который применяется только когда экономия размера и стоимость декодирования оправдывают дополнительные узлы и метаданные.

## 3. Принципы, которые нельзя нарушать

1. **Lossless и lossy — разные контракты.** LOSSLESS должен восстанавливать точные исходные байты, dtype, shape и специальные значения. INFERENCE может использовать приближённые представления, но допускаемая ошибка должна быть явно объявлена и проверяться на выходе модели.
2. **Никакого скрытого понижения точности.** Профиль, кодек и допуски должны быть указаны в manifest.
3. **Целостность — часть формата и Runtime.** Проверки chunk/tensor/archive должны быть различимы и описаны; provenance-проверка не должна называться прямой SHA-256 проверкой восстановленного GPU-тензора.
4. **Память ограничена явно.** Кэши, staging buffers, очереди декодирования и scratch должны иметь измеряемые пределы.
5. **Обновление безопасно.** Ошибка чтения, декодирования или проверки не должна оставлять частично изменённый параметр/модель без корректного статуса.
6. **Сравнение честное.** Размер архива, RAM, VRAM, холодная загрузка, переключение версии и скорость инференса — отдельные метрики.
7. **Не оптимизировать ради оптимизации.** Новая сложность добавляется только при измеримом выигрыше либо при закрытии необходимого функционального ограничения.

## 4. Текущее состояние — 2026-12-17

Статусы ниже отражают проверенные артефакты и отчёты в аудиторском пакете. «Проверено» означает наличие указанного эксперимента, а не промышленную готовность.

### 4.1 Основная линия RFS2 — W15/W16

| Компонент | Текущее состояние | Что ещё не следует утверждать |
|---|---|---|
| RFS2 v2 container | Прототип заголовка, manifest, chunk data/index, footer и integrity checks | Не считать финальным стабильным стандартом |
| Streamed Safetensors import | Есть потоковый импорт тензоров/срезов и точная сверка | Не равнозначно полноценному streaming inference |
| RFS Family (W15) | Есть shared Base + lossless bytewise XOR Delta для пары версий | Не путать с более поздним рекурсивным графом |
| W16.0 Recursive Codec | Исследованы рекурсивные листья и обратимые представления; отдельно выполнялся low-rank probe | Low-rank probe не означает, что lossy codec уже включён в runtime |
| W16.1 Recursive Family Graph | Экспериментальный `.rfsrf`: SPLIT/LEAF и XOR/FULL/REF; построен граф для двух Pythia checkpoint | Builder ограничен двумя версиями и одинаковой схемой tensor names/dtype/shape |
| W16.2 Recursive Runtime | Reader подключён к GPT-NeoX исполнителю; проверялась загрузка и переключение между двумя версиями | Не доказан универсальный runtime для любых архитектур |
| W16.3 Resident Base/Delta | Развит путь обновления параметров на месте | Проверки относятся к описанной тестовой конфигурации |
| W16.4 Sparse Delta audit | Sparse bitmap проверялся на реальной паре; для данной пары оказался невыгоден | Не включать sparse автоматически без повторного cost test |
| W16.5 Adaptive Delta | Оптимизированы декодирование и применение Delta на уровне параметра с bounded decode queue | Это не уменьшает автоматически raw объём дельты |
| W16.6 Pinned transfer overlap | Развивался overlap host/device transfer и CUDA работы | Отдельно проверять метрики на целевой системе |
| W16.7 GPU Delta | Развивалось применение Delta на GPU | Учитывать цену проверки целостности и readback |
| W16.8 GPU-resident pipeline | Есть tiled GPU XOR pipeline и provenance mode без полного D2H readback результата | Provenance не равен прямому SHA-256 readback целевого тензора |
| W16.9 GPU chunk integrity | В аудиторском отчёте зафиксирован успешный GPU-прогон на GTX 1650 | Один короткий прогон не доказывает производительность на длинных последовательностях или всех моделях |

### 4.2 Что подтверждает W16.9

Аудиторский пакет содержит отчёт `W16_9_FULL_GPU_RUNTIME.json`. В нём зафиксировано:

- граф `.rfsrf` для Pythia-1.4B, две версии: `step142000` и `step143000`;
- размер графового архива: **4,184,279,149 байт**;
- 364 исходных tensor entries: 292 параметра и 72 структурных буфера;
- GPU: NVIDIA GeForce GTX 1650, compute capability 7.5;
- 24 transformer layers на CUDA;
- `delta_apply_mode = gpu_resident_tiled_xor_provenance_no_readback`;
- prefill logits и KV-decode logits совпали с независимым Safetensors reference в приведённом тесте (ошибка 0.0);
- сгенерированные token IDs совпали;
- заполнение KV cache проверено для 24 слоёв;
- тест короткий: 4 входных токена и 4 новых токена.

В том же отчёте загрузка Base из графа заняла около **26.91 с**, тогда как прямая загрузка source checkpoint — около **6.02 с**; graph prefill/decode также несколько медленнее source path в этой короткой конфигурации. Поэтому W16.9 — важное доказательство корректности GPU-resident Delta pipeline, но не доказательство конкурентной скорости загрузки. Снижение времени загрузки и переключения остаётся приоритетом.

Режим provenance в W16.8/W16.9 проверяет цепочку происхождения (аутентифицированные метаданные/базу, целостность Delta leaf и детерминированный GPU XOR), но не вычисляет SHA-256 конечного GPU-тензора прямым чтением результата обратно на CPU. Для этого предусмотрен отдельный strict readback контроль. Эти два режима должны оставаться явно различимыми.

### 4.3 W16.10-D Runtime Hardening — актуальные результаты на 2026-12-18

В дополнение к W16.10-A/B/C и D13 evidence, для D-B-01 локально применён guarded W16.7 model transaction patch. Пользователь подтвердил:
- существующие W16.7 regression tests: 10/10 PASS;
- D-B-01 model transaction CPU tests: 4/4 PASS;
- targeted real-CUDA transaction integration на GTX 1650 SM75: PASS; два CUDA-параметра Target-коммитятся tiled XOR, injected fault после второго commit приводит к W16.6 reverse recovery `second → first`, Base SHA и два trust token восстановлены;
- on-disk `.rfsrf` integration: штатные `RFSRecursiveFamilyWriter` и `RFSRecursiveFamilyReader`, временный архив, footer/manifest validation, отключённый Reader cache, disk leaf decode, W16.7 CUDA XOR, injected fault, W16.6 rollback и `reader.verify_all()` для Base/Target — PASS.

On-disk test archive: 2 tensor entries, 2 versions, 4 Target XOR leaves, 0 Target FULL leaves; 39,065 encoded Delta bytes прочитано с диска; GPU XOR — 2 tensors / 4 kernels / 4 MiB; CPU fallback 0; оба Target SHA и оба восстановленных Base SHA совпали. Временный архив удалён после теста; рабочие checkpoints/archives не менялись.

**Что это доказывает:** D-B-01 теперь подтверждён на synthetic CPU regressions, реальной CUDA-памяти и полном on-disk Writer → Reader → leaf decoder → GPU apply → rollback → verify_all пути.

**Что не доказывает:** полная D01–D14 fault matrix, W16.9 chunk-hash overlay внутри on-disk transaction test, concurrent inference visibility, production serving-level atomic publication и concurrent Reader file I/O. По user-run reports D01–D08 имеют PASS evidence; D09/D10/D11 изолированный stdlib coordinator прошёл Windows/Python 3.11.9: 11/11. Это prototype PASS, не production acceptance. D12 retirement cleanup/retry и D14 process-local idempotency prototype добавлены; их combined Windows/Python 3.11.9 run завершился 19/19 PASS (2026-12-18T07:53:49.072075+00:00). D14 не обещает exactly-once после process restart. Request-scoped Executor GenerationLease adapter добавлен как следующий isolated harness (27 tests); real PyTorch integration, immutable payload enforcement и Reader concurrency пока не проверены.

Локальный W16.7 patch SHA-256: `1b84a82aa6a4f745c53d1c24f66597e8f866179130f7d3e7c64ec99f4537c061`; pristine `.w16_10_db01.bak` сохранён у пользователя. Патч не влит в `main`.

### 4.3 Отдельная линия HEL 3B / Ministral

HEL 3B — модельный исполнитель и испытательный backend, а не определение всей архитектуры RFS2.

На локальной машине пользователя зафиксирована следующая линия:

- Ministral 3B Instruct, 14 слоёв;
- собственный `.rfs2` архив с groupwise INT4 представлением;
- LoRA adapter;
- CUDA fused INT4 Tile8 kernel для SM75 / GTX 1650;
- full-model prefill/decode A/B ранее показал заметное ускорение fused INT4 относительно baseline;
- LM Head Last Token оптимизация прошла A/B для контекстов 128/512/1024: выходная последовательность LM head сокращается до 1 токена, parity последних logits прошёл (cosine около 0.999997); выигрыш prefill составил примерно 6.3–6.8%.

**Критическое разграничение:** текущий INT4 archive и Tile8 backend HEL не означают, что Ministral уже использует `.rfsrf` Family Graph, рекурсивные Delta или переключение семейством версий. Интеграция HEL с Recursive Family Runtime — будущий отдельный этап.

## 5. Главные пробелы

1. Нет единой зафиксированной спецификации совместимости между `.rfs2`, `.rfsrec` и `.rfsrf`.
2. Family Graph builder пока ограничен парой checkpoint с идентичной схемой тензоров.
3. Не завершена и не доказана производительная N-version/branching Family Graph модель.
4. Холодная загрузка через Graph заметно медленнее прямой загрузки в W16.9.
5. Нужно систематически сравнить strict readback и provenance integrity modes.
6. Не доказан оптимальный путь переключения для длинного списка параметров на GPU.
7. HEL 3B ещё не подключён к полноценному Recursive Family Runtime.
8. Нет общего воспроизводимого benchmark suite для размера, загрузки, version switch, памяти, transfer traffic, integrity и inference parity.
9. Нужен устойчивый формат manifest/schema/versioning и инструменты миграции перед стабильным релизом.

## 6. Roadmap и критерии выхода

### Этап 0 — Architecture Freeze и воспроизводимая база

**Цель:** зафиксировать договорённости и не допускать смешения прототипов.

Работы:
- сохранить данный документ как главную точку отсчёта;
- оформить отдельную спецификацию контейнера, Family Graph и Runtime API;
- инвентаризировать реальные файлы/версии форматов и manifest schemas;
- составить матрицу совместимости форматов и кодеков;
- сохранить исходные benchmark reports как неизменяемые baseline;
- завести единый реестр тестов и результатов.

**Выход:** архитектурный документ, format compatibility matrix, список API и проверяемые baseline-команды. Никаких изменений рабочих CUDA/model source на этом этапе.

### Этап 1 — W16.10 Runtime Hardening и performance diagnosis

**Цель:** сделать существующий двухверсионный Runtime повторяемым, измеримым и отказоустойчивым.

Работы:
- воспроизвести W16.9 на тех же входных checkpoint и железе;
- раздельно измерить cold archive open, Base load, first parameter materialization, Base→Target switch, warm-cache switch и model execution;
- записывать decoded bytes, leaf count, cache hits/misses, CPU staging, H2D/D2H bytes, kernel time, peak RAM/VRAM;
- отдельно прогнать provenance и strict readback и документировать гарантию каждого;
- проверить ошибки/повреждённые leaf, неверную Base hash, отмену и отсутствие частичного commit;
- сравнить с прямой загрузкой Safetensors и с текущим RFS2 Family baseline.

**Критерий выхода:** повторяемые отчёты на одной конфигурации; все integrity/parity тесты проходят; известны и объяснены основные компоненты времени и памяти; нет скрытых integrity компромиссов.

### Этап 2 — N-version Recursive Family Graph

**Цель:** перейти от одной пары Base→Target к настоящему семейству версий.

Работы:
- определить формальную модель parent/version/branch и идентификаторы версий;
- сделать builder для 3+ checkpoint и ветвящихся графов;
- задать правила совместимости schema: одинаковые тензоры, добавленные/удалённые тензоры, изменившиеся dtype/shape;
- сохранять XOR/FULL/REF выбор на уровне leaf; решение принимать по реальной закодированной стоимости вместе с metadata/index;
- обеспечить multi-hop восстановление, адресное чтение региона и bounded cache;
- добавить тесты для одинаковой версии, цепочки A→B→C, веток A→B и A→C, повторного merge только при явно определённых правилах;
- измерять экономию относительно двух baseline: независимые RFS2 archives и обычное chunked DEFLATE.

**Критерий выхода:** минимум три checkpoint в одном семействе, минимум две ветви; каждый target точно восстанавливается и проверяется; размер/стоимость доступа измерены против baseline; повреждения зависимостей выявляются до commit.

### Этап 3 — Runtime version switching и data-path optimization

**Цель:** быстро обновлять активную модель, не загружая второй полный экземпляр и не перечитывая неизменившиеся параметры.

Работы:
- построить version switch planner: какие параметры unchanged, XOR-updated, FULL-replaced или REF-shared;
- объединять мелкие операции на уровне параметра/плитки;
- оптимизировать порядок чтения, bounded decode queue и cache reuse;
- уменьшать лишние CPU staging и H2D/D2H transfer;
- обеспечить отмену/rollback или гарантированное прекращение Runtime при ошибке;
- измерить cold switch, warm switch, несколько последовательных переключений и переключение между ветками.

**Критерий выхода:** безопасное переключение в одном model instance, повторяемые метрики по всем путям данных, bounded memory и exact output parity с независимо загруженным Target. Численные performance targets назначить только после воспроизводимого baseline, не подменять их произвольными обещаниями.

### Этап 4 — HEL 3B integration

**Цель:** подключить Ministral/HEL к RFS2 Family, не смешивая экспериментальный INT4 backend с базовыми гарантиями Family Graph.

Порядок:
1. определить базовый и целевой checkpoint Ministral с идентичными архитектурными требованиями;
2. создать независимые эталонные checkpoint и проверить их schema;
3. построить для них lossless Family Graph — сначала без INT4/приближённых кодеков;
4. подключить Family Reader к загрузчику HEL и проверить точное восстановление весов;
5. выполнить Base→Target switch в одном экземпляре HEL;
6. только после lossless parity спроектировать совместимость Family Delta с groupwise INT4 representation;
7. определить отдельно семантику LoRA: adapter как отдельный объект/версия, merged checkpoint или иной явно описанный механизм.

Tile8 и LM Head Last Token остаются backend оптимизациями HEL. Они не заменяют Family Runtime и не должны менять форматную семантику RFS2.

**Критерий выхода:** HEL загружает версии из одного Family Graph, переключает версию без полной повторной загрузки, проходит проверку весов/логитов/KV cache, а INT4/LoRA пути документированы и проверены отдельно.

### Этап 5 — Codec portfolio и adaptive representation planner

**Цель:** научить RFS2 выбирать представление для данных по измеримой стоимости, а не навязывать один алгоритм.

Кандидаты: RAW, DEFLATE с обратимыми transforms, XOR/DELTA, REF, FULL, далее LOW-RANK, SPARSE и quantized representations.

Работы:
- определять стоимость хранения вместе с metadata/index;
- учитывать decode latency, peak scratch и memory traffic;
- выбирать codec per tensor/region/leaf;
- поддерживать явные LOSSLESS и INFERENCE profiles;
- для lossy профиля проверять PPL/downstream и model-output metrics, а не только RMSE весов;
- не добавлять codec, если он проигрывает сильному baseline.

**Критерий выхода:** planner воспроизводимо выбирает кодек/комбинацию по заданному objective (size, latency, memory, precision), записывает решение в manifest и сохраняет возможность точного аудита.

### Этап 6 — Stabilization и release

**Цель:** превратить исследовательский прототип в воспроизводимый инструмент.

Работы:
- зафиксировать versioned specs и compatibility guarantees;
- CLI для pack/import/build-family/inspect/verify/extract/stream/switch;
- единый regression suite и benchmark suite;
- fuzzing парсеров, malformed archive tests, interrupted-read tests;
- документировать threat model, integrity levels, atomicity и recovery;
- собрать чистый release package и примеры для поддерживаемых моделей;
- маркировать экспериментальные возможности и неподдерживаемые комбинации.

**Критерий выхода:** новая машина может воспроизвести build, verify, load и version-switch по документации; старые архивы имеют предсказуемую совместимость; отчёты подтверждают заявленные свойства.

## 7. Benchmark protocol — единая система доказательств

Для каждого сравнения сохранять:
- exact source checkpoint IDs, hashes, schema и model architecture;
- hardware, driver, CUDA, PyTorch, Transformers версии;
- archive format/version, codec settings, leaf/chunk size, cache limits, decode workers;
- cold/warm distinction, warmups, repeats и median/p95;
- compressed archive bytes и полные metadata/index bytes;
- bytes read/decompressed, leaf decodes, cache hits;
- RAM/VRAM peak, staging buffers, H2D/D2H traffic;
- Base load, Target switch, prefill, decode;
- exact tensor SHA или явно заявленный provenance integrity mode;
- logits parity, KV-cache parity и token-ID parity.

Каждый benchmark должен включать прямой исходный checkpoint baseline и соответствующий независимый архивный baseline. Не сравнивать результаты с разными prompt lengths, dtype, cache state или hardware configuration без явного пояснения.

## 8. Ближайшие конкретные задачи

Работаем в таком порядке:

1. **Продолжить W16.10-D fault hardening:** D01–D08 имеют user-run JSON PASS evidence; D09/D10/D11/D12/D14 isolated coordinator прошёл Windows/Python 3.11.9 run (19/19); request-scoped Executor GenerationLease adapter теперь также PASS (27/27, Windows/Python 3.11.9). Все эти результаты prototype-level: реальный PyTorch Executor, immutable per-generation model storage и concurrent Reader I/O не проверены.
2. **После Executor adapter prototype PASS — снять точную локальную source inventory:** выполнить RUN_W16_10_D_EXECUTOR_SOURCE_INVENTORY.bat, сверить pinned W16.5–W16.9 hashes и определить фактический inference/Executor entrypoint, model factory, mutation sites и Reader I/O. Затем спроектировать production serving boundary: отдельный Target Executor/model instance в private staging, полная integrity/parity проверка и публикация immutable generation handle; старый экземпляр освобождать только после reader lease drain. Нельзя использовать последовательный in-place Parameter.copy_() как atomic publication. Reader seek/read/cache/stats должны быть сериализованы или разделены по Reader instances. Durable idempotency across restart требует persistent transaction journal.
3. **Повторить W16.9 baseline и закрыть instrumentation gaps:** cold archive open, Base load, first materialization, Base→Target switch, warm switch, provenance/strict readback и inference parity на одинаковом hardware/checkpoint.
4. **После fault acceptance и performance measurements выбрать одно узкое место** и исправлять только его, повторяя полный integrity/parity regression.
5. **Затем перейти к Этапу 2 — N-version Recursive Family Graph:** builder для 3+ checkpoint, branching, multi-hop restore и совместимость schema; не подключать HEL к Family до надёжной двухверсионной базы.

HEL 3B текущий рабочий runtime не переписывать в рамках этапа 0/1. Tile8 kernel зафиксировать как текущий выбранный вариант; LM Head Last Token оставить включённым после пройденного A/B. Любые дальнейшие изменения — только отдельными проверяемыми патчами и с backup.

## 9. Что не делаем сейчас

- Не переписываем весь runtime ради теоретической производительности.
- Не меняем выбранный Tile8 на другой tile без нового обоснованного эксперимента.
- Не объявляем `.rfsrf` универсальным N-version форматом до реализации и тестирования.
- Не включаем lossy LOW-RANK/SPARSE/quantized Family nodes без явного precision contract.
- Не называем provenance mode эквивалентом direct target SHA-256.
- Не утверждаем, что HEL 3B уже использует recursive family switching.
- Не объединяем форматы только ради одного расширения файла.
- Не выдаём короткий smoke test за доказательство производительности на длинных контекстах и крупных моделях.

---

## 10. Определение успеха RFS2

RFS2 можно считать доказавшей свою основную идею, когда она на реальном семействе checkpoint одновременно показывает:

1. меньшее суммарное хранение, чем независимые полные архивы;
2. корректное и проверяемое восстановление любой версии;
3. адресный доступ к нужным фрагментам;
4. быстрое и безопасное переключение активной модели с переиспользованием неизменившихся весов;
5. измеряемую экономию RAM/VRAM или передач данных без скрытых компромиссов целостности;
6. воспроизводимую интеграцию хотя бы с одним полноценным model executor.

**Финальная формула проекта: RFS2 хранит не просто модели — RFS2 управляет семействами их представлений и обновлений и подаёт нужную версию в исполняющую систему.**


### W16.10-D user-run update — 2026-12-18

D01 footer, D02 payload, D03 manifest leaf SHA descriptor, D07 Reader short read and D08 CUDA decoder-worker exception all PASS in the user's on-device report. D08 confirms first-parameter GPU commit followed by worker failure, reverse rollback `second → first`, both Base SHA exact, 2 trust tokens restored, worker pool drained and Reader `verify_all()` successful. Environment: GTX 1650 SM75 / PyTorch 2.5.1+cu121 / CUDA 12.1.

Next: execute the separately prepared D04 CUDA SHA backend failure, D05 CUDA allocation OOM fallback and D06 host MemoryError after partial GPU commit. D09–D12/D14 remain not tested/not applicable until the required public APIs and transaction seams exist.

### W16.10-D D04-D06 user-run update — 2026-12-18

D05 CUDA tile-allocation OOM fallback PASS: GPU path disabled after injected allocation failure, both tensors completed through W16.6, Target SHA exact and Reader `verify_all()` successful. D06 host MemoryError PASS after first CUDA Target commit: rollback `second → first`, both Base SHA exact, two trust tokens restored, model `RESTORED_BASE`, Reader `verify_all()` successful.

D04 did not execute because the CUDA extension build environment could not find `cl.exe` in PATH (`C++ host compiler was not found in PATH`). This is BLOCKED, not a runtime failure and not PASS. A separate runner `RUN_W16_10_D04_RETRY_WITH_MSVC_ENV.bat` now activates Visual Studio's x64 Developer Environment via `VsDevCmd.bat`, verifies `cl.exe`, and reruns the pinned D04-D06 harness. Retry prepared, not yet executed.



### W16.10-D D04-D06 retry user-run update — 2026-12-18 07:23 UTC

**D04/D05/D06 all PASS** in user-run JSON report (`PASS_D04_D05_D06`, exit code 0). D04's real compiled CUDA SHA extension loaded and passed KAT; one injected failure at `sha256_chunks` dispatch boundary after self-test caused fail-closed trust-token invalidation, while tiled XOR recovery restored exact Base SHA and Reader `verify_all()` passed. D05 deterministic CUDA tile allocation OOM correctly disabled GPU XOR and used W16.6 for both tensors with exact Target SHA. D06 injected host MemoryError after a real first CUDA Target commit triggered rollback `second → first`, exact Base hashes, two restored trust tokens, `RESTORED_BASE` and successful Reader verification. D05 is not a physical all-VRAM exhaustion test; D04 does not simulate illegal native-kernel access/context damage.

Together with the earlier user-run D01/D02/D03/D07/D08 report, the applicable D01–D08 fault probes now have PASS evidence. A separate stdlib-only D09/D10 coordinator prototype has been implemented; authoring-host CPU probes passed 6/6, including worker drain, staging cleanup failure, both cancel/commit winners, and 16 barrier contention rounds. This prototype is not yet user-Windows validated and is not integrated with W16.5–W16.9 or a serving executor; therefore production D09/D10 remain NOT ACCEPTED. Next: run `RUN_W16_10_D_D09_D10_COORDINATOR_PROTOTYPE.bat`, then design the immutable generation lease/executor adapter. D11/D12/D14 remain NOT IMPLEMENTED / NOT TESTED. D13 and D-B-01 retain their narrower evidence scopes. Do not modify `main` or merge branches.


### W16.10-D D09/D10 user Windows validation and D11 prototype update — 2026-12-18

D09/D10 isolated coordinator prototype passed on the user's Windows/Python 3.11.9 environment: 6/6, zero failures/errors, exit 0. This is prototype compatibility evidence only, not production Runtime or serving acceptance.

An isolated D11 increment adds expected-generation CAS, active-generation read leases, and retired-generation tracking. Five new tests cover competing switch requests (one winner), old generation pinning until lease release, stable reader snapshot across publication, explicit rebase after stale rejection, and concurrent idempotent lease close. Commit-pinned runner: RUN_W16_10_D_D09_D10_D11_GENERATION_LEASE_PROTOTYPE.bat. D11 remains USER RUN REQUIRED / NOT ACCEPTED. Payload immutability is not enforced; executor adapter and concurrent Reader file I/O/cache safety remain open. D12 cleanup manager and D14 idempotent commit are not implemented. Do not modify main.


### W16.10-D D09/D10/D11 Windows PASS; D12/D14 prototype prepared — 2026-12-18

User-run D09/D10/D11 coordinator report timestamp 2026-12-18T07:44:26.280963+00:00: PASS_D09_D10_D11_COORDINATOR_PROTOTYPE, 11 tests, zero failures/errors, exit code 0. This is isolated stdlib CPU prototype validation, not production serving acceptance.

D12/D14 extension is now added:
- D12 lease-aware post-commit generation retirement; cleanup failure remains pending with attempt/error metadata and explicit retry, without rolling back the active Target.
- D14 process-local idempotent commit replay; same transaction ID with a different Base/Target/request fingerprint is rejected.
- Combined probe reruns D09/D10/D11 and adds D12 cleanup/deferred lease/retry tests and D14 replay/concurrent replay/collision tests. Expected 19 test methods, including the fail-closed requirement for an explicit transaction ID to carry a request/content fingerprint.
- Runner: RUN_W16_10_D_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE.bat.

D12/D14 remain USER RUN REQUIRED / NOT ACCEPTED. The extension does not make idempotency durable across restarts; Executor snapshot integration, immutable tensor storage, and concurrent Reader I/O remain open. Do not change main.


### W16.10-D transaction prototypes — D09/D10/D11/D12/D14 Windows PASS — 2026-12-18

User-run report timestamp 2026-12-18T07:53:49.072075+00:00: PASS_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE, 19 tests, 0 failures, 0 errors, exit code 0. D09 cancellation/drain/cleanup, D10 linearizable cancel/commit, D11 CAS/generation leases, D12 lease-aware post-commit cleanup/retry, and D14 process-local idempotent commit/fingerprint collision rejection all passed.

This remains isolated stdlib CPU prototype evidence: no W16.5–W16.9 integration; no real CUDA/archive/Executor inference; no concurrent Reader I/O; no durable exactly-once across restart; payload immutability remains a caller contract. Production acceptance stays open. Next step: prototype a request-scoped Executor adapter which acquires exactly one GenerationLease and retains it until synchronous inference (or an explicitly awaited completion) is finished. The existing sequential mutable Parameter.copy_() transition cannot be advertised as atomic inference publication. Keep main unchanged.


### W16.10-D — D09/D10/D11/D12/D14 prototype PASS; Executor adapter prepared — 2026-12-18

User report 2026-12-18T07:53:49.072075+00:00: PASS_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE, 19/19, exit 0 on Windows/Python 3.11.9.

A request-scoped GenerationExecutorAdapter has been added as an isolated stdlib prototype. It pins one GenerationLease for synchronous inference, waits for concurrent Future completion, and holds the lease for a streaming iterator until exhaustion/close/error. Eight new tests rerun the prior 19 transaction tests (27 total). Runner: RUN_W16_10_D_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE.bat. This is PREPARED / USER RUN REQUIRED; it does not exercise the real PyTorch model.

Production integration blocker confirmed in W16.2 source snapshot: _load_model_from_recursive_graph() copies tensors sequentially into one mutable model via parameter.copy_(). A GenerationLease around that same mutable model cannot prevent mixed-version reads. Production must build/verify a separate Target Executor/model instance (or immutable/COW storage) before publishing the new Generation; old instance retires only after all request leases drain. The actual shared Reader also needs compound seek/read/cache/stats locking or one Reader per transaction. No main or production source changes.


### W16.10-D Executor GenerationLease adapter — Windows PASS — 2026-12-18

Пользовательский отчёт `2026-12-18T08:02:06.866976+00:00`: `PASS_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE`, 27/27 tests, 0 failures, 0 errors, exit code 0. Все 19 тестов D09–D14 и 8 тестов adapter прошли на Windows/Python 3.11.9. Проверены request-scoped lease для synchronous callback, streaming iterator и Future completion, а также освобождение lease при exception/close/awaitable rejection.

Это только stdlib isolated prototype: real PyTorch Executor не тестировался; W16.5–W16.9 не интегрированы; immutable model payload — caller contract; concurrent Reader file cursor/cache/stats не тестировались; serving inference atomicity и durable exactly-once across restart не заявляются.

Следующий шаг: read-only local Executor source inventory на текущем локальном дереве пользователя. Доступный historical source snapshot показывает W16.2 diagnostic loader с последовательным `parameter.copy_()` в одном mutable model и не содержит явного общего serving Executor. Нельзя делать production patch до определения актуального entrypoint и source hash. 


### W16.10-D Executor Source Trace — подготовлен — 2026-12-18

Пользователь загрузил read-only inventory \`w16_10_executor_source_inventory_20261218_081319.json\`. Отчёт охватил 33 Python-файла, 0 AST parse failures, 33 потенциальных model mutation sites и 97 Reader/file-I/O call sites. W16.5–W16.9 local SHA совпали с ожидаемыми значениями; первоначальный false флаг был вызван неверными именами W16.5/W16.6 в inventory pin table. Таблица исправлена в runner.

Source trace по доступному W15.12/W16.2 snapshot подтверждает, что Base/Target переходы меняют один и тот же model object параметр за параметром. W15.12 DynamicCache локален одному prefill/decode прогону; это не подтверждает serving request cache lifecycle. W16.5 выполняет Reader seek/read в вызывающем потоке до отправки уже считанных bytes в decoder worker pool, однако конкурентное использование одного Reader независимо не доказано безопасным.

Добавлены read-only trace runner и документ:
- \`experiments/w16_10_runtime_hardening/w16_10_executor_source_trace.py\`
- \`experiments/w16_10_runtime_hardening/RUN_W16_10_D_EXECUTOR_SOURCE_TRACE.bat\`
- \`experiments/w16_10_runtime_hardening/W16_10_D_EXECUTOR_SOURCE_TRACE_RU.md\`

Runner нужно выполнить на текущем локальном дереве: это подтвердит D-B-01 W16.7 и W16.9 patched source, которые нельзя подменять historical snapshot на main. Загрузить JSON \`w16_10_executor_source_trace_*.json\` в рабочую ветку.

**Production integration остаётся NOT ACCEPTED.** Безопасная целевая схема: отдельный Target model/Executor в private staging → полная integrity/parity verification → атомарная публикация immutable Generation handle → retirement старого объекта после drain всех leases. Main и production source не изменялись.
