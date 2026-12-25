# Рабочая памятка ИИ-ассистенту по проекту RFS2

**Версия памятки:** 1.1  
**Составлена:** 2026-12-25  
**Последняя сверенная точка main:** 93cb3dda9d266823bdc8ec6a6061b2c075d832f1687b8a4d02a378c974d29578 (25.12.2026)  
**Назначение:** быстро восстановить смысл проекта и его реальные границы в будущих технических сессиях.  
**Важно:** это навигационная рабочая память, а не замена архитектурной спецификации, тестового отчёта или проверки актуального кода.

---

## 1. Что такое RFS2

**RFS2 = Recursive Fractal Storage 2** — исследовательская архитектура рекурсивного представления, хранения, сжатия, адресации, связывания версий, выборочного восстановления и использования данных ИИ.

Главная мысль проекта:

> Archive хранит. Family связывает версии. Reader/Runtime выборочно читает, декодирует и обновляет. Executor исполняет модель. Backend ускоряет вычисления. Serving безопасно публикует и удерживает поколения модели.

RFS2 — не просто ZIP-архиватор, не только квантователь, не модель HEL и не отдельный CUDA kernel. Рекурсивное представление должно оправдывать себя измеряемой экономией или функциональной выгодой с учётом метаданных, индекса, стоимости доступа, декодирования, RAM/VRAM и времени переключения.

### Не путать названия

| Термин | Значение |
|---|---|
| **RFS2** | Имя архитектуры: Recursive Fractal Storage 2 |
| **.rfs2** | Контейнер / архив одной модели |
| **.rfsrf** | RFS Recursive Family Graph — отдельный формат семейного графа |
| **.rfsrec** | Экспериментальный рекурсивный codec для матриц |
| **HEL** | Отдельный модельный Executor / приложение на базе Ministral 3B; потенциальный клиент RFS2 Runtime |

HEL не является синонимом RFS2. INT4 и CUDA в HEL — оптимизации конкретного исполнителя, а не автоматическое доказательство возможностей общего хранилища.

## 2. Каноническая точка проекта и навигация

- Репозиторий: [YearOR365/RFS2_Prototype](https://github.com/YearOR365/RFS2_Prototype).
- Каноническая интеграционная ветка: **main**. Исторические W15/W16/HEL ветки сохраняют происхождение экспериментов; не считай их текущей основной линией без проверки.
- Перед каждым новым анализом проверь актуальный HEAD main, дату последнего коммита, активные PR и workflow runs. Не полагайся только на эту памятку: она может устареть.
- Ключевые документы:
  - [Карта фактической архитектуры](PROJECT_ARCHITECTURE_RU.md)
  - [Архитектурная память](RFS2_ARCHITECTURE_MEMORY_RU.md)
  - [Research Vision и roadmap](RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md)
  - [Master Roadmap](../roadmap/RFS2_MASTER_ROADMAP_RU.md)
  - [Development Plan](../roadmap/RFS2_DEVELOPMENT_PLAN_RU.md)
  - [Fractal Core F0–F7 roadmap](../roadmap/RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md) — специализированная линия модельных весов, подчинённая общей RFS2 vision и Master Roadmap
  - [Гигиена репозитория](../governance/RFS2_REPOSITORY_HYGIENE_RU.md)
  - [Security policy](../../security/SECURITY_RU.md)

Карта исходников:

| Путь | Роль |
|---|---|
| rfs2/format.py | Константы, заголовок и физическая структура контейнера |
| rfs2/writer.py | Потоковая запись, чанки, дедупликация, финализация |
| rfs2/reader.py | Чтение, валидация структуры и проверка целостности |
| rfs2/codecs.py | Базовые RAW и DEFLATE |
| rfs2/family.py | Shared Base + bytewise XOR Delta для пары версий |
| rfs2/recursive_family.py | Прототип RFS Recursive Family Graph |
| rfs2/runtime.py | Экспериментальные потоковые CPU-примитивы |
| rfs2/w15_*, rfs2/w16_* | Эволюция Reader/Runtime, CPU/GPU data path и integrity |
| rfs2/cuda/ | CUDA-компонент chunk SHA-256 |
| experiments/w16_10_runtime_hardening/ | Fault probes, transactions, leases, coordinator/serving prototypes |
| experiments/hel_int4_cuda_sm75/ | HEL-specific packed INT4 CUDA kernels, tests и benchmarks |
| outputs/ | Измерения и evidence; сами по себе не production-код |

## 3. Что уже реализовано — и что это доказывает

### RFS2 Archive

В rfs2/ есть действующий Python namespace и прототип контейнера:
- фиксированный 96-байтовый header;
- JSON manifest;
- независимые data chunks и JSON chunk index;
- 40-байтовый footer;
- RAW и DEFLATE;
- потоковая запись с ограниченным буфером и дедупликацией;
- случайное и потоковое чтение;
- проверки SHA-256 и CRC32 на уровне chunks, а также проверка digest контейнера и восстановленных тензоров.

Это рабочая основа формата, но **не финальный стабильный стандарт**: нужны versioned schema contracts, compatibility policy, migration rules, fuzzing и clean-install/release workflow.

### Family и Recursive Family Graph

- rfs2/family.py реализует семейный архив с одним Base и Target, восстановленным как побайтовый XOR: target_bytes = base_bytes XOR delta_bytes.
- XOR не является арифметическим вычитанием float. Он сохраняет биты lossless-представления, включая специальные значения.
- Текущий базовый builder требует одинаковых tensor names, dtype и shape у Base и Target. Это ограничение, а не универсальная поддержка произвольных изменений схемы.
- rfs2/recursive_family.py — отдельный экспериментальный формат графа с рекурсивным разбиением и leaf-узлами, XOR и повторным использованием одинаковых блоков (REF); в архитектурных материалах также описан FULL.
- Настоящее N-version семейство с несколькими версиями и ветвями, общим builder, schema evolution и завершённым production graph runtime ещё не следует считать готовым.

### Отдельная линия Fractal Core для модельных весов

На 25.12.2026 существует открытая Draft feature-линия [PR #2](https://github.com/YearOR365/RFS2_Prototype/pull/2), ветка `feature/fractal-pattern-discovery`. Она не входит в main до merge.

В этой ветке:
- discovery prototype реализован в `rfs2/fractal_discovery.py`;
- RFSRF2 exact graph Writer/Reader и DOMAIN_REF находятся в `rfs2/recursive_family.py`;
- изолированный RFSRF3 approximate CPU reference находится в `rfs2/fractal_approx.py`;
- соответствующие спецификации и roadmap F0–F7 доступны в `docs/README_RU.md`.

Не переносить статусы этой ветки на main и не называть её runtime-accepted: тесты, импорты, исполнения и builds в рамках текущей работы не выполнялись.

### Runtime и модельное исполнение

- Есть отдельные W15/W16 пути для потокового чтения, CPU/GPU Delta, GPU-resident обработки и integrity.
- rfs2/runtime.py содержит экспериментальный streaming linear CPU path. Не называй его универсальным runtime для любых моделей.
- У HEL есть модельно-специфичный Ministral/INT4/CUDA эксперимент. В текущем Git-дереве нет завершённого самостоятельного root-пакета hel/ или core/mistral/; часть HEL integration README ссылается на локальные компоненты, которых нет в tracked tree. Clean-checkout воспроизводимость HEL поэтому не подтверждена.
- Общего Token Store, Hierarchical Context Store, KV-cache reuse layer для RFS2 и native operations over compressed representation пока нет. Это исследовательские направления, а не текущие завершённые возможности.

## 4. Обязательные различия в точности и целостности

1. **LOSSLESS** означает точное восстановление исходных байтов, dtype и shape по объявленному контракту.
2. **Lossy / INFERENCE / semantic** — отдельный профиль с явно объявленными codec, допуском и quality checks. Не обещай точное восстановление без original/residual/reference.
3. **Chunk SHA**, **tensor SHA**, **container digest**, **source provenance** и **GPU output verification** — разные гарантии. Называй конкретный уровень проверки.
4. Provenance-проверка W16.8/W16.9 не равна прямому вычислению SHA-256 всего восстановленного GPU-тензора через readback. Strict readback и GPU chunk-SHA/provenance должны оставаться явно различными режимами.
5. Наличие CUDA kernel не доказывает корректность Archive/Family Graph/transaction lifecycle. Наличие теста на одной модели/GPU не доказывает универсальную производительность.
6. Не утверждай, что RFS2 всегда сжимает лучше альтернатив. Сравнивай с сильными baseline (в том числе независимые archives и обычный chunked DEFLATE) и учитывай metadata/index и decode cost.

## 5. Измерения: использовать аккуратно

### W16.9 — Pythia / GPU-resident Delta

В roadmap зафиксирован тест на Pythia-1.4B, GTX 1650 / SM75, две версии и 24 transformer layers на CUDA. Короткий parity test использовал 4 входных и 4 новых токена; в отчёте указаны совпадающие logits/token IDs и заполнение KV cache.

Одновременно Base из Family Graph загружался около **26,91 с**, тогда как прямой source Safetensors path — около **6,02 с**. Это сильное evidence корректности конкретного pipeline, но отрицательный сигнал по cold-load latency. Не скрывать его при обсуждении преимуществ RFS2.

### HEL INT4 CUDA — модельно-специфичный A/B

В experiments/hel_int4_cuda_sm75/END_TO_END_AB_RESULTS.md более поздний follow-up сообщает:
- одна и та же GTX 1650 / SM75;
- 53-token prompt и ровно 32 generated tokens;
- один загруженный model + adapter, чередование режимов и reset KV cache;
- два измеренных повтора на режим;
- 0 fused calls в baseline и 3 234 успешных fused calls в каждой fused trial;
- median полного прогона: 43,642 с baseline против 2,115 с Vec8 decode + Vec8 Tile8 prefill — заявлено 20,64×;
- benchmark отмечен как локальный пользовательский результат, не CI и не независимое воспроизведение.

Это относится к конкретному HEL INT4 kernel/runtime и короткому фиксированному сценарию. Не переноси этот коэффициент на Archive, Family Graph, универсальный RFS2 Runtime или другие модели. Feature flag остаётся opt-in; default off.

Всегда различай:
- локальный пользовательский результат;
- воспроизводимый автоматический тест;
- CI PASS;
- независимое внешнее воспроизведение.

Не называй результат «проверенным CI», если CI его не запускал.

## 6. Текущие важные пробелы и review notes

Ниже — зафиксированные на момент последней проверки выводы; перед исправлением снова посмотри актуальную реализацию.

1. **Writer overwrite semantics.** В RFS2Writer.finalize() используется os.replace(), а у базового Writer нет явного opt-in контракта overwrite=False. Прямое использование Writer может заменить существующий целевой файл. В Family Builder есть своя предварительная проверка, но она не заменяет гарантию в базовом API. Нужны явная политика перезаписи и regression tests.
2. **Family schema evolution.** Нужны добавленные/удалённые тензоры, изменившиеся shape/dtype, несколько версий, цепочки и ветвления.
3. **Reproducible project setup.** На момент архитектурного аудита не было root pyproject.toml, общего корневого tests/ или единого build/test manifest.
4. **CI scope.** Workflow-файл не означает, что workflow запускался. Часть workflow targeted и привязана к экспериментальным веткам/path filters; нет полной общей CPU/unit/integration/CUDA CI matrix для всех слоёв.
5. **HEL clean checkout.** Перенести фактические runtime/model sources и интеграцию в воспроизводимый компонент, не полагаясь на локальные пути и не смешивая его с общим RFS2 core.
6. **Serving lifecycle.** Отдельно доказать durable catalog, atomic publication, CAS/fencing, request/stream leases, multi-process convergence, worker restart/recovery, retirement cleanup и rollback на нескольких процессах. Process-local prototype PASS не равен production serving.
7. **Cold-load performance.** Диагностировать чтение graph/base, decode, CPU staging, H2D/D2H, cache и integrity. Холодная загрузка должна сравниваться с тем же source checkpoint и одинаковым scope измерений.
8. **Format stability.** Зафиксировать версии схем, совместимость и migration прежде, чем объявлять стабильный release.

### Открытый HEL PR

На последней проверке PR [#1](https://github.com/YearOR365/RFS2_Prototype/pull/1) был **open + draft**, с 246 изменёнными файлами и примерно 312 тысячами добавлений; его base — hel/int4-cuda-sm75-prototype, а не main. Поэтому он не означает, что HEL уже интегрирован в каноническую ветку.

Описание PR содержало прежний A/B результат 8,41×, в то время как более поздний follow-up в END_TO_END_AB_RESULTS.md указывал 20,64× и валидацию Vec8. Перед review PR следует синхронизировать его описание с актуальными evidence и уточнить, какие именно файлы действительно должны войти в интеграцию. Не вливать такой широкий PR без разбиения/проверяемого scope.

## 7. Репозиторий и безопасность

- На последней сверке репозиторий был **Public**.
- Security audit от 20.12.2026 утверждает, что текущее дерево main обезличено и текущие refs веток приведены к очищенному дереву; старые commit objects/history не переписывались.
- Поэтому удалённые из текущей версии пути, traces или архивы могут сохраняться в прежней публичной Git-истории, forks, clones и скачанных копиях.
- Security scanner эвристический: его PASS означает отсутствие настроенных сигнатур в просканированном снимке, а не абсолютную гарантию отсутствия секретов.
- На последнем известном HEAD 11106cb GitHub Actions показывал успешный запуск Security scan; combined status checks были пустыми. Это **не** означает общий CI PASS.
- Перед публикацией outputs/traces проверяй локальные пути, hostname, username, email, переменные окружения, credentials и вложенные архивы. Не коммить .env, токены, ключи или локальные конфиги.

Подробности: [Security Audit](../../security/SECURITY_AUDIT_2026-12-20_RU.md) и [Security Policy](../../security/SECURITY_RU.md).

## 8. Как будущему ассистенту работать с проектом

- Сначала проверь latest main, commit SHA/date, ветки, PR, workflow runs и соответствующие тесты. Указывай точку, к которой относится вывод.
- При работе над Fractal Core модельных весов используй специализированный план F0–F7 из `RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md`. Он подчинён общей Research Vision P0–P12 и Master Roadmap, не переопределяет их глобальные этапы.
- Исторические обозначения F2/F3/F4 в старых технических документах/коде — названия прежних engineering work packages. Новую нумерацию F0–F7 применяй к Fractal Core roadmap; не переименовывай существующие API и файлы только ради номера этапа.
- Разделяй **реальный код**, **документацию**, **локальные пользовательские отчёты**, **автоматические тесты** и **CI evidence**.
- Не смешивай RFS2, .rfs2, .rfsrf, .rfsrec, HEL, INT4 kernel и Serving.
- Не называй эксперимент production-ready только потому, что есть README, runner или один успешный тест.
- Не обещай универсальное сжатие, скорость или снижение VRAM без полного сравнения и точного scope.
- При code review указывай конкретный файл/метод, последствия, приоритет и тест, который должен закрыть риск.
- Предлагай сначала минимальные изменения с regression tests. Не перестраивай архитектуру/каталоги косметически до фиксации API и migration tests.
- Не выполнять локальные скрипты, сборки, установки или destructive operations без явного согласия пользователя. При работе через LocalBridge следовать отдельному пользовательскому протоколу подтверждений.
- Сохраняй отрицательные результаты и evidence. Не удаляй traces/reports/archives только по имени или дате — сначала проверь provenance, ссылки и ценность baseline.

## 9. Рекомендуемая очередность развития

1. Укрепить Archive: overwrite policy, parser/fuzz tests, versioned schema и clean package/install.
2. Закрепить контракты Archive / FamilyGraph / Reader / Runtime и единую regression + benchmark suite.
3. Завершить N-version Family Builder и branching graph для 3+ checkpoints, включая schema changes.
4. Устранить cold-load/switch bottlenecks, сохранив точные integrity/parity gates.
5. Сделать HEL воспроизводимым отдельным Executor и подключить его к Family Runtime сначала через LOSSLESS path.
6. Завершить serving lifecycle: сначала process-local end-to-end, затем multi-process fault/recovery и CUDA worker validation.
7. Лишь затем расширять общую архитектуру на tokens, hierarchical context, shared KV-cache и native operations over compact representation.

**Основной принцип:** сейчас ценнее сделать уже существующие Archive → Family → Runtime → Executor → Serving слои цельными, воспроизводимыми и проверяемыми, чем добавлять новые экспериментальные направления.

## Fractal Core F3 — Reader working-set update (feature branch, 2026-12-25)

This update applies only to `feature/fractal-pattern-discovery` / PR #2. It is not in canonical `main` until merge.

Current static Reader changes in `rfs2/recursive_family.py`:
- `estimate_region_working_bytes()` recursively models explicit in-flight buffers for LEAF inverse transforms/region copies, XOR sibling results, DOMAIN_REF identity/transpose/residual, and SPLIT destination/child retention.
- Optional `max_working_bytes` preflight is exposed on `read_region_bytes()`, `read_region()`, `read_tensor()`, `iter_tensor_blocks()`, and `verify_all()`; streaming/verification applies the limit separately per tile.
- `RFSRecursiveFamilyRuntime.stream_linear()` and `stream_recursive_family_linear()` accept `reader_max_working_bytes` and forward it to weight/bias Reader tile streams.
- This controls Reader tile-decode estimates only. It excludes accumulated full bias bytes/Torch clone, model inputs/outputs, the consumer carry buffer and concurrent operations.
- LRU eviction occurs before inserting a new leaf; `clear_cache()` and `close()` release retained cache bytes. RFSRF2 DEFLATE leaf `stored_size < raw_size <= leaf_bytes`; RFSRF1 validation semantics are unchanged.
- The working-set formula is a conservative explicit-allocation admission estimate, not a process-RSS hard cap. OS high-water RAM and read amplification remain unmeasured.

Evidence boundary: no tests, imports, Python execution, builds, benchmarks, CI, or runtime checks were run for these changes. Continue static-only work unless the owner explicitly changes that restriction.
