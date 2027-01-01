# Рабочая памятка ИИ-ассистенту по проекту RFS2

**Версия памятки:** 1.2  
**Составлена:** 2026-12-31  
**Последняя сверенная базовая точка main перед переносом HEL Fractal 0.1:** 0df346c3734871d9f8cd2d518ce3909a11df271574167e1f275d34fb7e7a21fc (31.12.2026)  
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
  - [Fractal Core F0–F8 roadmap](../roadmap/RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md) — специализированная линия F2 Discovery, подчинённая общей RFS2 vision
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
| rfs2/recursive_family.py | Прототип RFS Recursive Family Graph и общий recursive leaf partition helper |
| rfs2/fractal_discovery.py | Read-only F2 Pattern Discovery prototype, переиспользующий готовые RFS2/W16 helpers |
| rfs2/runtime.py | Экспериментальные потоковые CPU-примитивы |
| hel/fractal_text.py | HEL Fractal 0.1 recursive byte model; shared composer, scale/node residuals, similarity over recursively derived byte prototypes |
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


### Fractal Core F2 — read-only Discovery prototype (main, 2026-12-25)

- Канонический план: `docs/roadmap/RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md`; это специализированная линия внутри общей RFS2 roadmap, не отдельный engine.
- `rfs2/fractal_discovery.py` — analysis-only модуль: exact hash/byte confirmation, sampled SimHash/LSH shortlist, exact XOR residual cost, affine FP16/INT8 probes, candidate report и multi-checkpoint CLI.
- Переиспользует `rfs2/w16_recursive_codec.py::_best_leaf`, `rfs2/family.py::_xor_block`, `rfs2/recursive_family.py::_raw_from_safetensors_region`, `_NP_DTYPE_BY_NAME`, `_iter_recursive_leaf_regions` и `_validate_version_label`.
- Partition общий с текущим RFSRF1 Writer: Writer использует `_split_recursive_region` в `_build_pair_region`, Discovery — `_iter_recursive_leaf_regions`; поэтому default `leaf_bytes` следует той же longest-axis геометрии. Block IDs — SHA-256 canonical logical identity, не склеенная строка пользовательского tensor name; пустая group автоматически наследует tensor name.
- `iter_safetensors_blocks()` читает существующим Safetensors region path и сохраняет BF16 identity. `rfs2.__init__` exposes Discovery symbols lazily, so normal Archive imports remain light.
- Scope is restricted to one `object_id`; default search stays within exact group label; optional `cross_group_search` widens only inside that object. Input block order controls source-before-target DAG policy.
- Discovery does not write `.rfs2`/`.rfsrf`, does not modify weights, and does not call Runtime. Report is `ANALYSIS_ONLY`; estimated pair storage is not full archive size.
- Default retained input budget is 1 GiB; exact/LSH index entries are separately capped (`max_index_entries`, default 1.2M). This bounds entry count, not actual Python heap/RSS. Hitting `max_blocks` or `max_total_input_bytes` returns an explicitly truncated partial report; a single oversized block is rejected. Candidate records expose one logical source dependency and raw source-variant bytes, but not physical Reader I/O, decoder peak-working-set or process RSS.
- CLI accepts repeated `--source` / `--version-id` pairs in source-before-target order, emits a JSON report, and records each checkpoint filename/size/SHA-256 with pre/post digest comparison. Optional `--groups-json` and `--cross-group-search` define the search pool. Optional repeated `--lowrank-tensor` invokes the existing W16.0 `lowrank_patch_probe()` separately for each checkpoint; its patch-level output is not included in F2 candidate ranking.
- Controlled-loss affine candidates remain `eligible_for_encoder=false` even when `max_relative_l2` marks their diagnostic quality gate as passed; F4 codec/encoder is not implemented. Exact XOR candidates additionally expose raw residual byte count and SHA-256; direct exact references expose zero residual bytes.
- F2 acceptance remains open pending deterministic execution evidence and reports on representative checkpoints. The CLI has not been run on a real checkpoint. No imports, tests, Python execution, builds, benchmarks, CI or runtime checks were run during this static implementation pass.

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
5. **HEL Fractal Text.** Первая Fractal 0.1 модель теперь находится в каноническом hel/ package и имеет clean-checkout tests/workflow. Динамический topology growth и снятие fixed context/width limits остаются следующей реализационной задачей. Исторический Ministral/INT4 path по-прежнему отдельный и требует собственной clean-checkout проверки.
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


## 10. HEL Fractal Text 0.1 — актуальный mainline contract

- Канонический код: hel/fractal_text.py; compatibility import: experiments/HEL_FRACTAL_01_MODEL.py.
- Trainer/data/generation: experiments/HEL_FRACTAL_01_TRAIN.py, HEL_FRACTAL_01_BUILD_DATA.py, HEL_FRACTAL_01_GENERATE.py.
- Model checkpoints используют RFS2 v2.0 tensor leaves и compute graph metadata.
- CPU regression tests: experiments/tests/test_hel_fractal_text.py; workflow: .github/workflows/hel-fractal-text.yml. Наличие workflow не равно CI PASS — проверять runs и status у текущего commit.
- Архитектурная опора — технический журнал §33 и исходный анализ Fractal 0.1 в §2.

Текущая реализация всё ещё фиксирует context_bytes как power-of-two и width 16–512. В ней нет автоматического динамического роста model topology, candidate quarantine, Episode/Concept semantic memory, независимого Critic и мультимодальных audio/image/video pathways. Следующее изменение должно расширить эту же mainline модель, не подменять её Transformer/Instruct архитектурой.


## 12. HEL Fractal Text 0.3 — проверяемая эволюция

- main содержит §36: HEL Fractal Text 0.3 с document-level train/validation/untouched-test для RU/EN/ZH и отдельным evolution runner.
- Candidate — глубокая копия baseline; only candidate получает grow_width и FractalGraphFlow updates. Baseline parameter digest проверяется до/после.
- Candidate сначала проходит deterministic paired validation windows. При неуспехе untouched test не открывается.
- Claim создаётся atomically по fingerprint полного набора исходных документов с привязкой к языку. Смена seed, split fractions, manifest или baseline SHA не позволяет повторно открыть test того же корпуса. Для следующего эволюционного цикла нужны новые исходные документы.
- Acceptance означает только выполнение заданного byte-loss gate, не понимание/семантическую компетентность. Нет автоматического serving promotion, semantic fields или multimodal executor.
- CPU CI для commit 448c977 прошёл compileall и test suite. Каждый последующий SHA должен иметь собственный successful run.

Продолжать с §33 как architecture compass и §§34–37 как исходной реализации. Не начинать параллельную модель и не заменять fractal executor Transformer/Instruct.


### HEL Semantic Memory v1 — добавлено в main

- `hel/semantic_memory.py`: typed immutable records for Evidence, SurfaceForm, Concept, Episode, Relation, versioned SemanticGraph, candidate/approval/mutation record; source hashes and exact byte spans; supports/contradicts polarity; stale-revision protection.
- `hel/semantic_rfs2.py`: standard RFS2 U8 payload adapter for canonical graph JSON. This is a HEL-level logical graph snapshot inside an ordinary `.rfs2`, not a new `.rfsrf` schema and not a native columnar graph store.
- The first slice is a data/provenance contract only. It does not implement semantic inference, MDL-based birth, split/merge, uncertainty calibration, Critic, retrieval ranking, lifecycle/GC, or automatic training.
- The CPU workflow runs the whole `experiments/tests` directory so semantic graph tests are not silently omitted.
- See `docs/architecture/HEL_SEMANTIC_MEMORY_CORE_RU.md` and §43 in `HEL_RFS2_TECHNICAL_LEDGER_RU.md`.


### HEL Semantic Memory — evidence inspection / abstention follow-up

- После §45 доступен `inspect_surface_candidates`: он перепроверяет актуальный lexical candidate set, сверяет полный source SHA-256/byte_count и возвращает точные Evidence byte spans; без исходных bytes evidence остаётся unavailable.
- В context inspection входят только direct Relations, закреплённые за переданным Episode; graph traversal и filtering кандидатов не выполняются.
- `evaluate_surface_ambiguity` abstains при нескольких кандидатах, непроверенном Evidence или противоречивых прямых context Relations. Один проверенный lexical candidate передаётся на external review; автоматического Concept selection нет.
- Код и четыре regression tests находятся в PR #4 (`hel/semantic-evidence-abstention`); CPU workflow run `53035224757` завершился success. До merge это не является mainline functionality.


## RFS2 Native Byte-Lane Palette — принятый исследовательский baseline (2027-01-01)

- Эксперимент Native Byte-Lane Palette / R2PAL001 признан успешным по точному round-trip, скорости и воспроизводимости и принят как baseline дальнейших исследований.
- Evidence: PR #5, commit `0e8547503ffcab0d355d45df98e6b82729d7aa3771d535d927aa2ad3b981408b`; GitHub Actions run [53160811291](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53160811291), artifact [18409174465](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53160811291/artifacts/18409174465).
- Четыре независимые модели прошли точное восстановление SHA-256 и все четыре скоростных условия. Encode speedup vs DEFLATE: 1.42–3.69x; decode: 2.98–3.58x; полный archive write vs AUTO: 1.32–2.43x; read: 1.77–1.95x.
- Размер не универсально лучше: на этих четырёх моделях Palette в сумме на 0.62% больше AUTO; Pythia-70M на 5.00% меньше AUTO, три F32-only модели на 0.95–1.46% больше. Отдельная пара SmolLM2 ранее дала примерно 11.0% уменьшение; сумма шести независимых архивов — примерно 2.30% уменьшение, но это не единый объединённый тест.
- Код находится в `experiments/research/rfs2_palette_kernel.cpp`, `rfs2_codec_search.py`, `rfs2_validate_four_architectures.py` и отдельном GitHub Actions workflow. Отчёт: [RFS2_NATIVE_PALETTE_CODEC_VALIDATION_RU.md](RFS2_NATIVE_PALETTE_CODEC_VALIDATION_RU.md).
- **Важно:** это research-only метод. Постоянный registry `rfs2/codecs.py`, production Writer/Reader и HEL integration пока не обновлены. HEL потребуется совместимый RFS2 codec integration перед чтением/созданием таких архивов; HEL model architecture менять не нужно.
- В дальнейшем считать этот метод подтверждённой экспериментальной отправной точкой, но не production default и не универсальным победителем по размеру. Следующие gates: собственная адаптивная политика по блокам, отдельная оптимизация F32, HEL checkpoint save/resume с точной проверкой и backward-compatibility tests.


### Абсолютная скорость four-architecture Palette

Из исходного JSON-артефакта run 53160811291 сохранены абсолютные throughput (MiB/s):
- Полный RFS2 Writer AUTO → Palette: BERT 25.39→61.80 write, 187.25→330.72 read; GPT-2 29.84→68.30, 196.96→352.96; Pythia-70M 30.02→39.60, 192.91→375.92; FLAN-T5-small 27.47→62.80, 188.33→359.02.
- Codec-only DEFLATE → Palette: BERT 32.55→120.21 encode, 258.85→770.57 decode; GPT-2 36.16→126.41, 276.23→865.86; Pythia-70M 35.76→50.71, 273.04→978.60; FLAN-T5-small 32.99→103.88, 261.30→909.43.
- Aggregate throughput over four independent runs (sum logical bytes / sum elapsed time): full archive write 27.88→60.32 MiB/s (2.16x), read 191.65→349.54 MiB/s (1.82x); codec encode 34.28→102.72 (3.00x), decode 267.26→853.84 (3.19x). These are not measurements of one combined archive.
- Absolute table and measured seconds are in docs/architecture/RFS2_NATIVE_PALETTE_CODEC_VALIDATION_RU.md; source JSON artifact: [run 53160811291 artifact 18409174465](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53160811291/artifacts/18409174465). Runner CPU AMD EPYC 9V74, CPU-only, 1 MiB blocks for primary method; warm page cache on random access.


---

## Актуальное дополнение: параллельность RFS2 (01.01.2027)

Реализация общего ограниченного parallel path добавлена в PR #5:

- `rfs2/parallel.py`: общий bounded ordered execution helper; автоматический cap 8 worker threads, queue cap по умолчанию 2×workers.
- `RFS2Writer`: независимые encode/SHA-256/CRC32 операции для chunks выполняются в worker pool; spool/index/dedup/journal commit сохраняют строгий порядок.
- `RFS2Reader`: независимые chunk read/decode/hash/CRC задачи выполняются параллельно; на POSIX используется positional `os.pread`; итератор отдаёт данные в tensor order.
- `PagedChunkIndex`: независимая валидация pages параллельна; single-page miss coalescing через page-specific locks.
- Family/compactor/Safetensors пути наследуют параллельность через общие Writer/Reader API; RFSRF2Reader.verify_all() параллельно проверяет независимые тензоры, ограничивая очередь параметром max_pending_tensors и используя существующий working-set budget.
- R2PAL001 research C++ kernel: std::thread параллелит независимые внутренние блоки, а при одном блоке — две byte lanes. C API принимает worker count 0=auto, 1=serial, 2..64=explicit.
- Новая production регистрация Palette не выполнена: кодек всё ещё research-only. Не утверждать обратное.
- Production RFS2 2.1 real-checkpoint A/B (две SmolLM2 модели, около 513 MiB logical, Intel Xeon 6975P-C): serial writer/reader 13.8/147.3 MiB/s; auto 4 workers 21.4/222.7 MiB/s; archive size одинаковый 407.86 MiB, exact per-tensor SHA-256 и footer прошли. Run [53168583885](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53168583885), artifact [18414145347](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53168583885/artifacts/18414145347).
- Synthetic A/B на 9 deterministic наборов (около 42.15 MiB), одинаковый CPU AMD EPYC 9V45: взвешенная запись 53.0→113.0 MiB/s (2.13×), чтение 305.2→601.4 MiB/s (1.97×), рассчитано из объёма/суммы времён. Новый run [53168583874](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53168583874), pre-parallel baseline [53160811323](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53160811323).
- Native C++ R2PAL001 на 4 реальных весах, automatic=4 threads: encode 1.32–2.80×, decode 1.16–1.59× на CPU AMD EPYC 9V74; побайтная идентичность serial/parallel streams и exact round-trip. Run [53168583912](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53168583912), artifact [18413411352](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53168583912/artifacts/18413411352).
- Дополнительный SmolLM2 full-archive run R2PAL001 512KiB blocks, 4 C++ workers, 513.13MiB logical: archive 362.85MiB, encode/decode 85.35/951.06MiB/s, full write/read 60.98/345.93MiB/s; RFS2 AUTO 407.86MiB, 17.75/219.55MiB/s. Оба режима exact; сравнение использует одинаковый общий worker budget (AUTO: 4 Python; Palette: 1 Python + 4 C++ — note: фактически Palette budget равен 5 worker slots; следует трактовать эту строку как конфигурацию сравнения, а не строгий равный бюджет). Run [53168583969](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53168583969), artifact [18412364609](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53168583969/artifacts/18412364609).
- RFSRF2Reader дополнен bounded parallel verification независимых version/tensor pairs внутри verify_all(), использует single-flight/caches/working-set budget и POSIX pread. Graph reconstruction внутри зависимого tensor и RFSRF2 graph build остаются последовательно-порядковыми. Test suite [53168607199](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53168607199): 65 passed, 2 skipped.
- W16 E1/E2 source-pin + serving integration passed with exact source manifest: [53168733653](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53168733653). Fail-closed SHA manifest обновлён, guard не отключался.
- Документ архитектуры: `docs/architecture/RFS2_PARALLEL_EXECUTION_RU.md`.
