# HEL Dynamic Growth — аудит хранения, памяти workers и переход к RFS2-native

**Статус:** статический аудит исходников DG 0.4 и архитектурных документов RFS2/HEL на 2026-12-28. Локальный диск владельца не сканировался. Программные тесты, обучение и benchmark не запускались.

## 1. Краткое заключение

Текущая DG 0.4 не является RFS2-native модельной памятью. Рабочий HEL graph и его веса живут в domain_graph.sqlite3; при checkpoint SQLite backup копирует всю базу, а затем этот snapshot целиком помещается в один U8 tensor .rfs2. RFS2 здесь служит упаковкой контрольного снимка, а не адресуемым хранилищем доменов/параметров и источником истины для активного обучения.

Это расходится с целевой картой HEL ↔ RFS2: логический HEL graph, parameter payloads и observations должны иметь версионируемые RFS2 object/tensor references; стандартный Reader не интерпретирует произвольный semantic graph JSON. .rfsrf REF сохраняет точную identity/reuse семантику и не может подменяться DOMAIN_REF.

## 2. Подтверждённая причина роста диска

В DG 0.4 save_rfs2_checkpoint() вызывает _snapshot_database(), где sqlite3.Connection.backup() делает физическую полную копию активной SQLite-базы во временный файл latest.snapshot.sqlite3. Этот файл целиком читается блоками и передаётся в RFS2Writer.add_tensor_stream() как один U8 tensor hel.dynamic_domain_graph.sqlite с DEFLATE. После записи snapshot удаляется.

Из известных владельцу измерений:
- активная domain_graph.sqlite3: 8.155 GiB;
- latest.rfs2: 2.188 GiB;
- свободные SQLite страницы: 284,926 × 4 KiB ≈ 1.087 GiB;
- страничная ёмкость DB: 2,137,682 × 4 KiB ≈ 8.155 GiB.

Следовательно, только активная DB и уже записанный archive дают около 10.34 GiB. Во время checkpoint к ним временно добавляется ещё одна полная SQLite snapshot примерно сопоставимого с DB размера. Дополнительно остаются worker .sqlite3 shards, -wal/-shm, JSONL input shards, .work от прерванных batches, другие checkpoint/run directories, dataset и .venv. Это объясняет, почему каталог порядка 22 GiB вполне возможен, но **не доказывает точную разбивку 22 GiB** без инвентаризации локальных файлов.

SQLite freelist не является потерянной информацией или повреждением. Эти страницы остаются внутри файла и могут быть повторно использованы SQLite. VACUUM не является первым исправлением: он временно требует дополнительное место и не устраняет причины создания миллионов избыточных строк.

## 3. Почему маленький корпус превращается в гигантский граф

Модель сохраняет не только исходный текст, но и производные наблюдения с индексами:

- context_records: документ → абзац → каждое предложение;
- context_members: на токен сохраняется исходная surface запись, разрешённая base_unit, а затем unit для рекурсивно скомпонованной последовательности;
- domain_edges: связи предложения с наблюдаемыми surface/recursive units, соседние PRECEDES, композиционные связи;
- feature_weights: разреженные отношения с dyadic-контекстом 1,2,4,8,...; при обучении добавляются также negative samples;
- pair_observations, sense_candidate_occurrences и provenance/source-таблицы хранят происхождение повторов и контекстов;
- индексы дублируют ключи и поля этих отношений для поиска/merge.

Поэтому размер графа может многократно превышать исходный UTF-8 corpus. Это не один «случайно раздутый весовой файл»: большая часть прироста создаётся подробным сохранением токеновых событий, контекстных членств, рёбер, кандидатов, provenance и индексов.

Пока отсутствует dbstat, нельзя достоверно назвать, какой процент 8.155 GiB приходится на каждую таблицу. Статистика page_count/freelist_count — только общий уровень.

Новая инвентаризация владельца показывает `experiments` = 23.87 GiB. Восьми worker-файлам соответствуют восемь крупнейших одинаковых файлов примерно по 1.137 GiB: их суммарный размер около 9.096 GiB. Это согласуется с восемью seed DB DG 0.4. Точные полные пути обрезаны форматированием PowerShell, поэтому до получения untruncated listing сопоставление сильное, но не абсолютно подтверждённое.

## 4. Почему workers могли занимать около 1 GiB

DG 0.4 не копирует feature_weights в каждом worker: они читаются через общую read-only SQLite connection. Это лучше DG 0.3. Однако каждый worker всё равно получает отдельную SQLite seed database, в которую копируются все не-context domains, surface_index, senses, composites, sense_candidates и sense_candidate_sources. Затем он добавляет свои context records, members, edges, observations и relation event shards.

Планировщик памяти оценивает worker как:

    max(384 MiB, 256 MiB + min(128 MiB, base_db_size / 8) + largest_document_bytes * 20)

Это эвристика, а не измеренный peak процесса. Для большого графа она ограничивает оценку seed-copy числом 128 MiB. SQLite cache_size=32 MiB ограничивает только SQLite page cache, но не полный RSS/private working set Python-процесса, Python-объекты, seed DB/indexes, временные структуры и OS/file-cache accounting.

Найден ещё один конкретный горячий путь: _compose_units() вызывал _known_composites() на каждом предложении. _known_composites() каждый раз перечитывал всю таблицу composites и заново строил Python dict. Это лишний повторяющийся SQL scan + Python allocations. Первоначальный вариант полного кэша был пересмотрен: удерживать полный dict в каждом worker способно само создавать большой расход RAM. В текущей ревизии используется ограниченный LRU-кэш до 16 384 пар и индексированные point-lookups по составному первичному ключу composites. При рождении новых composites кэш очищается. Это bounded hot-path fix, который не загружает весь граф composites в Python память; выигрыш времени и реальный RSS ещё нужно измерить локально.

Без точного Task Manager column/Process Private Bytes/Working Set и worker count нельзя разложить наблюдаемый 1 GiB на точные компоненты. Но текущая seed-copy архитектура и недооценка RAM планировщиком — реальные источники риска.

## 5. Причины медленного обучения

1. Повторный полный read + построение composites dict на каждом предложении (исправляется этим hot-path cache change).
2. Python/SQLite per-token inserts/upserts и многочисленные secondary indexes.
3. Worker seed copy и отдельная SQLite DB на каждый worker.
4. Canonical reducer остаётся одним последовательным SQLite writer; _merge_one_worker() проходит по строкам shard и делает поштучные canonical execute/upsert операции для контекстов, members, edges, provenance/events.
5. Checkpoint делает полный SQLite backup, полное потоковое чтение/сжатие snapshot и полный RFS2 rewrite.

CUDA DG 0.4 ускоряет только числовые sparse relation-gradient chunks. Токенизация, контексты, SQLite writes, provenance merge и основная часть графового роста остаются CPU. Поэтому наличие CUDA в логе не означает, что весь training pipeline работает на GPU.

## 6. Целевая RFS2-native схема — что следует изменить

### 6.1 Источник истины

Новые версии HEL не должны сохранять модельную память/веса в SQLite, а потом заворачивать DB в RFS2. Каноническими durable payloads должны стать RFS2 artifacts и tensor objects:
- variable-shape domain/parameter payloads;
- episode/raw observation blocks и адресуемые текстовые/token streams с exact provenance;
- typed HEL logical graph records и graph revision manifests;
- decoder/generator trainable tensors и optimizer/runtime state, если он необходим для resume;
- FamilyGraph lineage, parent revision, refs, hashes и version metadata.

Это не требование держать всё в одном физическом файле. .rfs2 archive может содержать несколько именованных tensors/payloads, а несколько immutable .rfs2 segment/checkpoint artifacts могут быть связаны FamilyGraph. Все durable model-state payloads остаются в RFS2 ecosystem; временные input buffers/worker scratch не становятся канонической памятью.

### 6.2 Инкрементальная запись, а не полная перепаковка

Текущий RFS2Writer создаёт immutable archive и не имеет произвольного in-place append API. Поэтому корректный путь — versioned immutable RFS2 segments/deltas:
1. Observation/worker пишет свой локальный RFS2 delta artifact из новых records/events.
2. Coordinator проверяет schema, checksums, source provenance и независимые evidence.
3. FamilyGraph revision ссылается на прежние неизменяемые payloads и новые segments.
4. Проверенная ревизия становится новой active HEL generation атомарной публикацией.
5. Периодически Planner выбирает compaction по полной стоимости: bytes, metadata, read amplification, decode time, RAM/VRAM.
6. Старые revision/artifacts остаются доступными для rollback и удаляются только по reachability/retention policy.

Это требует RFS2-native record/chunk layout и адаптеров HEL Reader/Writer. Не следует помещать произвольный JSON в manifest и объявлять его исполняемым графом. Нельзя использовать .rfsrf REF как новый semantic DOMAIN_REF: новые typed dependency/transform semantics потребуют отдельного versioned contract и Reader.

### 6.3 Рабочий набор вместо копирования базы

Workers должны получать immutable source references и только локальную mutable delta:
- shared read-only RFS2 source snapshot / selected chunks;
- локальные compact event buffers или RFS2 delta segments;
- no per-worker full seed copy;
- memory planner считает реальный resident working set и scratch, а не base_db/8 с жёстким 128 MiB ceiling;
- admission учитывает per-worker измеренные peaks, общий budget и reducer workspace.

Reducer должен принимать columnar/batched updates и выполнять set-based merges, а не Python row-by-row upserts на миллионы событий. Worker count должен уменьшаться, когда измеренная per-worker memory выше бюджета.

## 7. Генерация и самоулучшение — обязательная часть HEL

Результат HEL_DG_05_GRAPH_GENERATOR (набор несвязных продолжений) показал, что выбор right-ребра из DG 0.4 не является достаточным языковым декодером. Это не тот генератор, который должен быть конечной архитектурой HEL.

В репозитории уже существует отдельный генеративный эксперимент feature/hel-fractal-rfs2-native-200m-2026-12-27: byte-level autoregressive decoder с next_byte_logits, training objective на продолжение bytes, sampling и RFS2-native checkpoint, где веса/состояние RNG записываются отдельными tensor objects. Его статус в собственном документе — код подготовлен, обучение и качество ещё не подтверждены; конфигурация 200M параметров использует фиксированные width=4080 и context_bytes=256, поэтому это специализированный fixed-shape Executor, а не полная dynamic-growth cognitive architecture.

Его можно оценивать как генеративный Executor HEL, не выдавая за всю систему. Целевая HEL должна объединить:
- генеративный декодер, обучаемый на следующем токене/байте и сохраняемый в RFS2;
- динамическую knowledge/domain memory с evidence/provenance;
- context resolver, critic и uncertainty;
- F2 self-improvement loop: residual/error analysis → discovery → mutation proposal → independent validation → new version commit;
- FamilyGraph lineage, rollback, resource Planner и typed registered Executors.

Самоулучшение не равно бесконтрольному росту SQLite rows или автоматической мутации активных весов. Новая структура/декодер сначала создаётся как isolated candidate; активная версия заменяется только после независимых quality gates, а предыдущая остаётся доступной.

## 8. Безопасное следующее действие

- Не продолжать DG 0.4 training в его текущем SQLite-canonical виде.
- Сохранить последнюю проверенную latest.rfs2, FamilyGraph metadata и незавершённый .work до проверки необходимости восстановления. Не удалять .work, WAL/SHM и не запускать VACUUM до аудита.
- Сначала получить локальный top-files inventory и фактическую разбивку каталога.
- Перенести durable graph/weights/observations в RFS2-native typed payloads и FamilyGraph revisions, сохранив чтение/экспорт старого SQLite checkpoint только как migration adapter.
- После миграции продолжать обучение на новую архитектуру; не терять старый checkpoint, provenance и cursor.

**Не выполнено в рамках этого аудита:** table-level byte attribution, измерение per-worker private bytes, запуск/тесты, физическая миграция пользовательского checkpoint. Эти данные требуют локального запуска read-only диагностик владельцем или предоставленного отчёта.
