# HEL Dynamic Growth: RFS2-native граф, worker/reducer и генерация

**Implementation branch:** feature/hel-dynamic-rfs2-native-integration-2026-12-28

**Базовая линия:** текущий main RFS2_Prototype. Старая DG4 SQLite-ветка используется только как read-only источник миграции.

## 1. Задача и границы

HEL здесь — не фиксированный Transformer и не просто поиск по текстам. Его когнитивное состояние — растущий типизированный граф:

- домены и поверхностные формы;
- контекстно различаемые senses;
- документы, абзацы, предложения и их участники;
- ориентированные семантические/контекстные рёбра;
- рекурсивно возникающие composites;
- разреженные обучаемые веса отношений;
- происхождение наблюдений, источники и cursor обучения.

Граф не ограничен глобальной фиксированной шириной, числом слоёв, vocabulary или окном контекста. Ограничиваются конкретные операции, размер batch, fan-out чтения, ресурсный бюджет и bounded cache.

**RFS2 = Recursive Fractal Storage 2.** В этом переходе RFS2 выступает долговременным типизированным хранилищем HEL: отдельные тензоры, неизменяемые архивы ревизий, FamilyGraph-ссылки, Reader и lineage. Семантический граф HEL и RFS2 Family Compute Graph — разные графы с разными контрактами. Первый описывает понятия/контексты/свидетельства; второй адресует data refs и исполнителей.

.rfs2 — архив типизированных тензоров. .rfsrf — отдельная экспериментальная Recursive Family Graph реконструкции SPLIT/LEAF/XOR/REF. Этот код не меняет семантику REF и не превращает произвольный JSON в исполняемый Family Graph.

## 2. Что хранится в RFS2

Новый формат графа: HEL-DYNAMIC-GRAPH-RFS2, schema version 2.

| Семейство | Основное содержимое |
|---|---|
| domains | ID, вид, label, язык, статус, support и время рождения |
| surface_index | язык + нормализованная поверхность → surface domain |
| contexts | document / paragraph / sentence, parent, source, SHA-256, byte region, content |
| members | позиции, роли, domain/surface/sense ID и byte offsets |
| edges / edge_deltas | typed рёбра и аддитивные изменения count/weight |
| senses, sense_candidates, sense_occurrences | гипотезы смыслов, evidence и promotion |
| composites, pair_observations | повторяемые соседние пары и рождение рекурсивных узлов |
| feature_weights | разреженные обучаемые F64-веса domain-role-feature |
| training_sources | source ID, hash, язык, split и epoch |
| graph_meta | cursor, next IDs и конфигурация |

Индексные таблицы также являются обычными типизированными RFS2-тензорами: domain_context_index, surface_context_index, paragraph_sentence_index, sense_candidate_index, domain_identity_index, context_source_index.

Числовые колонки хранятся собственными dtype (U64/I64/F64 и т. п.) плюс validity mask. Строки/байты представлены как offsets(U64) + bytes(U8) + validity(U8). Поэтому переменная длина не требует одного giant-blob и может читаться диапазонами.

## 3. Версии и commit

Каждая запись — новый неизменяемый RFS2-архив:

1. Worker публикует отдельный observation shard.
2. Единственный reducer применяет документы в заданном порядке.
3. Reducer пишет только изменённые типизированные колонки как delta revision.
4. В RFS2 FamilyGraph записываются локальные refs изменённых тензоров и lineage к parent revision.
5. Новый revision становится commit point; старые архивы не переписываются.

Локальные tensor heads каждой ревизии не копируют все старые refs. Reader ищет логический тензор по revision lineage. Это предотвращает рост текущего FamilyGraph от повторного копирования всей карты тензоров на каждом batch.

Reducer после commit очищает временные Python-словари batch и продолжает работу поверх lazy RFS2GraphView. Reader использует общий bounded decompressed chunk cache (по умолчанию 32 MiB) и LRU-пул не более чем из 16 открытых архивных Reader; остальные ревизии при обращении переоткрываются через стабильный handle. Legacy-основа и новые delta-сегменты читаются одним интерфейсом. Каждая прочитанная chunk-порция проверяется по SHA-256 и CRC; полная проверка всего архива и tensor lineage вынесена в read-only Inspector, чтобы рабочее открытие графа не сканировало повторно все предыдущие архивы.

Полный typed snapshot содержит тот же набор вторичных индексов, что и delta: domain/surface-to-context, paragraph-to-sentence, sense-candidate, domain identity и source-region. Это сохраняет одинаковый query contract после смены lineage root на snapshot.

**Streaming compaction пока не включён в training CLI.** Старые delta revisions сохраняются как immutable lineage. Для длительных многолетних обучающих потоков следующим отдельным этапом нужен streaming snapshot compactor, который будет читать lineage по блокам и публиковать новый typed snapshot без материализации всего графа. Текущая state.compact() намеренно отклоняет попытку уплотнить любой уже подключённый lazy RFS2 lineage через RAM; нужен отдельный потоковый compactor.

## 4. Worker / reducer

hel.observation_worker делает только локальную работу над переданным source document:

- Unicode surface segmentation;
- paragraph/sentence spans;
- абсолютные UTF-8 byte offsets;
- source SHA-256 и provenance;
- typed RFS2 observation shard.

Worker **не получает граф**, не копирует seed DB, не открывает SQLite и не пишет общую память. Его результат — один небольшой документный RFS2 archive.

experiments/HEL_DG_05_TRAIN_RFS2.py:

- читает исходную упорядоченную JSONL очередь DG3/DG4;
- проверяет queue SHA-256 и, если sidecar имеется, dataset-manifest SHA-256;
- запускает изолированные observation workers;
- сводит observation shards детерминированно по document index;
- публикует один RFS2 delta per batch;
- сохраняет epoch/document cursor в graph metadata;
- после commit сбрасывает временный reducer overlay и читает из RFS2.

Параллельность относится к наблюдению документов; общий граф изменяет один coordinator. Это устраняет восемь копий seed SQLite graph и сериализованный SQLite reducer как долговременный путь.

При повторной эпохе уже известный source с тем же SHA-256 проходит relation-learning заново, но не создаёт повторные source/byte-span occurrences и не увеличивает повторно domain support или уже существующие структурные edge counts. Новые sense/composite узлы и действительно новые для графа связи фиксируются один раз; sparse feature weights при этом обновляются на каждом разрешённом обучающем проходе. Таким образом, число эпох не подменяет число независимых источников evidence.

## 5. Миграция DG4

experiments/HEL_DG_04_MIGRATE_TO_RFS2.py открывает SQLite только через mode=ro, query_only=ON, проверяет integrity_check, фиксирует read transaction и экспортирует все постоянные DG4 graph tables колонками. Также создаёт сортированные RFS2 secondary-index tensors. Исходная SQLite не изменяется.

При передаче --checkpoint мигратор проверяет:
- целостность контейнера RFS2 и всех tensor chunks;
- модельный формат HEL DG4, имя графового U8-тензора, размер и SHA-256 извлечённого payload;
- SQLite integrity_check и маркеры формата/schema внутри извлечённого checkpoint snapshot;
- схему и логическое содержимое каждой постоянной DG4-таблицы: source и embedded snapshot сравниваются построчно в ограниченных batch, с порядком по primary key (или rowid при его отсутствии);
- что исходный SQLite-файл не изменился за время экспорта.

**Важно:** latest.rfs2 содержит SQLite backup, созданный через connection.backup(), а не гарантированно побайтную копию domain_graph.sqlite3. Поэтому хеши двух физических SQLite-файлов сравнивать нельзя. Мигратор проверяет SHA-256 именно извлечённого payload, затем доказывает равенство логических строк и экспортирует состояние из embedded checkpoint snapshot. Если строки отличаются, миграция останавливается с именем таблицы и номером строки; ничего не исправляется автоматически.

Мигратор откажется работать при непустом SQLite WAL: сначала требуется согласованный остановленный источник. Не отключать проверку и не удалять ни базу, ни checkpoint при несовпадении логических данных.

В новую RFS2 Family импорт публикуется как revision type legacy_import того же HEL schema v2. Cursor и training config DG4 сохраняются в метаданных. После импорта lazy Reader читает граф напрямую из typed RFS2 chunks; таблицы не разворачиваются в миллионы Python dict.

Временные spools мигратора создаются на выбранном --temp-dir; это дисковая рабочая область, не долговременное хранилище модели.

В консоли мигратор печатает этапные сообщения с префиксом [DG4->RFS2]:
- прогресс SHA-256 по файлам и извлечение графового payload;
- начало/завершение integrity_check обеих SQLite-баз;
- имя и количество строк каждой таблицы, а при длительной обработке — текущий счётчик и процент;
- ход экспорта базовых колонок и secondary indexes;
- начало и завершение публикации RFS2 revision.

PRAGMA integrity_check и verify_all сами по себе не предоставляют точного процента завершения; во время них будет показано сообщение о выполняемой операции. Для уже работающего старого процесса дополнительный вывод задним числом включить нельзя. Его грубую активность можно наблюдать из отдельного PowerShell окна через CPU/I/O процесса Python и рост файлов в migration spool.

## 6. Генерация

Генерация подключена через hel.generation.HELGenerationExecutor и experiments/HEL_DG_05_GENERATE.py. При обычном исследовательском запуске checkpoint можно передать напрямую; для production-пути executor принимает --agent-id и --agent-version, сверяет активный published status и SHA-256 checkpoint с RFS2 agent registry.

1. HEL Dynamic Graph интерпретирует surface forms/senses запроса.
2. По typed RFS2 индексу извлекаются evidence sentences и provenance.
3. Подобранный контекст подготавливается для byte-level HEL Fractal 0.2.
4. Генератор продолжает autoregressive byte stream.
5. Ответ возвращает ID graph revision, generator checkpoint/step и источники evidence.

Executor предоставляет close/context-manager lifecycle и CLI закрывает Reader в finally, чтобы долгоживущий процесс не удерживал file handles после генерации.

Ветвь содержит RFS2-native HEL Fractal 0.2 model/trainer/generator и профиль experiments/HEL_FRACTAL_02_200M_GTX1650.json. Это примерно 200M параметров, 256-byte local context, FP32 RFS2 checkpoint. **256 bytes — локальная настройка данного генеративного эксперта, а не глобальный лимит HEL.** Генератор является отдельным Executor; граф памяти не превращается в byte-генератор сам по себе.

Без предварительного обучения Fractal checkpoint качество генерации не подтверждено. Код подключения не означает, что генератор уже обучен или что ответы уже имеют качество общего языкового ассистента.

## 7. Запуск на локальной машине

Ниже — команды после переноса файлов этой ветки в рабочую копию. Исходные DG4 DB/checkpoint не удаляются и не перезаписываются. Старые DG01–DG04 файлы в списке заменяются retirement-stubs: старые SQLite trainers, query и executor больше не имеют исполняемого кода. Download-скрипт предварительно сохраняет каждый существующий файл как `.pre-rfs2-native.bak`; backups не удалять до полной миграции и отдельной проверки.

### 7.1 Скачать файлы ветки

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
$Branch = "feature/hel-dynamic-rfs2-native-integration-2026-12-28"
$Raw = "https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/$Branch"

$Files = @(
    "rfs2/family_graph.py",
    "rfs2/hel_native_store.py",
    "hel/__init__.py",
    "hel/rfs2_columns.py",
    "hel/legacy_view.py",
    "hel/rfs2_graph.py",
    "hel/observation_worker.py",
    "hel/dynamic_growth_rfs2.py",
    "hel/fractal_02_200m.py",
    "hel/generation.py",
    "hel/rfs2_self_improvement.py",
    "experiments/HEL_DG_01_MODEL.py",
    "experiments/HEL_DG_01_QUERY.py",
    "experiments/HEL_DG_01_TRAIN.py",
    "experiments/HEL_DG_02_EXECUTOR.py",
    "experiments/HEL_DG_02_TRAIN.py",
    "experiments/HEL_DG_03_TRAIN.py",
    "experiments/HEL_DG_04_RESOURCE_EXECUTOR.py",
    "experiments/HEL_DG_04_TRAIN.py",
    "experiments/HEL_DG_04_MIGRATE_TO_RFS2.py",
    "experiments/HEL_DG_05_TRAIN_RFS2.py",
    "experiments/HEL_DG_05_GENERATE.py",
    "experiments/HEL_DG_05_INSPECT_RFS2.py",
    "experiments/HEL_FRACTAL_02_200M_TRAIN_RFS2.py",
    "experiments/HEL_FRACTAL_02_200M_GENERATE.py",
    "experiments/HEL_FRACTAL_02_200M_GTX1650.json"
)

foreach ($Relative in $Files) {
    $Destination = Join-Path $Repo $Relative
    $Directory = Split-Path -Parent $Destination
    New-Item -ItemType Directory -Force -Path $Directory | Out-Null

    if (Test-Path -LiteralPath $Destination) {
        $Backup = "$Destination.pre-rfs2-native.bak"
        if (Test-Path -LiteralPath $Backup) {
            $Stamp = Get-Date -Format "yyyyMMddTHHmmssfff"
            $Backup = "$Destination.pre-rfs2-native.$Stamp.bak"
        }
        Copy-Item -LiteralPath $Destination -Destination $Backup
    }

    Invoke-WebRequest -Uri "$Raw/$Relative" -OutFile $Destination
    Write-Host "updated $Relative"
}
~~~

### 7.2 Чистый запуск HEL graph learning в RFS2 (рекомендуется)

Если старое DG4 состояние признано экспериментальным и переносить его не нужно,
миграцию SQLite вообще не запускать. Используйте первый пункт
[HEL_DG_RFS2_PIPELINE.bat](../../HEL_DG_RFS2_PIPELINE.bat):
- создаётся отдельная новая папка `experiments/hel_dynamic_growth_05/rfs2_native`;
- `HEL_DG_05_TRAIN_RFS2` запускается **без** `--resume-revision`, поэтому строит пустую HEL graph family;
- workers создают временные observation shards в RFS2, единственный reducer публикует неизменяемые типизированные RFS2 delta revisions;
- начальные параметры консервативны: один worker и один документ на batch;
- ни старый `domain_graph.sqlite3`, ни старый DG4 `latest.rfs2` не открываются.

Для чистого старта нужны только входная очередь `training_queue.jsonl`, её
`training_queue.meta.json` и исходные корпуса/manifest, на которые ссылается очередь.
**Не удаляйте их вместе со старым SQLite состоянием.** Не удаляйте всю папку
`experiments/hel_dynamic_growth_04`, пока очередь не сохранена в другом месте:
она находится внутри этой папки. Нативное состояние обучения будет создаваться
отдельно в `experiments/hel_dynamic_growth_05/rfs2_native`.

Пункт 2 батника продолжает только эту новую RFS2 family. Он не импортирует DG4
и не подхватывает его cursor. Генеративный Fractal checkpoint обучается отдельно
пунктом 3; обучение генератора автоматически не стартует.

Старый DG4 SQLite import ниже остаётся только необязательным путём сохранения
совместимого legacy состояния. Для выбранного чистого старта он не нужен.

### 7.3 Мигрировать committed DG4 checkpoint (необязательно)

Для запуска этапов из меню без ручного ввода PowerShell-команд скачайте
[HEL_DG_RFS2_PIPELINE.bat](../../HEL_DG_RFS2_PIPELINE.bat) в корень рабочей папки
RFS2_AI и запустите его. Батник сам обновит только hel/rfs2_columns.py
с этой ветки, предварительно сохранив резервную копию, затем предложит миграцию,
инспекцию, продолжение DG05, обучение генератора или генерацию. Он не удаляет
старые SQLite/checkpoint и не запускает обучение 200M без отдельного выбора.

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
$Py = Join-Path $Repo ".venv-hel311\Scripts\python.exe"
$DG4 = Join-Path $Repo "experiments\hel_dynamic_growth_04"
$LegacyDB = Join-Path $DG4 "domain_graph.sqlite3"
$Checkpoint = Join-Path $DG4 "latest.rfs2"
$Store = Join-Path $DG4 "rfs2_native"
$Spool = Join-Path $env:TEMP "hel-rfs2-dg4-migration-spool"

New-Item -ItemType Directory -Force -Path $Spool | Out-Null

$MigrationArgs = @(
    "-m", "experiments.HEL_DG_04_MIGRATE_TO_RFS2",
    "--legacy-sqlite", $LegacyDB,
    "--checkpoint", $Checkpoint,
    "--output-dir", $Store,
    "--revision", "dg04-import-2026-12-28",
    "--temp-dir", $Spool
)
& $Py @MigrationArgs
~~~

Мигратор читает SQLite/checkpoint, но не удаляет и не изменяет их. Для базы порядка 8 GiB нужны значительные свободные место и время на чтение, индексы и RFS2 запись; точный объём результата зависит от данных и кодирования.

Перед обучением можно отдельно проверить импортированную ревизию read-only инспектором:

~~~powershell
$InspectArgs = @(
    "-m", "experiments.HEL_DG_05_INSPECT_RFS2",
    "--store-dir", $Store,
    "--revision", "dg04-import-2026-12-28",
    "--cache-mib", "32"
)
& $Py @InspectArgs
~~~

В отчёте должны быть целостность RFS2 контейнера и lineage FamilyGraph, schema HEL, статистика графа и сохранённый training cursor.

### 7.4 Продолжить HEL graph learning после импорта legacy

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
$Py = Join-Path $Repo ".venv-hel311\Scripts\python.exe"
$DG4 = Join-Path $Repo "experiments\hel_dynamic_growth_04"
$Queue = Join-Path $DG4 "training_queue.jsonl"
$QueueMeta = Join-Path $DG4 "training_queue.meta.json"
$Store = Join-Path $DG4 "rfs2_native"

$TrainArgs = @(
    "-m", "experiments.HEL_DG_05_TRAIN_RFS2",
    "--queue", $Queue,
    "--queue-meta", $QueueMeta,
    "--output-dir", $Store,
    "--resume-revision", "dg04-import-2026-12-28",
    "--epochs", "3",
    "--batch-documents", "2",
    "--workers", "2",
    "--legacy-cache-mib", "32"
)
& $Py @TrainArgs
~~~

Начальная точка resume берётся из checkpoint metadata: queue hash, dataset-manifest hash, epoch и next-document cursor. Количество workers здесь означает количество независимых document observers; каждый worker создаёт только RFS2 observation shard. Начальная настройка 2 workers консервативна; реальный лимит следует подбирать по измеренному RSS, а не по размеру файлов seed DB.

При следующем отдельном запуске trainer можно продолжить от единственной текущей leaf-ревизии без ручного копирования её имени:

~~~powershell
$ContinueArgs = @(
    "-m", "experiments.HEL_DG_05_TRAIN_RFS2",
    "--queue", $Queue,
    "--queue-meta", $QueueMeta,
    "--output-dir", $Store,
    "--resume-revision", "latest",
    "--epochs", "5",
    "--batch-documents", "2",
    "--workers", "2",
    "--legacy-cache-mib", "32"
)
& $Py @ContinueArgs
~~~

Значение latest принимается только когда в RFS2 Family ровно одна leaf-ревизия. Если есть расходящиеся candidate heads, Reader откажется выбирать автоматически.

Успешные batch-логи печатают revision=.... Последняя revision — аргумент --graph-revision в следующем шаге; её можно также не передавать, тогда generation CLI откроет latest leaf.

### 7.5 Обучить генеративный Fractal 0.2 checkpoint

Это отдельный этап. Он не использует SQLite; веса, RNG и metadata сохраняются в RFS2:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
$Py = Join-Path $Repo ".venv-hel311\Scripts\python.exe"

$GeneratorTrainArgs = @(
    "-m", "experiments.HEL_FRACTAL_02_200M_TRAIN_RFS2",
    "--config", (Join-Path $Repo "experiments\HEL_FRACTAL_02_200M_GTX1650.json"),
    "--data-dir", (Join-Path $Repo "experiments\hel_fractal_01\data"),
    "--output-dir", (Join-Path $Repo "experiments\hel_fractal_02\checkpoints")
)
& $Py @GeneratorTrainArgs
~~~

Ожидаемые артефакты: latest.rfs2 и best.rfs2. Профиль задаёт 50,000 steps; это конфигурация, не гарантия времени выполнения или качества. 4 GiB VRAM совместимость этого полного обучения ещё не подтверждена; при CUDA OOM не считать checkpoint созданным.

### 7.6 Генерация с retrieval из HEL-графа

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
$Py = Join-Path $Repo ".venv-hel311\Scripts\python.exe"

$GenerateArgs = @(
    "-m", "experiments.HEL_DG_05_GENERATE",
    "--generator-checkpoint", (Join-Path $Repo "experiments\hel_fractal_02\checkpoints\best.rfs2"),
    "--graph-dir", (Join-Path $Repo "experiments\hel_dynamic_growth_04\rfs2_native"),
    "--prompt", "Объясни связь между понятиями из памяти HEL.",
    "--language", "ru",
    "--max-new-bytes", "256",
    "--device", "auto"
)
& $Py @GenerateArgs
~~~

При проблемах с CUDA можно явно указать --device cpu. Вывод содержит evidence provenance и revision графа. Использовать именно обученный best.rfs2, а не предполагать, что случайно инициализированная модель уже годится для ответов.

### 7.7 Controlled F2 candidate lifecycle

~~~python
from hel.rfs2_graph import RFS2GraphRepository
from hel.rfs2_self_improvement import (
    EvaluationSource,
    RFS2AgentCatalog,
    RFS2LearningPipeline,
    SkillTrainingSpec,
    TrainingSource,
)

repository = RFS2GraphRepository(
    r"experiments/hel_dynamic_growth_04/rfs2_native",
    "hel.dynamic-growth",
)
catalog = RFS2AgentCatalog(repository)
pipeline = RFS2LearningPipeline(catalog)

# The application explicitly registers trusted callbacks:
# pipeline.register_trainer("fractal-trainer-v1", trusted_train_callback)
# pipeline.register_evaluator("fractal-evaluator-v1", independent_eval_callback)

spec = SkillTrainingSpec(
    skill_id="hel.fractal.generator",
    version="candidate-0.1",
    goal="Improve Russian/English/Chinese autoregressive generation",
    capabilities=("utf8-byte-generation", "retrieval-grounded-response"),
    trainer_id="fractal-trainer-v1",
    evaluator_id="fractal-evaluator-v1",
    executor_id="hel.fractal-02",
    training_config={"architecture": "HEL-Fractal-0.2"},
    resource_estimates={"estimated_memory_bytes": 4 * 1024**3},
    min_quality_score=0.70,
)
# train_sources and held_out_sources are tuples of provenance-bearing
# TrainingSource / EvaluationSource values with disjoint content hashes.
# candidate = pipeline.create_candidate(
#     spec, train_sources, evaluation_sources=held_out_sources
# )
# Only when candidate.status == "validated":
#     pipeline.publish_candidate(candidate.agent_id, candidate.version)
~~~

Артефакт callback обязан быть неизменяемым RFS2 archive, URI имеет вид rfs2://..., а SHA-256 относится к байтам архива. Сам реестр кандидатов и lifecycle events сохраняются в HEL graph lineage. Registry не исполняет код из artifact URI и не выбирает произвольный candidate автоматически.

Для генерации с проверкой реестра:

~~~powershell
$GenerateArgs = @(
    "-m", "experiments.HEL_DG_05_GENERATE",
    "--generator-checkpoint", (Join-Path $Repo "experiments\hel_fractal_02\checkpoints\best.rfs2"),
    "--graph-dir", (Join-Path $Repo "experiments\hel_dynamic_growth_04\rfs2_native"),
    "--agent-id", "hel.fractal.generator",
    "--agent-version", "candidate-0.1",
    "--prompt", "Объясни связь между понятиями из памяти HEL.",
    "--language", "ru",
    "--max-new-bytes", "256",
    "--device", "auto"
)
& $Py @GenerateArgs
~~~

Проверяется, что указанная версия является текущей published-версией и что SHA-256 локального checkpoint совпадает с RFS2 registry. Для восстановления предыдущей версии используется явный `catalog.rollback(agent_id, version)`; старые артефакты не перезаписываются.

## 8. Статус и что не следует считать готовым

В этой ветке **добавлен код** миграции, typed graph store, lazy Reader, observation workers, reducer, RFS2 revision lineage и retrieval-grounded generation.

Статическая ревизия дополнительно закрыла дедупликацию уникальных context hits, повторный учёт source при росте composite, поддержку secondary indexes в typed snapshot и корректное закрытие генеративного Reader. Table-directory metadata, materialized column descriptors, открытые RFS2 readers и decompressed chunks ограничены отдельными LRU. Агрегаты domain/pair/feature/edge кэшируются в RAM с фиксированными пределами и обновляются по только что committed delta rows. Новые delta/snapshot metadata несут sort-key min/max bounds, поэтому точечные lookup пропускают revisions вне нужного key range. Statistics используют компактные row counts, а internal verify обход тензоров и lineage потоковый.

Из этой работы не выполнялись локальное обучение, физическая миграция пользовательской DG4 базы или запуск генерации. Автоматические и ручные тесты также не запускались; изменения reviewed статически по исходникам GitHub. Поэтому сейчас не подтверждены:
- точное совпадение всех legacy row counts после физической миграции локальной DG4 базы;
- реальное потребление RAM/скорость worker/reducer на локальной машине;
- стабильность обучения и quality генератора на GTX 1650 4 GiB;
- качество свободной генерации на русском, английском и китайском;
- реальное создание кандидата зарегистрированными trainer/evaluator callbacks на локальных данных, качество новых весов и end-to-end публикацию/rollback в работающем serving-процессе. Сам RFS2 candidate/publish/rollback lifecycle добавлен в код, но его end-to-end поведение пока не подтверждено исполнением.

В этой ветке появился RFS2-native F2 lifecycle: таблицы agent_versions, agent_active и agent_lifecycle_events сохраняют candidate metadata, artifact URI/SHA-256, provenance, independent evaluation evidence, active pointer, publish/deprecate/reject/rollback transitions. RFS2AgentCatalog и RFS2LearningPipeline требуют доверенных trainer/evaluator callbacks, disjoint training/held-out sources и gates provenance/schema/held-out quality/regression/safety/resource budget. Каждая смена статуса — отдельная immutable RFS2 revision. Публикация и rollback только явные операции.

При этом это ещё не автономное самообучение генератора «из коробки»: в репозитории нет встроенного trainer/evaluator callback, который автоматически создаёт новый качественный Fractal model candidate. Приложение должно явно зарегистрировать доверенные callbacks, которые сохраняют веса отдельным RFS2 archive и проводят независимую оценку. Без таких callbacks candidate не создаётся; непроверенная мутация не становится активной автоматически.

SQLite импортируется только через ReadOnlySQLiteMigrator. Новый trainer, reducer, graph Reader и generator не используют SQLite как постоянное хранилище HEL.
