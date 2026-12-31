# HEL DG 0.4 — установка, запуск и восстановление на Windows

**Версия:** Adaptive Resource Executor 0.4  
**Статус:** исходники подготовлены и статически просмотрены. Программные тесты и обучение на целевой Windows-машине не запускались.

## 1. Что делает DG 0.4

- Определяет доступные logical CPU, текущую загрузку, available RAM и свободную CUDA VRAM.
- Планирует до 75% текущих свободных ресурсов перед каждой порцией документов.
- По умолчанию использует Workers auto; на 12 logical CPU при низкой текущей загрузке это обычно около восьми workers, если RAM допускает.
- Не копирует таблицу миллионов feature_weights в каждую worker DB: она общая и read-only в течение порции.
- Готовит worker shards параллельно.
- Использует CUDA для пакетного sparse relation gradient, когда есть PyTorch CUDA и допустимый VRAM budget; иначе использует NumPy CPU fallback.
- Сохраняет канонический graph в latest.rfs2 после каждой порции.

Один canonical SQLite writer остаётся последовательным ради целостности единого графа. GPU не исполняет весь semantic graph: он используется для числовой части обновления sparse relations.

## 2. Остановка предыдущей версии

Если HEL DG 0.3 ещё запущен, останови его через Ctrl+C в окне обучения. Не удаляй:

experiments\hel_dynamic_growth_03

В ней должен оставаться первый подтверждённый latest.rfs2 с cursor 8/57. Это источник восстановления для DG 0.4.

Перед запуском проверь:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Get-Item "$Repo\experiments\hel_dynamic_growth_03\latest.rfs2" |
    Select-Object Name, Length, LastWriteTime
~~~

Не используй незавершённые DG 0.2 каталоги как checkpoint: в них worker shards не были сведены в канонический graph.

## 3. Установка runtime-файлов

Загрузи файлы одной командой. $Repo назначается внутри блока, поэтому его можно запускать в новом окне PowerShell.

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
$Branch = "feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28"
$Base = "https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/$Branch"

$Files = @(
    "experiments/HEL_DG_01_MODEL.py",
    "experiments/HEL_DG_01_TRAIN.py",
    "experiments/HEL_DG_02_EXECUTOR.py",
    "experiments/HEL_DG_03_TRAIN.py",
    "experiments/HEL_DG_04_RESOURCE_EXECUTOR.py",
    "experiments/HEL_DG_04_TRAIN.py",
    "experiments/HEL_DG_04_GROWTH.json",
    "experiments/HEL_DG_04_RUN.ps1",
    "rfs2/family_graph.py"
)

foreach ($Relative in $Files) {
    $Destination = Join-Path $Repo ($Relative -replace "/", "\")
    $Parent = Split-Path $Destination -Parent
    New-Item -ItemType Directory -Force -Path $Parent | Out-Null
    $Temporary = "$Destination.download"

    Invoke-WebRequest -Uri "$Base/$Relative" -OutFile $Temporary
    if (-not (Test-Path $Temporary -PathType Leaf) -or
        (Get-Item $Temporary).Length -lt 100) {
        throw "Download appears incomplete: $Relative"
    }

    Move-Item -Force $Temporary $Destination
    Write-Host "Installed $Relative"
}
~~~

Этот набор включает точные worker/reducer dependencies. HEL_DG_03_TRAIN.py нужен для manifest-aware queue staging и стабильного порядка документов.

## 4. Возобновление с DG 0.3

Первый DG 0.3 checkpoint имеет документный cursor 8/57. Возобновляем его в новой папке DG 0.4, не меняя и не перезаписывая данные DG 0.3:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Set-Location $Repo

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Repo\experiments\HEL_DG_04_RUN.ps1" -Epochs 3 -Workers auto -OutputDir "experiments\hel_dynamic_growth_04" -Resume "experiments\hel_dynamic_growth_03\latest.rfs2"
~~~

-Epochs 3 — общий целевой номер эпох, а не три дополнительные эпохи. Если исходный checkpoint содержит epoch 1, cursor 8/57, DG 0.4 продолжит epoch 1 с документа 9.

При успешном первом batch результат запишется в:

- experiments\hel_dynamic_growth_04\latest.rfs2
- experiments\hel_dynamic_growth_04\latest.family.json
- experiments\hel_dynamic_growth_04\resources.latest.json
- experiments\hel_dynamic_growth_04\training.log

## 5. Мониторинг

В отдельном PowerShell окне:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Get-Content "$Repo\experiments\hel_dynamic_growth_04\training.log" -Tail 50 -Wait
~~~

Важные строки:

- resource_plan — CPU count/busy/budget, workers, RAM budget, GPU model/free/budget и enforcement;
- worker_seed_pool_start / worker_seed_ready — параллельная подготовка изолированных БД без копирования feature_weights;
- worker_start ... pid=... — реальные process IDs;
- incremental_workers_complete — все документы порции обработаны;
- reducer_progress — прогресс слияния доменов, контекстов, members, edges, observations и relation events;
- relation_update_start backend=cuda:0 — CUDA relation-gradient включён;
- relation_update_start backend=cpu_numpy — CPU fallback;
- incremental_reduction_complete — обновлён канонический граф;
- checkpoint_committed — RFS2 archive проверен и курсор сохранён;
- batch_committed — итоговые graph statistics.

Ожидаемое число workers автоматически зависит от текущей нагрузки и RAM. При 12 логических CPU и низкой загрузке расчёт может дать 8–9 workers; точное значение видно в resource_plan.

## 6. Проверка аппаратного плана

Последний план записывается в:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Get-Content "$Repo\experiments\hel_dynamic_growth_04\resources.latest.json"
~~~

Обрати особое внимание на:

- cpu_logical_allowed, cpu_utilization, workers, cpu_rate_percent;
- ram_available_bytes, ram_budget_bytes — физическая RAM для admission workers;
- commit_total_bytes, commit_available_bytes, commit_budget_bytes — системный commit и 75% свободного дополнительного бюджета;
- process_private_commit_bytes — уже занятый private commit основного Python-процесса;
- job_memory_cap_bytes — абсолютный Job Object cap: baseline private commit плюс дополнительный commit budget;
- gpu_available, gpu_name, gpu_free_bytes, gpu_budget_bytes;
- enforcement.

Значение windows_job_cpu_and_memory_hard_caps означает, что Windows приняла CPU и committed-memory Job Object limits. windows_job_cpu_hard_cap_memory_not_set или windows_job_cpu_hard_cap_memory_baseline_unknown означает, что CPU hard cap активен, но hard commit cap не подтверждён; остаётся physical-RAM worker admission. Если enforcement содержит memory_limit_update_failed, новый лимит памяти не принят; при невозможности безопасно сохранить старый лимит следующая порция не продолжится. soft_admission_only означает, что Windows не разрешила назначить процесс в Job Object; тогда остаются CPU worker-count fallback и admission по физической RAM/cache, но жёсткие process-tree caps не подтверждены.

На GPU не следует ожидать постоянные 75% utilization: CUDA используется только для числовых sparse relation updates, а токенизация, контексты и SQLite graph mutation выполняются на CPU.

## 7. Восстановление DG 0.4

Если обучение прервётся, сначала проверь наличие latest.rfs2:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Test-Path "$Repo\experiments\hel_dynamic_growth_04\latest.rfs2"
~~~

Если True, возобновляй из той же папки:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Set-Location $Repo

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Repo\experiments\HEL_DG_04_RUN.ps1" -Epochs 3 -Workers auto -OutputDir "experiments\hel_dynamic_growth_04" -Resume "experiments\hel_dynamic_growth_04\latest.rfs2"
~~~

Не запускай второй trainer в тот же output directory. Не используй -Overwrite. Не удаляй каталог незавершённой порции, пока не выяснен последний checkpoint.

## 8. Архитектурные границы

HEL остаётся переменно-размерным рекурсивным графом; глобальная ширина, число слоёв, закрытый словарь и фиксированное окно контекста не вводятся. RFS2 остаётся storage/family/integrity/version layer. HEL semantic graph не становится физическим .rfsrf форматом, и REF не переопределяется.

DG 0.4 — экспериментальная ступень. Текущие смыслы и композиции являются ранними graph primitives; это не полноценная когнитивная система, не свободная генерация текста и не подтверждённая general language understanding.

Программные тесты не запускались. Первый запуск на пользовательском компьютере должен подтвердить реальную совместимость Job Object, CUDA и долгосрочного reducer поведения.
