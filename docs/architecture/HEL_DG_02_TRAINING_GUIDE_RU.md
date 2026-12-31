# HEL Fractal Dynamic Growth 0.2 — запуск на Windows

**Состояние:** исследовательский код подготовлен и статически просмотрен. Локальные тесты и обучение не запускались. Не считай первую сессию DG 0.2 подтверждённой до получения логов и RFS2 checkpoint.

## 1. Что входит в версию

- HEL_DG_02_TRAIN.py — обучающий конвейер с до восьми CPU-процессами;
- HEL_DG_02_EXECUTOR.py — приватные worker shards, сбор наблюдений и reducer;
- HEL_DG_02_GROWTH.json — конфигурация роста и параллельности;
- HEL_DG_02_RUN.ps1 — PowerShell launcher;
- HEL_DG_01_MODEL.py — общий HEL graph core; последняя версия также записывает DG 0.2 executor identity в checkpoint;
- HEL_DG_02_MULTI_PROCESS_EXECUTOR_RU.md — архитектура, batch objective и RFS2 boundary.

Новая версия использует тот же HEL graph schema, но меняет исполнение обучения. DG 0.2 не является продолжением DG 0.1 по параметрам online optimizer: relation weights во время параллельного наблюдения заморожены; после этого reducer применяет до восьми детерминированных mini-batch обновлений по shard-ам.

## 2. Безопасная остановка DG 0.1

Если DG 0.1 ещё работает, останови его в окне, где запущен HEL_DG_01_RUN.ps1, сочетанием Ctrl+C. Ctrl+C в другом окне с Get-Content -Wait остановит только просмотрщик лога, а не обучение.

Не удаляй папку experiments\hel_dynamic_growth_run02. Не запускай DG 0.2 поверх неё.

- Если latest.rfs2 создан после завершённой эпохи, его можно использовать как исходную ревизию DG 0.2.
- Если первого checkpoint ещё нет, частичная domain_graph.sqlite3 не является RFS2 checkpoint. Её нужно сохранить отдельно; DG 0.2 стартует с новой базы в experiments\hel_dynamic_growth_02.
- Не передавай .sqlite3 в --resume: параметр принимает только проверяемый HEL .rfs2 checkpoint.
- Если DG 0.1 уже завершил несколько эпох, DG 0.2 продолжит с номера следующей эпохи. -Epochs 3 означает общий целевой номер эпох, не три дополнительных эпохи.

## 3. Скачивание файлов

Открой PowerShell и выполни блок целиком. Он скачивает только перечисленные файлы в проект и не меняет корпус:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
$Branch = "feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27"
$Base = "https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/$Branch"

$Files = @(
    "experiments/HEL_DG_01_MODEL.py",
    "experiments/HEL_DG_02_EXECUTOR.py",
    "experiments/HEL_DG_02_TRAIN.py",
    "experiments/HEL_DG_02_GROWTH.json",
    "experiments/HEL_DG_02_RUN.ps1"
)

foreach ($Relative in $Files) {
    $Destination = Join-Path $Repo ($Relative -replace "/", "\")
    $Parent = Split-Path $Destination -Parent
    New-Item -ItemType Directory -Force -Path $Parent | Out-Null
    $Temporary = "$Destination.download"
    $Uri = "$Base/$Relative"
    Write-Host "Downloading $Relative"
    Invoke-WebRequest -Uri $Uri -OutFile $Temporary
    if (-not (Test-Path $Temporary -PathType Leaf) -or (Get-Item $Temporary).Length -lt 100) {
        throw "Download appears incomplete: $Relative"
    }
    Move-Item -Force $Temporary $Destination
    Write-Host "Installed $Destination"
}
~~~

Руководство и спецификация доступны отдельно в GitHub; скачивание документа для запуска необязательно.

## 4. Первый запуск

Сначала рекомендую оставить восемь workers — Windows и остальные процессы сохранят примерно четыре логических потока для системы, поскольку executor запускает максимум восемь отдельных Python processes.

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Set-Location $Repo

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Repo\experiments\HEL_DG_02_RUN.ps1" -Epochs 3 -Workers 8 -OutputDir "experiments\hel_dynamic_growth_02"
~~~

В отдельном окне просмотр журнала:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Get-Content "$Repo\experiments\hel_dynamic_growth_02\training.log" -Tail 40 -Wait
~~~

В начале должны появиться HEL Fractal Dynamic Growth 0.2, parallel_executor_start workers=8, а затем worker_start id=... pid=.... При малом числе документов фактическое число workers будет меньше восьми.

## 5. Продолжение с checkpoint DG 0.1

Если у DG 0.1 появился полный latest.rfs2, продолжай из него, сохраняя новую рабочую папку DG 0.2:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Set-Location $Repo

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Repo\experiments\HEL_DG_02_RUN.ps1" -Epochs 3 -Workers 8 -OutputDir "experiments\hel_dynamic_growth_02" -Resume "experiments\hel_dynamic_growth_run02\latest.rfs2"
~~~

Проверь, что путь к checkpoint совпадает с реальным output directory DG 0.1.

## 6. Где искать результат

- experiments\hel_dynamic_growth_02\domain_graph.sqlite3 — канонический HEL logical graph;
- experiments\hel_dynamic_growth_02\latest.rfs2 — RFS2 checkpoint завершённой эпохи;
- experiments\hel_dynamic_growth_02\latest.family.json — FamilyGraph sidecar с версией исполнителя;
- experiments\hel_dynamic_growth_02\training.log — общий лог;
- временные hel_dg02_epoch_* папки — удаляются после успешного сведения и сохраняются при ошибке для диагностики.

Не запускай второй trainer в тот же output directory одновременно.

## 7. Что оценивать по логам

Успешная эпоха должна дойти до:
- parallel_reduction_complete;
- epoch=N complete;
- checkpoint=...latest.rfs2.

Для понимания реального распараллеливания важны разные pid у worker_start, количество документов каждого worker и elapsed time. Снижение времени заранее не гарантируется: объём reducer, SQLite и дисковые операции остаются последовательными.

validation lexical coverage — только лексическое покрытие известных surface forms. Это не оценка понимания языка, качества рассуждений или генерации: DG 0.2 по-прежнему не реализует свободную генерацию.
