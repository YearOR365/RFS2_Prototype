# HEL Fractal Dynamic Growth 0.3 — запуск и восстановление на Windows

**Статус:** исходный код подготовлен и статически просмотрен. Я не запускал программные тесты или обучение на локальном компьютере пользователя. Первый фактический запуск должен подтвердить совместимость среды и длительную работу.

## 1. Что меняется относительно DG 0.2

DG 0.2 сводил worker-графы только после завершения всей эпохи. DG 0.3 сводит наблюдения после каждой порции документов и сохраняет новый latest.rfs2.

При 8 workers одна порция содержит до 8 документов: один документ на worker. После завершения порции единый reducer обновляет канонический граф, relation weights, подтверждённые senses и рекурсивные composites. Следующая порция стартует уже с обновлённого канонического состояния.

Восьмикратное ускорение не гарантируется. Worker-процессы CPU-only; канонический reducer и SQLite write phase выполняются последовательно.

## 2. Установка файлов

Используй отдельную новую ветку и скачай все четыре runtime-файла. Обновление HEL_DG_01_MODEL.py обязательно: в нём добавлены cursor metadata и последовательные FamilyGraph revisions для промежуточных checkpoint.

Открой PowerShell и выполни блок целиком:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
$Branch = "feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28"
$Base = "https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/$Branch"

$Files = @(
    "experiments/HEL_DG_01_MODEL.py",
    "experiments/HEL_DG_02_EXECUTOR.py",
    "rfs2/family_graph.py",
    "experiments/HEL_DG_03_TRAIN.py",
    "experiments/HEL_DG_03_GROWTH.json",
    "experiments/HEL_DG_03_RUN.ps1"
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

HEL_DG_02_EXECUTOR.py и rfs2/family_graph.py включены в загрузку, чтобы локальные worker/reducer и RFS2 FamilyGraph были точно той же ревизии, что и новый trainer.

## 3. Первый запуск

Не используй незавершённые папки hel_dynamic_growth_02 или hel_dynamic_growth_02_restart01 как готовые модели. В них нет завершённого reducer checkpoint. Сохрани их для диагностики.

Запускай DG 0.3 в новой директории:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Set-Location $Repo

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Repo\experiments\HEL_DG_03_RUN.ps1" -Epochs 3 -Workers 8 -OutputDir "experiments\hel_dynamic_growth_03"
~~~

В другом окне PowerShell смотри лог (в новом окне заново объяви $Repo):

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Get-Content "$Repo\experiments\hel_dynamic_growth_03\training.log" -Tail 40 -Wait
~~~

Ожидаемые сообщения по каждой порции:

- incremental_batch_start;
- worker_start ... pid=... — до восьми разных PID;
- worker_document_complete и incremental_worker_result;
- incremental_reduction_complete — канонический граф обновлён;
- checkpoint_committed — RFS2 checkpoint обновлён;
- batch_committed — размер графа и рост подтверждённых доменов показаны в логе.

Первый запуск также создаёт начальный checkpoint до старта workers. Поэтому при прерывании первой порции уже будет валидная точка возврата.

## 4. Продолжение после Ctrl+C или аварийного завершения

После остановки не удаляй рабочую папку. Сначала проверь:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Test-Path "$Repo\experiments\hel_dynamic_growth_03\latest.rfs2"
~~~

Если результат True, возобнови из последнего checkpoint в ту же выходную папку:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
Set-Location $Repo

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Repo\experiments\HEL_DG_03_RUN.ps1" -Epochs 3 -Workers 8 -OutputDir "experiments\hel_dynamic_growth_03" -Resume "experiments\hel_dynamic_growth_03\latest.rfs2"
~~~

-Epochs 3 — общий целевой номер эпох, а не три дополнительные эпохи. Cursor следующего документа и номер следующей порции берутся из metadata внутри RFS2 checkpoint. Если остановка произошла внутри порции, вся незавершённая порция (максимум 8 документов) обрабатывается повторно на основе последнего подтверждённого графа.

Если процесс останавливается после записи checkpoint, но до удаления worker scratch, resume восстанавливает каноническую базу из RFS2 и затем удаляет/пересоздаёт только рабочий каталог следующей незавершённой порции.

Если checkpoint отсутствует, не запускай поверх существующей базы. Сохрани папку, собери training.log и список файлов; отсутствие checkpoint означает, что ещё не завершилась ни одна reducer-порция.

## 5. Что хранится на диске

- domain_graph.sqlite3 — активная каноническая HEL graph database;
- latest.rfs2 — авторитетный checkpoint канонического графа и cursor;
- latest.family.json — FamilyGraph sidecar для текущей revision;
- training_queue.jsonl — зафиксированный порядок текстовых документов;
- training_queue.meta.json — manifest SHA-256, queue SHA-256 и количество документов;
- hel_dg03_epoch_*_batch_*.work — временные приватные worker DB/input файлы текущей порции; удаляются после checkpoint.

Не редактируй очередь вручную. Не запускай второй trainer в тот же output directory. При resume RFS2 archive восстанавливает каноническую SQLite-базу; незавершённые scratch-файлы не считаются обученными результатами.

## 6. Архитектурные границы

HEL остаётся динамическим рекурсивным графом без фиксированной глобальной ширины, глубины слоёв, закрытого словаря или фиксированного контекстного окна. Рост смыслов и рекурсивных композиций происходит только после reducer объединяет evidence разных документов.

RFS2 отвечает за контейнер, целостность, версии и typed refs. HEL graph сохраняется как U8 tensor payload обычного .rfs2; FamilyGraph sidecar фиксирует revisions. DG 0.3 не добавляет несуществующую семантику к .rfs2 или .rfsrf, и не трактует REF как ссылку на похожий смысл.

HEL DG 0.3 всё ещё не реализует свободную генерацию текста. Validation lexical coverage не является оценкой понимания языка.
