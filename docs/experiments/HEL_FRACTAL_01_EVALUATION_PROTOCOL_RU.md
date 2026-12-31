# HEL Fractal 0.1 — протокол оценки модели

Этот протокол предназначен для проверки уже обученного RFS2 checkpoint. Он не запускает обучение и не изменяет файл checkpoint.

## 1. Независимый тестовый корпус

Создайте отдельное дерево:

~~~text
experiments/
  hel_fractal_01/
    test_raw/
      ru/
        heldout_ru_001.txt
        heldout_ru_002.txt
      en/
        heldout_en_001.txt
        heldout_en_002.txt
      zh/
        heldout_zh_001.txt
        heldout_zh_002.txt
~~~

Поместите туда UTF-8 документы, которые не использовались ни в обучающей, ни в валидационной выборке. Не копируйте в эту папку весь исходный каталог hel_from_scratch_starter/data/raw: его документы уже участвовали в построении обучающей/валидационной выборки.

Каждый документ должен содержать не менее 129 UTF-8 байт. Желательно использовать несколько независимых документов на язык и различные темы/жанры. Файлы должны быть обычными .txt; оценщик сохраняет SHA-256 каждого включённого документа в отчёте.

## 2. Получить оценщик в локальный проект

Скрипт размещён в отдельной ветке:

feature/hel-fractal-evaluation-2026-12-27

Его можно скачать в PowerShell без Git:

~~~powershell
$Repo = "$env:RFS2_REPO"
if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
$EvalScript = Join-Path $Repo "experiments\HEL_FRACTAL_01_EVALUATE.py"
$EvalUrl = "https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/feature/hel-fractal-evaluation-2026-12-27/experiments/HEL_FRACTAL_01_EVALUATE.py"
Invoke-WebRequest -Uri $EvalUrl -OutFile $EvalScript
~~~

Скрипт использует текущие HEL_FRACTAL_01_MODEL.py и RFS2 reader из проекта.

## 3. Оценка лучшего checkpoint

Сначала убедитесь, что файл существует:

~~~powershell
$Checkpoint = Join-Path $Repo "experiments\hel_fractal_01\checkpoints_run02\best.rfs2"
Test-Path $Checkpoint
~~~

Основной запуск:

~~~powershell
Set-Location $Repo
$Python = Join-Path $Repo ".venv-hel311\Scripts\python.exe"
$TestDir = Join-Path $Repo "experiments\hel_fractal_01\test_raw"
$Report = Join-Path $Repo "experiments\hel_fractal_01\reports\run02_independent_eval.json"
$Log = Join-Path $Repo "experiments\hel_fractal_01\run02_independent_eval.log"

$ErrorActionPreference = "Continue"
$EvalArgs = @(
    "--checkpoint", $Checkpoint,
    "--test-dir", $TestDir,
    "--windows-per-language", "1024",
    "--batch-size", "32",
    "--device", "cuda",
    "--ablate",
    "--report", $Report
)
& $Python -u -m experiments.HEL_FRACTAL_01_EVALUATE @EvalArgs *> $Log
Get-Content $Log -Tail 80
~~~

Это только инференс/оценка: обучение не продолжается, optimizer не создаётся, checkpoint не перезаписывается. Флаг --ablate создаёт временные варианты в оперативной памяти и восстанавливает исходное состояние модели после каждого варианта.

Для первого запуска можно убрать --ablate, если требуется только базовый результат. Для большей статистической устойчивости позднее увеличьте --windows-per-language до 4096 или 8192; начните с 1024.

## 4. Что измеряется

Для каждого языка и каждого масштаба 1, 2, 4, 8, 16, 32, 64 и 128 байт отчёт содержит:

- cross-entropy в nat на целевой байт;
- byte perplexity как exp(loss) для соответствующего масштаба;
- top-1 accuracy — долю точных предсказаний байта;
- число учтённых целевых байтов.

Кроме того, сохраняется среднее по восьми масштабам. Оно повторяет многомасштабную постановку обучения. Его нельзя считать обычной next-byte perplexity стандартной языковой модели: цели на разных уровнях дерева имеют разный контекст и шаг.

Архитектурная диагностика показывает норму общего оператора, нормы остаточных параметров каждого уровня, относительное отклонение эффективного оператора от общего и косинусное сходство эффективного оператора с общим.

Режим --ablate дополнительно сравнивает базовую модель с четырьмя временными вариантами:
- без scale residuals;
- без bit-node residuals;
- без context-node residuals;
- без всех этих остаточных параметров одновременно.

Положительный delta_loss_vs_baseline означает, что при отключении группы loss вырос и группа помогает на этом тестовом корпусе. Отрицательный delta означает, что после отключения результат улучшился. Это диагностическое вмешательство в уже обученную модель, а не замена отдельному эксперименту с повторным обучением.

Параметрические нормы и косинусные сходства не являются формальным измерением фрактальной размерности и сами по себе не доказывают фрактальность вычислений.

## 5. Генерация текста

Используйте тот же checkpoint и уже существующий генератор:

~~~powershell
$Checkpoint = Join-Path $Repo "experiments\hel_fractal_01\checkpoints_run02\best.rfs2"

$PromptArgs = @(
    "--checkpoint", $Checkpoint,
    "--prompt", "В глубине леса начиналась узкая тропа, которая",
    "--max-new-bytes", "256",
    "--greedy",
    "--device", "cuda"
)
& $Python -u -m experiments.HEL_FRACTAL_01_GENERATE @PromptArgs

$PromptArgs = @(
    "--checkpoint", $Checkpoint,
    "--prompt", "At the edge of the old city, a narrow road",
    "--max-new-bytes", "256",
    "--greedy",
    "--device", "cuda"
)
& $Python -u -m experiments.HEL_FRACTAL_01_GENERATE @PromptArgs

$PromptArgs = @(
    "--checkpoint", $Checkpoint,
    "--prompt", "在古老的城市边缘，一条狭窄的道路",
    "--max-new-bytes", "256",
    "--greedy",
    "--device", "cuda"
)
& $Python -u -m experiments.HEL_FRACTAL_01_GENERATE @PromptArgs
~~~

Повторите каждый prompt несколько раз с обычной выборкой (без --greedy), чтобы отдельно посмотреть вариативность. Генератор ограничивает длину в байтах, а не в символах; последний многобайтовый символ в конце вывода может быть неполным.

## 6. Как интерпретировать

1. Сравнивайте языки по отдельности. Общий средний score может скрывать слабость одного языка.
2. Сравнивайте все восемь масштабов. Если качество резко ухудшается на крупных span, модель пока хуже предсказывает удалённые продолжения.
3. Смотрите на разницу между train/validation и независимым test. Существенный разрыв может указывать на переобучение или сдвиг домена.
4. Смотрите на ablation delta. Она показывает функциональный вклад соответствующей группы параметров в конкретном checkpoint и тестовом корпусе.
5. Сохраняйте тексты генераций вместе с prompt, режимом и параметрами. Loss не заменяет качественную оценку генерации.

Этот протокол проверяет байтовое предсказание, генерацию и несколько свойств внутренней фрактальной параметризации. Он ещё не проверяет рассуждение, фактические знания, долговременную память или полноценный диалоговый интеллект.
