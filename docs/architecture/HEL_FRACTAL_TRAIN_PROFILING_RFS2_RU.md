# HEL Fractal Instruct — диагностика времени обучения через RFS2

**Ветка:** \`feature/hel-fractal-train-step-profiler-rfs2-2026-12-29\`  
**Основа:** \`feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29\`  
**Назначение:** измерить стоимость полного шага обучения и периодических проверок/сохранений, не меняя архитектуру HEL и не записывая диагностическое состояние в постоянные RFS2-семейства.

## 1. Сохранение идентичности HEL

Этот диагностический пакет не заменяет и не упрощает:

- байтовый словарь HEL (259 токенов);
- обучаемый рекурсивный оператор \`FractalMerge\`;
- бинарную фрактальную пирамиду и её временные уровни;
- Fractal Prefix Memory: dyadic prefix frontier плюс raw local tail;
- причинный выбор памяти для каждого query tile;
- Fractal Tile Fusion и ограниченный кэш геометрии;
- validation-gated рост блоков/ширины/rank;
- RFS2 как единственный постоянный источник модели, датасета, AdamW state, RNG и training cursor.

Ни один параметр, имя тензора, размерность модели, правило объединения FractalMerge, набор видимых ключей FPM, tokenizer или формат RFS2 не меняется диагностическим профилировщиком.

## 2. Read-only benchmark полного train-step

Новый модуль:

\`experiments/HEL_FRACTAL_TRAIN_STEP_PROFILE_RFS2.py\`

Он читает из RFS2:

1. выбранную immutable model revision и её FamilyGraph;
2. точную dataset revision, закреплённую в model metadata;
3. веса модели;
4. AdamW \`exp_avg\`, \`exp_avg_sq\` и шаги, если они присутствуют.

После восстановления выполняются несколько настоящих forward/backward/AdamW шагов только в памяти текущего процесса. Модель и optimizer state в RAM изменяются, но после завершения процесса эти временные изменения исчезают.

Никакие RFS2 API записи/commit профилировщик не вызывает. Он не меняет revision graph, dataset, RNG checkpoint или training cursor. Генератор и quality gate не используются и не меняются.

### Измеряемые участки

| Этап | Что включает |
|---|---|
| \`batch_assembly_cpu\` | Выбор токенов и целей через существующий \`make_batch\` на CPU |
| \`pin_memory_cpu\` | Создание pinned-memory буферов для CUDA |
| \`h2d_transfer\` | Асинхронный перенос batch на GPU |
| \`forward\` | Embedding, FractalMerge pyramid, позиционные коды, QKV, FPM attention и block completion |
| \`loss\` | Cross-entropy по assistant target bytes |
| \`backward\` | Расчёт градиентов |
| \`unscale_and_gradient_clip\` | GradScaler unscale и clipping |
| \`adamw_update\` | Реальное обновление весов и optimizer moments |

CUDA этапы замеряются CUDA events. Host-время подготовки batch и запуска операций измеряется отдельно. CPU-подготовка следующего batch может перекрываться с уже поставленными в очередь GPU-операциями, поэтому host и CUDA значения нельзя просто складывать. Итоговое wall-clock время и общий input throughput измеряются отдельно.

Используется реальный датасет и точная RFS2-ревизия модели. Для устойчивого измерения один репрезентативный batch повторяется; профиль не потребляет сохранённый курсор и не претендует на обучение на новых примерах.

### Команда Windows / PowerShell

Запускать только после остановки остальных HEL-процессов, поскольку benchmark использует ту же GPU:

\`\`\`powershell
& .\\.venv-hel311\\Scripts\\python.exe -u -m experiments.HEL_FRACTAL_TRAIN_STEP_PROFILE_RFS2 --revision latest --device cuda --batch-size 24 --steps 10 --warmup-steps 3 --optimizer-implementation foreach
\`\`\`

Команда использует выбранную последнюю immutable RFS2 model revision, её сохранённую attention policy и dataset lineage. Для полностью воспроизводимого A/B сравнения после первого запуска зафиксировать напечатанное имя ревизии и передавать его явно вместо \`latest\`.

Если нужно использовать сохранённый batch size, убрать \`--batch-size 24\`.

### Сравнение AdamW

Каждый вызов заново восстанавливает одинаковые веса и optimizer moments из той же immutable revision. Поэтому варианты можно сравнить отдельными запусками:

\`\`\`powershell
# Существующий foreach path
& .\\.venv-hel311\\Scripts\\python.exe -u -m experiments.HEL_FRACTAL_TRAIN_STEP_PROFILE_RFS2 --revision model-v000019-step-000042000 --device cuda --batch-size 24 --steps 10 --warmup-steps 3 --optimizer-implementation foreach

# Обычный per-parameter path
& .\\.venv-hel311\\Scripts\\python.exe -u -m experiments.HEL_FRACTAL_TRAIN_STEP_PROFILE_RFS2 --revision model-v000019-step-000042000 --device cuda --batch-size 24 --steps 10 --warmup-steps 3 --optimizer-implementation loop

# Отдельный эксперимент с fused AdamW (если установленная сборка PyTorch поддерживает его на данном GPU)
& .\\.venv-hel311\\Scripts\\python.exe -u -m experiments.HEL_FRACTAL_TRAIN_STEP_PROFILE_RFS2 --revision model-v000019-step-000042000 --device cuda --batch-size 24 --steps 10 --warmup-steps 3 --optimizer-implementation fused
\`\`\`

Сравнивать только один и тот же model revision, dataset revision, batch, sequence length, device и AMP setting. Fused вариант — диагностический эксперимент, а не новая настройка обучения по умолчанию. Его принятие требует отдельной проверки качества и реального продолжения обучения.

### Операторный trace

Чтобы увидеть конкретные PyTorch/CUDA операции, можно добавить:

\`\`\`powershell
--trace .\\profile\\hel_train_step_trace.json --trace-steps 2
\`\`\`

Chrome trace можно открыть в Perfetto UI или совместимом viewer. Trace собирается отдельными дополнительными шагами, которые также изменяют только временную RAM-копию модели/optimizer state. Сам JSON trace — диагностический файл, не checkpoint и не источник состояния HEL.

## 3. Измерение периодического validation + RFS2 commit

В \`HEL_FRACTAL_INSTRUCT_TRAIN_RFS2.py\` добавлен лог:

\`[TRAIN CHECKPOINT TIMING] global=... validation_and_rfs2_commit_ms=...\`

Он измеряет полную wall-clock длительность callback на checkpoint boundary: validation (sampled на промежуточном checkpoint или full split на границе эпохи) плюс последующий immutable RFS2 commit. Это реальная длительность текущего процесса, а не оценка по размеру архива.

Текущий \`input_rate\` в train log включает время, потраченное на этот callback. Новый лог позволяет увидеть, какая часть общего времени уходит на checkpoint validation и RFS2 запись.

Финальная полная validation и growth evaluation происходят вне обычного train-step loop и не входят в этот callback timer. Их wall-clock время можно сравнить по временным меткам начала и конца соответствующих этапов; отдельная инструментализация этих стадий может быть добавлена после первого профиля, если окажется, что они существенны.

## 4. Как выбирать следующую оптимизацию

Профилировщик намеренно не включает speculative kernel changes. Сначала измеряем и только затем выбираем оптимизацию:

- большой \`forward\` — смотреть operator trace: FractalMerge GEMM, QKV/projection, SDPA, layer norm, индексирование или позиционные коды;
- большой \`backward\` — исследовать градиентную часть и повторные промежуточные активации, не меняя саму функцию FractalMerge;
- большой \`adamw_update\` — сравнить foreach, loop и fused на одном checkpoint;
- большой \`batch_assembly_cpu\` — рассматривать reusable CPU/pinned buffers и overlap подачи данных;
- большой checkpoint callback — оптимизировать RFS2 writer/validation scheduling, но не удалять проверки и не менять запрошенную частоту 1,000 шагов;
- большой host overhead при коротких GPU events — исследовать CUDA Graphs и уменьшение Python launch overhead.

Изменение признаётся успешным только при сопоставлении throughput и памяти, parity-тестах и сохранении held-out качества. Нельзя принимать ускорение, которое достигается пропуском assistant targets, ослаблением causal mask, сокращением FractalMerge или выключением validation gates.

## 5. Тестовая граница

GitHub Actions workflow компилирует новый profiler и запускает существующие CPU FPM smoke tests. Это проверяет синтаксис и CPU-регрессию, но не доказывает работу на локальной GTX 1650. CUDA timing, optimizer variants, profiler trace и дальнейшее продолжение обучения должны запускаться отдельно на целевой машине, без параллельных HEL GPU-процессов.
