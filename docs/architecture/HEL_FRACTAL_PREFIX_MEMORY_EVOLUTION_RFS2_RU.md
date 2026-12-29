# HEL Fractal Prefix Memory — ветка продолжения и эволюции

**Рабочая ветка:** feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29  
**База:** агрессивный batch-профиль HEL Fractal Instruct, commit 2305fb5eb8e84a1f91c811744bda5a852202ee8ccc2856c10d0cf73d3ba25255  
**Назначение:** безопасная исследовательская линия для продолжения HEL с сохранением обученных весов и единственного долговременного хранилища RFS2.

**Статус этой ветки:** кодовый прототип Fractal Prefix Memory (FPM), статический review. Он не считается runtime-валидированным, пока smoke и A/B benchmark не пройдены на целевой Windows/GTX 1650. Никакого обещанного коэффициента ускорения нет.

---

## 1. Цель HEL — не копия Transformer

Целевая формулировка HEL:

> Самостоятельная byte-native генеративная система с рекурсивной памятью, адаптивным вычислением и управляемой эволюцией.

Архитектурная гипотеза состоит в том, что модель должна иметь собственное многоуровневое представление истории. Важность исторического фрагмента не должна определяться только близостью к текущему токену. Старый фрагмент должен сохранять компактное фрактальное представление и раскрываться подробнее, когда это действительно полезно для текущего предсказания.

Нельзя считать новизной само употребление слов «фрактал», «рекурсия» или «адаптивность». Научная новизна должна быть продемонстрирована математически и экспериментально. В частности, локальное внимание, sparse attention, recurrent memory и byte-level модели уже являются известными направлениями. HEL не должен становиться простым переименованием таких механизмов.

Неприкосновенные принципы:

1. **Byte-native:** исходный генеративный алфавит — байты UTF-8 и управляющие специальные ID; BPE не становится обязательным фундаментом.
2. **Recursive memory:** общий обучаемый FractalMerge переиспользуется на разных узлах и масштабах.
3. **Adaptive compute:** стоимость чтения истории должна зависеть от её иерархического представления и потребности запроса.
4. **Controlled evolution:** кандидат архитектуры/памяти обучается отдельно и публикуется только после проверок качества, регрессий, происхождения данных и ресурсов.
5. **RFS2-only durable state:** все долговременные данные модели, optimizer, RNG, training cursor, revisions и growth history остаются в RFS2.

## 2. Что уже есть в исходной Instruct-модели

Исходный HEL Fractal Instruct — byte-level causal LM с 259 ID (байты 0–255, EOS, BOS, PAD), обучаемым FractalMerge и четырьмя исходными блоками width=384/rank=96/6 attention heads. Весовая архитектура содержит embedding, QKV, attention output, FFN, нормализации, residual scale и выходную проекцию.

В исходном dense-режиме каждый блок:

1. строит все выровненные двоичные поддеревья из скрытых состояний;
2. добавляет их к исходным байтовым событиям;
3. сортирует события по правой временной границе;
4. выполняет причинное внимание исходных байтовых запросов ко всей последовательности событий.

Для окна из 384 байтов это примерно 766 событий: 384 raw byte events и около 382 сводных узлов. Таким образом, старые фрактальные узлы добавляются к памяти, но ещё не заменяют собой исторические raw events. Attention остаётся плотным.

Это существенное архитектурное ограничение: мы строим дерево, но не используем дерево как компактное покрытие префикса.

## 3. Fractal Prefix Memory (FPM)

FPM — первая экспериментальная политика, которая меняет использование истории, но **не меняет набор обучаемых параметров**.

Пусть:

- W — длина сохраняемого raw-суффикса;
- T — длина query tile;
- q — абсолютная позиция текущего байта;
- s=floor(q/T)*T — начало его tile.

Тогда граница сжатого префикса:

    c(q) = max(0, s - W)

Префикс [0,c) раскладывается на каноническое покрытие выровненными двоичными поддеревьями. Покрытие:

- идёт слева направо;
- не содержит перекрывающихся интервалов;
- покрывает каждый байт префикса ровно один раз;
- использует не более O(log c) узлов.

Для запроса внутри tile модель получает:

1. K/V канонических FractalMerge-поддеревьев, покрывающих старый префикс [0,c);
2. raw K/V байтов от c до конца текущего query tile;
3. причинную маску, разрешающую запросу только raw позиции не правее самого запроса.

Иными словами, старый префикс не представлен сотнями отдельных токенов и всеми промежуточными сводками одновременно. Он представлен небольшим набором непересекающихся обучаемых фрактальных сводок.

### 3.1 Не только маска: selective K/V

FPM заранее собирает объединение summary-узлов, которые действительно требуются префиксным покрытиям всех tile. Затем проектирует K/V только для:

- всех raw byte events;
- summary events, входящих хотя бы в одно каноническое покрытие.

Неиспользуемые уровни сводок не проходят K/V projection. Query вычисляется только для raw byte events. Для dense-пути сохраняется исходная полная QKV-проекция как контрольная реализация.

Это важно: замена плотной маски на разреженную сама по себе не гарантирует экономию вычислений. FPM сокращает не только доступную key-последовательность, но и набор summary K/V, реально участвующих в attention.

Дополнительно FPM строит recursive pyramid только до максимальной границы сжатого префикса данного batch. Последний локальный хвост не проходит FractalMerge, поскольку его исходные byte states и так остаются доступны. Dense-reference по-прежнему строит полную пирамиду по всей последовательности.

### 3.2 Почему это не просто «локальное окно + глобальный токен»

Здесь нет одного глобального summary-токена, который должен вместить всё прошлое. Память — это упорядоченное покрытие разных интервалов истории. Каждый элемент покрытия вычислен тем же FractalMerge, что и остальные узлы текущего блока. Его уровень и правая временная граница сохраняются при вычислении positional features и при последующем генеративном исполнении.

Это сохраняет структурную связь между обработкой последовательности, рекурсивным деревом и состоянием генерации.

Однако текущий FPM **ещё не является content-adaptive retrieval**. Выбор сводок пока геометрический и детерминированный, по границам префикса. Он адаптируется к длине истории и tile, но ещё не решает самостоятельно, какой смысловой фрагмент раскрывать глубже. Это следующий исследовательский этап, не реализованная функция.

## 4. Генерация: bounded prefix frontier вместо растущего KV

В dense-режиме генерации K/V-кэш растёт по мере генерации, так как сохраняет raw и все fractal events.

В FPM-режиме состояние каждого слоя состоит из:

- бинарного frontier — непересекающиеся поддеревья, покрывающие [0,c);
- локальной очереди исходных hidden/K/V-состояний после границы c;
- абсолютной позиции;
- параметров W, T и лимита памяти.

Когда начинается новый tile, больше не нужные raw-байты по очереди извлекаются из локального хвоста и сливаются существующим обученным FractalMerge. Новые frontier K/V вычисляются только для вновь образованных сводок.

Размер локального хвоста ограничен W+T; число prefix-узлов ограничено числом единичных битов в двоичном представлении длины префикса. Поэтому число хранимых K/V-позиций растёт как O(W+T+log N), а не как число всех событий истории.

Это ограничивает память генератора, но не делает вычисления бесплатными или бесконечными. Каждое новое событие всё ещё требует embedding, обработки блоков, рекурсивного merge при переносе и выходной проекции.

FPM prefill и последовательный advance() должны давать те же logits в последней позиции при одинаковом контексте. Это обязательный parity test.

## 5. Warm-start: как использовать текущее обучение

FPM не добавляет, не удаляет и не переименовывает обучаемые параметры текущего Instruct-блока. Параметры FractalMerge, QKV, FFN, LayerNorm, embedding и LM head имеют прежние имена и формы.

В RFS2 model_config добавляются только поля политики:

- attention_mode: dense или fractal-prefix;
- fractal_local_window;
- fractal_query_tile.

Старый checkpoint, у которого этих полей нет, по умолчанию загружается в dense. Это сохраняет совместимость старых ревизий.

При переключении attention policy:

- веса восстанавливаются напрямую;
- AdamW моменты восстанавливаются по прежним именам/формам тензоров;
- RNG и training cursor восстанавливаются из RFS2;
- старая validation-оценка не объявляется сопоставимой с новой топологией внимания;
- выполняется новая полная валидация восстановленных весов в новой политике;
- новая best revision публикуется только на основании новой оценки.

Смена sequence_bytes меняет геометрию target windows. Поэтому trainer разрешает её только при сохранённом data_cursor=0, то есть на границе эпохи. При ненулевом cursor команда завершится ясной ошибкой. Это предотвращает повторный/пропущенный target-byte coverage.

Пример намеренного перехода на новую политику на epoch boundary:

    & .\.venv-hel311\Scripts\python.exe -u -m experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 --config .\experiments\HEL_FRACTAL_INSTRUCT_GTX1650.json --resume --attention-mode fractal-prefix --fractal-local-window 64 --fractal-query-tile 128

Если cursor текущей эпохи ещё не равен нулю, продолжи dense-режим до границы эпохи и затем переключай политику. Не пытайся обходить защиту cursor.

Для перехода на другой размер контекста — только на границе эпохи:

    & .\.venv-hel311\Scripts\python.exe -u -m experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 --config .\experiments\HEL_FRACTAL_INSTRUCT_GTX1650.json --resume --attention-mode fractal-prefix --sequence-bytes 768

Это новый экспериментальный режим обучения, а не утверждение, что 768 всегда будет быстрее или качественнее 384.

## 6. Проверки перед долгим запуском

### 6.1 Smoke tests

experiments/HEL_FRACTAL_PREFIX_MEMORY_SMOKE.py проверяет:

- каноническое dyadic покрытие всех префиксов длины 0–2048 без перекрытий/пропусков;
- forward/backward и конечность loss/градиентов;
- отсутствие влияния будущих байтов на более ранние logits;
- parity между полным FPM forward, prefill и инкрементальной генерацией;
- прохождение границ query tile и ограничение длины локального хвоста.

Запуск:

    & .\.venv-hel311\Scripts\python.exe -u -m experiments.HEL_FRACTAL_PREFIX_MEMORY_SMOKE --device cuda

### 6.2 Read-only A/B benchmark

experiments/HEL_FRACTAL_PREFIX_MEMORY_BENCHMARK.py загружает выбранную model revision и тот же RFS2 dataset. Сравнивает dense и fractal-prefix на одинаковых target windows, sequence length и наборах batch sizes.

Он выполняет forward/backward без optimizer.step(), не меняет веса/AdamW/RNG в RFS2, не создаёт модельных revisions и не записывает внешний checkpoint. Профиль показывает B/s и дополнительный пик VRAM для каждого batch.

Запускать только после остановки основного процесса обучения, чтобы измерение не конкурировало за GPU:

    & .\.venv-hel311\Scripts\python.exe -u -m experiments.HEL_FRACTAL_PREFIX_MEMORY_BENCHMARK --revision best --device cuda --sequence-bytes 384 --local-window 64 --query-tile 128 --batch-sizes 4 8 12 16 20 24 32 --repeats 3

Benchmark не выполняет настоящий optimizer update и не заменяет тест полного training epoch. Финальное подтверждение производительности — реальное обучение с checkpoint/validation на GTX 1650.

### 6.3 Что измерять

Сравнивать только при одинаковом:

- checkpoint revision/weights;
- dataset revision и source SHA-256;
- sequence_bytes и target-window geometry;
- batch size;
- AMP;
- числе потоков CPU;
- версии PyTorch/CUDA и свободной VRAM.

Собирать:
- input bytes/s;
- шаги/сек и время на эпоху;
- GPU utilization и peak/allocated/reserved VRAM;
- CPU utilization по логическим процессорам;
- validation mean и strata;
- время checkpoint commit;
- размер RFS2 archives и суммарный размер model-family.

Не считать уменьшение optimizer-step count доказательством ускорения: сравнивать пропускную способность по реально обработанным target bytes.

## 7. Что ускорение может дать — и чего нельзя обещать

Для длины 384 dense-путь формирует около 766 событий и на каждом query tile работает со всей этой последовательностью. При W=64,T=128, FPM использует максимум около 192 raw локальных keys плюс несколько prefix nodes на запрос.

Это уменьшает объём собственно attention interactions в несколько раз на данном окне по арифметической оценке. На более длинном контексте доля экономии attention потенциально растёт.

Это **не** означает такой же множитель ускорения всего обучения. Остаются:
- FractalMerge-проходы при построении иерархии;
- FFN и output projection для каждого raw query;
- backward и AdamW;
- batch gathering, H2D transfer и CUDA launch overhead;
- validation и RFS2 commits.

Для GTX 1650 SM75 производительность FPM SDPA с bool mask и отдельными query tiles должна быть измерена на локальной сборке PyTorch. Не утверждать, что FlexAttention, FlashAttention или INT4-ядро для другой модели автоматически ускорит этот training path.

## 8. Ресурсы и масштабирование

Trainer уже использует PyTorch intra-op thread pool по умолчанию на всех видимых логических CPU ядрах и до четырёх inter-op threads. Batch calibration измеряет реальный forward/backward путь. Увеличение batch не гарантирует рост bytes/s, как показал batch20 A/B.

Следующие оптимизации должны выбирать лучший путь по измерениям:

1. FPM сокращает key set и K/V projections.
2. Проверить, какой SDPA backend реально используется для фактических форм и маски.
3. Измерить fused AdamW vs foreach на конкретной CUDA-сборке; не менять optimizer без parity/quality check.
4. Измерить pinned-memory/H2D overlap и GPU-resident corpus, используя только доступную память с резервом ОС.
5. Кэшировать неизменяемые индексы/позиции для одинаковых sequence geometry.
6. Исследовать fused FractalMerge, projection и loss kernels только после profiling.

Не выделять всю RAM/VRAM только ради occupancy. Оставлять запас для ОС, драйвера, других процессов, checkpoint serialization и роста модели.

Архитектура не имеет искусственного общего лимита блоков, но реальный рост ограничен памятью, пропускной способностью, бюджетом эксперимента и quality gates. «Без ограничений» не означает бесконечные физические ресурсы.

## 9. Следующий исследовательский этап: content-adaptive fractal retrieval

Текущий FPM использует геометрическое покрытие префикса. Следующая гипотеза — добавить обучаемый управляющий механизм:

1. запрос получает компактное описание доступных prefix nodes;
2. router оценивает релевантность/неопределённость каждого узла;
3. для части узлов выполняется раскрытие до дочерних поддеревьев;
4. простые/малополезные области остаются сводками;
5. вычислительный бюджет определяет максимальную глубину/число раскрытий;
6. итоговая задача оптимизируется вместе с loss и бюджетным штрафом.

Это должно быть не обычный top-k по фиксированным токенам, а рекурсивная политика разрешения иерархических областей. Требуется проверить:
- causal correctness;
- отсутствие утечки будущих данных;
- устойчивость роутера и предотвращение коллапса выбора;
- gradient flow через выбранные/невыбранные ветви;
- качество при одинаковом compute budget;
- сравнение против dense и текущего FPM.

Эта функция **не реализована в данной ветке**. Она должна появиться как новая policy/version с явной схемой параметров в model_config и RFS2 revision.

## 10. Управляемая эволюция

Текущий trainer уже поддерживает evidence-gated growth: hard examples, предложение нового блока, изолированное обучение кандидата, полная held-out validation, отклонение при недостаточном улучшении/регрессии и публикация новой RFS2 revision только после принятия.

На этой ветке новый block наследует активную attention policy. Долгосрочно growth engine должен уметь предлагать не только новые блоки и width/rank, но и новые memory topology/router policies. Никакая кандидатная мутация не должна менять опубликованную модель до прохождения gates.

Генерируемые моделью ответы не становятся автоматически истинными обучающими данными. Для пополнения корпуса обязательны provenance, deduplication, проверка источника и запрет leakage в validation/test.

## 11. RFS2 — единственный долговременный источник истины HEL

RFS2 разделяет разные обязанности:

| RFS2 слой | Задача в HEL |
|---|---|
| Archive / Writer | Типизированные tensors и bounded chunk writes в immutable .rfs2 |
| Reader | Чтение и проверка chunk/tensor hashes и CRC |
| FamilyGraph | Provenance, parent lineage и логические tensor heads |
| Dataset family | Единственная долговременная копия токенов, окон/индексов, split и source provenance |
| Model family | Веса, AdamW moments, RNG, cursor, validation, growth history и model_config |
| Revisions | Immutable training/growth checkpoints, best/latest provenance |

В HEL не должны появляться SQLite, отдельная база, torch.save, pickle, внешние optimizer checkpoints или JSON sidecar как источник истины весов/прогресса. JSON config содержит только параметры запуска. Dataset хранится в RFS2 dataset-family и не копируется в каждый model checkpoint.

При этом важно не приписывать RFS2 несуществующие возможности:
- сегодня HEL восстанавливает logical tensors в PyTorch CPU/GPU memory;
- GPU выполняет neural forward/backward;
- существующий rfs2/runtime.py::stream_linear_from_chunks — экспериментальный CPU FP32 inference primitive без autograd, а не CUDA training kernel;
- .rfsrf и .rfs2 — разные форматы;
- RFSRF1 SPLIT/LEAF/XOR/REF не означает, что текущий HEL умеет выполнять matmul напрямую над DOMAIN_REF/LOW_RANK/SPARSE-компонентами;
- текущий RFS2HelStore умеет наследовать неизменённые тензоры, но обычный базовый checkpoint вновь записывает изменившиеся веса и optimizer moments. Универсального межархивного delta/compaction пути для всех HEL checkpoints пока нет.

RFS2 — долговременная память, версионирование, целостность и происхождение модели. Он не должен выполнять каждый CUDA matmul через декодирование compressed weights. Следующий storage milestone — lossless tensor-delta и контролируемая compaction непосредственно в RFS2, с SHA проверкой исходного и восстановленного tensor. Это отдельная работа, она не должна разрушить текущий RFS2 контракт.

Состояние FPM K/V при генерации — временная runtime-память процесса. Оно не является новой базой или внешним checkpoint. Веса, policy, training state и все долговременные model artifacts остаются в RFS2.

## 12. Условия принятия

FPM не становится основной политикой по факту наличия кода.

Минимальные gates:

- smoke PASS на CPU;
- smoke PASS на CUDA GTX 1650;
- dense output parity не нарушен;
- prefill/advance parity в FPM проходит границы нескольких tile;
- causal test PASS;
- no OOM при целевом budget;
- A/B benchmark с одинаковым dataset/checkpoint/sequence/batch;
- реальное продолжение обучения без потери optimizer/cursor;
- полная validation на той же held-out split;
- подтверждённое улучшение throughput или качества/compute tradeoff;
- RFS2 revision integrity и resume проверены.

До прохождения gates dense остаётся контрольной/безопасной политикой, а FPM — экспериментальной.

**Главный принцип:** развивать собственную рекурсивную память HEL, не подменять её типовым Transformer; сохранять все подтверждённые состояния в RFS2; принимать только те ускорения и архитектурные изменения, которые выдерживают измерения, проверку причинности и сравнение качества.


## 13. Runtime optimization continuation

The first target-PC FPM implementation has now passed CPU and CUDA smoke tests, run a read-only GTX 1650 A/B benchmark, and completed an incremental CUDA generation call. That generation produced valid UTF-8 bytes but incoherent text; execution correctness must not be confused with language quality.

The next optimization branch fuses the position-wise block completion after tile-specific attention and caches the deterministic event/index/mask geometry in a bounded eight-entry process-local LRU. The learned FractalMerge values, attention tiles, causal masks, model parameters and RFS2 persistence contract remain intact.

The GTX 1650 experiment also found a substantially higher forward/backward benchmark with AMP disabled. The follow-on profile uses FP32 by default, pending confirmation through real optimizer updates and a complete held-out validation.

Detailed implementation, measurements, limits and acceptance gates: [HEL Fractal Runtime Optimization — RFS2](HEL_FRACTAL_RUNTIME_OPTIMIZATION_RFS2_RU.md).
