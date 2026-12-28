# HEL Fractal Dynamic Growth 0.4 — Adaptive Resource Executor

**Статус:** исследовательский runtime подготовлен и статически просмотрен. Программные тесты и обучение на целевой Windows-машине не запускались. Не считать версию production-accepted до реального запуска и наблюдения аппаратной телеметрии.

## 1. Назначение

DG 0.4 решает две конкретные проблемы DG 0.3:

1. фиксированное число workers не учитывало реальную текущую загрузку CPU и доступную RAM;
2. каждый worker копировал всю таблицу feature_weights, хотя она является замороженным состоянием на время наблюдения документа.

DG 0.4 автоматически выбирает размер порции по доступным CPU/RAM, ограничивает процессное дерево и использует общую read-only базу отношений. GPU допускается только для подходящей числовой операции — пакетного обновления sparse relation weights.

Цель политики — **не более 75% текущих свободных ресурсов**, а не искусственная загрузка аппаратуры до 75% любой ценой.

## 2. Каноническая роль RFS2 и HEL

Архитектурные уровни сохраняются:

- **RFS2 Archive** хранит переменные payloads и metadata, проверяет целостность через Reader.
- **FamilyGraph** фиксирует revision, parent revision, typed data refs и executor dependency.
- **Reader/Runtime** отвечает за чтение/восстановление и бюджетный data path.
- **HEL Executor** исполняет обучение и мутации HEL semantic graph.
- **Backend** выполняет подходящие CPU/CUDA операции.
- **Resource Planner** выбирает worker count, cache, batch size и backend в рамках общего бюджета.

HEL graph остаётся HEL-level SQLite domain graph. В .rfs2 он сохраняется как U8 tensor payload; FamilyGraph sidecar связывает версии. DG 0.4 **не заявляет**, что старый RFS2 Reader интерпретирует HEL semantic graph, и не добавляет новые операторы в .rfs2 или .rfsrf. Существующие SPLIT, LEAF, XOR, REF и смысл REF не меняются.

## 3. Суть фрактальной модели

DG 0.4 не вводит Transformer, глобальные embeddings, фиксированную ширину, стек слоёв, закрытый словарь или фиксированное окно контекста.

Текущая экспериментальная структура HEL:

- Surface domains хранят наблюдаемые языковые формы.
- Sense candidates и подтверждённые senses разделяют контекстные значения неоднозначной формы.
- Ordered pair candidates могут продвигаться в рекурсивные composites.
- Relations хранят sparse scalar weights по ключу (domain, role, feature-domain).
- Контекст адресуется как document → paragraph → sentence; масштаб отношений идёт по динамическим расстояниям 1, 2, 4, 8, ... до границы предложения.
- Рост новых смыслов и композиций происходит только после объединения evidence из независимых документов.

Здесь «фрактальность» означает конечную рекурсивную многоуровневую само-подобную организацию. DG 0.4 не заявляет формальную фрактальную размерность.

**Граница зрелости:** этот эксперимент пока реализует примитивы surface/sense/composite/context/evidence и sparse relations. Он не реализует полный Concept/Episode/Rule lifecycle из F0, не доказывает общее языковое понимание и не генерирует свободный текст. Метрика validation — lexical coverage, не semantic reasoning score.

## 4. Автоматический планировщик ресурсов

Перед каждой порцией документов и перед числовой reducer-фазой повторно считываются CPU, RAM и CUDA VRAM.

### 4.1 CPU

Windows:
- число логических CPU определяется с учётом process affinity;
- загрузка системы измеряется через GetSystemTimes;
- бюджет workers считается как до 75% оценённых свободных логических CPU;
- один native BLAS/OpenMP thread на процесс предотвращает многократное oversubscription;
- при доступном Windows Job Object процессное дерево получает aggregate CPU hard cap, рассчитанный как 75% × текущая доля idle CPU.

Например, при 12 доступных логических CPU и примерно 15% системной загрузки планировщик получает около 8 свободных CPU-equivalents внутри лимита 75%, поэтому обычно выберет 8 workers, если достаточно RAM и документов. Это пример расчёта, а не обещание фиксированного числа.

Если Windows не разрешает назначить процесс в Job Object, в лог записывается soft_admission_only. Тогда остаются ограничение числа процессов и оценка памяти, но жёсткий aggregate CPU cap не гарантирован.

### 4.2 RAM

- RAM budget = не более 75% физической памяти, доступной на момент планирования.
- Из него вычитается reserve координатора.
- Worker count ограничивается консервативной оценкой памяти на worker.
- Размер SQLite cache ограничен отдельно для каждого worker и canonical writer.
- Отдельно измеряется свободный system commit (Windows pagefile/commit budget), из которого допускается до 75% дополнительных commit allocations.
- Windows Job Object по возможности задаёт абсолютный process-tree JOB_OBJECT_LIMIT_JOB_MEMORY cap: текущий private commit Python-координатора плюс 75% свободного system commit. Так baseline-память уже запущенного координатора не отнимается повторно из бюджета дополнительных allocations.
- JOB_OBJECT_LIMIT_JOB_MEMORY ограничивает committed memory всех процессов в job, а не физические resident pages. Поэтому physical RAM admission и system commit budget сохраняются раздельно в telemetry.
- Если Windows не может понизить уже установленный job cap до нового бюджета, следующая порция не стартует; предыдущий RFS2 checkpoint остаётся точкой восстановления.
- Если текущий private commit координатора нельзя измерить, Job Object может отклонить лимит; такой режим будет явно отмечен и не выдаётся за подтверждённый hard cap.
- `KILL_ON_JOB_CLOSE` намеренно не включён: координатор сам входит в Job Object, поэтому такой флаг завершил бы его при штатном закрытии handle. Worker lifecycle контролируется `ProcessPoolExecutor`.

RAM policy — предел и admission control, а не намеренное заполнение 75% памяти.

### 4.3 GPU / VRAM

- Свободная VRAM считывается через torch.cuda.mem_get_info.
- GPU budget = до 75% свободной VRAM.
- torch.cuda.set_per_process_memory_fraction ограничивает PyTorch caching allocator относительно общей VRAM на рассчитанном уровне.
- Если CUDA недоступна, свободной VRAM недостаточно или allocator cap не устанавливается, числовая часть выполняется через NumPy CPU fallback.

GPU в DG 0.4 **не выполняет** токенизацию, SQLite mutation, provenance merge или весь semantic graph executor. CUDA ускоряет только числовые sparse relation-gradient chunks. Уровень загрузки GPU зависит от объёма таких обновлений; отсутствие 75% GPU utilization не является основанием искусственно выделять неиспользуемую память.

## 5. Исполнитель и согласованность графа

1. Planner выбирает актуальную порцию до числа admitted workers.
2. Seed workers выполняется отдельным bounded ProcessPool.
3. Worker получает собственную изменяемую SQLite delta-базу с доменами/индексами/композициями, но **не копирует многомиллионную feature_weights таблицу**.
4. Замороженные relation weights читаются из одной общей read-only SQLite базы. Worker записывает только локальные relation events и наблюдения.
5. Все workers порции завершаются.
6. Канонический reducer последовательно сводит документы в единственный граф HEL; relation events агрегируются пакетно, а числовой градиент выполняется в CUDA, когда допустим бюджет, иначе на CPU.
7. Подтверждённые senses и рекурсивные composites продвигаются в каноническом графе.
8. После успешного commit новый снимок сохраняется в latest.rfs2; в metadata фиксируются resource plan, progress cursor, executor ID/version и FamilyGraph revision.

Один canonical SQLite writer сохранён намеренно: одновременные независимые writers к одному semantic graph не допускаются. Это не значит, что весь pipeline всегда занимает одно ядро: document observation и shard preparation используют несколько процессов. Но reducer write/identity phase остаётся последовательной и может ограничивать общую скорость.

## 6. Checkpoint и восстановление

Начальный latest.rfs2 создаётся до первой порции.

После каждой успешно сведённой порции:
- SQLite canonical graph коммитится;
- RFS2 snapshot записывается во временный archive;
- RFS2Reader.verify_integrity() проверяет архив;
- cursor и resource plan должны пройти metadata round-trip;
- после проверки временный archive атомарно заменяет latest.rfs2;
- latest.family.json фиксирует текущую FamilyGraph revision;
- resources.latest.json сохраняет последний план ресурсов для диагностики.

При прерывании внутри порции восстановление идёт от последнего подтверждённого RFS2 checkpoint. Повторно обрабатывается максимум одна незавершённая порция. В DG 0.4 сохранённый cursor совместим с DG 0.3, если checkpoint и очередь относятся к одному dataset manifest и одному SHA-256 document queue.

## 7. Что означает «не более 75%»

75% — верхний бюджет, а не гарантия:
- 75% CPU загрузки в каждый момент;
- 75% занятых RAM-байтов;
- 75% GPU utilization;
- восьми процессов на любой конфигурации.

Планировщик выбирает не более рассчитанного количества workers и ограничивает процессное дерево, когда поддержка ОС доступна. Часть операций неизбежно последовательна. Память не резервируется просто для того, чтобы график использования выглядел выше.

## 8. Файлы

- experiments/HEL_DG_04_RESOURCE_EXECUTOR.py — hardware detection, resource plan, Windows Job Object, shared-weight worker graph, CUDA/NumPy reducer;
- experiments/HEL_DG_04_TRAIN.py — incremental training, resume, canonical commit and checkpoint;
- experiments/HEL_DG_04_GROWTH.json — 75% resource policy;
- experiments/HEL_DG_04_RUN.ps1 — Windows launcher;
- experiments/HEL_DG_01_MODEL.py — HEL graph, RFS2 archive snapshot, FamilyGraph revision metadata;
- experiments/HEL_DG_02_EXECUTOR.py — private shard schema and canonical merge;
- experiments/HEL_DG_03_TRAIN.py — deterministic document queue used by DG 0.3/0.4.

## 9. Ограничения и acceptance

- Код статически просмотрен; программные тесты не запускались по требованию владельца проекта.
- Никакой запуск на локальной машине пользователя мной не выполнялся.
- Реальная поддержка Windows Job Object, GPU availability и CUDA gradient path должна быть подтверждена логом на целевой машине.
- Ускорение 8x не обещается; reducer остаётся последовательным для canonical writes.
- На GTX 1650 CUDA может ускорить только relation-gradient chunks; прочая графовая логика остаётся CPU/SQLite.
- Resource planner не меняет модельную математику за пределами перехода от per-event SGD к batch sparse gradient, уже зафиксированного в DG 0.2/0.3 policy.
