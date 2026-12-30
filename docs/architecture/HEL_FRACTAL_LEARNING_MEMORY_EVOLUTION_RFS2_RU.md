# HEL Fractal — обучение, адаптивная ёмкость и долговременная память в RFS2

**Рабочая ветка:** feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30  
**База:** feature/hel-fractal-adaptive-capacity-evolution-rfs2-2026-12-29  
**Модель:** существующая HEL Fractal Instruct, семейство hel.fractal-instruct.model  
**Статус:** экспериментальное обновление; качество новых growth-кандидатов и CUDA-производительность должны быть подтверждены на целевой машине.

## 1. Принцип обновления

Это продолжение существующей HEL, а не новая модель и не миграция на другую архитектуру.

Сохраняются:
- HELFractalInstructModel, byte-level словарь и текущая схема параметров;
- обучаемый FractalMerge, бинарная пирамида контекста и Fractal Prefix Memory;
- RFS2 model family, immutable checkpoint revisions, optimizer/RNG state и lineage;
- текущие model checkpoints, включая v41 и v45. Обновление кода не переписывает и не удаляет их.

Изменяется цикл обучения и развития ёмкости: новая архитектура должна учиться на репрезентативной части всего корпуса, а не на маленьком наборе трудных примеров в полной изоляции.

## 2. Что изменено в цикле роста

### 2.1 Полный корпус плюс дополнительное внимание к трудным примерам

Прежний growth-проход отбирал ограниченное число записей, выбирал верхние 35% по train-loss и обучал новый блок только на этом наборе. В эксперименте v45 это приводило к повторным проходам по 89 примерам при замороженной базе.

Новая схема формирует пул:

    W_candidate = W_train ∪ k W_hard

где:
- W_train — все обучающие target-windows;
- W_hard — все окна отобранных сложных записей;
- k — настраиваемый коэффициент дополнительного предъявления трудных окон.

По умолчанию кандидат проходит не менее одной полной перестановки объединённого пула. Дополнительные hard windows усиливают трудные участки, но не заменяют широкое обучение.

### 2.2 Частичная адаптация уже существующей модели

Во время роста:
- новый Fractal-блок, новая нормализация и output head обучаются с полным candidate learning rate;
- по умолчанию последний существующий блок также размораживается;
- размороженная часть backbone получает уменьшенный learning rate;
- более ранние замороженные блоки переводятся в eval mode, чтобы dropout не менял их представления;
- исторические AdamW moments существующих параметров сохраняются;
- после принятия кандидата прежние выходные norm/head удаляются из optimizer groups вместе со своими моментами;
- при отклонении кандидат и его optimizer group удаляются, опубликованная база остаётся неизменной.

Технически группы AdamW получают lr_multiplier: обычная группа backbone по умолчанию 0.10, новый кандидат — 1.0. Перед сохранением завершённой модели множители возвращаются к 1.0, чтобы последующее обычное обучение не наследовало growth-only LR.

Настройки в experiments/HEL_FRACTAL_INSTRUCT_GTX1650.json:
- growth_full_data_epochs = 1;
- growth_backbone_unfreeze_blocks = 1;
- growth_backbone_lr_multiplier = 0.10;
- growth_hard_example_oversample = 1.

Они настраиваемы. Для GTX 1650 кандидат обучается дольше старого 1200-step прохода, потому что должен охватить весь набор окон. Ресурсный admission выполняется до создания блока.

### 2.3 Условия публикации остались строгими

Кандидат не публикуется только потому, что его предложил capacity planner. Сохраняются:
- полный held-out validation;
- минимальный прирост validation quality;
- ограничение регрессии по short/medium/long strata;
- resource budget;
- immutable RFS2 commit только для принятого кандидата.

Отклонённый кандидат не меняет опубликованную модель.

## 3. Как HEL решает, когда ей нужна дополнительная ёмкость

hel/fractal_capacity.py строит измеримый профиль датасета:
- полезные целевые байты ответов, а не размер JSONL-файла;
- разнообразие prompt/document groups;
- энтропия байтов ответов;
- разнообразие domain/source;
- occupancy sketch триграмм;
- вариативность длины ответов;
- доля корректно разобранных строк и доля дубликатов.

Объёмный сигнал насыщается логарифмически. Поэтому десятикратно больший файл не выдаёт десятикратно больше слоёв. Разнообразие и качество данных участвуют отдельно.

Capacity pressure объединяет информационную нагрузку корпуса с полной held-out validation demand. Он задаёт только бюджет архитектурных гипотез и размеры приращений ширины/ранга. Принятие блока всё равно зависит от фактического улучшения модели.

**Важно:** для legacy dataset без измеренного information profile capacity planner теперь выдаёт ноль growth proposals. Приближённый размер старого корпуса недостаточен для решения об увеличении модели. Новый multi-source preparer записывает измеренный профиль в RFS2 metadata.

Это сознательно консервативная политика: сначала получить измеряемые данные, затем разрешать архитектурные эксперименты.

## 4. Подготовка языкового корпуса и instruction corpus

experiments/HEL_FRACTAL_INSTRUCT_PREPARE_MULTI_RFS2.py объединяет повторяющиеся --source в одну immutable RFS2 dataset revision.

Поддерживаются:
- instruction/output, prompt/completion и QA-поля;
- chat messages / conversations;
- plain-text records в полях text, document или content.

Plain-text record становится целью продолжения текста. Это позволяет включать обычные статьи, книги, справочные материалы и технические тексты в byte-level обучение той же HEL, без создания отдельной модели.

### Разделение train/validation

Одинаковые инструкции группируются по хэшу prompt, чтобы ответы на один и тот же вопрос не распределялись между train и validation.

У plain-text документов prompt служебный и одинаковый. Для них split identity теперь строится по содержимому документа, иначе весь корпус мог попасть в одну partition. Точные дубликаты prompt/answer по-прежнему удаляются глобально до split.

Подготовщик сохраняет source manifest, исходные номера строк, provenance tensors и профиль информационной нагрузки. Все данные после подготовки остаются в RFS2 dataset family.

## 5. Продолжение обучения на новом корпусе

Модель не пересоздаётся. --allow-dataset-transition разрешает перейти на другую immutable dataset revision только с опубликованного checkpoint на границе эпохи.

При переходе:
- модельные веса сохраняются;
- AdamW moments и RNG lineage сохраняются;
- dataset cursor сбрасывается для нового корпуса;
- строится новая полная held-out baseline;
- старый best score не сравнивается с новым корпусом;
- capacity plan пересчитывается по новому dataset profile;
- история переходов фиксируется в следующей RFS2 model revision.

Нельзя применять переход посреди эпохи или во время обучения непубликованного growth-кандидата.

## 6. Долговременная память: три самостоятельных контура

В проекте нужно различать три вида состояния.

| Контур | RFS2 family | Что хранит |
|---|---|---|
| Языковая модель | hel.fractal-instruct.model | веса, optimizer, RNG, training cursor, validation, growth history |
| Корпус | hel.fractal-instruct.dataset | byte IDs, offsets, answer ranges, split, source provenance, dataset profile |
| Долговременная семантическая память | hel.fractal-instruct.memory | граф понятий, поверхностей, связей, контекстов, source spans и извлекаемых свидетельств |

RFS2 — не просто расширение файла. В проектной архитектуре Archive хранит данные, Family Graph связывает immutable revisions, Reader/Runtime выборочно читает и декодирует, Executor выполняет операции, Backend ускоряет вычисления, Planner выбирает представление.

Model checkpoint сам по себе не является семантической базой знаний. Ранее graph-based Dynamic Growth уже имел RFS2-native хранение и query API, но текущий Instruct generator не подключал эту базу автоматически, а dataset pipeline не синхронизировал туда знания.

### 6.1 Первичное заполнение памяти

experiments/HEL_FRACTAL_INSTRUCT_SYNC_MEMORY_RFS2.py:
1. читает точную immutable RFS2 dataset revision;
2. выбирает только train split, не включая validation;
3. формирует детерминированную очередь документов из prompt/context и assistant answer;
4. задаёт content-addressed source IDs и SHA-256;
5. передаёт очередь существующему RFS2-native DG05 graph trainer;
6. сохраняет обученный граф в отдельную RFS2 family hel.fractal-instruct.memory.

JSONL queue — временный воспроизводимый staging input. После успешного commit он удаляется. Каноническое состояние памяти, связи, source hashes и lineage находятся в RFS2 graph family.

### 6.2 Добавление новых знаний

DG05 теперь поддерживает --allow-queue-transition только после полностью сохранённой epoch-complete revision предыдущей очереди. При переходе граф не очищается: он продолжает существующую RFS2 family и записывает manifest/hash старой и новой очереди.

Содержимое получает идентификатор по языку и SHA-256 текста. Повторно импортированные документы не создают новую независимую порцию evidence; существующий источник может уточнять обучаемые связи на следующих эпохах.

### 6.3 Автоматическое использование генератором

experiments/HEL_FRACTAL_INSTRUCT_GENERATE_RFS2.py теперь по умолчанию ищет:
- store: experiments/hel_fractal_instruct_rfs2/memory_store;
- family: hel.fractal-instruct.memory.

При наличии графа генератор выполняет query по prompt, помещает найденные свидетельства в ### Контекст и записывает статус, revision и source provenance в semantic_memory report.

--no-memory отключает retrieval. --graph-dir и --graph-revision позволяют выбрать другой граф или конкретную ревизию.

**Граница:** семантическая память — внешний к модели механизм поиска свидетельств, а не дополнительные параметры нейросети. Она не доказывает понимание и не заменяет накопление языковых закономерностей в весах через обучение.

## 7. Практический процесс обновления

### 7.1 Подготовить composite dataset

Из корня проекта в PowerShell:

    $Python = ".\\.venv-hel311\\Scripts\\python.exe"
    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_PREPARE_MULTI_RFS2 --source ".\\datasets\\raw\\russian_instructions_2_cleaned.jsonl"

Для нескольких корпусов повтори --source для каждого существующего JSONL-файла. Для plain text используй JSONL-строки вида {"text":"полный текст документа","domain":"название области"}. Не добавляй в train/validation один и тот же текст вручную: split и дедупликацию выполняет preparer.

### 7.2 Продолжить обучение той же модели

После создания новой dataset revision:

    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 --config ".\\experiments\\HEL_FRACTAL_INSTRUCT_GTX1650.json" --resume --dataset-revision latest --allow-dataset-transition --device cuda --no-amp

Эта команда сохраняет текущую model/AdamW/RNG lineage и обучает её на новой dataset revision. Adaptive Capacity Plan будет пересчитан по новому измеренному профилю. Не удаляй старые RFS2 archives.

### 7.3 Первично заполнить долговременную память

После подготовки dataset (и независимо от того, завершено ли нейронное обучение) выполни:

    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_SYNC_MEMORY_RFS2 --dataset-revision latest --epochs 1 --workers 1

Это создаст RFS2 memory family. В дальнейшем, после появления новой dataset revision, увеличь абсолютный target epoch и явно разреши переход, например:

    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_SYNC_MEMORY_RFS2 --dataset-revision latest --epochs 2 --allow-queue-transition --workers 1

Переход с --epochs 2 допустим, когда предыдущая memory queue уже завершила epoch 1. Следующий переход после завершённой epoch 2 использует --epochs 3.

### 7.4 Генерация с подключённой памятью

После заполнения graph store отдельный --graph-dir больше не требуется:

    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_GENERATE_RFS2 --revision best --device cuda --prompt "Твой запрос"

В отчёте ожидается semantic_memory.status = active и выбранная graph_revision. До первичного заполнения будет статус not-initialized или empty, а не молчаливое утверждение, что память работает.

## 8. Что пока остаётся экспериментальным

- Пороговые коэффициенты Adaptive Capacity v1 — эвристики, их нужно калибровать на нескольких корпусах с контролируемой повторяемостью и разнообразием.
- Growth-кандидат ещё должен доказать, что full-corpus + partial-backbone training улучшает validation на GTX 1650; до acceptance его параметры не публикуются.
- Fractal Prefix Memory и dense attention нужно сравнивать на тех же весах и корпусе. Сам факт наличия FPM в архитектуре не означает, что каждая сохранённая модель обучалась в этом режиме.
- Семантический graph retrieval ограничен тем, что действительно было импортировано из train split. Он не автоматически поглощает произвольные файлы или внешние знания.
- Полезность memory retrieval, CUDA throughput и итоговое качество генерации не подтверждаются CPU smoke test. Нужны реальные тесты на локальном GPU и сохранённые результаты в RFS2.

Главный критерий развития HEL — не число слоёв и не размер файла. Это измеримое улучшение языкового обучения, сохранения контекста, использования источников и эффективности на новой информационной нагрузке.
