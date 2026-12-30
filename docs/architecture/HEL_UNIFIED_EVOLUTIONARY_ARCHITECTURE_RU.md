# HEL — единая архитектура генеративной системы и план эволюции

**Статус:** канонический инженерный blueprint для продолжения линии HEL Fractal Instruct. Это целевая архитектура и контракт дальнейшей разработки, а не утверждение, что все описанные механизмы уже реализованы или прошли целевые GPU-испытания.

## 1. Идентичность HEL

**HEL — самостоятельная byte-native генеративная система с рекурсивной фрактальной обработкой, многоуровневой памятью, адаптивным вычислением и управляемой эволюцией собственной архитектуры и знаний.**

HEL не является оболочкой над внешней языковой моделью, не использует чужие pretrained weights как фундамент и не сводится к обычной модели, в которую добавили FractalMerge. Её собственное генеративное ядро предсказывает следующий UTF-8 byte и строит ответ autoregressive-путём.

RFS2 — не сама HEL. **RFS2 (Recursive Fractal Storage 2) — единственный долговременный persistence substrate HEL:** он хранит и связывает версии модели, корпуса, optimizer/RNG state, memory graph, результаты проверки и историю эволюции.

## 2. Архитектурные принципы

1. **Byte-native first.** Основная последовательность — UTF-8 bytes 0..255 и небольшой набор управляющих ID. BPE не становится обязательным скрытым слоем.
2. **Recursive computation.** Один обучаемый FractalMerge внутри блока применяется на разных уровнях бинарной структуры. Изменение глубины не должно требовать полного дублирования разных правил слияния.
3. **Causal integrity.** Ни будущее, ни withheld target bytes не могут влиять на logits предыдущих позиций. Все пути dense/FPM/incremental должны проверяться на causal и parity свойства.
4. **Instruction continuity.** Каждый target window длинного ответа должен сохранять исходную задачу/ограничения и наиболее полезную доступную часть предшествующего ответа. Молчаливое превращение позднего фрагмента в «продолжение без вопроса» запрещено.
5. **Memory is layered.** Нейронные знания, рабочая рекурсивная память и долговременная семантическая память имеют разные контракты и не подменяют друг друга.
6. **Adaptive compute.** Глубина извлечения, число активных summaries/experts, размер cache и вычислительный путь выбираются с учётом задачи, качества и ресурсного бюджета. Геометрический FPM не называется семантическим retrieval.
7. **Evolution is evidence-gated.** Ни параметры, ни блоки не добавляются по расписанию или только по размеру корпуса. Каждое архитектурное изменение — отдельный кандидат с полной проверкой и возможностью отката.
8. **RFS2-only durable state.** Ни модельные веса, ни optimizer, RNG, cursor, память и lineage не переносятся в альтернативный изменяемый checkpoint store.

## 3. Слои системы

### 3.1. Byte-native generative core

Существующая линия HEL Fractal Instruct остаётся основой:
- byte/control embeddings;
- causal fractal blocks: Q/K/V attention, residual/normalization/FFN;
- собственный rank-controlled FractalMerge;
- output normalization и byte head;
- autoregressive generation state.

Базовая линия с width=384, 6 heads, FFN multiplier=3, 4 blocks и rank=96 — отправная контрольная конфигурация, а не предписанный предел модели. Существующие обученные веса не заменяются новой архитектурой только ради чистоты дизайна.

### 3.2. Recursive working memory

Fractal Prefix Memory представляет старый префикс неперекрывающимся dyadic frontier, а локальный suffix хранит исходные байты. FractalMerge строит summary-узлы; selected-event projection подготавливает только raw события и реально используемые summary K/V.

Сейчас геометрия FPM детерминирована по абсолютным позициям, local window и query tile. Следующий исследовательский шаг — **content-adaptive memory policy**: оценивать полезность раскрытия конкретного summary и выбирать глубину/число узлов под запрос. До появления независимого parity/quality gate это остаётся экспериментом, а не включённой функцией.

### 3.3. Long-term semantic memory

DG05 RFS2 graph — отдельная долговременная память:
- domains, surface forms и context-specific senses;
- документы, paragraphs, sentences и их byte spans;
- typed relations, recurring composites и support;
- immutable source identity, hashes и evidence provenance.

Генератор может использовать retrieved evidence как дополнительный контекст, сохраняя источник и revision. Graph retrieval не заменяет нейронное усвоение, а neural weights не являются заменой точной provenance-памяти. Обучение генератора и обучение графа должны иметь согласованные, но независимые cursors и quality gates.

### 3.4. Adaptive compute controller

Контроллер вычислений должен составлять per-request plan:
- оценка длины, структуры и неопределённости входа;
- допустимые уровни FPM / memory retrieval;
- лимиты CPU, RAM, VRAM, cache и latency;
- выбор дешёвого или расширенного пути;
- возможность остановить расширение, если ожидаемая полезность ниже стоимости.

Текущая версия FPM умеет ограничивать prefix frontier и local tail; полноценный content-based router ещё не реализован. Его нельзя подменять случайным переключением dense/FPM.

## 4. Контур обучения знаний

### 4.1. Неизменяемые корпуса и происхождение

Каждый корпус — отдельная immutable RFS2 dataset revision. Для каждого источника фиксируются SHA-256, parser/schema, source line, split, количество записей и точные target-byte ranges. Дедупликация и split должны быть глобальными для всех источников: одинаковый prompt не может утечь одновременно в train и validation.

### 4.2. Полное покрытие целевых байтов

Base training проходит по полному множеству непересекающихся assistant-target windows. За завершённую эпоху каждый target byte, включая EOS, должен войти в loss ровно один раз. Сэмплирование hard examples не заменяет базовый проход по корпусу.

### 4.3. Инструкция и контекст в каждом окне

Для target window применяется instruction-anchored context:
- если instruction целиком помещается, она сохраняется;
- при длинной instruction сохраняются её начало и окончание с явной structural-gap меткой;
- добавляется наиболее свежая доступная часть предыдущего ответа;
- omission не маскируется как непрерывная исходная последовательность;
- loss по-прежнему применяется только к целевым assistant bytes данного окна.

Реализуемая первая версия использует имеющийся PAD control ID как структурную метку пропущенного контекста, не меняя размер byte vocabulary и формы обученных весов. Это сохраняет совместимость checkpoint. Позднее можно исследовать отдельную обучаемую gap embedding только с явной миграцией и parity-сравнением.

### 4.4. Расширение корпуса без забывания

Новый корпус принимается только на завершённой epoch boundary. Model weights, AdamW moments и RNG сохраняются; dataset cursor сбрасывается для новой immutable revision, выполняется новая полная validation baseline. Старые корпуса и ревизии остаются доступны через lineage.

Replay старых данных должен оставаться доступен в curriculum. Баланс источников учитывается при выборе окон, а не только по общему числу байтов. Качество измеряется отдельно по источникам, доменам, длине записи и типу инструкции.

## 5. Контур архитектурной эволюции

### 5.1. Диагностика прежде роста

Контроллер должен различать:
- недостаточную экспозицию данных / незавершённое обучение;
- низкое качество или дубликаты корпуса;
- потерю инструкции / контекста в preprocessing;
- отдельную слабость source/domain/length strata;
- saturation качества на полной validation;
- ограничение ёмкости модели;
- ограничение вычислительного бюджета.

Высокая loss сама по себе не доказывает нехватку параметров. Adaptive Capacity v1 использует measured dataset profile и полный holdout как предварительный pressure signal; это эвристика для планирования экспериментов, а не семантический измеритель знаний.

### 5.2. Кандидатные архитектуры

Для одной и той же опубликованной модели будущий evolution planner должен уметь сравнивать:
- оставить архитектуру без изменений и продолжить base training;
- добавить блок без увеличения ширины;
- добавить блок с увеличением ширины;
- изменить rank/ёмкость FractalMerge;
- изменить политику FPM / retrieval;
- выделить specialist branch, когда доказана устойчивая доменная специализация.

Это альтернативные гипотезы, а не команды на последовательное увеличение модели. До экспериментов с несколькими кандидатами planner не должен заявлять, что нашёл математически оптимальную форму роста.

### 5.3. Изолированное обучение кандидата

Текущий Instruct growth lifecycle остаётся append-only:
1. опубликованный backbone заморожен;
2. новый блок получает near-identity warm start;
3. кандидат обучается отдельно;
4. training pool содержит трудные окна, отобранные top-loss **внутри каждой группы source × length**, и отдельный deterministic representative replay из обычной выборки;
5. optimizer state старой модели не сбрасывается;
6. полная validation выполняется на том же held-out корпусе.

Backbone не размораживается по умолчанию. Partial unfreeze может изучаться как отдельная A/B-гипотеза, но не подменяет безопасный isolated-growth путь.

### 5.4. Условия публикации

Кандидат публикуется только когда одновременно выполнены:
- full held-out coverage, а не sampled validation;
- улучшение выше min_growth_improvement;
- отсутствие регрессии по всем обязательным strata;
- finite loss/weights/gradients;
- resource admission с запасом RAM/VRAM;
- неизменность источников и schema;
- подтверждённая возможность сохранить и восстановить новую revision.

Отклонённый кандидат удаляется только из активной архитектуры, а факт попытки, метрики и причина отклонения остаются в RFS2 growth history. Непринятие роста — полноценное решение контроллера.

## 6. Долговременное состояние RFS2

Две независимые Families сохраняют:
- Dataset Family: UTF-8 byte IDs, offsets, answer ranges, split, source provenance и measured information profile.
- Model Family: веса, AdamW state, RNG, training cursor, model config, validation reports, growth plan, candidate decisions и dataset-transition history.

DG05 semantic graph остаётся отдельной RFS2 family со своим immutable revision lineage. Любая ссылка между generator и graph должна включать точные family/revision identity. latest допустим только как разрешённый pointer на момент запуска; сохранённый результат должен записывать разрешённую конкретную revision.

## 7. Система измерений

Минимальный обязательный отчёт для каждого изменения:
- mean validation loss и per-source/domain/length strata;
- target bytes/s и optimizer steps/s;
- полное время эпохи и checkpoint commit;
- peak/allocated/reserved VRAM, host RAM и CPU threads;
- число и размер параметров, optimizer-state bytes;
- генерация: prefill bytes/s, decode bytes/s, latency и качество;
- memory retrieval hit/evidence provenance;
- качество на старых корпусах после перехода на новые;
- utility per added parameter / per additional GiB / per added millisecond.

Сравнения выполняются на одном checkpoint lineage, immutable dataset revisions, seeds и hardware profile. Smoke/compile PASS не равен generation-quality PASS или target-GPU performance PASS.

## 8. Очерёдность разработки

1. **Сохранить базовую HEL Instruct identity.** Зафиксировать checkpoint compatibility и RFS2 lineage.
2. **Исправить instruction-anchored windows.** Проверить точное покрытие target bytes, causal mask и отсутствие утечек.
3. **Усилить data curriculum.** Multi-source provenance, source-balanced sampling, immutable dataset transitions и replay старых навыков.
4. **Усилить growth experiment.** Stratified hard-window probe + replay, полный held-out gate, rollback и evidence в RFS2.
5. **Построить диагностический evolution planner.** Отличать data/context/training deficit от capacity deficit.
6. **Сравнить архитектурные гипотезы.** Width/rank/depth/FPM variants на общей validation matrix.
7. **Развить content-adaptive recursive memory.** Только с parity, quality и performance gates.
8. **Согласовать DG05 с генератором.** Retrieval, evidence provenance и memory-update policy через независимые RFS2 revisions.
9. **Оптимизировать GPU/CPU runtime.** Только после измерений полного training/inference path.
10. **Сохранить единый канонический lineage.** Без конкурирующих HEL forks; экспериментальные candidates остаются внутри одного семейства ревизий.

## 9. Текущая граница готовности

Уже присутствуют в этой линии: byte-level causal generator, recursive FractalMerge, FPM, selected-event projection, RFS2 model/dataset persistence, full assistant-target coverage, dataset-aware capacity proposal, append-only isolated growth и immutable dataset transitions.

В текущей реализации добавлены instruction-anchored target windows, проверка полного покрытия target bytes, source/length-stratified hard probe, top-loss отбор отдельно внутри каждой source × length группы и отдельный deterministic general replay. Публикация кандидата требует full-split validation и одинакового набора обязательных strata.

Остаются отдельными исследовательскими задачами: content-adaptive semantic memory routing, общий compute planner, полноценное сравнение нескольких архитектурных гипотез, надёжная DG05 generator integration и доказательство качества генерации на целевой машине. Никакой уровень качества или ускорения не объявляется без соответствующего воспроизводимого теста.
