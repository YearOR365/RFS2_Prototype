# HEL / RFS2 — технический журнал архитектуры и эволюции

**Назначение документа:** единый проверяемый конспект технологий, механизмов и истории версий HEL и RFS2. Документ пополняется по веткам: ветка считается изученной только после проверки её дерева, истории коммитов и существенных исходников; результат записывается сюда до перехода к следующей ветке.

**Дата начала аудита:** 2026-12-31  
**Основная ветка документа:** `main`  
**Статус:** изучено 31 из 31 уникальных состояний refs на момент инвентаризации 2026-12-31. Все 43 branch refs сгруппированы по 31 уникальной вершине; 13 имён с одной вершиной проверены как одна общая линия. Это завершает аудит именно зафиксированных branch-tip состояний, но не означает, что выполнены все тесты/эксперименты проекта или что позднее изменившиеся refs уже повторно проверены.

## Правила достоверности

Чтобы не смешивать замысел и реально работающую реализацию, утверждения маркируются так:

- **[CODE]** подтверждено исходным кодом конкретной ветки.
- **[DOC]** описано в документации проекта, но само по себе не доказывает работающую реализацию или успешный эксперимент.
- **[EXPERIMENT]** подтверждено сохранённым отчётом/логом выполнения.
- **[NOT VERIFIED]** не найдено подтверждения в просмотренных исходниках или требуется отдельный запуск/проверка.
- **[REMOVED/REPLACED]** было удалено, перестало использоваться или заменено в пределах указанной ветки/версии. Это не означает, что код удалён из всего репозитория.

Для каждой версии фиксируются: базовая точка ветки, архитектура, представление данных, обучение, память/инференс, формат RFS2, что появилось, что было заменено/исключено, проверки и ограничения. Если ветка содержит только эксперимент или дизайн-документ, это явно указывается.

---

## 1. Карта веток репозитория на момент начала аудита

**[CODE / GitHub refs]** В API репозитория обнаружено 43 ветки с 31 уникальным SHA на вершине. Тринадцать имён указывают на один и тот же commit `3e06a5b9...`; это разные refs, но не тринадцать различных состояний кода. `main` на момент инвентаризации указывал на `e82e996d...` (2026-12-28), а самая новая из HEL feature-веток — на `65dc0b7e...` (2026-12-31). Следовательно, чтение только `main` не показывает всю текущую историю HEL.

### 1.1. Уникальные ветки и их вершины

| Ветка | SHA вершины (короткий) | Состояние аудита |
|---|---:|---|
| `analysis/local-rfs2-ai-snapshot-2026-12-26` | `a9b3656016` | **Изучена — раздел 27** |
| `feature/fractal-pattern-discovery` | `c20b9a1531` | **Изучена — раздел 28** |
| `feature/hel-dg04-hotpath-cache-fix-2026-12-28` | `3b29b42629` | **Изучена — раздел 23** |
| `feature/hel-dynamic-rfs2-native-integration-2026-12-28` | `50d29f1205` | **Изучена — раздел 24** |
| `feature/hel-elastic-fractal-rfs2-native-2026-12-28` | `7a6e09fbb1` | **Изучена — раздел 25** |
| `feature/hel-fractal-200m-2026-12-27` | `99cb2a88d1` | **Изучена — раздел 5** |
| `feature/hel-fractal-adaptive-capacity-evolution-rfs2-2026-12-29` | `65dc0b7e39` | **Изучена — раздел 19** |
| `feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27` | `248c022a08` | **Изучена — раздел 7** |
| `feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28` | `86d79b1a5e` | **Изучена — раздел 8** |
| `feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28` | `f59207e014` | **Изучена — раздел 9** |
| `feature/hel-fractal-dynamic-growth-design-2026-12-27` | `2e3b694187` | **Изучена — раздел 6** |
| `feature/hel-fractal-evaluation-2026-12-27` | `68175f159c` | **Изучена — раздел 26** |
| `feature/hel-fractal-generator-01-graph-decoder-2026-12-28` | `49d9ccfdde` | **Изучена — раздел 10** |
| `feature/hel-fractal-instruct-adaptive-batch-rfs2-2026-12-29` | `16bc025666` | **Изучена — раздел 12** |
| `feature/hel-fractal-instruct-aggressive-batch-rfs2-2026-12-29` | `2305fb5eb8` | **Изучена — раздел 13** |
| `feature/hel-fractal-instruct-full-data-fast-rfs2-2026-12-29` | `2daaf739e9` | **Изучена — раздел 14** |
| `feature/hel-fractal-instruct-rfs2-2026-12-28` | `b693529165` | **Изучена — раздел 11** |
| `feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30` | `36fba59e9c` | **Изучена — раздел 20** |
| `feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29` | `403c81a3bb` | **Изучена — раздел 15** |
| `feature/hel-fractal-rfs2-native-200m-2026-12-27` | `e7baf00a88` | **Изучена — раздел 4** |
| `feature/hel-fractal-selected-event-projection-rfs2-2026-12-29` | `18668b1d3b` | **Изучена — раздел 18** |
| `feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29` | `8b2e64d139` | **Изучена — раздел 16** |
| `feature/hel-fractal-train-step-profiler-rfs2-2026-12-29` | `6ae65ba3ec` | **Изучена — раздел 17** |
| `feature/hel-fractal-training-prototype-2026-12-27` | `bc811c7204` | **Изучена — раздел 2** |
| `feature/hel-rfs2-native-memory-learning-2026-12-28` | `55ef0e613c` | **Изучена — раздел 22** |
| `feature/hel-rfs2-native-store-core-2026-12-28` | `338bfe0284` | **Изучена — раздел 21** |
| `feature/rfs2-family-compute-graph-2026-12-26` | `e1271f203b` | **Изучена — раздел 3** |
| `hel/int4-cuda-runtime-integration` | `df7822c4a5` | **Изучена — раздел 29** |
| `main` | `e82e996d08` | **Изучена — раздел 32 (исходный baseline)** |
| `rfs2-core-validation-2026-12-29` | `224266a14b` | **Изучена — раздел 30** |

### 1.2. Имена веток с одной и той же вершиной

Следующие 13 refs все указывают на один commit `3e06a5b9...`: `hel/int4-cuda-sm75-prototype`, `rfs2/master-roadmap`, `rfs2/unified-project`, `rfs2/w16-10-d-fault-hardening`, `rfs2/w16-10-e1-rfs2-production-bridge`, `rfs2/w16-10-e2-gpu-accelerated-bridge`, `rfs2/w16-10-e2-verified-baseline`, `rfs2/w16-10-e3-gpu-sha256`, `rfs2/w16-10-e3-source-intake`, `rfs2/w16-10-e-torch-executor-integration`, `rfs2/w16-10-f-serving-hardening`, `rfs2/w16-10-runtime-hardening`, `tmp/archive-content-inspection-20261218`. Они проверены как одна общая вершина плюс её единая история, а не как 13 независимых версий.

**Статус общей вершины:** изучено — раздел 31. Все 13 refs имеют один и тот же commit SHA и одно дерево; их нельзя считать 13 независимыми состояниями кода.

---

## 2. Ветка 1 — HEL Fractal Learning Engine 0.1

**Ветка:** [feature/hel-fractal-training-prototype-2026-12-27](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-training-prototype-2026-12-27)  
**Вершина:** [bc811c720456](https://github.com/YearOR365/RFS2_Prototype/commit/bc811c7204563936c0adabe86401a25e4cb34cf91c67dfa665f59c55b428fe37)  
**База ответвления:** commit `e1271f203b...` из ветки `feature/rfs2-family-compute-graph`. В этой ветке — 13 последовательных коммитов от первого HEL fractal byte model до документации прототипа. История RFS2 до базового commit относится к отдельной ветке RFS2 и будет разобрана отдельно.

### 2.1. Что это за версия

**[CODE + DOC]** Это первый исполняемый исследовательский прототип HEL, названный в документации *HEL Fractal Learning Engine 0.1*. Его гипотеза — обучаемое рекурсивное представление байтов, где общий оператор композиции применяется на разных уровнях дерева, а отдельные узлы получают свои локальные остаточные поправки.

Это **не** текущая HEL Fractal Instruct и не Transformer. Нельзя переносить её свойства на более поздние версии без проверки их кода.

### 2.2. Архитектура и вычисление

**[CODE]** Реализация находилась в `experiments/HEL_FRACTAL_01_MODEL.py`.

1. Каждый входной UTF-8 byte (0…255) раскладывается на восемь упорядоченных двоичных листьев. Обучаемые `bit_atoms` задают состояния нуля и единицы.
2. Пары листьев сворачиваются в byte-node, затем byte-nodes сворачиваются в сбалансированное бинарное дерево контекста.
3. Один `FractalComposer` переиспользуется для всех пар на всех масштабах.
4. Композиция учитывает левый и правый дочерние узлы раздельно, покомпонентное произведение дочерних состояний, общий bias и нелинейность `tanh`. До композиции применяются фиксированные циклические сдвиги каналов: left=1, right=3, cross=5.
5. Порядок детей значим: перестановка left/right меняет вычисление.
6. Byte-кандидаты не берутся из отдельной обучаемой таблицы 256 embeddings. Они повторно строятся тем же рекурсивным кодировщиком; предсказание получается через similarity/dot product состояния контекста и 256 byte prototypes.

Упрощённая форма композиции из кода:

`parent = tanh(aL * roll(left,1) + aR * roll(right,3) + aC * roll(left*right,5) + bias + scale_residual + node_residual)`

**Параметры, подтверждённые кодом:** два бинарных атома; общая матрица/набор коэффициентов `composer.base_rule` формы [4,width]; `composer.level_residual` формы [total_levels,4,width]; byte-tree residuals для уровней с 4, 2 и 1 узлом; context-tree residuals для каждого внутреннего узла каждого уровня; параметры query gain/shift/bias и scalar logit scale.

Фактический trainable parameter count по numel() всех nn.Parameter — **23,425** при этой конфигурации. Это не 200M и не 200M-ветки: число складывается из shared binary atoms, общего composer, scale/node residuals и небольшого readout.

На финальном состоянии этой ветки конфигурация по умолчанию: `context_bytes=128`, `width=128`; уровней битового дерева 3, контекстных уровней 7, всего 10 уровней? **Уточнение:** `context_levels = log2(128) = 7`, `bit_levels = 3`, следовательно `total_levels = 10`. Это число масштабов оператора; prediction loss покрывает spans 1,2,4,8,16,32,64,128 байт.

### 2.3. Функция обучения и оптимизация

**[CODE]** Цель — byte-continuation на нескольких масштабах дерева. На каждом масштабе вычисляется categorical cross-entropy по 256 возможным значениям следующего byte; итоговая потеря — среднее по масштабам. Смысл — обучать предсказание продолжения не только из полного контекста, но и из рекурсивных подузлов/срезов.

**[CODE]** Оптимизатор этой версии — собственная процедура `FractalGraphFlow`, а не Adam/AdamW:
- для общей композиционной базы применяется агрегированный autograd gradient с отдельным множителем learning rate;
- масштабные residuals получают L2 penalty и дискретный Laplacian coupling между соседними уровнями;
- локальные byte/context residuals получают градиент и L2 penalty;
- logit scale обновляется с отдельным коэффициентом и ограничивается допустимым диапазоном;
- перед обновлением применяется clipping общей нормы градиента;
- моментных буферов и оценок дисперсии Adam в этой реализации нет.

Это ранний отдельный экспериментальный оптимизатор. Его нельзя считать тем же механизмом, что AdamW в более позднем HEL Fractal Instruct trainer.

### 2.4. Данные и формат входа

**[CODE]** Data builder: `experiments/HEL_FRACTAL_01_BUILD_DATA.py`.
- Исходный формат — UTF-8 текстовые документы `.txt`; после нормализации строки объединяются в потоки сырых байтов `.u8`.
- Train/validation разделяются по целым документам, а не фрагментам одного документа.
- Разделение детерминировано seed-ом отдельно для языка.
- Metadata включает размеры, SHA-256 исходных файлов и итоговых byte-потоков, число документов и split hashes.
- Входная модель не использует BPE tokenizer и не преобразует байты в subword tokens.

### 2.5. Обучение и профиль оборудования

**[CODE]** Скрипт обучения: `experiments/HEL_FRACTAL_01_TRAIN.py`; конфигурация: `experiments/HEL_FRACTAL_01_GTX1650.json`.

Параметры профиля на вершине ветки: context 128 bytes, width 128, batch 32, FP32, learning rate 0.02, 20 000 шагов по умолчанию. Языки RU/EN/ZH чередуются по шагам. Оценка и сохранение выполняются с интервалом 200 шагов; evaluation использует ограниченное число случайно выбираемых validation batches на язык (по умолчанию 8), а не полный перебор всего validation-потока. Сохраняются `best.rfs2` и `latest.rfs2`.

**[DOC / NOT VERIFIED]** Документация ветки прямо указывает, что обучение на пользовательской GTX 1650 не выполнялось, тесты при добавлении прототипа не создавались и не запускались. Поэтому профиль — конфигурация для эксперимента, не доказанный optimum и не подтверждение полученного качества.

### 2.6. Генерация

**[CODE]** Скрипт `experiments/HEL_FRACTAL_01_GENERATE.py`:
- загружает RFS2 checkpoint;
- кодирует prompt в UTF-8 bytes;
- на каждом шаге использует последние 128 байт контекста (с дополнением пробелами при коротком prompt);
- генерирует ровно один byte за шаг;
- поддерживает greedy либо sampling с temperature и top-k;
- ограничивает выход параметром `max-new-bytes`, а не количеством символов/слов.

Это базовая autoregressive byte generation, без KV-cache/attention-механизма.

### 2.7. Что добавлялось и что было исключено/заменено

Хронология 13 коммитов ветки:
1. `1e3f62a` — добавлена рекурсивная byte-модель и её compute-graph manifest.
2. `424a6d4` — добавлен tokenizer-free builder сырых UTF-8 byte-потоков с document-level split и SHA-256 provenance.
3. `4a55c09` — добавлен профиль GTX1650.
4. `c32e215` — добавлен FractalGraphFlow trainer и RFS2 checkpoints.
5. `906aab2` — добавлен byte-generation entrypoint.
6. `caa9d86` — добавлены node-local residuals для каждого внутреннего узла byte-tree/context-tree; финальная конфигурация увеличена с первоначальных context=64/width=64 до 128/128.
7. `beba330` — custom FractalGraphFlow расширен локальными residual updates и scale coupling.
8. `27fb4a8` — зафиксирован GTX1650 context/batch profile.
9. `c7cb4f2` — добавлена документация обучения.
10. `21c7cca` — документация индексирована.
11. `663a98c` — добавлена проверка graph manifest при RFS2 load.
12. `a5f143d` — ограничены пути byte streams корнем data directory.
13. `bc811c7` — прототип отмечен как целевое архитектурное направление HEL.

**[REMOVED/REPLACED — в рамках этой версии]**
- Отдельные BPE/токенизаторные потоки и старые HEL-LM-Zero checkpoints не используются этой моделью; обучение начинается из её собственного byte-level parameterization. Это несовместимость/отказ от использования старого представления в данном эксперименте, а не доказательство удаления прежних файлов из всего репозитория.
- Transformer, self-attention, dense trainable projections и Adam/AdamW сознательно не входят в HEL Fractal 0.1 design contract. Это ограничения данной ветки, не утверждение о всех последующих версиях HEL.
- В первой редакции FractalComposer были общая и масштабная поправки; позднее добавлены node-local residuals. В финальном состоянии ветки они присутствуют одновременно.

### 2.8. RFS2 в этой версии — точная граница реализации

**[CODE]** Используется существующий RFS2 2.0 archive API (`RFS2Writer`/`RFS2Reader`):
- каждый parameter tensor записывается отдельным tensor leaf с именем `param.<state_dict name>` и dtype F32;
- metadata включает `HEL-FRACTAL-MODEL`, версию 0.1.0, model config, fractal graph manifest, train state, optimizer config, dataset metadata SHA-256 и split hashes;
- RNG state CPU и, если используется CUDA, CUDA сохраняются отдельными U8 tensor leaves;
- загрузка проверяет целостность архива, формат модели, наличие каждого параметра, dtype и shape, затем восстанавливает state dict и RNG.

**Важно:** это RFS2 archive с parameter tensor leaves и графовым описанием в metadata. Документация прямо отмечает, что на этом этапе ещё нет универсального `.rfsrf` DOMAIN_REF encoder для произвольных dense tensors и нет native GPU kernels, которые исполняют произвольные сжатые выражения весов напрямую. Наличие fractal compute graph в manifest не означает, что параметры уже losslessly сжимаются фрактальным codec.

### 2.9. Что ещё не было реализовано в HEL Fractal 0.1

**[DOC / NOT VERIFIED]** В этой ветке как будущие задачи перечислены: динамический split/merge/rewrite топологии, поиск DOMAIN_REF-кандидатов между произвольными блоками параметров, универсальный lossless/controlled-loss fractal encoder/decoder весов, native GPU kernels для исполнения сжатых весовых выражений, структурная память фактов/reasoning/critic и мультимодальность. Эти пункты описывались как отсутствующие или следующие исследовательские этапы, а не готовые возможности версии 0.1.

### 2.10. Исходники и история, на которых основан этот раздел

- [Сравнение базы RFS2 compute graph с веткой HEL Fractal 0.1 (13 commits)](https://github.com/YearOR365/RFS2_Prototype/compare/e1271f203b5e7bb9ea40dba7c2dcba126625f03aed7bc6d9dee8d1cb15de5f20...bc811c7204563936c0adabe86401a25e4cb34cf91c67dfa665f59c55b428fe37)
- [Первоначальная модель](https://github.com/YearOR365/RFS2_Prototype/commit/1e3f62af0cbfc4d555cac6e524799e0a5d01b1272888bb01a820d039831b70cf)
- [Добавление node-local residuals](https://github.com/YearOR365/RFS2_Prototype/commit/caa9d869ff98256729a58f9451217a7b7c061ddc6a31dbb698c6c8634f16b9eb)
- [Обновление FractalGraphFlow](https://github.com/YearOR365/RFS2_Prototype/commit/beba33040fb19213943c5ff929f952c2051b0f69ed57fdce1abc9720f3f88b8b)
- [Документ HEL Fractal Learning Engine 0.1 в ветке](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-training-prototype-2026-12-27/docs/architecture/HEL_FRACTAL_LEARNING_ENGINE_RU.md)
- [Model source](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-training-prototype-2026-12-27/experiments/HEL_FRACTAL_01_MODEL.py)
- [Trainer source](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-training-prototype-2026-12-27/experiments/HEL_FRACTAL_01_TRAIN.py)

---

## 3. Следующие ветки аудита

Переходить к следующему пункту можно только после завершения раздела текущей ветки и сохранения обновления этого файла в `main`.

1. `feature/rfs2-family-compute-graph-2026-12-26` — базовая ветка графа вычислений RFS2, от которой ответвился первый HEL fractal prototype.
2. `feature/hel-fractal-rfs2-native-200m-2026-12-27`.
3. `feature/hel-fractal-200m-2026-12-27`.
4. `feature/hel-fractal-dynamic-growth-design-2026-12-27`.
5. `feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27`.
6. `feature/hel-fractal-evaluation-2026-12-27`.
7. Остальные HEL/RFS2 feature-ветки из карты выше — в порядке их фактической генеалогии, не только по дате в названии.

Этот журнал не завершён, пока каждая уникальная ветка не будет проверена на предмет собственных изменений и отличий от её базового commit. Ветви с одинаковой вершиной будут сравнены по ancestry/merge-base, чтобы не потерять изменения, которые могли появиться раньше общего tip.


## 3. Ветка 2 — RFS2 Family Compute Graph + HEL Runtime

**Ветка:** [feature/rfs2-family-compute-graph-2026-12-26](https://github.com/YearOR365/RFS2_Prototype/tree/feature/rfs2-family-compute-graph-2026-12-26)  
**Вершина:** [e1271f203b5e](https://github.com/YearOR365/RFS2_Prototype/commit/e1271f203b5e7bb9ea40dba7c2dcba126625f03aed7bc6d9dee8d1cb15de5f20)  
**Связь:** от этой вершины ответвилась первая изученная HEL Fractal Learning Engine 0.1. Это её инфраструктурная родительская ветка.  
**Масштаб истории:** сравнение с main показало 527 коммитов впереди и 1 позади общего предка. Это большая интеграционная история, не один изолированный коммит. Просмотрены исходники ключевых слоёв, implementation-status документ и группы коммитов по назначению. Это не заявление о ручном построчном прочтении каждого из 527 коммитов.

### 3.1. Что это за версия и как она соотносится с HEL Fractal 0.1

**[CODE]** Главный результат этой ветки — не замена алгоритма HEL Fractal 0.1, а создание общей инфраструктуры данных, вычислений, агентов, моделей и serving, в которую разные модели подключаются через единые контракты.

В этой ветке появился и отдельный языковой эксперимент **HEL-LM-Zero 0.1** — decoder-only Transformer с нулевой инициализацией. Это самостоятельная ветвь исследования языковой основы, а не новая реализация FractalComposer. Поэтому на этом этапе сосуществуют как минимум две существенно разные модельные идеи:

- **HEL Fractal Learning Engine 0.1:** рекурсивное byte-level представление и собственная FractalGraphFlow оптимизация (см. раздел 2).
- **HEL-LM-Zero 0.1:** небольшой decoder-only Transformer, обучаемый с нуля на локальном Byte-Level BPE токенизаторе (см. раздел 3.15).

**[NOT VERIFIED]** Наличие обеих реализаций не доказывает, что одна из них лучше другой, что они объединены в одну нейросеть или что одна стала финальной архитектурой HEL. Это разные исполняемые пути с разными целями и параметризациями.

### 3.2. В RFS2 нужно различать четыре разных формата/слоя

Слово RFS2 в проекте обозначает систему из нескольких взаимодействующих, но не взаимозаменяемых механизмов.

| Слой | Формат/модуль | Назначение |
|---|---|---|
| Общий архив тензоров | .rfs2, RFS2Writer/Reader | Хранить логические тензоры, metadata, chunk index и контроль целостности |
| Рекурсивное семейство тензоров | .rfsrf, RFSRecursiveFamilyWriter/Reader | Хранить несколько версий тензоров как граф split/leaf/xor/ref, с lossless payload и адресуемыми регионами |
| Семейство Base/Delta внутри обычного RFS2 | RFS2-FAMILY-XOR | Хранить базовые тензоры и дельты; логическая Target-версия восстанавливается как Base XOR Delta |
| Граф вычислений и ссылок на данные | RFS2-FAMILY-GRAPH | Описывать, какие компоненты читают/пишут данные, от каких операций зависят и какие агенты/модели исполняются |

**[CODE]** Эти форматы не следует называть одним и тем же архивом. RFS2-FAMILY-GRAPH — типизированный граф/sidecar manifest, а не сжатый тензорный архив. .rfsrf — отдельный формат с собственными magic/header/footer, не подмена стандартного .rfs2. RFS2-FAMILY-XOR использует обычный .rfs2 как физический контейнер. Комментарий в recursive_family.py прямо фиксирует, что RFSRF независим от существующих .rfs2 и .rfsrec; старые форматы остаются читаемыми.

### 3.3. Стандартный контейнер .rfs2 версии 2.0

**[CODE]** Реализация: rfs2/format.py, rfs2/writer.py, rfs2/reader.py, rfs2/codecs.py.

**Структура и запись:**
- Формат имеет версию 2.0, фиксированный 96-байтовый header, magic RFS2 и footer marker RFS2END! с SHA-256 digest тела архива.
- Manifest хранит описания логических тензоров; index связывает tensor chunks с расположением в архиве. Сериализация metadata каноническая: стабильный порядок ключей, без NaN/Infinity.
- Данные сохраняются bounded chunks, а не одним неограниченным буфером. Есть потоковая запись tensor blocks; writer принимает крупный тензор через iterable блоков и повторно разбивает вход на чанки ограниченного размера с выравниванием по размеру элемента.
- Для chunk dedup используется raw SHA-256 вместе с codec identity. Повторный эквивалентный chunk может ссылаться на уже записанный payload, вместо повторной физической записи.
- В базовой codec registry этого формата присутствуют raw и deflate. Трансформационные предикторы рекурсивного семейства относятся к RFSRF/другому codec path, а не означают, что любой .rfs2 автоматически кодирует тензор фрактальным деревом.
- Writer использует временный spool/payload файл и атомарную публикацию итогового архива: файл финализируется, синхронизируется и перемещается на целевой путь только после успешной сборки. При ошибке потоковой записи очищаются добавленные в рамках неудачной операции куски/ссылки.

**Чтение и целостность:**
- Reader проверяет magic, версию, header CRC, границы файла и metadata, корректность типов/размеров/форм тензоров, chunk ranges, отсутствие недопустимых разрывов/пересечений и совпадение суммарных размеров.
- При чтении chunk проверяется его SHA-256 и CRC32; целый логический tensor проверяется по собственному SHA-256. Полная integrity-проверка дополнительно проверяет footer SHA-256.
- Большие integrity scans идут блоками, с передачей request context для deadline/cancellation, physical read budget и memory reservations. В этой ветке metadata parsing тоже получает тот же request context, а не выполняется вне ограничений запроса.
- Ограничения на размер manifest/index, количество тензоров и чанков — часть формата и проверки безопасности, а не настройка качества модели.

**Итог:** .rfs2 — универсальный контейнер тензорных данных с bounded chunking, dedup и integrity checks. Сам по себе он не означает ни обучение модели, ни выполнение сжатых весов GPU-kernel-ом, ни автоматическое изменение архитектуры.

### 3.4. Рекурсивный family archive .rfsrf — отдельный lossless путь версий весов

**[CODE]** Реализация в rfs2/recursive_family.py; в исходниках указан W16.1 prototype. Формат имеет magic RFSRF1, manifest RFS-RECURSIVE-FAMILY, version 1 и 32-байтовый SHA-256 footer. Его задача — совместно представить base/target versions тензоров, переиспользуя одинаковые области и записывая разности там, где это выгодно.

**Построение графа:**
- Тензор рекурсивно разбивается по самой длинной оси примерно пополам, пока регион не укладывается в leaf_bytes. Есть ограничение глубины графа и максимального rank тензора.
- Граф содержит четыре операции: split (разбиение региона), leaf (закодированный payload), xor (восстановить Target из Base и Delta) и ref (повторно использовать идентичный ранее записанный leaf).
- На каждом конечном регионе builder кодирует Base, bytewise XOR Delta и полный Target. Для Target выбирается XOR только когда размер сжатой Delta плюс оценка overhead графового узла (96 байт) меньше размера полного Target leaf; иначе пишется полный Target leaf.
- Dedup leaf делается по dtype + shape + raw SHA-256. Перед записью результат leaf-кодирования декодируется обратно и побайтно сверяется с источником.
- Для leaf пробуются трансформации, после которых применяется DEFLATE. По умолчанию поиск sampled: варианты оцениваются на образце (64 KiB по умолчанию), выбираются кандидаты и обязательно добавляется identity-control; затем выбранные варианты проверяются на полном leaf. Есть exhaustive режим, более дорогой. Это lossless схема: результат проходит raw SHA/CRC checks.

**Чтение:**
- При открытии проверяется footer SHA-256 и валидируется manifest, version lineage и DAG зависимостей без циклов.
- Запрос прямоугольного региона проходит только по пересекающимся split-ветвям и leaf; не требуется заранее декодировать весь tensor.
- Декодированные leaf могут храниться в ограниченном LRU cache; Reader учитывает leaf decode, cache hits, node visits и число декодированных raw bytes.
- Есть блочная итерация tensor и проверка полного tensor hash в конце потока.
- RFSRecursiveFamilyRuntime держит Reader открытым между операциями, чтобы не повторять открытие архива, сканирование footer и загрузку manifest для каждой проекции.
- stream_linear() может считать матрично-векторную проекцию по потоку весовых блоков, не материализуя всю матрицу целиком.

**Граница:** RFSRF — lossless storage + region access + повторное использование версий. Из факта его наличия не следует, что HEL Fractal 0.1 уже использует .rfsrf для своих обучаемых весов или что выполнение модели всегда идёт непосредственно по сжатым leaves. Это отдельный storage/runtime adapter; конкретная модель должна быть к нему подключена.

### 3.5. RFS2-FAMILY-XOR — Base/Delta, но не тот же алгоритм, что RFSRF

**[CODE/DOC]** Provider rfs2_family_xor в rfs2/family_providers.py читает специальный family layout, размещённый в стандартном .rfs2:
- логические Base и Target descriptors сопоставляются с физическими Base/Delta tensors;
- логический Target восстанавливается побайтно как Base XOR Delta;
- блоки Base и Delta выравниваются при потоковом чтении, а результат ограничивается block budget;
- проверяются manifest, schema, physical tensor hashes и logical hash;
- если Base и Target имеют одинаковый SHA-256, может использоваться прямой REF/одинаковая ссылка без физического Delta tensor.

Это ещё один вариант семейного хранения, отличный от RFSRF: у него другой manifest contract и другой physical layout. Он не меняет стандартный .rfs2 header/container contract.

### 3.6. Типизированный Family Graph: разделение данных и вычислений

**[CODE]** Реализация: rfs2/family_graph.py. Граф имеет RFS2-FAMILY-GRAPH schema version 1 и канонический JSON envelope с SHA-256. Он хранит revision, parent_revision, metadata, nodes и typed edges; fork() создаёт новую ревизию, глубоко копируя структуру и указывая исходную ревизию как parent. Запись sidecar atomic через временный файл/fsync/replace.

**Data nodes** — ссылки на объекты, а не исполняемый код:
- tensor_ref, artifact_ref, token_ref, context_ref, kv_cache_ref, state_ref;
- ссылка описывает provider, URI, key, version, data_kind, при необходимости dtype/shape/SHA-256, writable flag, metadata и provenance;
- tensor_ref обязан иметь dtype и shape; hash и размеры проверяются схемой.

**Compute nodes:**
- operation, agent, expert, router, model_executor;
- содержат executor_id, capabilities, config/resources, version, provenance; agent/expert дополняются agent_id/version/status, quality score, artifact SHA;
- executor_id — идентификатор callback, который приложение явно зарегистрировало в runtime. Это не python import path и не команда выполнить код из graph JSON.

**Основные отношения:**
- Data lineage: DATA_DERIVES_FROM, DATA_VERSION_OF.
- Data I/O: READS, WRITES, PRODUCES.
- Compute/control: DEPENDS_ON, CALLS, HANDOFF_TO.
- Роутинг: ROUTES_TO от router к agent/expert.
- Семантика направления важна: reader DEPENDS_ON writer означает, что сначала выполняется writer (target), затем reader (source). Само наличие READS/WRITES не создаёт порядок выполнения.
- WRITE/PRODUCES разрешены только к data-ref, отмеченному как writable. Контрольный DAG и data-lineage DAG валидируются отдельно на отсутствие циклов. Лимиты графа ограничивают размер node/edge collections.

**Итог:** Family Graph описывает зависимость вычислений и ссылки на данные. Он не заменяет tensor archive и не содержит произвольный сериализованный Python.

### 3.7. Immutable catalog и lifecycle: graph revisions и agents

**FamilyGraphCatalog — [CODE]:**
- Ревизия идентифицируется family_id + revision, хранит parent revision, URI, SHA-256 graph file, status, gates и provenance.
- URI разрешается только внутри явно allowlisted graph roots.
- Регистрация сначала проверяет graph и parent lineage; уже существующая ревизия неизменяема. Повторно использовать ту же identity с другим hash/URI нельзя.
- Lifecycle: candidate → validated либо rejected → published → deprecated. Валидация требует evidence и шести обязательных boolean gates: graph_schema, data_refs, compute_dag, agent_versions, resource_budget, security.
- Только revision со всеми gates=True допускается к публикации. Публикация помечает прежнюю active revision deprecated; rollback может восстановить прежнюю проверенную revision.
- Это в первую очередь process-local catalog с атомарным JSON persistence; в этой ветке ещё нет распределённого CAS/fencing или multi-host coordinator.

**AgentCatalog — [CODE]:**
- AgentVersion закрепляет agent_id/version, executor_id, artifact URI + SHA-256, capabilities, resources, quality score, provenance и validation evidence.
- Candidate создаётся только с явными артефактом и происхождением; повторное использование agent_id/version с другим содержимым не допускается.
- Шесть gate names: provenance, schema, held_out_quality, regression, safety, resource_budget. Все должны быть True для статуса validated/publishable.
- publish переключает active version, прежняя становится deprecated; rollback активирует ранее прошедшую gates версию. Pinned serving generation может продолжить использовать retained deprecated version, пока версия прошла исходные gates.
- Каталог использует lock и atomic JSON persistence, но не является распределённой системой каталогов.

### 3.8. Data providers и lazy access

**[CODE]** rfs2/family_providers.py, rfs2/blob_provider.py, rfs2/builtin_providers.py реализуют explicit provider adapters:
- rfsrf — lazy view в .rfsrf, включая version и region;
- rfs2 — lazy tensor view стандартного .rfs2;
- rfs2_family_xor — lazy Base/Delta reconstruction;
- blob — локальные бинарные объекты (artifact/token/context/KV/state и подобные), если blob roots отдельно разрешены.

Общие требования:
- пути архива/файла должны оставаться внутри configured allowlisted roots; URI path traversal и symlink escape не допускаются;
- reader pools открывают архив один раз и переиспользуют reader/cache;
- views предоставляют iter_blocks(), а не обязаны загружать весь tensor;
- schema/hash сверяются с graph data-ref metadata; полное содержимое и logical SHA проверяются в подходящем полном read path;
- физические чтения, временные буферы и eager materialization учитываются в общем request budget; provider получает request context для cancellation/deadline/read/memory budget.

Lazy view — контракт чтения, а не обещание, что все downstream executors работают без материализации. Конкретный executor может вызвать read_bytes/read_numpy и материализовать объект; стоимость такого действия должна пройти через provider reservations.

### 3.9. Bounded streaming operations

**[CODE]** rfs2/streaming_ops.py реализует двумерный streaming linear operation W @ x над lazy tensor views:
- CPU reference path использует NumPy, ограниченные row-aligned blocks, преобразование матричного блока и вектора в float32, matrix-vector multiply и сборку результирующего вектора.
- При наличии output_sink результат можно отдавать блоками, не выделяя полный output vector.
- Есть max_block_bytes и max_output_bytes; vector materialization, float copy, row-block pending buffers, output и scratch buffers учитываются в ExecutionContext.
- Accelerator callback получает исходные view/vector без автоматического преобразования в NumPy и сам отвечает за device decode, allocation, synchronization и device-memory safety. Callback должен соблюдать свой лимит CUDA-памяти; request memory reservations HEL остаются заявленными оценками.
- make_streaming_linear_executor() создаёт доверенный graph executor; его можно зарегистрировать через HELRuntime.

**Не путать:** эта streaming операция — generic матричная проекция над внешним tensor-view. Она не доказывает наличие специализированного native fractal kernel для HEL Fractal, не является self-attention и не заменяет train step.

### 3.10. ComputeGraphRuntime: безопасное и ограниченное исполнение графа

**[CODE]** rfs2/compute_runtime.py содержит:
- ExecutorRegistry — явный allowlist callables; регистрация executor identity неизменяема, callback concurrency по умолчанию 1.
- DataProviderRegistry — явный allowlist reader/writer callbacks; по умолчанию callback concurrency 1, можно увеличить только для потокобезопасной реализации.
- ComputeGraphRuntime — проверяет граф, запускает compute-node entrypoint, сначала выполняет declared control dependencies, получает declared READS views, вызывает зарегистрированный executor, обрабатывает declared WRITES/PRODUCES через ExecutionProduct.
- Agent/Expert node нельзя выполнить, пока он не опубликован и его artifact SHA, executor ID, capabilities, quality/resources не совпадают с AgentCatalog. Для pinned request проверяется точная версия из ServingGeneration.
- Executor metadata никогда не загружает/не исполняет callback автоматически: callback должен быть зарегистрирован приложением после старта процесса.

**Request-wide ExecutionBudget** разделяется между узлами и фазами. В коде присутствуют лимиты на nodes, depth, executor calls, wall time, estimated memory, trace events, router candidates, data reads, data writes и parallelism. Стандартные значения в ExecutionBudget: 256 nodes, depth 32, 128 calls, 30 секунд, 8 GiB заявленной working memory, 20 000 trace events, 4096 router candidates, 4096 reads, 4096 writes и max_parallelism 4. Это дефолтный контракт кода, не универсальная настройка production для каждой модели.

**Параллельное исполнение — [CODE]:**
- Реализован bounded work-first fork/join по независимым control dependencies и выбранным MoE-экспертам. Caller thread выполняет одну ветку сам; дополнительные worker threads создаются только при получении слота из общего request-local semaphore. Вложенные fork groups делят один semaphore, поэтому общая параллельность остаётся ограниченной одним request budget.
- Перед параллельным запуском сравниваются объявленные READS/WRITES/PRODUCES ресурсов, достижимых из sibling branches. Write↔write или write↔read conflict ведёт к последовательному исполнению группы в стабильном порядке; read↔read может исполняться параллельно.
- Это анализ graph-declared provider+URI+key+version, а не универсальная блокировка физических файлов. Неописанные внешние side effects и provider aliases этим механизмом не обнаруживаются.
- Shared DAG dependency защищается single-flight: один поток реально исполняет узел, другие ждут ту же выдачу или ту же ошибку, а не запускают второй раз.
- При первой ошибке новые ветки прекращают запуск, существующие workers должны остановиться на ближайшей проверке context cancellation/deadline, вызывающий поток делает join. Python callback, не опрашивающий context, принудительно остановить нельзя.
- Trace содержит metadata-only events; итоговый порядок стабилизируется по узлам, поэтому это не точная глобальная временная шкала всех конкурентных событий.
- Executor/provider callback ограничен своим concurrency gate; случайно безопасным для параллельного запуска он не считается.

**Честная граница:** реализован bounded concurrent graph scheduler, но не distributed scheduler и не hardware telemetry. Memory budget использует resource estimates и request reservations, не снимает фактические показатели процесса или VRAM allocator.

### 3.11. MoE router — baseline интерпретируемый, не обучаемый

**[CODE]** rfs2/moe.py:
1. Кандидат обязан быть published и available.
2. Hard filters проверяют требуемые capabilities, minimum quality/reliability и предельные latency/memory/cost.
3. Для прошедших фильтры считается прозрачная взвешенная сумма component scores: capability, quality, latency efficiency, memory efficiency, cost efficiency, reliability.
4. Результат сортируется детерминированно по score, quality, reliability и устойчивому ID/version tie-break, затем выбирается top-k.
5. Все отклонённые кандидаты получают объяснение, почему исключены.

Это **не learned gating network**: нет обучаемых роутер-весов, которые сами учатся маршрутизации. RouteWeights — явно настроенные deployment policy coefficients. Задача запроса может ужесточать filters, но не менять pinned scoring policy. Полный hash роутинг-конфигурации и normalized weights входит в ServingGeneration pin.

### 3.12. HEL Cognitive Runtime — слой управления вокруг подключённых моделей

**[CODE]** Ветка соединяет граф, зарегистрированные модели, память, контекст, serving и обучение под одним HELRuntime. Это control/runtime слой; он не превращает автоматически любой подключённый backend в новую нейросетевую архитектуру.

**HELRuntime — единый application facade:**
- создаёт FamilyGraphCatalog, AgentCatalog, HELMemoryCatalog, ContextCatalog, ImprovementPlanner, KVCacheCatalog, HELServingRegistry;
- регистрирует built-in archive/blob providers, ExecutorRegistry, DataProviderRegistry, MoERouter и ComputeGraphRuntime;
- держит TokenizerRegistry, ModalityAdapterRegistry, ModalityPipeline, HELController, HELService, LearningPipeline;
- имеет согласованный lifecycle для graph/agent/serving deployment, requests, backend binding, checkpoint и shutdown;
- возвращает metadata-only runtime status, включая missing executors/providers/writers/tokenizers/modality adapters и состояние readiness active generation.

**Tokenizers и modality adapters:**
- TokenizerRegistry хранит immutable tokenizer_id/version с artifact SHA-256 и vocab cardinality. Модельный контракт проверяет exact tokenizer identity/hash/vocab size.
- Из коробки встроен Text UTF-8 adapter. Registry допускает image/audio/video/document/structured adapters, но полноценные image/audio/video encoders/decoders не поставляются этой веткой: application должен явно зарегистрировать свои trusted handlers.
- Для каждой ModelContract фиксируются именно те modality adapter identities, которые использует конкретная модель; изменение уже закреплённого adapter set требует нового model contract.

**ModelContract / ModelExecutorAdapter:**
- ModelContract связывает model_id/version, tokenizer ID/version/hash/vocab, архитектуру и KV-cache compatibility; может включать modality adapter manifest и конкретные tensor bindings.
- ModelExecutorAdapter создаёт model_executor node и оборачивает backend как зарегистрированный executor.
- Serving/activation/dispatch проверяют контракт, tokenizer и modality availability. Не допускается silent замена backend под прежним model ID/version.

**ContextCatalog:**
- Сегмент содержит owner_scope, source_id, kind, ссылку на физические данные, tokenizer identity, token_start/token_count, content hash, summary/tags/priority/provenance и derived_from lineage.
- Pack собирает контекст внутри token budget, поддерживает обязательные segment IDs, tags all/any, лимит числа сегментов, исключает перекрывающиеся token spans одного источника и родительские сегменты, если выбран их derived summary.
- Compaction создаёт новый summary segment с явной ссылкой на предыдущие segments, сохраняет source/tokenizer identity и provenance. Это каталог ссылок и правил выбора, не самодостаточный semantic vector database.

**MemoryCatalog:**
- Типы: working, episodic, semantic, skill. Запись указывает на data_ref плюс summary, tags, source_refs, owner_scope, confidence и provenance.
- Working memory требует TTL; её удаление по expiration предусмотрено. Promotion в episodic/semantic/skill — отдельная операция, которая сохраняет provenance/связь promoted_from и не выполняется автоматически.
- Search на этом уровне — фильтрация по kind, owner_scope, tags и confidence ordering; это не embedding-based semantic retrieval engine. В graph nodes память попадает как внешние data references.

**ImprovementPlanner:**
- Неудачные задачи могут оставлять compact FailureSignal с capability gap, critic/quality info, source refs, pinned versions и ограниченным metadata-only execution trace.
- Повторяющиеся схожие сигналы могут породить SkillProposal после заданного support threshold (в примере документации — минимум 3).
- Наличие сигнала не запускает обучение само: proposal и создание кандидата — отдельные явные вызовы. Raw prompt/payload не копируется автоматически в failure ledger.

**HELController:**
- Принимает HELTask, reasoning graph entrypoint и optional critic entrypoint.
- Исполняет ограниченный цикл reasoning → critic → refine, использует общий request budget по wall time/executor calls, task/memory/context refs и pinned agent versions.
- Reflection реализована внешним bounded controller loop, граф вычислений остаётся ацикличным.
- Останавливается на accepted result либо лимите циклов. Опциональная запись episodic output требует явного remember_output_ref; сам ответ не добавляется в веса модели.

### 3.13. KV cache, serving generations и model pinning

**KVCacheCompatibility — [CODE]:**
Совместимость cache закрепляет model_id/version, architecture, tokenizer_id/version/artifact SHA/vocab, layer_count, num_kv_heads, head_dim, dtype, RoPE scheme/config SHA, attention layout, adapter-set SHA и cache format. Из них строится compatibility key. Snapshot содержит owner_scope, request id, prefix SHA, sequence length, data_ref, expiry и parent cache id. При продвижении snapshot lineage и sequence length проверяются.

**Ограничение:** каталог умеет хранить metadata snapshots и owner-scoped renewable leases, но реальные efficient K/V tensor payload layout, физическое чтение/запись и измеренное accounting требуют backend integration. Lease state process-local и не восстанавливается при перезапуске.

**ServingGeneration — [CODE]:**
- неизменяемо закрепляет family graph revision + graph SHA/URI, model id/version + ModelContract SHA, exact agent version map, route_policy_id + route_policy SHA и input/output modalities;
- сначала candidate, затем validation gates и отдельная активация;
- активный generation выдаёт owner/request-scoped lease. Длинные операции могут renew lease; при переключении новая generation активируется, прежняя draining, а после завершения leases может retire;
- rollback переключает активную generation на ранее validated generation;
- запрос остаётся привязан к своей generation и её graph/agent pins, даже если active deployment уже сменился.

**HELService** перед dispatch проверяет graph catalog URI/hash/revision, entrypoints и их reachability, model contract, exact tokenizer and adapter bindings, route policy hash и agent artifact/executor identity. Отсутствующий provider/executor/tokenizer или несовпадающий pin блокирует выполнение, а не исправляется молча.

### 3.14. Persistent checkpoint HELRuntime — cross-catalog commit boundary

**[CODE]** Это отдельный механизм сохранения control-plane state HEL; он не равен сохранению model weights в .rfs2 и не равен checkpoint оптимизатора HEL Fractal trainer.

При наличии state_dir HELRuntime:
1. Через deployment/checkpoint barrier запрещает новые requests/configuration transitions и ждёт завершения активных запросов.
2. Сохраняет согласованный набор каталогов: agents, FamilyGraph revisions, memory, context, improvement ledger, serving generations, KV-cache snapshots.
3. Собирает файлы в новую staging directory, считает SHA-256 файлов, синхронизирует содержимое и переносит в новый checkpoint directory.
4. Пишет manifest с format/schema/checkpoint_id, каталогом snapshot, normalized MoE weights и hashes файлов. Manifest заверяется своим SHA-256 и становится одним атомарным указателем текущего состояния.
5. Хранит previous manifest для last-good recovery; при восстановлении проверяются manifest/file hashes и cross-catalog graph/agent/serving relationships.
6. Symlink/path escapes для manifest/checkpoint directories отклоняются. Garbage collection старых snapshots разрешён только при подтверждённой directory durability; если filesystem/platform не подтверждает fsync/write-through rename, старые checkpoints сохраняются, а не удаляются на риск потери последней рабочей точки.
7. Ошибка commit после in-memory mutation переводит текущий runtime в fail-closed состояние: процесс должен быть перезапущен с последнего committed checkpoint. Это не тихий откат текущих объектов в RAM.

**Что не входит в этот checkpoint:**
- Python executor/provider/trainer/evaluator callbacks, tokenizer backend objects и model backend instances не десериализуются из JSON. Их нужно повторно зарегистрировать после запуска процесса.
- Живые serving/KV leases process-local; они не восстанавливаются как active leases после рестарта.
- Это локальный согласованный checkpoint одного HEL process, не distributed transaction across hosts/processes.

### 3.15. HEL-LM-Zero 0.1 — отдельная собственная языковая модель

**[CODE + DOC]** В той же ветке добавлен experiments/HEL_LM_ZERO_01_MODEL.py. Документ HEL_LM_ZERO_DESIGN_RU.md формулирует цель: обучать базовую языковую модель с нуля, независимо от Ministral/pretrained weights, чтобы отдельно измерить собственное качество HEL. Это небольшой стенд под GPU примерно 4 GB, не финальный масштаб cognitive system.

**Архитектура из кода:**
- Decoder-only Transformer.
- ModelConfig: n_layers=6, n_heads=8, d_model=256, d_ff=1024, max_seq_len=512 (профиль обучения использует seq_len=256).
- RMSNorm, Pre-Norm residual blocks.
- Causal multi-head self-attention через torch.nn.functional.scaled_dot_product_attention с causal mask.
- RoPE applied to Q/K.
- SwiGLU FFN: silu(gate(x)) * up(x), затем down projection.
- Token embedding и LM head tied/shared parameter.
- Byte-Level BPE tokenizer; tokenizer vocabulary обучается локально на RU/EN/ZH материалах, а не загружается из чужой pretrained модели.

**Training profile из HEL_LM_ZERO_01_GTX1650.json:**
- micro-batch 1 × gradient accumulation 16;
- seq_len 256, model max sequence 512;
- AdamW, initial LR 0.0003, min LR 0.00003, weight decay 0.1;
- warmup 100 steps, cosine-style decay по training script, grad clip 1.0;
- FP16 + GradScaler при CUDA, evaluation каждые 250 шагов по 20 iterations, checkpoint latest каждые 500, best checkpoint при улучшении validation mean;
- seed 42, device auto, workers 0.

**Обучение:** trainer получает локальные token streams, случайно выбирает последовательности длиной seq_len + 1, строит x/y next-token pairs, чередует языки RU/EN/ZH, gradient accumulation, optimizer AdamW, безопасно сохраняет checkpoint с model/optimizer/config/scaler/token count и tokenizer SHA. В resume проверяется tokenizer hash. Checkpoint читается через torch.load(weights_only=True), а не unrestricted pickle loading.

**Границы этой модели:**
- Это маленькая general language-model baseline, не instruction-tuned chatbot и не сама HEL Fractal архитектура.
- Наличие backend/trainer/evaluator-кода и примеров регистрации не является доказательством успешного обучения на GTX1650.
- Реальные checkpoint/tokenizer/обучающие файлы не входят в этот RFS2 implementation branch как готовая model release; local artifacts должны быть предоставлены отдельно.
- Independent held-out evaluation должна использовать отдельные источники/хэши, не совпадающие с train. В design note отдельно запрещено считать тот же validation split, использованный для выбора лучшего checkpoint, независимым held-out gate.
- Без external safety evaluator safety gate остаётся False; создание candidate не должно вести к publish автоматически.

### 3.16. LearningPipeline — candidate training без автоматической публикации

**[CODE]** rfs2/learning_pipeline.py реализует orchestration contract:
1. TrainingSource проверяет source identity, URI, SHA, license, attribution и допустимые purposes (training / fine_tuning).
2. EvaluationSource отдельно проверяет source identity, URI, SHA, license и purpose (evaluation / validation).
3. Training/evaluation source IDs и content SHA-256 обязаны быть раздельными; любое пересечение запрещает candidate run.
4. Registered trainer callback создаёт artifact + hash + training report.
5. Registered evaluator callback проверяет candidate и возвращает metrics + gate evidence.
6. Quality score ниже configured minimum принудительно опускает held_out_quality gate.
7. Candidate добавляется в AgentCatalog только после того, как trainer/evaluator result полностью сформирован и провалидирован.
8. Публикация — отдельная ручная операция publish_candidate(), доступная только validated candidate.

Для HEL-LM-Zero есть отдельные trusted trainer/evaluator callbacks в hel/learning_hel_lm_zero.py; trainer запускает существующий локальный trainer subprocess-ом с ограниченными путями/аргументами, evaluator сравнивает candidate с parent на независимых held-out streams и проверяет источники/manifest overlap. Однако эти callbacks и held-out artifacts должны быть реально зарегистрированы/подготовлены приложением. В исходном implementation-status зафиксировано, что обучение/evaluation и создание candidate в GitHub pass не запускались.

### 3.17. Что добавлено в этой ветке — ключевые этапы по истории

Ниже — опорные коммиты в хронологической логике работ, не полный список 527 коммитов:

| Подсистема/этап | Что внесено | Коммит |
|---|---|---|
| Типизированный Family Graph | Data refs, compute nodes, typed edges, отдельная валидация DAG | [d3ea86ee](https://github.com/YearOR365/RFS2_Prototype/commit/d3ea86ee) |
| Baseline MoE | Deterministic budget-aware capability router | [dd14b961](https://github.com/YearOR365/RFS2_Prototype/commit/dd14b961) |
| Lazy archive providers | RFS2/RFSRF data views and provider bundle | [a0765d5e](https://github.com/YearOR365/RFS2_Prototype/commit/a0765d5e) |
| HEL memory/learning | Reference-only memory + provenance-gated LearningPipeline | [3d74b029](https://github.com/YearOR365/RFS2_Prototype/commit/3d74b029), [4989fae4](https://github.com/YearOR365/RFS2_Prototype/commit/4989fae4) |
| Model contract | ModelContract and graph tensor/model adapter | [8a494c75](https://github.com/YearOR365/RFS2_Prototype/commit/8a494c75) |
| KV cache | Compatibility-aware snapshot/catalog and renewable leases | [593bd373](https://github.com/YearOR365/RFS2_Prototype/commit/593bd373) |
| Serving | End-to-end serving facade with pinned graph generations | [690e88a2](https://github.com/YearOR365/RFS2_Prototype/commit/690e88a2) |
| Graph revisions | Immutable FamilyGraphCatalog and publication/rollback lifecycle | [b61650fa](https://github.com/YearOR365/RFS2_Prototype/commit/b61650fa) |
| Atomic runtime checkpoint | Global HELRuntime catalog commit boundary and restore | [b5eff64c](https://github.com/YearOR365/RFS2_Prototype/commit/b5eff64c) |
| Local model backend | Verified local-only Transformers causal-LM/tokenizer adapter | [4b1fd100](https://github.com/YearOR365/RFS2_Prototype/commit/4b1fd100) |
| Streaming compute | Bounded streaming linear W @ x over lazy tensor views | [67233c52](https://github.com/YearOR365/RFS2_Prototype/commit/67233c52) |
| Parallel DAG | Bounded parallel DAG branch execution | [28430169](https://github.com/YearOR365/RFS2_Prototype/commit/28430169) |
| HEL-LM-Zero | Native model backend and initial cognitive starter sources | [40646827](https://github.com/YearOR365/RFS2_Prototype/commit/40646827), [b614b798](https://github.com/YearOR365/RFS2_Prototype/commit/b614b798) |

### 3.18. Что было удалено, заменено или намеренно не реализовано

**[REMOVED/REPLACED — verified boundary]:**
- В этой ветке нет подтверждения, что стандартные .rfs2 или .rfsrec были заменены на .rfsrf; наоборот, код прямо сохраняет старые форматы. RFSRF и Family XOR добавлены как дополнительные варианты storage.
- HEL Fractal 0.1 не была переписана в Transformer. HEL-LM-Zero добавлена как самостоятельная модельная линия; FractalComposer и FractalGraphFlow остаются спецификой Fractal-ветки.
- Arbitrary code execution/import из graph metadata не является допустимой моделью исполнения: callback ids разрешаются только через explicit registry. Это ключевое security ограничение новой архитектуры.
- Начальные текстовые/local backend пути не дают автоматически image/audio/video encoders; adapters должны быть зарегистрированы явно.

**[NOT IMPLEMENTED / NOT VERIFIED]:**
- Learned MoE gating — нет, router deterministic and configured.
- Distributed/multi-host graph catalog, agent catalog, checkpoint coordinator, lease store и fencing — нет, state/leases in-process.
- Реальное аппаратное измерение RAM/VRAM — нет; estimates и reservations.
- Полноценные modality encoders/decoders — нет, только registry contracts и Text UTF-8 built-in.
- Полное физическое KV-cache tensor layout/write/read/accounting — остаётся backend integration.
- Реальный deployment-specific trainer/evaluator для произвольных специалистов не реализован как единая универсальная train algorithm; LearningPipeline вызывает registered callbacks. HEL-LM-Zero callback существует отдельно.
- В implementation status ветки сказано: тесты не добавлялись и не запускались, а deployment persistence/restart acceptance на целевой машине не выполнялся. Следовательно, нельзя записывать production PASS или заявлять, что все механизмы уже operationally proven.

### 3.19. Исходники и документы, проверенные для этой записи

- [Ветка RFS2 Family Compute Graph](https://github.com/YearOR365/RFS2_Prototype/tree/feature/rfs2-family-compute-graph-2026-12-26)
- [RFS2 Family Computation Graph architecture](https://github.com/YearOR365/RFS2_Prototype/blob/feature/rfs2-family-compute-graph-2026-12-26/docs/architecture/RFS2_FAMILY_COMPUTATION_GRAPH_RU.md)
- [RFS2/HEL implementation status](https://github.com/YearOR365/RFS2_Prototype/blob/feature/rfs2-family-compute-graph-2026-12-26/docs/architecture/RFS2_FAMILY_COMPUTATION_GRAPH_IMPLEMENTATION_STATUS_RU.md)
- [RFS2 archive format/writer/reader](https://github.com/YearOR365/RFS2_Prototype/tree/feature/rfs2-family-compute-graph-2026-12-26/rfs2)
- [Recursive Family format and runtime](https://github.com/YearOR365/RFS2_Prototype/blob/feature/rfs2-family-compute-graph-2026-12-26/rfs2/recursive_family.py)
- [Family Graph schema](https://github.com/YearOR365/RFS2_Prototype/blob/feature/rfs2-family-compute-graph-2026-12-26/rfs2/family_graph.py)
- [Compute runtime](https://github.com/YearOR365/RFS2_Prototype/blob/feature/rfs2-family-compute-graph-2026-12-26/rfs2/compute_runtime.py)
- [Lazy providers](https://github.com/YearOR365/RFS2_Prototype/blob/feature/rfs2-family-compute-graph-2026-12-26/rfs2/family_providers.py)
- [HELRuntime](https://github.com/YearOR365/RFS2_Prototype/blob/feature/rfs2-family-compute-graph-2026-12-26/hel/runtime.py)
- [HELController](https://github.com/YearOR365/RFS2_Prototype/blob/feature/rfs2-family-compute-graph-2026-12-26/hel/controller.py)
- [LearningPipeline](https://github.com/YearOR365/RFS2_Prototype/blob/feature/rfs2-family-compute-graph-2026-12-26/rfs2/learning_pipeline.py)
- [HEL-LM-Zero model](https://github.com/YearOR365/RFS2_Prototype/blob/feature/rfs2-family-compute-graph-2026-12-26/experiments/HEL_LM_ZERO_01_MODEL.py)
- [HEL-LM-Zero design](https://github.com/YearOR365/RFS2_Prototype/blob/feature/rfs2-family-compute-graph-2026-12-26/docs/architecture/HEL_LM_ZERO_DESIGN_RU.md)

---

## 4. Следующая ветка аудита

Следующей будет feature/hel-fractal-rfs2-native-200m-2026-12-27 — её нужно рассматривать отдельно от первой 0.1 ветки: выяснить, как меняется архитектура Fractal, что означает 200M в её реальном config/code, как устроена совместимость/хранение весов в RFS2 и какие старые механизмы остаются/перестают использоваться. После её разбора раздел 4 будет записан в main до начала следующей ветки.


## 4. Ветка 3 — HEL Fractal 0.2: RFS2-native 200M, shared-kernel refactor

**Ветка:** [feature/hel-fractal-rfs2-native-200m-2026-12-27](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-rfs2-native-200m-2026-12-27)  
**Вершина:** [e7baf00a8811](https://github.com/YearOR365/RFS2_Prototype/commit/e7baf00a88111e899ecf1add89d1481098dc8822ad7ffbb66046d05fb870cf89), 2026-12-27 18:46:54 UTC.  
**Проверенные исходники:** HEL_FRACTAL_02_200M_MODEL.py, TRAIN.py, GENERATE.py, BUILD_DATA.py, GTX1650.json, PowerShell launcher, архитектурный документ и ключевые refactor/performance commits.  
**Статус по документации самой ветки:** код модели, trainer, generator и launcher подготовлены; обучение HEL Fractal 0.2 на целевой GTX1650 не запускалось. Реальный speed/VRAM/quality результат этой ветки не опубликован.

### 4.1. Краткая суть версии и отличие от HEL Fractal 0.1

HEL Fractal 0.2 сохраняет tokenizer-free рекурсивную byte-level идею, но радикально меняет распределение параметров.

- HEL Fractal 0.1 из раздела 2 использовала общую композиционную основу, масштабные поправки и локальные остатки для внутренних узлов дерева.
- Первый 200M draft Fractal 0.2 перешёл к общим bit-source matrices и общему рекурсивному composer, но оставил обучаемые low-rank поправки для адресов контекста и рекурсивных уровней.
- Финальный refactor этой ветки убрал адресные low-rank factors и scale-specific low-rank operator factors. Параметры сосредоточены в восьми глобальных source matrices и четырёх глобальных relation kernels; по уровням остаются только небольшие bias-векторы.

Это не просто увеличение ширины предыдущей модели. Это смена inductive bias: одинаковый byte при одинаковых весах получает один и тот же прототип независимо от позиции; роль позиции определяется путём byte в упорядоченном контекстном дереве, а не отдельными обучаемыми параметрами позиции.

### 4.2. Две архитектурные итерации внутри самой Fractal 0.2 — важно не путать

**Итерация A — первоначальный адресно-факторизованный 200M draft.** В первом model commit a4535f17 модель имела:
- context_bytes=256, width=768;
- domain_rank=120, operator_rank=32;
- 257 адресов источника: 256 контекстных позиций и отдельный адрес target byte;
- общие bit_base_domains [8,768,768] и bit_shared_right [8,768,120];
- адресные low-rank left factors leaf_domain_left [257,8,768,120];
- общие base composer kernels [4,768,768] плюс low-rank level_left/level_right для каждой пары recursive level/relation;
- 11 уровней контекстно-байтового дерева, отдельные level bias и readout.

**[CODE-derived calculation]** По числу элементов этих Parameter tensors первоначальная конфигурация содержала 199,507,201 обучаемый параметр. Основной параметрический объём приходился на leaf_domain_left: 189,480,960 элементов. Это было не независимое dense-ядро на каждую позицию, а low-rank адресная поправка к общему source domain. Первоначальный FractalGraphFlow учитывал address regularization и coupling соседних контекстных позиций, а также coupling low-rank operator corrections соседних recursive levels.

**Итерация B — финальная shared-kernel архитектура ветки.** Коммиты d41c1497 и 89bfaf66 изменили модель и trainer:
- width вырос с 768 до 4080;
- domain_rank/operator_rank и address count исчезли из конфигурации;
- полностью удалён leaf_domain_left — тензор поправок для каждой позиции/bit-lane;
- удалён bit_shared_right — дополнительный shared factor для адресно-зависимой факторизации;
- удалены composer.level_left и composer.level_right — low-rank corrections на каждом уровне/отношении;
- вместо них оставлены глобальные source matrices, глобальные composer kernels и компактный level_bias;
- из FractalGraphFlow удалён position-coupling механизм; остались matrix L2, level-bias L2 и smoothing соседних recursive level biases.

Эта финальная версия конфигурируется шириной 4080 и имеет 200,013,841 параметр. То есть название 200M стало практически точным по текущей архитектуре.

**Эволюционная разница:** первая итерация допускала обучаемую позиционную специализацию через low-rank address residuals; финальная итерация её сознательно убрала в пользу максимального повторного использования общего параметрического закона. Эти две реализации нельзя описывать как одну и ту же фактическую раскладку параметров.

### 4.3. Финальная параметрическая архитектура

**[CODE]** Реализация — experiments/HEL_FRACTAL_02_200M_MODEL.py, модель HELFractalModel, композиционный модуль FractalComposer.

Вход — один UTF-8 byte, который разворачивается в восемь упорядоченных двоичных bit-lanes, от least-significant bit к старшим. Есть два обучаемых атома на каждый bit-lane — атомы для значений 0 и 1. Для каждого lane обучается одна общая матрица A_b; шестнадцать бинарных source-state получаются из восьми матриц и шестнадцати атомов:

d[b,v] = A[b] × e[b,v].

Параметрические банки финальной конфигурации W=4080:

| Компонент | Tensor shape | Количество |
|---|---:|---:|
| Восемь общих bit source matrices | [8, 4080, 4080] | 133,171,200 |
| Четыре общих relation kernels | [4, 4080, 4080] | 66,585,600 |
| Двоичные атомы | [8, 2, 4080] | 65,280 |
| Level/relation bias | [11, 4, 4080] | 179,520 |
| Query gain, query shift, query bias, logit scale | 3 × [4080] + scalar | 12,241 |
| **Итого** | | **200,013,841** |

Формула из структуры кода:

N(W) = 8W² + 4W² + 16W + 44W + 3W + 1 = 12W² + 63W + 1.

При W=4080 получается 200,013,841.

Здесь важно различать **8 обучаемых source matrices** и **16 source-state**: матриц восемь, так как одна на lane; двоичных состояний шестнадцать, так как на каждом lane есть atom 0 и atom 1.

### 4.4. Рекурсивное объединение: точная операция

Один FractalComposer применяется ко всем bit-tree и context-tree узлам. Для каждой пары left/right строятся четыре упорядоченные relation:
1. roll(left, +1);
2. roll(right, +3);
3. roll(left × right, +5);
4. roll(left + right, +7).

Каждая relation пропускается через свою общую обучаемую матрицу W_r, добавляется bias соответствующего recursive level и relation, затем применяется tanh:

parent = tanh(sum_r(linear(relation_r, W_r, bias[level,r]))).

Все четыре W_r используются на всех узлах. Bias зависит от уровня и relation, но один и тот же bias разделяется всеми узлами этого уровня. Никаких matrix factors на отдельную позицию или внутренний узел нет.

**Два вложенных дерева:**
- byte tree: 8 bit leaves → 4 пары → 2 узла → 1 byte root; 3 уровня;
- context tree: 256 byte leaves → 128 → 64 → 32 → 16 → 8 → 4 → 2 → 1; 8 уровней;
- всего 11 уровней, один и тот же FractalComposer обслуживает оба дерева.

### 4.5. Как строятся 256 byte prototypes и как используется позиция

В финальном коде есть важная оптимизация последнего commit 179a7f40 — повторные поддеревья byte prototypes вычисляются один раз:
- сначала вычисляются 16 binary source states;
- четыре варианта для каждой из четырёх соседних пар bit-lanes дают 16 двухбитовых поддеревьев;
- затем строятся по 16 вариантов левой и правой четырёхбитовых половины;
- 256 byte roots строятся из этих четырёхбитовых вариантов.

Итого 304 внутренних composition outputs для генерации всех 256 byte prototypes, при этом повторяющиеся двух- и четырёхбитовые комбинации не просчитываются отдельно для каждого byte.

Входные байты context затем кодируются простым индексированием prototypes[byte_id]. Следовательно, в финальной версии byte prototype разделяется между всеми позициями. Position-specific embedding или matrix нет; позиционное различие возникает из порядка и уровня узла в сбалансированном context tree.

Readout:
- query = tanh(node_state * query_gain + roll(node_state,7) * query_shift + query_bias);
- logits — similarity/matrix product query против всех 256 byte prototypes;
- logit scale ограничен диапазоном 0.5…32 и делится на sqrt(width).

### 4.6. Обучающая цель

**[CODE]** Training objective — multi-scale next-byte prediction. На вход подаётся окно из 256 context bytes плюс следующий byte (257 bytes total). На каждом recursive level считается cross-entropy по 256 возможным значениям следующего byte для span:
1, 2, 4, 8, 16, 32, 64, 128, 256 bytes.

Потери всех девяти масштабов усредняются с одинаковым весом. То есть у модели есть локальная задача предсказать следующий byte из ближайшего контекста и более крупные задачи continuation из рекурсивно собранных контекстных узлов. Это не word-level objective, не BPE next-token loss и не instruction response objective.

### 4.7. FractalGraphFlow — как реально изменяются веса

Здесь нет Adam, AdamW, optimizer moments или variance buffers. FractalGraphFlow напрямую меняет параметры после backward:

- общий grad norm сначала ограничивается max_grad_norm=1.0;
- для bit_base_domains и composer.base_kernels добавляется matrix L2;
- для composer.level_bias добавляется level-bias L2 и Laplacian-like coupling соседних recursive levels;
- используются разные множители LR: source matrix 0.25, composer kernels 0.25, level bias 0.5, обычные readout-параметры 1.0, logit_scale 0.1;
- после шага logit_scale ограничивается log(0.5)…log(32).

В текущем config: base LR 0.003, matrix_l2 0.00001, level_bias_l2 0.0001, scale_coupling 0.0002. Learning rate проходит 500-step warmup, затем уменьшается по формуле base_lr × (0.20 + 0.80 × sqrt(1-progress)); на конце schedule остаётся 20% initial LR, а не ноль.

**Сравнение с первоначальным draft:** ранний FractalGraphFlow также был optimizer-free, но отдельно regularized/coupled address-specific leaf residuals и low-rank per-level operators. После shared refactor эти параметры и соответствующая регуляризация удалены; регуляризация сместилась на общие source matrices, kernels и small level biases.

### 4.8. Данные и выборка — что означает один training step

**[CODE]** Используется существующий tokenizer-free формат HEL-FRACTAL-BYTE-DATA-v1:
- train и validation raw UTF-8 byte streams для RU/EN/ZH;
- builder делит документы по языку детерминированным seed-based document-level split;
- metadata хранит исходный относительный путь, SHA-256 исходных документов, размер, число документов, SHA-256 byte stream и размер потока;
- trainer проверяет SHA-256 каждого byte stream и metadata-файла, не принимает symlinks и path traversal;
- по умолчанию data directory повторно использует experiments/hel_fractal_01/data. Модель Fractal 0.2 не загружает веса Fractal 0.1; повторно использует только подготовленные byte data.

Training sampling:
- batch size 1;
- на каждом optimizer-free step случайно выбирается окно длиной 257 byte;
- языки циклически чередуются RU → EN → ZH, по одному языку на step;
- окна сэмплируются случайно с replacement; это не полный проход всех train windows и не гарантия покрытия всего corpus за заданное число шагов;
- GPU data residency выключена конфигом gpu_data_limit_mb=0; streams открываются через torch.from_file и остаются memory-mapped на CPU, window копируется на target device.

Validation:
- каждые 1000 шагов;
- по умолчанию два случайных окна на каждый язык;
- метрика — среднее трёх языковых validation losses, языки имеют равный вес;
- это sampled validation, а не полный перебор validation streams и не независимый третий held-out/test split.

Поэтому best.rfs2 означает лучший результат **среди checkpoint save points**, не обязательно лучшее значение среди всех промежуточных validation измерений. Полноценный независимый тест качества в этой ветке не предусмотрен.

### 4.9. Профиль GTX 1650 и реальная стоимость

Текущая конфигурация:
- W=4080, context 256, batch 1, FP32;
- 50,000 steps;
- base learning rate 0.003;
- eval interval 1000, eval_batches=2;
- save interval 5000;
- GPU-resident dataset off;
- без AMP и без AdamW.

Память:
- 200,013,841 × 4 bytes = 800,055,364 bytes, примерно 763 MiB сырых параметров;
- gradients по объёму примерно ещё столько же; weights + gradients — минимум около 1.49 GiB до activations, autograd intermediates, temporary tensors и CUDA context;
- один raw parameter payload checkpoint около 800 MB decimal, без учёта metadata/chunk overhead.

**[CODE-derived compute estimate, not benchmark]:** один context tree имеет 255 внутренних merge nodes; byte prototype construction в финальном shared-subtree path выполняет ещё 304 merge nodes. Всего 559 FractalComposer nodes на один sample. Каждый node запускает 4 dense W×W linear projections. При W=4080 это около 74.4 GFLOPs прямого прохода только на четыре relation-kernel матричных умножения (считая multiply-add за 2 FLOPs), без backward, source transforms, readout, elementwise ops и framework overhead. Это статический подсчёт операций по графу кода, не измеренная скорость. Он показывает важный компромисс: общие веса сильно экономят число параметров и память параметров, но не делают вычисление автоматически дешёвым — общие крупные матрицы переиспользуются многократно.

**[NOT VERIFIED]** Ветка не содержит результата реального peak VRAM или step timing на GTX1650. Расчёт 763 MiB weights и профиля 4 GB не является гарантией, что полная training iteration поместится в 4 GB.

### 4.10. RFS2 checkpoint: что именно сохранено и чего нет

**[CODE]** Checkpoint создаётся стандартным RFS2Writer, не RFSRF:
- metadata model_format=HEL-FRACTAL-MODEL, model_version=0.2.0, model_config, parameter_count, parameter_report, representation_graph, training_state;
- каждый state_dict tensor записывается отдельным логическим tensor param.<name>, dtype F32, raw codec, row_major, потоковыми блоками по 8 MiB;
- max_chunk_bytes=8 MiB и deflate_level=0, то есть эта версия не пытается сжимать сами weight payloads;
- сохраняются CPU RNG state и CUDA RNG state (если CUDA используется);
- optimizer moments отсутствуют, потому что FractalGraphFlow не создаёт Adam/AdamW states;
- сохраняются step, best validation loss, bytes_seen, training config, flow config, dataset metadata SHA и split hashes.

Это обычные RFS2 tensor leaves + model metadata. Название “RFS2-native” означает, что параметры и состояние обучения пишутся/читаются стандартным RFS2 API; оно не означает, что веса уже записаны как recursive RFSRF graph или что RFS2 сам исполняет сжатые веса.

### 4.11. RFS2-FRACTAL-COMPUTE-GRAPH — typed manifest фиксированного Python executor

**[CODE]** Финальная модель строит representation_graph формата RFS2-FRACTAL-COMPUTE-GRAPH, schema_version=3. Он описывает:
- 16 бинарных source-domain references, адресуемых bit_lane и bit_value;
- source tensor identities через object_id/version_id/tensor/region_template/dtype/layout/digest_ref;
- четыре общих relation kernels;
- level_bias residuals;
- byte tree, context tree, derived 256 target prototypes, similarity readout;
- catalog всех parameter tensors, их shapes/dtype/layout и RFS2 descriptor digest refs;
- execution constraints: no Transformer/attention/BPE/AdamW, no per-node/per-position matrices.

**Граница исполнения особенно важна:**
- это фиксированная схема исполнителя HELFractalModel, записанная в metadata;
- обычный RFS2Reader проверяет архив и читает tensors, но не интерпретирует representation graph как общий исполняемый RFS2 Family Compute Graph;
- load_fractal_rfs2 создаёт Python HELFractalModel, проверяет что metadata graph в точности равен manifest, который строит текущий класс, проверяет model_version/schema/parameter_count и каждый tensor descriptor dtype/shape, после чего читает параметры по одному непосредственно в соответствующие CPU parameter tensors и только затем перемещает модель на target device;
- в этой ветке нет универсального .rfsrf DOMAIN_REF resolver, не требуется .rfsrf, нет generic interpreter произвольного Fractal Graph и не доказано исполнение произвольных compressed RFS2 leaves напрямую на GPU.

То есть архитектурный manifest описывает data identity и математическую схему, но исполнение делает фиксированный Python/PyTorch class.

### 4.12. Resume, best и механизм восстановления

Resume:
- загрузчик проверяет полный RFS2 integrity, model_format/version, config, graph schema, полный graph equality и parameter_count;
- каждый параметр проверяется по имени, dtype F32 и точной shape;
- память при загрузке ограничивается тем, что параметры читаются по одному, raw bytes конвертируются в tensor и копируются в созданный model parameter; весь state_dict не собирается во второй full-size dictionary;
- после восстановления проверяется совпадение config и dataset metadata SHA; затем восстанавливаются step, best validation loss, bytes_seen, CPU/CUDA RNG state.

Save/best:
- latest.rfs2 сохраняется на каждом save interval и на последнем шаге;
- best.rfs2 записывается, только когда validation mean на save step лучше прежнего best;
- в ранней версии был вариант сохранять full 200M checkpoint на каждом improvement, но commit 8a34df09 ограничил запись интервалами, потому что full FP32 state около 800 MB;
- во время обычного training process при validation regression веса автоматически не перезаписываются снимком best. Хороший best checkpoint остаётся отдельным файлом; продолжение из него возможно через --resume с путём best.rfs2.

**Compatibility note:** первые draft checkpoints использовали representation graph schema_version=2 и адресно-факторизованную архитектуру; финальный loader требует schema_version=3 и exact equality с финальным shared-kernel manifest. При этом model_version оставлен 0.2.0. Следовательно, ранний schema-v2 checkpoint не будет принят текущим loader, несмотря на ту же строку model_version. Ветки не добавили мигратор schema-v2 → schema-v3.

### 4.13. Генерация

Генератор:
- принимает prompt или prompt-file, переводит prompt в UTF-8 bytes;
- использует последние 256 bytes; короткий prompt слева дополняет пробелами;
- на каждом шаге строит logits 256 кандидатов, делает greedy либо sampling с temperature/top-k;
- генерирует ровно max-new-bytes, потому что специальных EOS/stop-token в raw byte model нет;
- сохраняет исходные bytes и/или UTF-8 text; decode использует errors=replace, поэтому невалидная последовательность UTF-8 может отображаться replacement characters.

Это byte continuation model, не instruction-following dialog model. В коде нет chat template, EOS training objective, stop sequences или специального механизма удержания корректных UTF-8 boundaries при sampling.

### 4.14. История изменений: что добавлено, что заменено

| Коммит | Изменение |
|---|---|
| [a4535f17](https://github.com/YearOR365/RFS2_Prototype/commit/a4535f17) | Первый RFS2-native HEL Fractal 0.2 executor: общий source basis, address-specific low-rank domain factors и scale-specific low-rank composer factors |
| [6381ab47](https://github.com/YearOR365/RFS2_Prototype/commit/6381ab47) | Добавлен optimizer-free FractalGraphFlow trainer и sampled multilingual validation |
| [d4cb4750](https://github.com/YearOR365/RFS2_Prototype/commit/d4cb4750) | Добавлен GTX1650 configuration profile |
| [33dea6fe](https://github.com/YearOR365/RFS2_Prototype/commit/33dea6fe) | Добавлен document-level UTF-8 byte data builder |
| [f4fa8eff](https://github.com/YearOR365/RFS2_Prototype/commit/f4fa8eff) | Добавлен byte generation entrypoint |
| [476682cb](https://github.com/YearOR365/RFS2_Prototype/commit/476682cb) | Добавлен PowerShell GTX1650 launcher |
| [9a324d65](https://github.com/YearOR365/RFS2_Prototype/commit/9a324d65) | Source domains привязаны к typed RFS2 tensor identities |
| [4c578705](https://github.com/YearOR365/RFS2_Prototype/commit/4c578705) | Typed refs распространены на binary source transforms и low-rank residual factors |
| [7c10f4dd](https://github.com/YearOR365/RFS2_Prototype/commit/7c10f4dd) | Устранена повторная одновременная аллокация новой 200M модели и восстановленной модели при resume |
| [8a34df09](https://github.com/YearOR365/RFS2_Prototype/commit/8a34df09) | Checkpoint writes ограничены save intervals, чтобы не записывать ~800 MB на каждом validation improvement |
| [d41c1497](https://github.com/YearOR365/RFS2_Prototype/commit/d41c1497) | Ключевой refactor: удалены адресные и scale low-rank factors, оставлены глобальные shared source domains/operators, width вырос до 4080 |
| [89bfaf66](https://github.com/YearOR365/RFS2_Prototype/commit/89bfaf66) | Trainer и regularization переработаны под shared-kernel bank; position-specific regularization удалена |
| [e8f12c1c](https://github.com/YearOR365/RFS2_Prototype/commit/e8f12c1c) | GTX1650 config переведён на width 4080 и настройки matrix/level bias regularization |
| [033c2ade](https://github.com/YearOR365/RFS2_Prototype/commit/033c2ade) | Документирована глобально shared архитектура 200M |
| [0c834dc0](https://github.com/YearOR365/RFS2_Prototype/commit/0c834dc0) | Loader стал читать большие RFS2 parameter tensors по одному, а не создавать полный второй state dict |
| [6073f131](https://github.com/YearOR365/RFS2_Prototype/commit/6073f131) | PowerShell launcher получил resume checkpoint аргумент |
| [179a7f40](https://github.com/YearOR365/RFS2_Prototype/commit/179a7f40) | Byte prototypes оптимизированы через повторное использование общих двухбитовых и четырёхбитовых поддеревьев |
| [e7baf00a](https://github.com/YearOR365/RFS2_Prototype/commit/e7baf00a) | Зафиксирована документация повторного использования byte subtrees |

### 4.15. Что удалено/заменено и чего эта ветка не доказывает

**[REMOVED/REPLACED внутри истории Fractal 0.2]:**
- leaf_domain_left — адресные low-rank residuals для каждого context position и bit-lane — удалены;
- bit_shared_right — фактор адресного low-rank преобразования — удалён;
- composer.level_left и composer.level_right — low-rank поправки каждого уровня/отношения — удалены;
- position coupling и address residual L2 из FractalGraphFlow удалены;
- вместо этого увеличен width, оставлены 8 shared source matrices + 4 shared composer kernels и level bias;
- отдельный learned 256-byte embedding table, BPE, Transformer, attention и AdamW отсутствуют в обеих итерациях этой ветки.

**[NOT IMPLEMENTED / NOT VERIFIED]:**
- обучение 50k steps на GTX1650 не подтверждено; нет измеренного peak VRAM, step/sec или throughput;
- validation не является полной и не является независимым third-party held-out;
- реальное качество генерации RU/EN/ZH не подтверждено логами этого branch;
- нет автоматического отката in-memory weights после sampled validation regression; есть отдельные latest/best RFS2 files;
- .rfsrf execution, generic RFS2 graph interpreter и native CUDA kernels для Fractal 0.2 не реализованы этой веткой;
- наличие RFS2 Family Compute Graph, W16 GPU runtimes и отдельного INT4 CUDA экспериментального каталога в общем дереве репозитория не означает, что HEL Fractal 0.2 использует их в forward. В этой ветке её forward — обычная фиксированная PyTorch реализация HELFractalModel.

### 4.16. Проверенные источники

- [Ветка HEL Fractal RFS2-native 200M](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-rfs2-native-200m-2026-12-27)
- [HEL Fractal 0.2 architecture document](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-rfs2-native-200m-2026-12-27/docs/architecture/HEL_FRACTAL_02_RFS2_NATIVE_200M_RU.md)
- [HEL Fractal 0.2 model source](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-rfs2-native-200m-2026-12-27/experiments/HEL_FRACTAL_02_200M_MODEL.py)
- [HEL Fractal 0.2 trainer source](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-rfs2-native-200m-2026-12-27/experiments/HEL_FRACTAL_02_200M_TRAIN.py)
- [Byte data builder](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-rfs2-native-200m-2026-12-27/experiments/HEL_FRACTAL_02_200M_BUILD_DATA.py)
- [Byte generator](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-rfs2-native-200m-2026-12-27/experiments/HEL_FRACTAL_02_200M_GENERATE.py)
- [Initial address-factorized 200M model commit](https://github.com/YearOR365/RFS2_Prototype/commit/a4535f17)
- [Global source-domain refactor](https://github.com/YearOR365/RFS2_Prototype/commit/d41c1497)
- [Global shared-kernel trainer refactor](https://github.com/YearOR365/RFS2_Prototype/commit/89bfaf66)
- [Shared byte subtree optimization](https://github.com/YearOR365/RFS2_Prototype/commit/179a7f40)

---

## 5. Следующая ветка аудита

Следующей будет feature/hel-fractal-200m-2026-12-27. Её нужно сравнить с финальным shared-kernel Fractal 0.2 из раздела 4: проверить точные отличия model/config/trainer/loader, что было добавлено или удалено, а также не смешивать её с веткой feature/hel-fractal-rfs2-native-200m. После завершения анализа её история будет добавлена сюда в main.


## 5. Ветка 4 — HEL Fractal 0.2 Multi-Field 200M: адресные матричные residuals

**Ветка:** [feature/hel-fractal-200m-2026-12-27](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-200m-2026-12-27)  
**Вершина:** [99cb2a88d1e4](https://github.com/YearOR365/RFS2_Prototype/commit/99cb2a88d1e45b766d4b6f2f87f4c3b9a722b9635d8b08e91c0e1a1a88e16203), 2026-12-27 18:22:22 UTC.  
**Прямая родительская линия:** первый model commit этой ветки — da90f084 — имеет parent bc811c7204, то есть tip ветки HEL Fractal Learning Engine 0.1 из раздела 2. Это ответвление от 0.1, а не линейное продолжение ветки RFS2-native 200M из раздела 4. Первый commit той RFS2-native ветки имеет другой direct parent SHA (6263ab72...). Поэтому здесь нужно фиксировать два различных проекта HEL Fractal 0.2, а не одну последовательную архитектуру.
**Проверены:** model/trainer/generator/config, model manifest and RFS2 save/load functions, architecture overview, RFS2 gap review, commits этой ветки.
**Финальное решение самой ветки:** experimental draft only; в gap-review документе прямое указание **не запускать обучение из этой ветки**. Это проектный статус, а не предположение по имени ветки.

### 5.1. Суть: 30 параллельных полей на узлах бинарного дерева

Это отдельная multi-field конструкция:
- вход — 128 raw UTF-8 bytes;
- width каждого field state — 128;
- контекстное дерево — 7 уровней, всего 127 внутренних узлов;
- на каждом узле вычисляются все 30 фрактальных полей;
- каждое поле имеет три матричных relation terms: left, right, left×right;
- четыре обучаемые field-interference planes связывают поля на left child, right child, multiplicative interaction и composed output;
- маршрутизатора/выбора эксперта нет: все 30 полей вычисляются. Trainable field_weights участвуют только в weighted readout.

Эта идея не эквивалентна MoE. Параллельные поля не являются отдельными агентами и не выбираются роутером; их состояния одновременно взаимно влияют друг на друга через dense field-interference tensors.

### 5.2. Параметрическая конструкция

Модель: HELFractal200M, конфигурация жёстко зафиксирована в validate(): context_bytes=128, width=128, field_count=30. Это не свободный профиль, а конфигурация, под которую откалиброван parameter-count guard.

На уровне контекстного узла l,n эффективная матрица каждой field/relation строится так:

W(field,level,node,relation) =
    W_shared(field,relation)
  + W_scale(level,field,relation)
  + W_node(level,node,field,relation).

То есть базовая матрица общая, но затем к ней добавляются отдельная full-size матричная поправка для уровня и отдельная full-size матричная поправка для конкретного узла.

**Точные parameter groups по коду и gap-review:**

| Компонент | Shape / правило | Параметров |
|---|---:|---:|
| Общие context matrices | 30 fields × 3 relations × 128 × 128 | 1,474,560 |
| Scale-specific matrices | 7 levels × предыдущая матрица | 10,321,920 |
| Node-specific full matrices | 127 nodes × предыдущая матрица | 187,269,120 |
| Общий, level и node bias | 30 × 128 × (1+7+127) | 518,400 |
| 4 field-interference planes | 4 × 30 × 30 × 128 | 460,800 |
| Binary atoms, symbol composer и 7 bit-node residuals | по параметрам кода | 3,200 |
| Readout и scales | field readouts + symbol readout + weights | 11,935 |
| **Итого** | | **200,059,935** |

Проверка количества реализована двумя способами:
- фактическая сумма numel всех model parameters;
- формула expected_parameter_count() из tensor dimensions.

Trainer останавливается, если фактическое число не совпадает с 200,059,935 или с расчётным количеством.

**Главный вывод по структуре:** 187,269,120 node-specific matrix parameters составляют примерно **93.61% всей модели**. Один context node имеет 30×3×128×128 = 1,474,560 обучаемых матричных поправок. Это не компактный residual к общей доменной ссылке, а полноценный отдельный набор матриц на каждый узел.

В FP32:
- все веса занимают 800,239,740 bytes (~763 MiB);
- только node-specific матрицы занимают 749,076,480 bytes (~714 MiB);
- градиенты требуют приблизительно ещё объём весов;
- Adam/AdamW moment buffers не создаются.

### 5.3. Binary byte encoder и SymbolFractalComposer

**[CODE]** Два обучаемых binary atoms имеют форму [2,128], то есть общие состояния 0/1 для всех byte values.

Каждый byte переводится в 8 битовых листьев, порядок — least-significant bit first. Три уровня SymbolFractalComposer сворачивают 8 → 4 → 2 → 1. Внутри byte tree используются:
- общий base_rule [4,128];
- level_residual для трёх уровней;
- node residual vectors для 4, 2 и 1 внутренних byte-tree nodes.

Composer применяет:
- сдвинутое left state;
- сдвинутое right state;
- сдвинутое left×right;
- общий additive rule bias;
- level и bit-node residuals;
- tanh.

256 byte prototypes строятся тем же рекурсивным encoder из двух binary atoms; отдельной обучаемой таблицы 256 embeddings нет.

### 5.4. Context composition и field interference

Для каждого уровня и его N узлов child states сначала расширяются/представляются в виде 30 полей. Затем выполняются четыре этапа взаимодействия полей:
1. left child проходит через plane 0;
2. right child — через plane 1;
3. multiplicative left×right — через plane 2;
4. итог после композиции — через plane 3.

Каждая plane имеет форму [30,30,128] и использует dense field-to-field mixing. Это позволяет одному field state влиять на другое поле с отдельным весом по каждому каналу ширины.

Для каждого узла вычисляются три relation:
- left;
- right;
- left×right.

Затем складываются:
- три shared matrix projections;
- три level-adjusted matrix projections;
- три node-specific matrix projections;
- additive base bias;
- level bias;
- node bias.

После tanh результат повторно проходит field-interference plane 3.

**Отличие от RFS2-native 200M из раздела 4:**
- здесь 30 parallel fields, width 128 и context 128;
- три матричных отношения и 4 field-interference planes;
- для каждого из 127 context nodes хранятся полные node-specific матричные поправки;
- в разделе 4 — один общий fractal state width 4080, context 256, четыре глобальных relation kernels и нет per-node matrices; там position specialization убрали в пользу shared parameters.

### 5.5. Readout и обучение

На span 1 byte-level nodes предсказывают следующий byte через отдельный symbol readout. Для последующих уровней все 30 field states оцениваются относительно 256 derived prototypes:
- field-specific query_gain/query_shift/query_bias;
- scores каждого field;
- trainable field_weights объединяют field scores;
- общий logit_scale ограничивается диапазоном 0.5…32.

Training loss — среднее восьми continuation cross-entropy масштабов: span 1, 2, 4, 8, 16, 32, 64 и 128 bytes.

### 5.6. FractalGraphFlow200M

Стандартный optimizer не применяется. FractalGraphFlow200M напрямую меняет parameters после backward:
- каждый parameter tensor получает собственный RMS gradient clip: gradient norm делится на sqrt(numel); затем RMS ограничивается max_grad_rms=0.05;
- базовые context operators получают LR multiplier 0.25;
- scale residuals получают residual L2 и Laplacian coupling по соседним recursive levels;
- node operator residuals, node bias residuals и field_interference получают residual L2 и LR multiplier 0.25;
- symbol composer base_rule получает multiplier 0.25;
- остальные параметры обновляются с базовым LR;
- Adam/AdamW, momentum и variance/moment states отсутствуют.

GTX1650 config:
- batch 1, FP32, 20,000 steps;
- base LR 0.002, warmup 250 steps;
- learning-rate schedule: base × warmup × (0.25 + 0.75 × sqrt(1-progress));
- scale_coupling 0.0005, residual_l2 0.00001;
- evaluation каждые 2,000 шагов, 4 sampled batches на язык;
- latest checkpoint каждые 5,000 шагов;
- best checkpoint записывается при каждом улучшении sampled validation;
- GPU-resident data budget 128 MiB.

Data builder здесь не новый: trainer импортирует load_byte_streams и sample_windows из HEL_FRACTAL_01_TRAIN.py и использует тот же HEL-FRACTAL-BYTE-DATA-v1 dataset (RU/EN/ZH). Окна выбираются случайно с replacement, языки циклически чередуются RU → EN → ZH. Validation также sampled, не полный held-out scan.

### 5.7. RFS2: что реально хранится

**[CODE]** Checkpoint создаётся стандартным RFS2Writer:
- model_format = HEL-FRACTAL-200M-MODEL;
- model_version = 0.2.0;
- model_config, parameter_count, representation_graph, training_state;
- все trainable parameters как отдельные F32 tensor payloads;
- CPU и optional CUDA RNG states;
- codec deflate, deflate_level=1, max_chunk_bytes=1 MiB;
- node-specific operator tensors дополнительно разбиваются на отдельные tensor leaves для каждого node index каждого уровня.

Loader проверяет archive integrity, model format, конфиг, exact equality representation_graph, parameter_count, наличие каждого tensor, dtype и shape; node-level matrix leaves читаются по одному. Восстанавливаются RNG states, затем модель переносится на target device.

**Однако это не полноценная RFS2-native fractal-weight representation.** Сам architecture document в branch и отдельный HEL_FRACTAL_02_200M_RFS2_GAP_REVIEW_RU.md прямо перечисляют незакрытые пробелы.

Graph metadata содержит JSON representation_graph и записи с op=DOMAIN_REF, но:
- нет .rfsrf recursive family graph для параметрических domains;
- нет typed source identity с object/version/tensor/region/dtype/layout/digest;
- нет исполняемого TRANSFORM contract;
- нет точной/controlled-loss residual semantics;
- нет dependency-validated region resolver/decoder;
- нет native operator, исполняющего компактные DOMAIN_REF/residuals напрямую;
- нет binding из typed tensor_ref в generic RFS2 Family/Compute Graph registered model_executor.

Следовательно, DOMAIN_REF в manifest на этой ветке — описательная ссылка/метка, а не доказанная runtime dependency, которая разрешается и выполняется RFS2. Стандартный .rfs2 writer/reader сохраняет и читает tensor payloads; Python HELFractal200M выполняет модельные операции. Называть эту ветку завершённой RFS2-native fractal compute реализацией нельзя.

### 5.8. Почему ветка была остановлена до обучения

Файл HEL_FRACTAL_02_200M_RFS2_GAP_REVIEW_RU.md содержит явный статус: **experimental draft only; do not start training from this branch**.

Аргументация review:
1. Большая часть параметров не self-similar domain reference: 187,269,120 (93.61%) — самостоятельные full matrix corrections, адресованные конкретным узлам.
2. Фиксированное число 30 fields — выбранная константа прототипа, не выведенная из RFS2 structural law и не подтверждённая measurement.
3. Описание graph-shaped parameter lists не эквивалентно фактической RFS2 recursive data graph.
4. Стандартный .rfs2 metadata не исполняет nested model graph.
5. Нужна ясная граница между HEL execution graph, RFS2 data graph, archive representation (.rfs2/.rfsrf) и runtime/backend.

Review рекомендует следующий порядок до нового 200M training:
- закончить source-to-design map RFS2 Archive/.rfsrf/.rfsrec/Family Compute Graph;
- описать точный HEL recursive compute node и parameter-domain schema;
- определить DOMAIN_REF, TRANSFORM и residual contracts с устойчивой object/version/tensor/region identity и DAG constraints;
- посчитать уникальные trainable domains, memory и compute;
- только затем реализовать новую 200M model и matching loader/runtime.

В самом review указано, что в рамках статического аудита не запускались tests, training, imports или benchmarks. Это важно: code path существует, но quality/performance не измерены, и итоговая рекомендация ветки — не использовать её для training.

### 5.9. Сопоставление двух разных HEL Fractal 0.2 / 200M веток

| Свойство | Multi-Field 200M (эта ветка) | RFS2-native shared-kernel 200M (раздел 4) |
|---|---:|---:|
| Branch tip | 99cb2a88d1 | e7baf00a88 |
| Parent первой model feature | HEL Fractal 0.1 tip bc811c7204 | Другая parent line 6263ab7252 |
| Model metadata format | HEL-FRACTAL-200M-MODEL | HEL-FRACTAL-MODEL |
| Model version string | 0.2.0 | 0.2.0 |
| Parameters | 200,059,935 | 200,013,841 |
| Context | 128 bytes | 256 bytes |
| Width | 128 | 4080 |
| Parallel fields | 30 | 1 state stream |
| Context operator | 3 matrix terms/field + four field interference planes | 4 global relation kernels |
| Node-specific full matrices | Да, 93.61% параметров | Нет |
| Level-specific parameters | Full matrix residual + bias | Small level/relation bias only |
| Position encoding | Узловые matrix/bias residuals | Путь в ordered context tree; position parameters отсутствуют |
| RFS2 tensors | Deflate, 1 MiB chunks, node matrices split per node | Raw F32, 8 MiB streamed chunks |
| RFS2 graph | Descriptive nested manifest without complete runtime resolver | Typed HEL-local manifest, but still fixed Python executor, not generic RFS2 graph interpreter |
| Branch status | **Отказ от training в gap review** | Training/benchmark not confirmed в документации ветки |

Обе ветки используют строку model_version=0.2.0, но имеют разные model_format, конфиги, parameter shapes, graph manifests и loaders. Их checkpoint files не взаимозаменяемы. Само совпадение номера 0.2.0 не означает единый совместимый release.

### 5.10. Что добавили и что в итоге не приняли

| Коммит | Изменение |
|---|---|
| [da90f084](https://github.com/YearOR365/RFS2_Prototype/commit/da90f084) | Добавлена 200M multi-field fractal model: 30 parallel fields, scale и node matrix residuals |
| [c244fa41](https://github.com/YearOR365/RFS2_Prototype/commit/c244fa41) | Добавлен direct FractalGraphFlow200M trainer |
| [1a11d10f](https://github.com/YearOR365/RFS2_Prototype/commit/1a11d10f) | Согласован parameter count в checkpoint metadata |
| [7578d27d](https://github.com/YearOR365/RFS2_Prototype/commit/7578d27d) | Встроен model parameter-count guard |
| [dc6ce5af](https://github.com/YearOR365/RFS2_Prototype/commit/dc6ce5af) | Добавлен 200M byte generator |
| [09f4b20c](https://github.com/YearOR365/RFS2_Prototype/commit/09f4b20c) | Описана multi-field архитектура |
| [3b32e81f](https://github.com/YearOR365/RFS2_Prototype/commit/3b32e81f) | Снижены временные memory allocations в graph updates |
| [49ea97f7](https://github.com/YearOR365/RFS2_Prototype/commit/49ea97f7) | Дополнены graph tensor references |
| [7d7f3f84](https://github.com/YearOR365/RFS2_Prototype/commit/7d7f3f84) | Добавлено parameter-normalized RMS gradient clipping |
| [28fdb9f7](https://github.com/YearOR365/RFS2_Prototype/commit/28fdb9f7) | Config переведён на RMS clipping |
| [39b7c7bd](https://github.com/YearOR365/RFS2_Prototype/commit/39b7c7bd) | Документирована нормализованная gradient flow схема |
| [99cb2a88](https://github.com/YearOR365/RFS2_Prototype/commit/99cb2a88) | Добавлен RFS2 gap review с рекомендацией не запускать обучение |

**Что не было принято:** не подтверждена идея, что граф node residual tensors автоматически является self-similar RFS2 domain architecture; полный набор 30×3×127 node matrices не был принят как целевой механизм эволюции HEL.

### 5.11. Связанные исходники и документы

- [Ветка Multi-Field 200M](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-200m-2026-12-27)
- [HEL Fractal 0.2 Multi-Field architecture](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-200m-2026-12-27/docs/architecture/HEL_FRACTAL_02_200M_RU.md)
- [RFS2 architectural gap review — do not train](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-200m-2026-12-27/docs/architecture/HEL_FRACTAL_02_200M_RFS2_GAP_REVIEW_RU.md)
- [Multi-Field model source](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-200m-2026-12-27/experiments/HEL_FRACTAL_02_200M_MODEL.py)
- [Multi-Field trainer](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-200m-2026-12-27/experiments/HEL_FRACTAL_02_200M_TRAIN.py)
- [Multi-Field generator](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-200m-2026-12-27/experiments/HEL_FRACTAL_02_200M_GENERATE.py)

---

## 6. Следующая ветка аудита

Следующей по архитектурной линии будет feature/hel-fractal-dynamic-growth-design-2026-12-27. Её нужно исследовать отдельно от уже рассмотренных статических 200M вариантов: что именно означает динамический рост/изменение топологии, как устроены candidate/rollback, как он связан с RFS2 representations и какие механизмы действительно дошли до исполняемого кода. Раздел будет записан в main до перехода к следующей ветке.

 
## 6. Ветка 5 — HEL Fractal Dynamic Growth 0.1: variable semantic/context graph (CPU + SQLite)

**Ветка:** [feature/hel-fractal-dynamic-growth-design-2026-12-27](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-dynamic-growth-design-2026-12-27)  
**Tip:** [2e3b6941879b](https://github.com/YearOR365/RFS2_Prototype/commit/2e3b6941879b477257671e9164c7a92ccf4149449aa482a642cb02ead9bff30a), 2026-12-27 20:08:41 UTC.  
**Прямая база:** HEL Fractal Learning Engine 0.1 tip bc811c720456... Сравнение базы с tip показывает ровно **25 новых коммитов**, без commits позади базы; в дереве compare все девять файлов этой линии добавлены, удалений/изменений старых файлов Fractal 0.1 нет.  
**Итог:** это отдельная параллельная экспериментальная линия, добавленная рядом с Fractal byte model, а не замена её архитектуры. Она повторно использует подготовленные Fractal byte-data streams, но реализует другой вид обучения — динамический граф языковых форм, контекстов, смысловых кандидатов и отношений.  
**Статус документов ветки:** F0 — архитектурный контракт; F1 — статическая карта RFS2 integration; F2 — discovery design/roadmap. Дополнительно в ветке есть исполняемый прототип HEL_DG_01 (модель, trainer, query, launcher), но он покрывает только ограниченную часть будущей архитектуры. Код статически изучен; документы этой ветки указывают, что тесты и обучение в этой исследовательской линии не запускались.

### 6.1. Самое важное различие: это не нейросеть Fractal 0.1

Название HEL Fractal Dynamic Growth легко принять за обновление HEL_FRACTAL_01_MODEL.py, но код показывает другой объект:

| HEL Fractal Learning Engine 0.1 | HEL Fractal Dynamic Growth 0.1 |
|---|---|
| HELFractalModel / PyTorch nn.Module | HELDynamicGraph / SQLite database |
| UTF-8 byte → 8 bit leaves → shared binary composer | Unicode-aware surface forms → senses / contexts / composites |
| Fixed width=128, context 128 | Нет глобального vector width; переменный SQL graph |
| Trainable dense-vector residuals and composer parameters | Sparse scalar relation weights, создаваемые по мере появления отношений |
| Multi-scale next-byte cross entropy | Online logistic updates для domain-role-feature relationships |
| FractalGraphFlow с autograd | Собственное обновление одного scalar relation weight |
| Byte continuation generation | Context lookup + evidence retrieval |
| .rfs2 хранит отдельные FP32 model tensors и metadata | .rfs2 содержит один U8 payload со SQLite snapshot |

Эта ветка не добавляет новые слои к нейронной Fractal 0.1 и не обучает её composer. Она использует experiments/hel_fractal_01/data как источник исходных документных потоков, но загружает/обрабатывает их через собственный SQLite trainer. В HEL_DG_01_MODEL.py нет наследования от HELFractalModel, нет nn.Parameter, нет PyTorch forward, нет byte logits и нет генератора следующего токена.

### 6.2. Разделение проекта: F0, F1, F2 и исполняемый DG_01

Эти документы имеют разный статус и не должны восприниматься как четыре уже завершённых runtime-компонента.

| Слой | Документ/код | Реальное содержание |
|---|---|---|
| F0 — архитектурный контракт | HEL_FRACTAL_DYNAMIC_GROWTH_RU.md | Принципы динамических доменов, evidence, MDL, контекста и жизненного цикла |
| F1 — RFS2 map | HEL_FRACTAL_DYNAMIC_GROWTH_RFS2_MAP_RU.md | Статическая карта точек интеграции и границ текущих RFS2 readers/writers |
| F2 — Discovery design | HEL_FRACTAL_DYNAMIC_GROWTH_F2_AND_ROADMAP_RU.md | Формат Semantic Discovery, кандидаты, независимые evidence, MDL, mutation lifecycle и этапы F3–F8 |
| DG_01 executable prototype | HEL_DG_01_MODEL.py, TRAIN.py, QUERY.py | CPU/SQLite-граф с surface/sense/context/composite domains и sparse scalar relation learning |

Документ F0 прямо говорит, что это не готовая модель и не заявление о реализованных RFS2 возможностях. F1 назван статической картой; исходники тогда только читались. F2 road map сообщает, что исполняемого Semantic Discovery ещё нет. Наличие DG_01 кода не означает, что F2 discovery или весь lifecycle из F0 были реализованы.

### 6.3. Фактическая схема данных DG_01

**[CODE]** experiments/HEL_DG_01_MODEL.py, HELDynamicGraph._initialize_schema() создаёт SQLite schema version 2. Главные таблицы:

| Таблица | Назначение |
|---|---|
| domains | Все идентификаторы доменов, kind, label, language, status, support_count, created_epoch/time |
| surface_index | Индекс нормализованной surface form по языку |
| senses | Sense domains, привязанные к одной surface form |
| context_records | Document / paragraph / sentence records с parent, source id/hash и byte offsets |
| context_members | Позиции surface/base_unit/recursive unit в конкретном sentence context |
| domain_edges | Направленные рёбра с edge_type, role, ordinal, count и weight |
| composites | Отображение упорядоченной пары дочерних доменов в новый composite domain |
| pair_candidates, pair_observations, candidate_sources | Кандидаты повторяющихся последовательных пар и их occurrence provenance |
| sense_candidates, sense_candidate_sources, sense_candidate_occurrences | Provisional sense proposals и подтверждения по документам/позициям |
| feature_weights | Разреженные обучаемые scalar weights для (domain_id, role, feature_domain_id) |
| training_sources | Source id, SHA, language, split, last epoch, byte count |
| meta | Graph format/schema marker и текущие параметры прогресса |

**Критически важно:** в реальной SQLite schema нет готовых таблиц concepts, episodes, rules, procedures, transformations, residual_payloads, graph_revisions, mutation_proposals или rollback_journal, как это предполагается более широкими проектными документами. Это компактный прототип конкретного семантико-контекстного графа. Слова Episode/Concept в F0/F2 — целевые типы архитектуры, а не все реализованные сущности DG_01.

Реальные domains.kind в ingestion path включают:
- surface — нормализованная наблюдаемая форма;
- boundary — BOS/EOS;
- context.document, context.paragraph, context.sentence;
- sense — контекстно выделенный смысл конкретной surface form;
- composite — повторяющаяся упорядоченная композиция двух доменов.

Это не общий произвольный типизированный граф всех знаний и событий, описанный в F0.

### 6.4. Сегментация и хранение контекста

**[CODE]**
- normalize_surface() выполняет Unicode NFC + casefold().
- tokenize_surface() не использует BPE и фиксированный vocabulary. Последовательности букв/чисел в письменностях с пробелами идут как lexical runs; Han/Kana диапазоны изначально разбиваются на отдельные примитивные символы; combining marks прикрепляются к поверхностной единице; пунктуация сохраняется как surface signal.
- Параграфы разделяются по пустым строкам; предложения — по заданным punctuation/newline boundaries (в т.ч. . ! ? 。 ！ ？ ؟). Это собственный сегментатор, а не полноценный языковой парсер.
- Исходный document/paragraph/sentence context сохраняет source_id, source_sha256, язык и byte offsets. Sentence text хранится в context_records.content; document/paragraph records в текущем коде создаются без собственного content payload.
- Для каждой исходной surface occurrence пишется context_members entry с role surface, а выбранная интерпретация записывается отдельно как base_unit. После рекурсивной композиции в context добавляется role unit.
- Source evidence не уничтожается при композиции: первичные surface members остаются в БД, а composite units записываются дополнительно.

**Ограничение контекста:** архитектурный F0 говорит о task/focus/entities/discourse/time/history graph. DG_01 фактически хранит document→paragraph→sentence hierarchy и dyadic lexical neighbors внутри предложения. В нём нет полноценной модели диалоговых задач, сущностей, временных событий, причинных рёбер, намерений или межрепличного контекста. Контекст не фиксирован по числу байтов, но реально используемый контекст — текущая sentence sequence и её границы.

### 6.5. Реальное обучение sense domains

**[CODE]** Sense learning — не абстрактный semantic understanding и не новый нейронный слой. Это конкретная процедура:

1. Для surface occurrence строятся left/right context features.
2. Дополнительно строятся dyadic shells на расстояниях 1, 2, 4, 8, ... до длины предложения. Роли записываются как left, right, left@2, right@2, left@4, right@4 и так далее. Вне sequence доступны специальные BOS/EOS boundary domains на непосредственной границе.
3. Кандидат уникален по surface_domain_id, непосредственным left/right domain IDs и полной context_signature из dyadic features.
4. Для кандидата накапливаются occurrences (source_id, byte_start) и distinct sources.
5. Если sense_min_occurrences и sense_min_documents достигнуты, _promote_sense_candidate() создаёт новый sense domain, связанный с исходной surface node через HAS_SENSE, переписывает соответствующие base_unit occurrences на новый selected domain и сохраняет provenance.
6. Уже существующие senses оцениваются через среднее значение sparse relation weights для текущих контекстных признаков; если лучший fit ниже min_sense_fit, формируется новый provisional candidate, а не форсируется выбор одного смысла.

В конфиге по умолчанию:
- sense_min_occurrences=4;
- sense_min_documents=2;
- min_sense_fit=-0.12.

Это локальное контекстное различение одной поверхностной формы. Оно не создаёт общую Concept node для разных слов/языков и не доказывает перенос смысла между RU/EN/ZH.

### 6.6. Реальное рекурсивное создание composite domains

**[CODE]** Composite growth — второй реально работающий механизм добавления доменов.

- В каждой sentence последовательности _observe_pair() накапливает ordered pairs соседних base/recursive units. Одна observation уникальна по candidate_id + source_id + byte_start.
- promote_composites() ищет повторяющиеся ordered pairs, проверяет support count и distinct source count.
- По умолчанию конфиг требует pair_min_occurrences=3 и pair_min_documents=2; в promotion code дополнительно соблюдается support_count > 2.
- После подтверждения создаётся новый composite domain. В таблицу composites добавляется точная ordered mapping (left_domain_id,right_domain_id) → composite_domain_id; создаются два COMPOSES edges с ролями left и right.
- В следующем проходе _compose_units() greedily заменяет уже известные соседние пары на composite domain; процесс повторяется, пока есть новые применимые известные пары.
- Вложенная композиция возможна, так как дочерние элементы следующего уровня могут сами быть composite domains. Новая глубина определяется обнаруженными повторяющимися парами.

**Что это не означает:** promote_composites() не является semantic merge. Дочерние домены не удаляются, не сливаются destructively и остаются в графе. Это добавление нового reusable ordered composite поверх существующих доменов. Оно также не является F0 MDL-based Semantic Discovery: текущий критерий — повторяемость и количество независимых source documents, без полноценного независимого semantic error profile и cost report.

### 6.7. Разреженные обучаемые параметры и optimizer

**[CODE]** Единственные обучаемые параметры DG_01 — записи feature_weights, по одной scalar value на ключ (domain_id, role, feature_domain_id). Это не плотная матрица embeddings и не тензорная neural layer.

Обновление в _update_weight():
- p = sigmoid(weight);
- gradient = target - p - l2 * weight;
- new_weight = clamp(weight + learning_rate * rate_scale * gradient, -8, +8);
- для target=1/0 обновляются positive_count/negative_count;
- новые relation rows создаются только при первом наблюдении соответствующей комбинации.

_train_relations():
- положительно обучает фактически наблюдавшиеся контекстные связи;
- добавляет один configured negative sample (если последовательность достаточно длинная);
- выбирает негативную позицию на dyadic distance × 2 и исключает совпадение с current/actual domain;
- для композиционного уровня применяет rate_scale=0.5, чтобы он обучался мягче базовых surface relations.

**Оптимизатор:** собственное online logistic gradient update; нет PyTorch autograd, SGD optimizer object, Adam/AdamW, momentum, variance estimates или optimizer checkpoint states. Параметр relation_parameters в metadata — это число строк feature_weights, то есть число разреженных scalar relations, а не число neural weights в обычном смысле.

### 6.8. Ingestion, trainer, evaluation и query

**Trainer** (experiments/HEL_DG_01_TRAIN.py):
- читает metadata.json формата HEL-FRACTAL-BYTE-DATA-v1;
- проверяет manifest hash, размеры потоков и SHA-256 train streams;
- восстанавливает document boundaries из source_files и utf8_bytes_in_stream; проверяет separators, source SHA и UTF-8 decoding;
- документы RU/EN/ZH обрабатываются последовательно; один document проходит внутри SQLite transaction;
- за epoch ingestion обрабатывает все перечисленные train documents по всем трём языкам;
- после epoch запускается promote_composites(), затем пишется checkpoint;
- --resume восстанавливает SQLite snapshot, проверяет тот же dataset manifest SHA и продолжает со следующего epoch. Это epoch resume, а не возврат к лучшим весам по validation.

**Evaluation:** evaluate_validation() вызывает только evaluate_coverage(), считающий known_surface_rate = known_surfaces / total_surfaces на validation documents. Это лексическое покрытие словаря/поверхностей, а не semantic accuracy, correctness of senses, quality of relations, response quality или независимый HEL competence score. Validation выполняется после training epochs и не участвует в автоматическом принятии/отклонении обученной graph revision.

**Query** (experiments/HEL_DG_01_QUERY.py):
- известные surface forms разрешаются по языку;
- choose_sense() выбирает active sense по среднему fit sparse context features; неизвестная форма возвращается со статусом unseen;
- _expand_domains() расширяет seed domains по положительным feature_weights и по PRECEDES/HAS_SENSE edges;
- retrieve_evidence() ищет sentence contexts с совпадающими surface/domain IDs, сортирует по числу совпавших surface/domain nodes и возвращает оригинальный sentence text плюс соседние sentences и source offsets;
- CLI поддерживает query по SQLite DB или по восстановленному .rfs2 checkpoint и interactive loop.

**Итог:** это context-conditioned evidence retrieval с ранним sense assignment, не свободная генерация текста, не полноценное рассуждение и не чат-модель. DG_01 не имеет byte generator, LM head, EOS objective, instruction training или доказательства общего semantic understanding.

### 6.9. Что именно означает «динамический рост» в реально работающем коде

Реально реализованы:
- создание новых surface и boundary domains;
- создание document/paragraph/sentence context records;
- создание provisional sense candidates и promotion в новые sense domains;
- создание повторно используемых composite domains по подтверждённым ordered pairs;
- создание новых sparse feature_weights при появлении relation;
- накопление support counts, source provenance и context occurrence references.

Не реализованы в HEL_DG_01:
- F0 Episode как отдельная полноценная domain type/таблица;
- общий Concept learning между различными surface forms или языками;
- semantic relation discovery широкого типа (subject/predicate/object, cause/effect, entity/time/intent etc.);
- F2 residual novelty analysis с supporting/contradicting evidence envelope;
- MDL/cost comparison между reuse/leaf/domain dependency;
- candidate proposal workflow и независимые quality gates для каждой мутации;
- semantic split операции существующих domains;
- equivalence merge двух доменов;
- prune/tombstone/Garbage Collection с dependency/lease checks;
- транзакционная публикация новой semantic graph revision и quality-triggered rollback;
- CPU/GPU working-set planner, lazy parameter-domain resolver и native RFS2 compute над компактными refs.

Есть метод promote_safe_dormancy(), но его реальное действие узкое: он может пометить surface rows со статусом provisional и слишком малым support как dormant; он **не удаляет** домены или payloads. Стандартный HEL_DG_01_TRAIN.py этот метод не вызывает. Следовательно, это не рабочий pruning pipeline.

**Rollback:** context document ingestion использует SQLite transaction; это защищает целостность одной операции записи. Epoch checkpoint позволяет вручную восстановить сохранённое состояние. Но validation не включает семантический quality gate и trainer не откатывает граф автоматически при ухудшении. Это не эквивалент rollback manager, описанного в F0/F2.

### 6.10. RFS2 persistence: точный wire path DG_01

**[CODE]** save_rfs2_checkpoint() сохраняет не нейронные параметры по отдельности, а согласованный SQLite snapshot всего HEL Dynamic Domain Graph:

1. SQLite connection.backup() создаёт snapshot database.
2. Считается sqlite_snapshot_bytes и SHA-256 самого snapshot.
3. Standard RFS2Writer создаёт .rfs2 archive с metadata:
   - model_format = HEL-FRACTAL-DYNAMIC-GROWTH;
   - checkpoint schema version 1;
   - graph format HEL-FRACTAL-DYNAMIC-DOMAIN-GRAPH, schema version 2;
   - tensor name hel.dynamic_domain_graph.sqlite;
   - parameter_count = число feature_weights rows;
   - domain count, graph statistics, epoch, dataset manifest SHA, config и graph payload SHA.
4. В archive записывается ровно один logical tensor: SQLite snapshot как U8 byte stream; chunk max 4 MiB, deflate level 6.
5. Создаётся sibling .family.json с FamilyGraph revision epoch-XXXXXXXX и parent revision epoch-(N-1), typed data refs на archive и U8 graph tensor и model_executor node hel.dynamic_growth.cpu_graph.v1.
6. Executor node только **объявлен**: metadata field executor_status = declared_not_yet_registered_in_runtime. В training guide также прямо сказано, что branch не регистрирует новые DataProvider/Executor handlers в общем ComputeGraphRuntime; используются прямой HEL loader и SQLite executor.

restore_rfs2_checkpoint():
- запускает RFS2Reader.verify_integrity();
- проверяет checkpoint format/version, tensor name и U8 dtype;
- потоково пишет tensor в temporary SQLite file;
- проверяет размер и SHA-256;
- проверяет SQLite PRAGMA quick_check, graph format и schema version;
- только затем заменяет destination DB.

**Граница:** это валидный путь хранения и восстановления SQLite graph payload в обычном .rfs2. Это не .rfsrf, не RFS2-FAMILY-XOR, не RFS2 DOMAIN_REF graph и не native Fractal weight compute. Сам .family.json не запускает граф без зарегистрированного executor/provider.

**Versioning caveat:** sidecar использует epoch revision/parent labels, но тренер по умолчанию сохраняет одно имя latest.rfs2 и один sibling .family.json. RFS2Writer.finalize() публикует новый архив через atomic os.replace; в стандартном запуске это заменяет предыдущий файл по тому же пути. Поэтому не следует считать эти epoch labels полноценным сохранением всей immutable revision history или готовой автоматической rollback chain. Для возврата к предыдущему epoch нужен сохранённый внешний checkpoint/copy.

### 6.11. F0/F1/F2 target design — что остаётся за пределами DG_01

**F0 (architecture contract):**
- Episode, Surface, Concept, Relation, Rule/Procedure, Composite, Residual;
- смысл как подтверждённый профиль отношений/ролей/инвариантов, а не vector similarity;
- динамический context subgraph из цели, фокуса, сущностей, ролей, времени, истории, provenance и неопределённости;
- поиск лучшего существующего объяснения, residual novelty, Episode-only vs reusable structural novelty vs Conceptual novelty;
- MDL comparison старого и предложенного графа с учётом payload/refs/transforms/residual/evidence/compute/decode cost;
- versioned Birth/Reuse/Split/Merge/Prune proposal; old revision active until independent gates pass; tombstones/GC only after dependency/lease/retention checks.

**F1 (RFS2 map):**
- существующий RFS2 FractalPatternDiscoverer анализирует tensor blocks и имеет ANALYSIS_ONLY status; он не является semantic concept discovery;
- .rfsrf REF — точная идентичность payload, не смысловая похожесть;
- старый RFSRF1 поддерживает SPLIT/LEAF/XOR/REF, но не DOMAIN_REF/TRANSFORM/RESIDUAL semantics;
- обычный .rfs2 metadata JSON не является исполняемым графом;
- рекомендуемый первый безопасный путь — отдельный HEL-level graph artifact и обычные поддерживаемые RFS2 payloads + registered HEL executor.

**F2 + roadmap:** описывает future Semantic Discovery candidates (EXACT_REUSE, STRUCTURAL_REUSE, DOMAIN_DEPENDENCY, ABSTRACTION, CONTEXT_SPLIT, EQUIVALENCE_MERGE, EPISODE_ONLY, DORMANCY_CANDIDATE, PRUNE_CANDIDATE), независимость evidence, novelty/noise handling, MDL gates, transactional Growth Manager и stages F3–F8. Сам roadmap явно указывает: Semantic Discovery, Growth Manager и новая HEL model **ещё не реализованы**; wire formats не изменялись; tests/training не запускались.

### 6.12. История 25 коммитов этой ветки — что добавлялось

Сравнение с базой Fractal 0.1 показало 25 branch-only commits. Хронология сгруппирована по изменениям:

| Коммит(ы) | Что добавлено/изменено |
|---|---|
| [a5f6b999](https://github.com/YearOR365/RFS2_Prototype/commit/a5f6b999) | F0: контракт динамического fractal/domain growth |
| [0638e404](https://github.com/YearOR365/RFS2_Prototype/commit/0638e404) | F1: карта интеграции HEL domains с RFS2 |
| [c3a916ef](https://github.com/YearOR365/RFS2_Prototype/commit/c3a916ef) | F2: discovery candidates и lifecycle design |
| [93ff47c4](https://github.com/YearOR365/RFS2_Prototype/commit/93ff47c4) | Добавлен исполняемый HELDynamicGraph: SQLite schema, surface/context graph, sparse relational learning, repeated pair observations |
| [1ace301d](https://github.com/YearOR365/RFS2_Prototype/commit/1ace301d), [2f6a4306](https://github.com/YearOR365/RFS2_Prototype/commit/2f6a4306), [a38e2337](https://github.com/YearOR365/RFS2_Prototype/commit/a38e2337) | Защищены ingestion/sense promotion; сохранение исходного surface evidence при композиции; unresolved sense candidates остаются контекстными |
| [e66012b4](https://github.com/YearOR365/RFS2_Prototype/commit/e66012b4) | Добавлен trainer по документам для variable semantic domain graph |
| [a93d1d6e](https://github.com/YearOR365/RFS2_Prototype/commit/a93d1d6e) | Добавлен RFS2 checkpoint + Family Compute Graph sidecar |
| [f081035c](https://github.com/YearOR365/RFS2_Prototype/commit/f081035c), [380ffd7f](https://github.com/YearOR365/RFS2_Prototype/commit/380ffd7f) | Контекст документа сохраняется один раз между эпохами; добавлен context graph query interface |
| [c8caa9ac](https://github.com/YearOR365/RFS2_Prototype/commit/c8caa9ac), [27cae57f](https://github.com/YearOR365/RFS2_Prototype/commit/27cae57f) | Добавлены growth profile config и PowerShell launcher |
| [b48dee26](https://github.com/YearOR365/RFS2_Prototype/commit/b48dee26) | Training guide с ограничениями и статусом прототипа |
| [c3c45c5c](https://github.com/YearOR365/RFS2_Prototype/commit/c3c45c5c), [53a51905](https://github.com/YearOR365/RFS2_Prototype/commit/53a51905) | Bounded composite labels, portable sidecar paths, безопасные source paths и запрет случайной перезаписи |
| [aac97c25](https://github.com/YearOR365/RFS2_Prototype/commit/aac97c25), [0a5a341e](https://github.com/YearOR365/RFS2_Prototype/commit/0a5a341e), [71a8ec84](https://github.com/YearOR365/RFS2_Prototype/commit/71a8ec84) | Добавлены dyadic context relations; неизвестные surface positions сохраняются в multiscale positions; sense candidates различаются по полной context signature |
| [ec7d8be0](https://github.com/YearOR365/RFS2_Prototype/commit/ec7d8be0), [5fcad176](https://github.com/YearOR365/RFS2_Prototype/commit/5fcad176) | Контекстная семантика и recursive context shells описаны в документации/checkpoint metadata |
| [0a9e57ae](https://github.com/YearOR365/RFS2_Prototype/commit/0a9e57ae), [b1f6d2a6](https://github.com/YearOR365/RFS2_Prototype/commit/b1f6d2a6) | Проверки восстановленного payload/query lookup; immediate context domains разрешаются до sense learning |
| [2c923f3b](https://github.com/YearOR365/RFS2_Prototype/commit/2c923f3b), [2e3b6941](https://github.com/YearOR365/RFS2_Prototype/commit/2e3b6941) | Добавлены in-document progress callbacks и сообщения о document/sentence progress в trainer |

### 6.13. Что было удалено/заменено в этой ветке

- По сравнению с родительским Fractal 0.1 tip никаких старых файлов/компонентов не удалено: compare показывает только 9 добавленных файлов. Neural Fractal 0.1 остаётся рядом.
- Вместо обучения dense Fractal byte composer эта отдельная линия добавляет SQLite domain graph и online sparse relation weights. Это параллельный исполнитель, а не миграция старых нейронных checkpoint.
- Использование корпуса Fractal 0.1 повторяется, но byte-level representation и model weights Fractal 0.1 в DG_01 не загружаются.
- Не реализованы и не могли быть «удалены» из кода, потому что это ещё целевые механизмы F0/F2: полноценные Concept/Episode semantics, residual/MDL discovery, semantic split/merge, transactional prune/GC, general RFS2 DOMAIN_REF, native compute, generic runtime registration и automated quality rollback.

### 6.14. Источники этой записи

- [Ветка HEL Fractal Dynamic Growth](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-dynamic-growth-design-2026-12-27)
- [Сравнение 25 commits с HEL Fractal 0.1](https://github.com/YearOR365/RFS2_Prototype/compare/bc811c7204563936c0adabe86401a25e4cb34cf91c67dfa665f59c55b428fe37...2e3b6941879b477257671e9164c7a92ccf4149449aa482a642cb02ead9bff30a)
- [F0 dynamic growth contract](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-design-2026-12-27/docs/architecture/HEL_FRACTAL_DYNAMIC_GROWTH_RU.md)
- [F1 RFS2 integration map](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-design-2026-12-27/docs/architecture/HEL_FRACTAL_DYNAMIC_GROWTH_RFS2_MAP_RU.md)
- [F2 discovery and roadmap](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-design-2026-12-27/docs/roadmap/HEL_FRACTAL_DYNAMIC_GROWTH_F2_AND_ROADMAP_RU.md)
- [DG_01 model and SQLite schema](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-design-2026-12-27/experiments/HEL_DG_01_MODEL.py)
- [DG_01 trainer](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-design-2026-12-27/experiments/HEL_DG_01_TRAIN.py)
- [DG_01 query interface](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-design-2026-12-27/experiments/HEL_DG_01_QUERY.py)
- [DG_01 training guide](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-design-2026-12-27/docs/architecture/HEL_DG_01_TRAINING_GUIDE_RU.md)

---

## 7. Следующая ветка аудита

Следующей будет feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27. Её нужно сравнить именно с DG_01, а не с нейронной Fractal 0.1: проверить, как добавлено multiprocessing, какие границы транзакций и merge/reducer semantics используются, как устроена детерминированность, checkpoint lineage и что остаётся общим с SQLite прототипом. До окончания проверки эту ветку нельзя считать улучшением только по названию. После разбора раздел 7 будет записан в main.


## 7. Ветка 6 — HEL Fractal Dynamic Growth 0.2: isolated multi-process executor + canonical reducer

**Ветка:** [feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27)  
**Tip:** [248c022a08dd](https://github.com/YearOR365/RFS2_Prototype/commit/248c022a08dd8f90a076dd782e747c28572d8709c0b53bf7ba8a0dc4b17736a3), 2026-12-28 04:33:17 UTC.  
**База:** tip DG_01 из раздела 6 — 2e3b6941879b...  
**История:** ровно **35 новых коммитов** поверх DG_01. В compare видно 6 новых файлов и один изменённый общий файл HEL_DG_01_MODEL.py; удалений нет.  
**Статус:** исходники и архитектура подготовлены и статически проверены. Сама документация ветки прямо говорит: программные тесты и обучение не выполнялись, фактическое ускорение и полнота reducer должны быть подтверждены отдельным запуском.

### 7.1. Суть версии

DG_02 не создаёт восемь независимых моделей HEL и не разрешает восьми процессам одновременно писать в одну SQLite DB. Она меняет executor/training policy DG_01:

1. Один canonical HEL SQLite graph фиксируется как общий снимок начала эпохи.
2. Полные исходные документы распределяются по отдельным worker shards.
3. Каждый CPU worker получает приватный SQLite seed с одинаковым состоянием semantic domains и relation weights.
4. Во время наблюдения все worker weights заморожены; workers только записывают локальные evidence и positive/negative relation events.
5. После завершения всех workers один canonical reducer последовательно remaps IDs, объединяет evidence и relation events.
6. В одной SQLite транзакции применяются batch relation updates, новые sense domains, новые recursive composites и epoch metadata.
7. Только после успешного reducer transaction сохраняется canonical graph checkpoint в RFS2.

Это ускорение именно **документного ingestion/graph learning**, а не инференса нейронной Fractal 0.1 и не GPU training. DG_02 остаётся CPU/SQLite executor.

### 7.2. Что изменилось относительно DG_01

| Компонент | DG_01 | DG_02 |
|---|---|---|
| Execution | Один Python process | До 8 процессов с multiprocessing spawn |
| DB writes | Один SQLite graph напрямую | Изолированные worker SQLite shards + один canonical writer |
| Graph snapshot | Живое состояние на время последовательного ingestion | Frozen semantic snapshot на начало эпохи |
| Sparse relation weights | Обновление после каждого observation | Workers накапливают events; reducer делает per-shard mini-batch updates |
| Sense promotion | Может происходить непосредственно в ходе document ingestion | Отложена до reducer barrier после всех shards |
| Composite promotion | После последовательной обработки эпохи | После global merge, в canonical transaction |
| Domain IDs | Одна база и один allocator | Worker-local IDs remap в canonical IDs |
| Context history | Одна DB | Исторические context rows не копируются в seed; каждый worker создаёт evidence только для назначенных документов |
| RFS2 checkpoint | Один SQLite snapshot как U8 tensor | Тот же storage path, но executor/version/training policy явно записаны |
| GPU | Не используется | Не используется |

Общий graph schema остаётся HEL Dynamic Growth schema version 2. Это прежде всего новая execution/training version, а не новый ontology/schema format.

### 7.3. Распределение документов и worker lifecycle

**[CODE]** experiments/HEL_DG_02_EXECUTOR.py:

- stage_documents() читает целые source documents из train streams и записывает их в JSONL worker shards.
- Документ не разрезается на случайные фрагменты: вместе с текстом передаются language, source_id и source_sha256, чтобы сохранить source provenance.
- Shard назначается жадно worker-у с наименьшей накопленной UTF-8 byte load; при равной нагрузке выбирается worker с меньшим индексом. Так балансируется объём байтов, а не просто число документов.
- Пустые shards удаляются. Фактический worker count поэтому не может превышать min(requested_workers, 8, число непустых shard-ов/документов).
- Для каждого worker заранее создаётся собственная SQLite DB. Базовые семантические таблицы копируются в batches по 8192 rows: meta, все non-context domains, surface index, senses, composites, feature weights, sense candidates и candidate sources.
- Исторические document/paragraph/sentence context_records и context_members не копируются. Это экономит повторное размножение всей прошлой истории на восемь процессов; worker сохраняет только контексты документов своего shard.
- Worker запускается как отдельный process через ProcessPoolExecutor с multiprocessing context spawn. На Windows предусмотрен multiprocessing.freeze_support().
- У worker собственные WAL/SQLite state; он не открывает канонический graph для записи.
- Worker прогресс логируется на уровне document и периодически sentence; итог каждого процесса содержит число documents/paragraphs/sentences/surface occurrences/composite units и elapsed time.

Временные worker databases и input JSONL лежат в отдельной временной папке эпохи. После успешного reducer transaction папка удаляется; если worker/reducer завершился ошибкой до успешной фиксации, папка сохраняется для диагностики. Срединного resume из незавершённых worker shards код не обещает.

### 7.4. Frozen snapshot и отложенный рост доменов

Каждый worker начинает с одного и того же canonical semantic snapshot:
- существующие surface/boundary/sense/composite domains и surface index;
- активные senses и composites;
- текущие sparse relation weights;
- существующие provisional sense candidates/source identities.

Новые document/paragraph/sentence contexts создаются локально. Новые surface forms тоже создаются в worker, но их ID остаются локальными. Sense promotion внутри worker фактически запрещён: HELDG02WorkerGraph поднимает sense_min_occurrences и sense_min_documents до 2^60. Поэтому новые sense candidates только накапливают evidence; новый sense не становится доступным соседним документам этого же worker или другому worker внутри этой эпохи.

Новые composites также не публикуются worker-ом. Workers фиксируют pair observations. Только reducer после объединения всех sources применяет глобальные пороги и выполняет promotion.

Следствие: все workers одной эпохи интерпретируют новые документы на одной и той же исходной graph revision. Новые смыслы/composites становятся доступны следующей эпохе. Это устраняет гонки от локального порядка документов, но одновременно означает, что worker не может использовать смысл/композицию, открытые другим worker в текущей эпохе.

### 7.5. Canonical ID mapping и reducer

**[CODE]** merge_worker_shards() запускает один _merge_one_worker() за раз в стабильном shard_id order.

- Существующие non-context IDs подтверждаются по kind/label/language и остаются теми же ID.
- Новые surface domains разрешаются в canonical DB по language + normalized form через _get_surface().
- Boundary domains разрешаются через canonical _get_boundary().
- Любой новый worker domain kind, кроме surface/boundary, отклоняется. Новые senses/composites не должны рождаться в worker.
- Для context records global identity задаётся source_id + source_sha256 + kind + byte_start + byte_end. Local context IDs не переносятся напрямую.
- Context rows маппятся сверху вниз: document → paragraph → sentence. Поэтому parent references разрешаются до переноса child records.
- context_members переносятся только после того, как domain/context ID maps готовы; domain, surface и sense references заменяются на canonical IDs.
- domain_edges объединяются по typed key, а counts/weights добавляются.
- pair observations remap-ятся через левый/правый child domain IDs и source/byte offset; canonical _observe_pair() сохраняет уникальность occurrence.
- sense candidate occurrences получают mapped surface/left/right IDs и mapped context_signature; reducer повторно находит canonical candidate и добавляет только отсутствующие source/byte occurrences.
- training_sources обновляются по source identity/hash/language/split/epoch/byte count.
- relation events remap-ятся в canonical IDs и добавляются в общую event table.

Local integer IDs разных worker shard-ов могут совпасть; reducer никогда не считает это одной и той же сущностью только на основании integer ID. Он сначала проверяет существующие seed identities или создаёт canonical mapping по semantic/provenance key.

Табличное копирование в seed использует fetchmany(8192), а основной reducer читает большие SQLite таблицы курсорами последовательно. Но это не полностью O(1)-memory reducer: он всё равно хранит base_domain_ids, base_support_counts и worker-to-canonical domain_map в памяти. То есть bounded row streaming внедрён, однако память для ID mapping растёт вместе с количеством domains.

### 7.6. Новая objective для sparse relation learning

Это ключевое математическое изменение DG_02. DG_01 делал online update после каждого примера:

g = target − sigmoid(w) − λw

и сразу менял w. Результат зависел от порядка документов/observations; усреднить восемь финальных worker weights было бы некорректно.

В DG_02 HELDG02WorkerGraph переопределяет _update_weight():
- исходное weight во всех workers остаётся frozen;
- вместо обновления weight worker накапливает positive_mass/negative_mass и raw positive_count/negative_count в таблице dg02_relation_events_v2;
- positive/negative mass учитывают rate_scale; raw counters сохраняют число примеров;
- событие адресуется по worker shard_id + domain_id + role + feature_domain_id.

Canonical reducer обрабатывает relation events в стабильной сортировке shard_id, domain_id, role, feature_domain_id. Для каждого relation key одного shard-batch вычисляет:

p = sigmoid(w)

g = (P × (1 − p) − N × p) / M − λw

M = positive_count + negative_count

w_new = clip(w + ηg, −8, +8)

Здесь P/N — weighted positive/negative mass, M — число исходных примеров до rate scaling, λ — L2, η — learning rate. После каждого shard-batch новое w используется следующим shard-batch того же отношения. Поэтому у relation может быть до восьми отдельных mini-batch updates в одной эпохе.

Важные последствия:
- recursive/composite relation rate_scale=0.5 сохраняется в positive/negative mass; он уменьшает вклад таких observations;
- process completion order не влияет на reducer result — shard results применяются в числовом shard_id порядке;
- результат не гарантированно одинаков при другом worker count, потому что меняется partition документов и число batch updates;
- DG_02 batch objective **не эквивалентна** DG_01 online-SGD. Это новая training policy и новая динамика весов, а не только ускоренный способ вычислить тот же порядок обновлений;
- observers одной эпохи не видят relation updates, сделанные другими shards или reducer: новые веса используются только после epoch barrier, то есть со следующей эпохи.

### 7.7. Recursive growth в одной canonical epoch transaction

В HEL_DG_02_TRAIN.py порядок одного успешного epoch:

1. stage документов и создать worker seeds;
2. дождаться завершения всех workers; exception одного worker не запускает canonical reduction;
3. открыть один контекст транзакции канонической SQLite connection;
4. merge_worker_shards() переносит domains/context/evidence/relation events;
5. apply_relation_events() выполняет deterministic shard mini-batch updates и очищает временные relation event rows;
6. promote_sense_candidates() находит candidate-ы, которые прошли global occurrence + distinct source thresholds;
7. model.promote_composites(epoch=epoch, commit=False) применяет global pair support/source thresholds и создаёт новые reusable ordered composites;
8. сохранить active_epoch, manifest SHA, last_completed_epoch, executor id и actual worker count;
9. транзакция фиксирует всё вместе — graph evidence, relation learning и sense/composite growth.

Если worker падает до reducer, canonical graph не тронут. Если reducer выбрасывает exception, SQLite connection context откатывает изменения epoch. Это **настоящая атомарность одной canonical DB epoch mutation**, не только отдельная транзакция на каждый документ, как в DG_01.

Однако checkpoint RFS2 записывается уже после успешного reducer transaction отдельной операцией. Поэтому это не атомарная транзакция «SQLite epoch + RFS2 archive + FamilyGraph sidecar» как единый cross-file commit. При ошибке до создания нового checkpoint надёжное восстановление — загрузить предыдущий полный RFS2 checkpoint через --resume и повторить epoch; промежуточный worker resume не поддерживается.

### 7.8. Composite promotion стал детерминированнее

Общий HEL_DG_01_MODEL.py изменён для DG_02:
- promote_composites() получил commit=True/False, чтобы reducer мог включить promotion в большую epoch transaction без отдельного внутреннего commit;
- candidates сортируются по support_count DESC, затем left_domain_id ASC, right_domain_id ASC. Это стабилизирует выбор при одинаковом support;
- новые composites всё равно рождаются только из repeated ordered pairs, с pair_min_occurrences/pair_min_documents и дополнительным support_count > 2.

Это не MDL discovery из F0. В коде нет полного описания стоимости payload/reference/compute/decode и выбора между reuse/leaf/abstraction. Это evidence-count promotion с детерминированным tie-break.

### 7.9. Migration DG_01 → DG_02 и checkpoint compatibility

DG_02 умеет принять завершённый DG_01 latest.rfs2:
- restore проверяет стандартный RFS2 integrity, model_format, checkpoint schema version, graph format/schema, U8 SQLite payload и dataset manifest SHA;
- продолжение начинается с epoch metadata + 1;
- --epochs — общий целевой номер эпох, не число дополнительных epochs;
- DG_02 создаёт отдельную output folder и восстанавливает DB из checkpoint. Не следует запускать поверх папки DG_01;
- частичная domain_graph.sqlite3 без полного RFS2 checkpoint не принимается как resume source.

**Совместимость по формату:** DG_01 и DG_02 используют тот же checkpoint model_format, checkpoint schema version и graph schema version. DG_02 добавляет metadata training_executor_id/version, execution mode, relation update policy, in-epoch weight policy, growth commit policy, worker counts и capabilities; schema payload SQLite остаётся совместимой.

**Найденный риск обратного перехода:** HEL_DG_01_TRAIN.py в этой ветке загружает checkpoint через restore_rfs2_checkpoint() и проверяет только dataset manifest SHA и epoch. Он не проверяет training_executor_id/version. Поэтому технически DG_01 trainer может принять checkpoint DG_02 и продолжить его старым последовательным online-SGD, незаметно сменив training semantics. Обратная совместимость storage не означает совместимость optimizer/training objective. Для checkpoint DG_02 следует продолжать работу через DG_02 trainer, пока executor-version guard не будет добавлен в DG_01 path.

### 7.10. RFS2 и FamilyGraph: версия executor явно маркируется, но runtime wiring остаётся декларацией

**[CODE]**
- Стандартный RFS2 Archive format 2.0 и HEL Dynamic Growth SQLite graph/checkpoint schema не заменяются.
- В архиве по-прежнему один U8 tensor с SQLite database snapshot, chunked/deflate.
- Metadata теперь явно сохраняет:
  - executor id hel.dynamic_growth.cpu_graph.v2;
  - executor version 0.2;
  - training_execution_mode isolated_document_shards_batch_relation_reducer;
  - relation_weight_policy deterministic_per_shard_minibatch_gradient;
  - in_epoch_weight_policy frozen_during_parallel_observation;
  - growth_commit_policy single_sqlite_epoch_transaction;
  - actual training_workers и training_workers_requested;
  - executor capabilities: recursive_domain_lookup, context_resolution, evidence_retrieval, parallel_document_observation, batch_sparse_relation_learning, epoch_barrier_recursive_growth.
- FamilyGraph sidecar создаёт model_executor node с этими capabilities/resources и edges READS к archive и U8 payload.

При этом в sidecar metadata остаётся executor_status = declared_not_yet_registered_in_runtime. Сам trainer непосредственно вызывает HEL_DG_02_EXECUTOR.py; эта ветка не регистрирует executor/provider в универсальном RFS2 ComputeGraphRuntime. В коде нет новых .rfsrf операций, DOMAIN_REF, TRANSFORM/RESIDUAL interpreter или native GPU executor.

### 7.11. Performance и ограничения

**Подтверждено кодом:**
- до 8 отдельных CPU processes;
- isolated SQLite DBs;
- byte-balanced whole-document shards;
- one canonical reducer;
- deterministic reducer order;
- SQLite seed/reduction row streaming с fetchmany/cursor;
- no GPU requirement.

**Не подтверждено запуском:**
- фактическое 8× или иное ускорение;
- реальный CPU/RAM peak для восьми copies graph seed;
- wall time и bottleneck reducer;
- качество multi-process training относительно DG_01 online-SGD;
- фактическая стабильность/детерминированность на Windows target machine;
- tests/training acceptance logs.

Документация прямо отмечает, что staging, SQLite, Python overhead и последовательный reducer могут ограничивать масштабирование. Кроме того, фактическая память включает не только row buffers: каждый worker seed содержит копию non-context domains, senses, composites и feature_weights, а reducer держит ID mapping structures. Поэтому 8 процессов — ограничение executor, а не доказанная оптимальная настройка.

**Остаётся неизменным по сравнению с DG_01:**
- смысловой граф всё ещё ограничен surface/sense/context/composite;
- свободной текстовой генерации нет;
- lexical coverage всё ещё единственная validation metric;
- нет полноценного causal/temporal/conceptual reasoning;
- нет semantic split/merge/prune/MDL Growth Manager;
- нет автоматического quality rollback;
- нет general RFS2 runtime registration/native semantic DOMAIN_REF.

### 7.12. История 35 коммитов этой ветки — ключевые изменения

| Коммит(ы) | Что добавлено/изменено |
|---|---|
| [cb165926](https://github.com/YearOR365/RFS2_Prototype/commit/cb165926) | Добавлен изолированный HEL DG 0.2 multi-process executor |
| [ffbcf6fc](https://github.com/YearOR365/RFS2_Prototype/commit/ffbcf6fc), [a5399ca4](https://github.com/YearOR365/RFS2_Prototype/commit/a5399ca4), [5eba45f9](https://github.com/YearOR365/RFS2_Prototype/commit/5eba45f9) | Добавлены trainer, config и Windows launcher |
| [918903c0](https://github.com/YearOR365/RFS2_Prototype/commit/918903c0), [12a4dd7c](https://github.com/YearOR365/RFS2_Prototype/commit/12a4dd7c), [9ade07b4](https://github.com/YearOR365/RFS2_Prototype/commit/9ade07b4) | Версионирование executor в checkpoint/FamilyGraph и архитектурная документация |
| [df187273](https://github.com/YearOR365/RFS2_Prototype/commit/df187273) | Детерминированное сведение candidate и relation-event shards |
| [79853dbe](https://github.com/YearOR365/RFS2_Prototype/commit/79853dbe), [a16b023a](https://github.com/YearOR365/RFS2_Prototype/commit/a16b023a) | Описан безопасный переход DG 0.1 → DG 0.2 и checkpoint migration guide |
| [0c748f76](https://github.com/YearOR365/RFS2_Prototype/commit/0c748f76), [bba16642](https://github.com/YearOR365/RFS2_Prototype/commit/bba16642) | Запись requested и actual worker counts |
| [0a941939](https://github.com/YearOR365/RFS2_Prototype/commit/0a941939), [9b791792](https://github.com/YearOR365/RFS2_Prototype/commit/9b791792), [1d2d357d](https://github.com/YearOR365/RFS2_Prototype/commit/1d2d357d) | Включение reduction и recursive growth в одну epoch transaction |
| [ca525c97](https://github.com/YearOR365/RFS2_Prototype/commit/ca525c97), [979666dd](https://github.com/YearOR365/RFS2_Prototype/commit/979666dd), [14b4c62c](https://github.com/YearOR365/RFS2_Prototype/commit/14b4c62c) | Training mode, frozen snapshot, batch weights и atomic growth policy записываются в checkpoint/FamilyGraph |
| [d1cb8c98](https://github.com/YearOR365/RFS2_Prototype/commit/d1cb8c98), [51c1f580](https://github.com/YearOR365/RFS2_Prototype/commit/51c1f580) | Исправлены gradient normalization и сохранение rate_scale |
| [28fe7048](https://github.com/YearOR365/RFS2_Prototype/commit/28fe7048), [9b87c569](https://github.com/YearOR365/RFS2_Prototype/commit/9b87c569) | Детерминированные per-shard mini-batches и уточнение semantics обучения |
| [f322fd2c](https://github.com/YearOR365/RFS2_Prototype/commit/f322fd2c), [59a21e32](https://github.com/YearOR365/RFS2_Prototype/commit/59a21e32) | Уточнены executor boundaries; SQLite seed/reducer переведены на bounded row streaming |
| [1a7e6468](https://github.com/YearOR365/RFS2_Prototype/commit/1a7e6468) | Детерминированная recursive composite promotion при одинаковом evidence |
| [f5f5d518](https://github.com/YearOR365/RFS2_Prototype/commit/f5f5d518), [248c022a](https://github.com/YearOR365/RFS2_Prototype/commit/248c022a) | Последние reducer/executor compatibility и annotation fixes |

### 7.13. Что удалено/заменено

- Старая последовательная схема непосредственного online-SGD из DG_01 не используется в DG_02 training path; вместо неё event aggregation и deterministic per-shard mini-batch update. Это изменение training objective, а не математически тождественная параллелизация.
- Однопроцессный trainer DG_01 не удалён: он остаётся отдельным entrypoint и может продолжать использовать старую online-SGD policy. DG_02 добавляет новый trainer/executor.
- Общий HEL graph core и SQL schema не заменены; изменён только commit control и checkpoint metadata.
- RFS2 format, RFSRF1, Family Compute Graph schema и generic ComputeGraphRuntime не расширялись новыми semantic graph ops.
- DG_02 не добавляет semantic split/merge/prune или полноценный MDL novelty manager; его recursive growth — deferred sense/composite birth по текущим occurrence thresholds.

### 7.14. Источники этой записи

- [Ветка HEL DG 0.2 Multi-Process](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27)
- [Сравнение 35 commits с DG_01](https://github.com/YearOR365/RFS2_Prototype/compare/2e3b6941879b477257671e9164c7a92ccf4149449aa482a642cb02ead9bff30a...248c022a08dd8f90a076dd782e747c28572d8709c0b53bf7ba8a0dc4b17736a3)
- [DG 0.2 multi-process architecture](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27/docs/architecture/HEL_DG_02_MULTI_PROCESS_EXECUTOR_RU.md)
- [DG 0.2 Windows training guide](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27/docs/architecture/HEL_DG_02_TRAINING_GUIDE_RU.md)
- [DG 0.2 executor](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27/experiments/HEL_DG_02_EXECUTOR.py)
- [DG 0.2 trainer](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27/experiments/HEL_DG_02_TRAIN.py)
- [DG 0.2 config](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27/experiments/HEL_DG_02_GROWTH.json)
- [DG 0.2 shared HEL graph core/checkpoint metadata](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27/experiments/HEL_DG_01_MODEL.py)

---

## 8. Следующая ветка аудита

Следующей будет feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28. Её нужно сравнить с DG_02: проверить, как меняется reducer/incremental update, какие прежние full-seed/full-merge операции заменены, как обеспечивается idempotency, checkpoint/transaction boundary и на каких таблицах/индексах достигается экономия. Нельзя считать incremental reducer улучшением качества модели — это прежде всего изменение persistence/update workload. После разбора раздел 8 будет записан в main.


## 8. Ветка 7 — HEL Fractal Dynamic Growth 0.3: incremental multi-process reducer + mid-epoch RFS2 checkpoints

**Ветка:** [feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28)  
**Tip:** [86d79b1a5e24](https://github.com/YearOR365/RFS2_Prototype/commit/86d79b1a5e24393bb89d034472916b4726c4c26885ae25d86a7b72539bb4185e), 2026-12-28 08:04:17 UTC.  
**Прямая база:** DG_02 tip 248c022a08dd... Compare показывает **15 branch-only commits**, 6 добавленных файлов и одно изменённое ядро experiments/HEL_DG_01_MODEL.py; удалений нет.  
**Что меняется:** это не новая ontology/schema и не новая нейросетевая архитектура. DG_03 меняет единицу работы и durability boundary: вместо одной большой reducer-транзакции на весь корпус эпохи — одна reducer-транзакция и RFS2 checkpoint на каждую порцию документов.  
**Статус:** исходники и документация статически изучены. Оба документа DG_03 прямо указывают, что тесты и обучение на целевой Windows-машине не запускались. Ускорение, реальная crash recovery и качество не подтверждены экспериментальным результатом.

### 8.1. Зачем возникла DG_03

DG_02 уже параллельно обрабатывала документы и детерминированно сводила worker graphs, но канонический граф коммитился только после завершения всей эпохи. Если процесс падал до reducer barrier, все завершённые worker shards текущей эпохи оставались несведёнными. Возобновление могло повторить всю эпоху.

DG_03 переносит commit boundary:
- **DG_02:** одна эпоха → параллельные workers → один reducer → один checkpoint.
- **DG_03:** одна порция документов → параллельные workers → один canonical reducer → один RFS2 checkpoint; затем следующая порция.

При 8 workers одна порция содержит максимум 8 документов, по одному документу на процесс. Последняя порция эпохи может быть меньше. После успешного сведения следующая порция уже видит новые canonical senses/composites и обновлённые relation weights.

### 8.2. Что осталось неизменным от DG_01/DG_02

**[CODE]** DG_03 продолжает использовать:
- тот же HELDynamicGraph и SQLite graph schema version 2;
- те же domain kinds: surface, boundary, context.document/paragraph/sentence, sense, composite;
- те же Unicode surface segmentation, dyadic context relations 1, 2, 4, 8, …;
- те же sparse scalar relation weights feature_weights;
- прежние HEL_DG_02_EXECUTOR.py функции создания worker seed, изолированного observation, canonical ID remapping и merge;
- те же пороги sense/composite promotion по повторяемости и source-document support;
- прежний validation known_surface_rate.

Иными словами, semantic graph representation не заменена. DG_03 — новая orchestration/reducer/checkpoint политика вокруг прежней HEL Dynamic Growth graph core.

### 8.3. Фиксированная очередь документов

Новый experiments/HEL_DG_03_TRAIN.py сначала строит training_queue.jsonl:
- каждый JSONL record содержит language, source_id, source_sha256, text;
- порядок соответствует последовательности LANGUAGES и iter_source_documents(); исходные документы не разрезаются на случайные фрагменты;
- считается SHA-256 всего queue, число документов и размер;
- training_queue.meta.json хранит format/version, dataset manifest SHA, queue SHA, document_count и queue_bytes;
- при resume проверяются SHA исходного dataset manifest, SHA очереди, а также queue SHA внутри checkpoint progress. Изменённый корпус или изменённый порядок документов не принимается как тот же run;
- если queue file есть, но metadata file отсутствует после неполной staging операции, поздний fix 95f7b9d8 сохраняет старый файл под именем training_queue.unverified[.N].jsonl и перестраивает очередь из проверенного dataset; metadata без queue приводит к явной ошибке.

Это даёт стабильный документный порядок между запусками и mid-epoch resume, но создаёт дополнительную JSONL-копию всего текста на диске.

**Обнаруженная стоимость чтения очереди:** read_document_batch() каждый раз открывает JSONL с начала и через enumerate() пропускает строки до start_index. Очередь не загружается целиком в RAM, но каждый следующий batch повторно проходит весь уже обработанный префикс. Для D документов и batch width B суммарное число просмотренных строк растёт примерно как сумма префиксов, то есть O(D²/B), а не как один линейный проход. Это статический вывод из реализации; насколько сильно он влияет на общий runtime, нужен профиль.

### 8.4. Worker topology и реальная стоимость «incremental»

Одна run_document_batch() выполняет следующую последовательность:

1. Создаёт временную папку hel_dg03_epoch_XXXX_batch_XXXXXX.work.
2. Для каждого документа записывает отдельный worker input JSONL.
3. Для каждого worker создаёт отдельную SQLite seed database через create_worker_seed() — копию текущего canonical semantic state.
4. Запускает ProcessPoolExecutor с multiprocessing spawn; worker получает ровно один документ.
5. Все workers получают одинаковую frozen копию графа, включая текущие domains, senses, composites, surface index, relation weights и кандидатов. Исторические document/paragraph/sentence context records в seed не копируются.
6. Workers записывают локальные contexts/evidence/pair observations/sense candidates/relation events; постоянные weights во время наблюдения не обновляются.
7. Только после успешного окончания всех workers reducer применяет их результаты в canonical DB.

**Важное ограничение:** DG_03 инкрементален по документным batch commits и cursor, но не является delta-only seed architecture. При каждой порции он снова копирует всё semantic state в отдельные worker DB. В отличие от DG_02, где seed copies создавались на весь epoch-run, DG_03 создаёт их многократно — на каждый batch. Это может повысить restartability, но стоимость копирования больших domains, senses, composites, surface_index, feature_weights и candidate tables повторяется на каждой порции. Reducer также повторно строит base-domain snapshot/ID maps для merge. Восемь процессов — верхний предел параллельности, а не гарантия ускорения.

### 8.5. Граница фиксации и рост графа

После завершения всех workers run_document_batch() входит в один with model.connection block и выполняет:

1. merge_worker_shards() — remap worker IDs и переносит additive support/evidence/context/relation events в канонический граф.
2. apply_round_relation_events() — один aggregate update на relation key.
3. promote_sense_candidates() — sense promotion только по объединённым observations/source counts этой порции.
4. promote_composites(commit=False) — recursive ordered-pair compositions рождаются после global merge.
5. Записывает active_epoch, last_committed_document_index, manifest SHA, executor id, actual workers и last_batch_index; при последней порции записывает last_completed_epoch.

Это одна SQLite transaction для merge + learning + sense/composite growth + cursor metadata. При ошибке reducer SQL изменения этой порции откатываются целиком. Следующая порция получает seed уже из обновлённого canonical graph.

**Что именно «инкрементально»:** в каждой порции фиксируется новый cursor и новая версия graph state. Это не означает, что весь reducer обрабатывает исключительно дельту без чтения существующего графа; существующие domain identities/supports и таблицы worker DB сканируются для remapping/merge.

### 8.6. Новая objective relation learning: глобальный batch gradient

DG_03 изменяет не только момент checkpoint, но и update schedule относительно DG_02.

В DG_02 apply_relation_events() шёл в стабильном порядке shard_id и делал последовательный mini-batch update на каждом shard. Текущий weight менялся после shard 0, затем обновлённое значение использовалось для shard 1 и т.д.

В DG_03 добавлен apply_round_relation_events():
- все events всех workers агрегируются SQL GROUP BY domain_id, role, feature_domain_id;
- сумма сортируется стабильно по domain_id, role, feature_domain_id;
- для каждого relation key выполняется **один** gradient update на всю документную порцию;
- после применения event table очищается.

Обозначения:
- P — сумма weighted positive mass;
- N — сумма weighted negative mass;
- M — raw positive_count + negative_count;
- p = sigmoid(w);
- λ — L2;
- η — learning rate.

Формула из кода:

g = (P × (1 − p) − N × p) / M − λw

w_new = clip(w + ηg, −8, +8)

rate_scale от composite relation сохраняется в positive/negative mass, но raw sample counters остаются целыми и используются в M.

**Следствие:** DG_03 делает один общий update на relation за batch, а DG_02 — до одного последовательного update на каждый worker shard. Обе схемы deterministic при заданной partition/order, но математически не тождественны. DG_03 не является просто ускоренной копией DG_02 optimizer; это другая гранулярность batch learning. Новые weights и domains доступны следующей порции, не worker-ам внутри текущей порции.

### 8.7. Mid-epoch resume: cursor и queue integrity

Перед первым worker batch trainer обязательно записывает initial latest.rfs2 с:
- epoch=1;
- epoch_complete=false;
- completed_documents=0;
- next_document_index=0;
- next_batch_index=1;
- total_documents;
- dataset manifest SHA;
- queue SHA.

После каждой успешной порции training progress обновляется:
- текущий epoch и epoch_complete;
- число обработанных документов;
- exclusive next_document_index;
- next_batch_index для следующей порции;
- dataset manifest SHA и queue SHA;
- статистика последнего batch: documents, sentences, surface occurrences, relation updates, new senses и composites.

На resume:
- каноническая SQLite DB удаляется вместе с WAL/SHM и заново восстанавливается из указанного RFS2 checkpoint;
- проверяется dataset manifest SHA;
- если есть DG_03 progress, проверяется queue SHA и восстанавливаются epoch/document/batch cursors;
- если progress говорит epoch_complete=true, стартует следующая эпоха с документа 0;
- если эпоха не завершена — обработка продолжается с next_document_index;
- для legacy DG_01/DG_02 checkpoint без DG_03 progress trainer начинает со следующей эпохи, так как старые реализации сохраняли checkpoint только на epoch barrier;
- work directories старее уже committed cursor очищаются. Неcommitted scratch текущей порции может быть удалён и создан заново; canonical RFS2 checkpoint является источником истины.

Незавершённая порция не считается committed. При остановке внутри неё повторно обрабатываются до requested_workers документов от последнего checkpoint. Поэтому заявленная верхняя граница повторной работы — одна порция, а не вся эпоха.

### 8.8. Atomic RFS2 checkpoint — что на самом деле атомарно

**[CODE]** write_checkpoint_atomic():
1. Строит latest.pending.rfs2 рядом с latest.rfs2.
2. Пишет в metadata training executor v0.3, config, requested/actual workers, checkpoint revision и полный progress cursor.
3. Создаёт SQLite snapshot через connection.backup().
4. Сохраняет snapshot как один U8 logical tensor hel.dynamic_domain_graph.sqlite, стандартный RFS2, deflate level 6, chunk max 4 MiB.
5. Создаёт pending FamilyGraph sidecar с revision epoch-XXXXXXXX-batch-XXXXXX и parent revision.
6. Открывает pending archive через RFS2Reader, проверяет полный integrity и round-trip training_progress.
7. Делает os.replace(pending_path, latest.rfs2).
8. Отдельно делает os.replace(pending_family, latest.family.json).
9. Только после успешного checkpoint удаляет worker scratch директорию.

**Нужно различать атомарность двух уровней:**
- атомарная транзакция SQLite обеспечивает целостность reducer batch в canonical graph;
- os.replace атомарно меняет имя архива latest.rfs2 на полностью сформированный новый archive;
- но пара latest.rfs2 + latest.family.json не заменяется одной общей файловой транзакцией: archive и sidecar — два последовательных os.replace. Между ними существует короткое окно, в котором новый archive уже опубликован, а sidecar ещё старый. При ошибке/сбое в этом окне FamilyGraph hash reference может не соответствовать archive. Resume trainer читает archive и может продолжить, но потребитель sidecar должен проверить digest и отказать на несовпадении. Это не следует описывать как атомарный cross-file commit.

**Lineage caveat:** каждый checkpoint имеет batch-specific checkpoint_revision и FamilyGraph parent_revision, но рабочие пути — один latest.rfs2 и один latest.family.json, которые перезаписываются. Эта ветка не сохраняет отдельный физический RFS2 архив для каждого revision. Parent labels образуют метаданные lineage, но сами предыдущие checkpoint payloads не остаются доступными в той же output folder как immutable history. Это отличается от RFS2 immutable revision lineage, описанной для HEL Fractal Instruct в более поздней ветке.

### 8.9. Что хранится в RFS2

Формат стандартного RFS2 2.0 не меняется. На каждый batch архив хранит:
- один логический tensor hel.dynamic_domain_graph.sqlite с полной SQLite snapshot;
- tensor dtype U8, shape равна размеру snapshot;
- chunk limit 4 MiB, codec deflate level 6;
- graph payload SHA-256 и размеры;
- checkpoint format/schema, executor id/version, training mode/update policy, actual/requested workers, model config, dataset manifest SHA, statistics;
- training_progress с queue SHA и mid-epoch cursor.

FamilyGraph sidecar фиксирует batch revision/parent revision, archive digest и typed refs на archive и U8 payload, а также model_executor node hel.dynamic_growth.cpu_graph.v3.

**Ограничение исполнения не изменилось:** executor_status остаётся declared_not_yet_registered_in_runtime. Ветвь продолжает напрямую вызывать HEL_DG_03_TRAIN.py и функции HEL_DG_02_EXECUTOR.py; generic ComputeGraphRuntime не получает зарегистрированный DG_03 handler. Нет новых .rfsrf операций, DOMAIN_REF semantics или native GPU execution.

### 8.10. Config, launcher и логи

Defaults HEL_DG_03_GROWTH.json:
- learning_rate 0.08;
- L2 0.015;
- min_sense_fit −0.12;
- sense promotion: 4 occurrences / 2 documents;
- pair promotion: 3 occurrences / 2 documents (с дополнительной проверкой support_count > 2 в model core);
- negative_samples 1;
- workers 8;
- epochs 3;
- checkpoint latest.rfs2;
- executor id hel.dynamic_growth.cpu_graph.v3, version 0.3;
- relation_weight_policy=deterministic_round_aggregate_sparse_gradient;
- in_epoch_weight_policy=updated_after_each_document_batch;
- growth_commit_policy=after_each_document_batch.

PowerShell launcher использует .venv-hel311\Scripts\python.exe, вызывает python -u -m experiments.HEL_DG_03_TRAIN, проверяет config/dataset/environment, поддерживает -Resume и пишет stdout/stderr через PowerShell append redirection *>> training.log. Поздний commit фиксирует сохранение лога при повторных сессиях. Requested и actual workers сохраняются раздельно в checkpoint metadata.

### 8.11. Совместимость и найденные эксплуатационные риски

**Поддерживаемый переход DG_01/DG_02 → DG_03:** старые checkpoint без training_progress принимаются как завершённые epoch-boundary checkpoints, и DG_03 начинает с epoch + 1. Это позволяет переходить на новую execution policy без потери уже завершённых эпох. Но численная training policy меняется (online SGD → DG_02 shard batches → DG_03 round aggregate); продолжение не является оптимизаторно-эквивалентным.

**Отсутствует строгий executor/config guard:**
- resume валидирует dataset manifest SHA и queue SHA, но не требует точного совпадения сохранённого training_executor_id/version, learning rate, L2, promotion thresholds и прочих hyperparameters с текущим config;
- можно загрузить DG_03 checkpoint с изменённой config и продолжить при новых параметрах;
- legacy trainer DG_02 (и DG_01) не проверяет executor version DG_03. Если им передать DG_03 checkpoint, они ориентируются на epoch и могут продолжить только со следующей эпохи, не обрабатывая незавершённый tail текущей DG_03 эпохи. Поэтому mid-epoch DG_03 checkpoints следует возобновлять только через DG_03 trainer.

**Ограничения производительности:**
- CPU-only; CUDA/GPU нет.
- Worker seeds копируют semantic state на каждую порцию; очередь повторно сканирует её префикс.
- Canonical reducer последовательный и должен дождаться самого медленного document worker.
- Один checkpoint создаётся на каждый batch и содержит snapshot всей SQLite DB, а не только delta. Чем больше graph/history, тем дороже каждый save/restore.
- 8x speedup не гарантируется и не измерен.

**Ограничения качества/роста:**
- Validation выполняется после завершения запрошенных эпох и измеряет только known_surface_rate; она не блокирует promotion, не управляет LR, не откатывает batch и не оценивает semantic correctness.
- Sense/composite growth всё ещё основан на occurrence/source thresholds, не на F0/F2 MDL novelty manager.
- Нет semantic split/merge/prune lifecycle, independent mutation gates, quality-triggered graph rollback или свободной генерации текста.
- RFS2 checkpoint — сохранение состояния графа и cursor, не автоматический quality rollback.

### 8.12. История 15 commits ветки — ключевые изменения

| Коммит | Что добавлено/исправлено |
|---|---|
| [5e1e5919](https://github.com/YearOR365/RFS2_Prototype/commit/5e1e5919) | Новый trainer с document queue, incremental batch reducer и resumable microbatch checkpoints |
| [7be745f7](https://github.com/YearOR365/RFS2_Prototype/commit/7be745f7) | В RFS2 metadata добавлены batch-specific revision, parent revision linkage и progress cursor |
| [48ee4919](https://github.com/YearOR365/RFS2_Prototype/commit/48ee4919) | Growth config для DG_03 policy |
| [2b41bc33](https://github.com/YearOR365/RFS2_Prototype/commit/2b41bc33) | Windows launcher |
| [3c823f9d](https://github.com/YearOR365/RFS2_Prototype/commit/3c823f9d), [838839d4](https://github.com/YearOR365/RFS2_Prototype/commit/838839d4) | Архитектурный документ и guide по mid-epoch resume |
| [743a355f](https://github.com/YearOR365/RFS2_Prototype/commit/743a355f) | Сохранена ссылка FamilyGraph на финальный latest.rfs2, несмотря на pending→final atomic swap |
| [de8e03bd](https://github.com/YearOR365/RFS2_Prototype/commit/de8e03bd) | Очистка pending snapshot/старых committed workdirs при resume |
| [9006d74a](https://github.com/YearOR365/RFS2_Prototype/commit/9006d74a) | Логи подготовки incremental batch и seed progress |
| [21654675](https://github.com/YearOR365/RFS2_Prototype/commit/21654675) | Документированы exact Windows dependencies |
| [95f7b9d8](https://github.com/YearOR365/RFS2_Prototype/commit/95f7b9d8) | Восстановление при orphan queue staging без потери unverified queue file |
| [47c1f01b](https://github.com/YearOR365/RFS2_Prototype/commit/47c1f01b) | Изменение update schedule: все worker relation events сведены в один global batch gradient per relation |
| [a8227c5d](https://github.com/YearOR365/RFS2_Prototype/commit/a8227c5d) | В checkpoint записан requested worker count |
| [6b06e75b](https://github.com/YearOR365/RFS2_Prototype/commit/6b06e75b) | Training log продолжается append-ом после resume |
| [86d79b1a](https://github.com/YearOR365/RFS2_Prototype/commit/86d79b1a) | Сохранены legacy absolute FamilyGraph artifact URI defaults |

### 8.13. Что заменено и чего DG_03 не делает

- Full-epoch reduction boundary DG_02 заменён на document-batch reduction/checkpoint boundary.
- Per-shard sequential mini-batch relation updates DG_02 заменены на один global aggregate gradient для каждого relation key на batch.
- До конца эпохи ждать для durable progress теперь не требуется; checkpoint создаётся после каждой порции.
- Модельная схема, доменные типы, параметры graph representation и общий worker executor DG_02 не заменяются.
- Это не incremental-only tensor/delta storage: каждый RFS2 checkpoint содержит полный SQLite snapshot.
- Это не immutable physical archive history: сохраняется один latest archive и один latest FamilyGraph sidecar.
- Это не общий RFS2 runtime integration; executor в sidecar объявлен, но не зарегистрирован.
- Это не quality-based rollback; validation остаётся coverage diagnostic.

### 8.14. Источники этой записи

- [Ветка HEL DG 0.3 Incremental Reducer](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28)
- [Сравнение 15 commits с DG_02](https://github.com/YearOR365/RFS2_Prototype/compare/248c022a08dd8f90a076dd782e747c28572d8709c0b53bf7ba8a0dc4b17736a3...86d79b1a5e24393bb89d034472916b4726c4c26885ae25d86a7b72539bb4185e)
- [DG_03 incremental reducer architecture](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28/docs/architecture/HEL_DG_03_INCREMENTAL_REDUCER_RU.md)
- [DG_03 Windows training guide](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28/docs/architecture/HEL_DG_03_TRAINING_GUIDE_RU.md)
- [DG_03 trainer](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28/experiments/HEL_DG_03_TRAIN.py)
- [DG_03 config](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28/experiments/HEL_DG_03_GROWTH.json)
- [DG_03 modified checkpoint model core](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28/experiments/HEL_DG_01_MODEL.py)
- [Reused DG_02 worker and reducer primitives](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28/experiments/HEL_DG_02_EXECUTOR.py)
- [DG_03 PowerShell launcher](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28/experiments/HEL_DG_03_RUN.ps1)

---

## 9. Следующая ветка аудита

Следующей будет feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28. Её нужно исследовать как продолжение DG_03: какие реальные resource budgets/probes/schedulers добавлены, учитываются ли RAM/CPU/SQLite/worker copy costs, как меняется выбор числа процессов и что происходит при ограничениях памяти. Отдельно проверить, не выдается ли static estimate за реальное runtime telemetry. После анализа раздел 9 будет записан в main.


## 9. Ветка 8 — HEL Fractal Dynamic Growth 0.4: Adaptive Resource Executor (CPU/RAM/VRAM, shared weights, optional CUDA reducer)

**Ветка:** [feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28)  
**Tip:** [f59207e01415](https://github.com/YearOR365/RFS2_Prototype/commit/f59207e01415a043c70f1792b108dec05270556411db51afba11708fabd230dd), 2026-12-28.  
**База:** DG_03 tip 86d79b1a5e24...  
**История:** 47 branch-only commits поверх DG_03, без коммитов позади базы; в compare — 4 новых файла, изменение общего HEL_DG_01_MODEL.py и существенное изменение HEL_DG_02_EXECUTOR.py (worker storage/merge).  
**Статус:** исходники, docs и финальные resource-planner changes статически проверены. Архитектурный документ и Windows guide прямо говорят: тесты и обучение на целевой Windows-машине не запускались. Не выдавать настройки Job Object, CUDA и speedup за прошедший acceptance.

### 9.1. Что DG_04 меняет относительно DG_03

DG_04 сохраняет graph ontology, relation objective и batch commit approach DG_03, но решает три эксплуатационные задачи:

1. Вместо фиксированного числа процессов планирует число workers по текущему CPU/RAM availability.
2. Убирает копирование большой таблицы feature_weights в каждую worker DB: во время parallel observation все workers читают одну canonical frozen table через SQLite read-only connection.
3. Разрешает использовать CUDA для batch arithmetic при обновлении sparse relation weights; SQLite graph/provenance merge остаются CPU.

DG_04 по-прежнему:
- не является нейронной HEL Fractal / Transformer;
- не вводит fixed width, layer stack, закрытый token vocabulary или fixed context window;
- использует surface/sense/context/composite domains и sparse scalar relation weights;
- выполняет единственный canonical SQLite reducer;
- фиксирует граф после каждой document batch порции;
- использует known_surface_rate как диагностическую validation metric, а не семантический quality gate.

Это execution/resource version HEL Dynamic Growth 0.4, не новая нейросетевая архитектура.

### 9.2. Точный ResourcePlan и измеряемые источники

experiments/HEL_DG_04_RESOURCE_EXECUTOR.py определяет ResourcePlan; он сохраняет отдельно:
- разрешённое число logical CPU и sampled CPU utilization;
- оценённые free CPU equivalents, CPU admission budget и Job CPU rate;
- total/free/75%-budget физической RAM;
- total/free/75%-budget системного committed memory;
- private commit основного Python coordinator;
- рассчитанный Windows Job memory cap;
- оценку RAM на worker и SQLite cache sizes;
- наличие CUDA, device index/name, total/free/budget VRAM и row chunk;
- итоговый enforcement status и warnings.

**CPU telemetry:**
- Число CPU учитывает process affinity: на Windows вызывается GetProcessAffinityMask, в Linux — sched_getaffinity, с fallback на os.cpu_count().
- System utilization измеряется через GetSystemTimes на Windows или /proc/stat в Linux; интервал выборки около 0.15 секунды.
- Если OS telemetry недоступна, fallback в коде использует оценку 15% busy. Это допущение, а не фактическое показание.
- CPU capacity оценивается по allowed logical CPUs × (1 − sampled utilization). Затем применяется configured 75% fraction.
- Для BLAS/OpenMP/MKL/OpenBLAS/NumExpr/VECLIB выставляется один native thread на процесс; PyTorch inter-op/intra-op threads также ограничиваются единицей, чтобы process-level parallelism не размножался внутренними thread pools.

Это sampled system-wide load, не точное измерение индивидуальной загрузки каждого worker или только CPU-affinity subset. План обновляется на batch boundary.

### 9.3. Физическая RAM и system commit — это два разных бюджета

Планировщик сознательно не смешивает available physical RAM и free system commit.

**Admission workers по RAM:**
- RAM budget = 75% текущей доступной физической памяти.
- Coordinator reserve = min(512 MiB, max(128 MiB, ram_budget / 8)).
- Worker memory estimate = max(384 MiB, 256 MiB + min(128 MiB, canonical_db_bytes / 8) + largest_document_utf8_bytes × 20).
- Worker count ограничивается usable_worker_ram // estimated_per_worker.
- Worker SQLite cache настраивается примерно в диапазоне 8–32 MiB на worker; canonical cache ограничен примерно 32–256 MiB.
- Оценка per-worker — эвристика из текущего размера базы и largest document, не измеренный реальный peak RSS каждого процесса.

**System commit / Windows Job memory:**
- Дополнительно считывается system commit limit/free commit (Windows GlobalMemoryStatusEx; Linux /proc/meminfo CommitLimit/Committed_AS, если доступны).
- Commit budget = 75% текущего свободного system commit.
- На Windows private committed memory coordinator считывается через PSAPI PrivateUsage.
- Если baseline измерен, абсолютный JOB_OBJECT_LIMIT_JOB_MEMORY задаётся как coordinator_private_commit + 75% free_system_commit. Это aggregate committed-memory cap всего process tree, а не физический RAM working-set cap.
- Если private commit coordinator неизвестен, hard commit cap отключается и это записывается в warning; physical-RAM worker admission остаётся.
- Если свободный commit budget на Windows ниже 64 MiB, planner отказывается запускать следующую batch.
- Если ранее установленный Job memory cap нельзя безопасно снизить к новому бюджету или baseline исчез при активном cap, batch/reducer не коммитится.

Таким образом, фраза «до 75% RAM» означает планирование по 75% текущей свободной физической RAM, а Windows Job Object memory cap — отдельный лимит committed virtual memory. Это не гарантия, что процесс никогда не превысит 75% всей установленной RAM.

### 9.4. Windows Job Object: где hard cap, а где только soft admission

**[CODE]** WindowsResourceJob создаёт Windows Job Object, задаёт:
- CPU rate control ENABLE | HARD_CAP;
- CpuRate в 1/10000 единицах, вычисленный из свободной доли CPU × configured fraction;
- JOB_OBJECT_LIMIT_JOB_MEMORY через JobMemoryLimit, когда committed-memory budget допустим;
- после настройки пытается включить текущий coordinator process в Job Object, чтобы spawned workers могли наследовать process-tree scope.

Внутри planner/лога различаются состояния:
- windows_job_cpu_and_memory_hard_caps — Windows подтвердила оба лимита;
- CPU hard cap без memory cap — CPU limit подтверждён, committed-memory limit не установлен/неподтверждён;
- soft_admission_only / soft_admission_only_non_windows — hard Job Object enforcement не действует.

Если назначить процесс в Job Object нельзя (например, несовместимая родительская Job policy), planner не выдаёт soft fallback за hard guarantee:
- число workers консервативно уменьшается до floor(75% × estimated idle logical CPUs);
- CPU worker budget может стать причиной отказа от новой порции, если не помещается хотя бы один целый worker;
- admission по RAM/cache и warnings сохраняются;
- hard aggregate process-tree CPU/commit cap при этом не подтверждён.

На Linux/non-Windows эта ветка не добавляет cgroups/rlimits. Там ресурсный planner — soft admission/sizing по telemetry, а не OS-enforced cap.

**Почему нет KILL_ON_JOB_CLOSE:** этот флаг не включён, поскольку coordinator сам находится в Job Object; финальные commits прямо отказались от kill-on-close варианта. Рабочие process pools завершаются/терминируются кодом ProcessPoolExecutor на обычном завершении, Ctrl+C и обрабатываемой ошибке. Поэтому не следует описывать закрытие Job Object как безусловный механизм принудительного завершения всех дочерних процессов при любом виде аварийного завершения ОС/процесса.

### 9.5. Adaptive worker count и фактическая batch sizing

В конфиге HEL_DG_04_GROWTH.json:
- workers=auto;
- maximum_workers=64;
- epochs=3;
- learning_rate=0.08, L2=0.015;
- sense promotion 4 occurrences / 2 documents;
- pair promotion 3 occurrences / 2 documents, при дополнительной проверке support_count > 2;
- один negative sample.

ResourcePlanner.plan_batch() ограничивает worker count минимумом из:
- maximum_workers;
- requested count или auto maximum;
- рассчитанного CPU capacity;
- RAM worker capacity;
- количества доступных документов.

_plan_batch() сначала получает capacity без загрузки большой порции очереди, затем читает соответствующее количество целых documents, пересчитывает план по реальным размерам документов и обрезает batch по последнему worker count. Один документ назначается одному worker; документы не режутся на случайные фрагменты.

**75% — максимум admission budget**, не целевая загрузка. Planner не пытается специально занять 75% CPU/RAM/GPU. Если ресурсы/документы не позволяют, batch уменьшается; если RAM не допускает одного worker, поднимается ошибка до запуска порции.

### 9.6. Главное изменение памяти: shared read-only feature_weights

DG_03 создавал каждую worker DB как SQLite seed с копией всей feature_weights таблицы. В DG_04 это устранено.

**Новая схема:**
- create_worker_seed_shared() создаёт приватную SQLite DB для worker, но копирует только mutable graph indexes и domains: meta, non-context domains, surface index, senses, composites, sense candidates, source identities.
- feature_weights не копируется.
- HELDG04WorkerGraph открывает canonical database по SQLite URI mode=ro, выставляет PRAGMA query_only=ON и читает базовые relation weights из общего feature_weights через _feature_weight().
- Worker пишет свои локальные positive/negative relation events и graph observations в приватную DB.
- Все worker processes одной порции видят один и тот же замороженный canonical relation state: canonical DB не меняется, пока workers не завершатся и reducer не начнёт commit.
- Это исключает многомиллионную копию relation table на каждый worker и снижает повторные seed/write costs.

Это не общий writable shared-memory graph и не несколько concurrent SQLite writers. Worker DB остаётся приватной; shared relation store — только read-only. Один canonical writer по-прежнему сводит изменения последовательно.

### 9.7. Отдельная оптимизация reducer: bounded CPU/CUDA gradient chunks

apply_relation_events_resource_aware() обновляет relation weights после merge:

1. На relation event table создаётся индекс (domain_id, role, feature_domain_id, shard_id).
2. Временная таблица агрегирует positive/negative mass и counts для relation keys.
3. События извлекаются отсортированными chunks, соединяются с текущими canonical feature weights.
4. NumPy arrays формируются для positive/negative masses, counts и current weights.
5. Если CUDA доступна и allocator cap успешно настроен, массивы переводятся в float32 torch tensors на GPU; считается sigmoid, sparse batch gradient и clipped new weight.
6. Результат возвращается на CPU и записывается обратно через SQLite UPSERT.
7. Если CUDA chunk выбрасывает exception, текущий и последующие chunks переходят на NumPy CPU fallback; canonical reducer transaction остаётся fail-closed.
8. После успешного прохода временная таблица и relation event rows очищаются.

Формула relation learning та же aggregate batch policy DG_03:

g = (P × (1 − sigmoid(w)) − N × sigmoid(w)) / M − L2 × w

w_new = clamp(w + learning_rate × g, −8, +8)

**Chunk memory sizing:**
- CPU row count ограничивается RAM budget: max(16,384, min(524,288, ram_budget_bytes / 512)).
- CUDA row count оценивается по free-VRAM budget: max(16,384, min(1,048,576, gpu_budget_bytes / 64)).
- Реальный batch rows — ограниченный минимум этих бюджетов.
- Если GPU недоступна, свободной VRAM внутри 75% budget меньше 128 MiB или PyTorch allocator cap не устанавливается, backend становится NumPy CPU.

**Точная граница GPU:** только числовой sparse relation-gradient arithmetic. Tokenization/surface parsing, contexts, domain IDs, provenance, SQLite reads/writes, worker graph mutations и canonical reducer всё ещё CPU. Это не GPU-модель HEL и не native RFS2/Fractal compute kernel.

### 9.8. Повторный resource plan на границе reducer

ResourcePlanner обновляет показатели:
- перед каждой document batch;
- после завершения worker processes, перед canonical reducer.

После worker phase он **не меняет уже отработавший worker count**, а пересчитывает текущие CPU/RAM/system commit/VRAM budgets, Job limits и допустимый reducer chunk size. Это позволяет учитывать память/VRAM, занятую другими приложениями за время обработки документов, и выбирать безопасный chunk size для reducer.

Если refresh не может подтвердить обновление CPU hard cap, обнаружено неизвестное baseline при активном memory cap или старый Job memory cap выше нового допустимого бюджета, batch остаётся незафиксированным и может быть повторён с последнего RFS2 checkpoint.

### 9.9. Worker seed, native threads и interruption handling

- Подготовка worker seeds выполняется отдельным bounded ProcessPoolExecutor и использует spawn.
- Одновременно worker processes ограничиваются выбранным планом.
- В каждом процессе native BLAS/OpenMP thread count равен одному, чтобы не получить oversubscription workers × native_threads.
- При исключении/Ctrl+C процессный пул вызывает terminate_process_pool() перед возвратом ошибки; canonical graph не должен получить частично обработанную worker batch.
- Рабочая папка batch сохраняется при ошибке для диагностики и возможного reuse.

Финальный commit f59207e0 добавил проверку **полностью завершённых worker shards** после прерывания:
- сверяется точное содержимое сохранённого input document;
- выполняется SQLite PRAGMA integrity_check;
- training_sources должен содержать ровно один row с ожидаемыми source ID/hash/language/split/epoch/byte_count;
- проверяется наличие document context и relation event table;
- только если все worker DB порции подтверждены, DG_04 повторно использует их и пропускает ingestion; если какая-то shard неполная/неверная, старый workdir сохраняется под .preserved[.N], затем batch выполняется заново.

Это позволяет не пересчитывать документные observations, если все shard databases завершились, а прерывание произошло до canonical reducer/checkpoint. Однако это не общий resume из любой частично записанной БД; проверяются конкретные условия integrity/provenance/context/event table.

### 9.10. RFS2 checkpoint и telemetry artifact

**[CODE]** Storage/graph schema DG_01–DG_03 не заменяются:
- стандартный RFS2 2.0;
- один logical tensor hel.dynamic_domain_graph.sqlite;
- U8 SQLite snapshot, deflate level 6, max chunk 4 MiB;
- metadata фиксирует executor hel.dynamic_growth.cpu_graph.v4, version 0.4, training_execution_mode, relation/update policy, requested/actual workers, resource policy и progress cursor;
- FamilyGraph sidecar указывает на archive + SQLite payload и model_executor node с этим executor id;
- executor_status остаётся declared_not_yet_registered_in_runtime: DG_04 trainer вызывает Python/SQLite executor напрямую, не через generic ComputeGraphRuntime.

Перед публикацией новый архив создаётся как latest.pending.rfs2, проверяется RFS2Reader.verify_integrity(), и проверяется round-trip progress/revision metadata; затем os.replace подменяет latest.rfs2. Sidecar latest.family.json подменяется отдельно, а resources.latest.json записывается отдельной atomic JSON helper. Поэтому:
- тело RFS2 archive проверено до публикации;
- latest.rfs2 замещается целиком, не пишется поверх незавершённого файла;
- **archive + FamilyGraph sidecar + resources.latest.json не являются одной cross-file atomic transaction**;
- в output по умолчанию остаётся один latest.rfs2 и актуальный sidecar/telemetry, а не физически сохранённые архивы каждой ревизии.

resources.latest.json отдельно содержит checkpoint_revision, training_progress, полный resource_plan, worker count/requested mode и caps CPU/RAM/GPU. Это диагностический sidecar, не замена RFS2 и не independent quality report.

### 9.11. Resume, dataset compatibility и validation

Resume остаётся mid-epoch через DG_03 training_queue.jsonl, queue SHA и next_document_index/next_batch_index. DG_04 поддерживает старые DG_01/02/03 epoch-boundary checkpoints, а также DG_03-compatible progress cursor, если dataset manifest SHA и queue SHA совпадают.

Как и в DG_03, trainer не требует строгого совпадения всех сохранённых hyperparameters/executor policy с каждым новым config. Поэтому storage compatibility не гарантирует идентичность training semantics; использовать следует именно trainer этой ветки, а не автоматически откатываться к старому DG_01/DG_02 update schedule.

После epochs выполняется только evaluate_validation() → known_surface_rate по RU/EN/ZH. Эта метрика:
- считает известные surface forms;
- не оценивает правильность sense disambiguation;
- не проверяет фактическую полезность composite domains;
- не проверяет смысловую точность evidence retrieval;
- не принимает/отклоняет изменения и не выполняет quality-based rollback.

DG_04 не реализует F0/F2 MDL novelty manager, semantic split/equivalence merge/prune, независимые mutation quality gates или полноценный automatic quality rollback.

### 9.12. Что именно добавлено — 47 commits, сгруппированные по функциям

| Коммиты / этап | Изменение |
|---|---|
| 7f5cb3e0, e6a704f1 | Adaptive CPU/RAM/GPU planner, shared-weight worker executor, merge progress hooks |
| 5e34d3a7, 53e98c07, c2295e4e, 593916bf | Автоматический DG_04 trainer, re-plan перед reducer, динамический RAM/VRAM refresh |
| 4f8cb615, 16759cee, 877f0cba, 41d11b15, 07f8ad83 | Resource API hardening, CPU sizing, thread caps, resource telemetry sidecar и Windows launcher |
| 1d4f5313, f73ddda5, fb284687 | GPU fallback logging, reducer resource refresh, optional CUDA gradient backend и FamilyGraph capabilities |
| eb2d0506, 4c65f98e, a19d1c13, df954dea, e65240fc, fd447ab5 | Affinity-aware CPU limits; отдельный учёт physical RAM vs committed memory; commit telemetry |
| 7a059609, cb94ab89, dbcab00f | Документация различий RAM/commit и смыслов budget |
| 11aed6fa, fcb0ebcd, 670ca234, 627cd20b, a3337988, 888e39f0, 67594535, be578336 | Не округлять GPU/Job caps выше бюджета; снижать workers без hard CPU enforcement; fail-closed при невозможности обновить CPU/memory hard cap; cap на coordinator baseline + free commit |
| b7cf50bc, 13dc68af, f440a05d, ced49c58, d7d0590b, affeac41 | Исследованы orphan worker/Job Object lifecycle; kill-on-close исключён, добавлена явная termination worker pools на interrupt/failure |
| 246beed7, 50ddeccb, 55cb263e, 697eeefa, 4714b04a | Сохранение uncommitted scratch; обработка unknown coordinator commit baseline; fail-closed если commit telemetry исчезает; документированы enforcement states |
| f59207e0 | Исправлены sense promotion import/resume и повторное использование валидных committed worker shards |

Дополнительные коммиты ветки включают configuration/PowerShell compatibility и отдельные исправления диагностики; полные 47 commits остаются видны в [compare DG_03 → DG_04](https://github.com/YearOR365/RFS2_Prototype/compare/86d79b1a5e24393bb89d034472916b4726c4c26885ae25d86a7b72539bb4185e...f59207e01415a043c70f1792b108dec05270556411db51afba11708fabd230dd).

### 9.13. Что заменено и чего DG_04 не делает

**Заменено/добавлено относительно DG_03:**
- фиксированный worker number заменён автоматическим CPU/RAM admission planner, max_workers до 64;
- копирование всей feature_weights в каждую worker DB заменено общей frozen read-only SQLite source;
- один fixed native thread policy предотвращает oversubscribed BLAS/OpenMP defaults;
- relation batch gradient получил bounded chunks и optional CUDA/NumPy backend;
- добавлен Windows Job Object CPU hard cap и committed-memory hard cap там, где ОС принимает assignment/limits;
- статический план заменён повторным telemetry sampling на каждой порции и перед reducer;
- добавлено reuse полностью подтверждённых worker shards после прерывания до reducer.

**Не изменено:**
- SQLite schema/domains/sparse relation learning objective DG_03;
- один canonical writer и sequential graph mutation;
- RFS2 Archive format 2.0, один U8 SQLite payload, FamilyGraph semantics;
- document queue и mid-epoch cursor/resume.

**Не реализовано/не доказано:**
- DG_04 не запускает SQLite semantic graph или whole model на GPU; CUDA ограничена gradient chunks.
- На non-Windows hard process-tree resource caps отсутствуют.
- Job Object hard caps зависят от successful assignment/update и не должны предполагаться только по конфигу.
- Worker memory estimator — эвристика; 75% — admission ceiling, а не математическая гарантия соблюдения реального peak RSS.
- Не доказано ускорение на GTX1650, 8x CPU speedup или качество модели; training/target Windows acceptance не запускались.
- Нет semantic quality gate и automatic rollback; есть resumable RFS2 persistence, не quality-based recovery.
- Нет общего registered ComputeGraphRuntime executor для DG_04; sidecar пока декларирует executor.
- Нет generic RFSRF DOMAIN_REF/TRANSFORM/RESIDUAL interpreter или native Fractal kernels.

### 9.14. Источники этой записи

- [Ветка HEL DG 0.4 Resource-Aware](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28)
- [Сравнение 47 commits с DG_03](https://github.com/YearOR365/RFS2_Prototype/compare/86d79b1a5e24393bb89d034472916b4726c4c26885ae25d86a7b72539bb4185e...f59207e01415a043c70f1792b108dec05270556411db51afba11708fabd230dd)
- [DG_04 resource architecture](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28/docs/architecture/HEL_DG_04_RESOURCE_AWARE_EXECUTOR_RU.md)
- [DG_04 Windows training guide](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28/docs/architecture/HEL_DG_04_TRAINING_GUIDE_RU.md)
- [DG_04 resource executor](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28/experiments/HEL_DG_04_RESOURCE_EXECUTOR.py)
- [DG_04 trainer](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28/experiments/HEL_DG_04_TRAIN.py)
- [DG_04 config](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28/experiments/HEL_DG_04_GROWTH.json)
- [DG_04 PowerShell launcher](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28/experiments/HEL_DG_04_RUN.ps1)
- [Shared worker core](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28/experiments/HEL_DG_02_EXECUTOR.py)
- [RFS2 checkpoint/model core](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28/experiments/HEL_DG_01_MODEL.py)

---

## 10. Следующая ветка аудита

Следующей по доступной HEL execution/model line будет feature/hel-fractal-generator-01-graph-decoder-2026-12-28. Нужно проверить, как генератор получает context/evidence, строит graph decoder, что в нём реально обучается и что остаётся retrieval/template/rule execution; отдельно проверить RFS2 storage, checkpoint, validation, trainability и lineage. Не следует считать graph decoder частью DG_04 автоматически: сначала сравнить branch ancestry и фактические исходники. После разбора раздел 10 будет записан в main.


## 10. Ветка 9 — HEL DG 0.5 Graph Text Generator: read-only autoregressive continuation over the sparse graph

**Ветка:** [feature/hel-fractal-generator-01-graph-decoder-2026-12-28](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-generator-01-graph-decoder-2026-12-28)  
**Tip:** [49d9ccfdde5e](https://github.com/YearOR365/RFS2_Prototype/commit/49d9ccfdde5e0c337ceed9f7849c87b2775fc100ceb6ce30e158813b3910dac7), 2026-12-28 11:51:11 UTC.  
**База:** DG_04 tip f59207e01415... Compare показывает ровно **7 branch-only commits**, без commits позади базы; добавлены три файла, существующие trainer/model/storage/executor файлы не изменены.  
**Статус:** статически проверены 523 строки генератора, PowerShell launcher и architecture note. Документ ветки сообщает: tests и запуск на целевой Windows-машине не выполнялись. Поэтому качество/грамматическая корректность генерации не подтверждены.

### 10.1. Суть версии — что добавлено

DG_05 добавляет первый autoregressive text continuation path к HEL Dynamic Growth graph. Он не обучает новую нейросеть и не меняет graph state; использует уже обученные directed relation weights, PRECEDES counts, surface/sense/composite domains и boundary EOS.

Это **graph text generator**, а не полноценный neural decoder:
- нет Transformer decoder/attention/KV cache;
- нет отдельной token embedding/LM head;
- нет next-token cross-entropy training;
- нет отдельной grammar model;
- нет новых trainable parameters;
- нет нового обучения после генерации.

Главное изменение относительно DG_04 — появился путь от обученного графа к последовательности текста. DG_01–DG_04 строили/reduced/recovered graph; DG_05 считывает его и выдаёт новые комбинации learned units.

### 10.2. Read-only access и схема данных

Код: experiments/HEL_DG_05_GENERATOR.py, class HELGraphTextGenerator.

Constructor:
- принимает путь к SQLite database file и language ru/en/zh;
- открывает SQLite URI mode=ro;
- устанавливает PRAGMA query_only=ON и busy_timeout=15000;
- проверяет graph_format = HEL-FRACTAL-DYNAMIC-DOMAIN-GRAPH и graph schema version 2;
- считывает языкоспецифичный boundary domain с label EOS;
- кеширует domains, active senses, composite pairs, sense→surface lookup и recursive expansions.

Генератор не меняет canonical graph:
- не создаёт tables;
- не обновляет relation weights;
- не продвигает senses/composites;
- не создаёт checkpoint;
- не меняет RFS2 archive или FamilyGraph sidecar.

**Важная граница RFS2:** генератор принимает SQLite file path, по умолчанию experiments/hel_dynamic_growth_04/domain_graph.sqlite3. Он не открывает .rfs2 archive через RFS2Reader и не извлекает U8 SQLite payload самостоятельно. Для генерации требуется уже доступная/restored working SQLite DB. RFS2 checkpoint остаётся отдельным способом переносить/persist graph snapshot; в DG_05 нет нового archive/provider/ComputeGraphRuntime adapter.

### 10.3. Prompt и выбор начального graph unit

Prompt сегментируется тем же normalize_surface/tokenize_surface logic, что использовалась для Dynamic Growth:
- Unicode normalization/casefold;
- lexical and punctuation surfaces;
- каждый prompt unit ищется в surface_index по выбранному language;
- неизвестные промежуточные токены записываются как None и пропускаются при context scoring;
- последний lexical token обязан присутствовать в graph выбранного языка, иначе генератор возвращает конкретную ошибку вместо случайного fallback;
- trailing punctuation после последнего lexical token отбрасывается при выборе generation anchor.

Это означает, что генератор не начинает с произвольного OOV token. Seed должен завершаться известной surface form.

### 10.4. Из каких сигналов собирается score следующего unit

Для текущего domain id генератор строит source variants:
- surface domain сам;
- плюс до 8 active sense domains, отсортированных по support_count DESC, sense_id ASC;
- composite domain остаётся собственным owner id.

**Сигнал 1 — выученные directed right relation weights.**
SQL выбирает feature_weights для:
- source owner IDs из текущего surface + senses;
- role = right;
- target kind surface того же языка;
- либо boundary EOS того же языка;
- либо composite domain.

Запрос ограничен первыми 512 строками, отсортированными по weight и positive_count. Для candidate складывается:
score_right = weight + 0.025 × log1p(positive_count) − 0.01 × log1p(negative_count).

Если один candidate достигнут через несколько source variants, используется максимальный score. Смысл: relation weight даёт основной learned signal, counts слегка корректируют confidence/frequency.

**Сигнал 2 — PRECEDES graph edges.**
Дополнительно считываются самые частые outgoing PRECEDES edges (limit 128). Sense target маппится обратно к наблюдаемой surface unit. Count-based score:
score_precedes = 0.18 × log1p(edge_count).
Для каждого candidate итоговый direct score — максимум из learned right weight score и PRECEDES count score. Это не сумма независимых evidence signals.

Кандидаты должны соответствовать выбранному языку. Composite language проверяется рекурсивно по обоим дочерним domains; cycle guard исключает рекурсивное зацикливание.

### 10.5. Context reranking по dyadic left shells

После direct candidate lookup:
- candidates сортируются по direct score;
- для context re-ranking берутся максимум 96 candidate IDs;
- если EOS есть среди direct candidates, он обязательно добавляется в context candidate set, даже если оказался ниже 96-го места;
- для prompt/output history выбираются left features на расстояниях 1, 2, 4, 8, 16, … до длины истории;
- роли: left для distance=1, затем left@2, left@4, left@8 и т.д.;
- важность каждого shell = 1 / sqrt(distance);
- для surface candidate проверяются также его active sense owner IDs;
- для каждой candidate собираются выученные feature_weights по matching history domain/role;
- если для candidate/role найдено несколько весов, используется максимум для этой роли;
- итоговый context score — weighted average доступных left weights с dyadic importance.

Финальный score:
score = direct_score + context_strength × context_score.

Default context_strength=0.25. Это retrieval/reranking learned relation weights, не attention over token embeddings и не learned transformer decoder.

### 10.6. Sampling, repetition penalty, EOS и разворачивание composites

Sampling:
- candidate score корректируется штрафом повторов по последним 12 generated/history unit IDs; каждые повторения снижают score на 0.28, максимум на 3 occurrence (penalty до 0.84);
- EOS запрещён, пока не выполнено minimum_tokens (default 3);
- candidates с пустым surface expansion исключаются;
- candidates сортируются по скорректированному score, затем ограничиваются top_k (default 20);
- score делится на temperature (default 0.8), применяется numerically stabilized exponential weight и random.choices();
- random seed default 42 обеспечивает воспроизводимую выборку при одинаковом SQLite graph state и параметрах.

Если выбран composite domain, он рекурсивно разворачивается через таблицу composites в left/right descendants до surface forms. Это позволяет одному generated unit выдавать несколько слов/символов. Максимальный limit max_tokens (default 40, CLI upper bound 512) считает generated graph units, а не обязательно число визуальных слов.

EOS — boundary domain. Генератор может остановиться:
- на learned_sentence_end;
- при отсутствии outgoing right/PRECEDES candidates;
- при отсутствии language-compatible/surface-expandable candidates;
- при исчерпании max_tokens.

### 10.7. Вывод текста и языковые границы

_append_piece() реализует базовое поверхностное форматирование:
- не добавляет пробел перед punctuation/closing brackets/closing quotes;
- не добавляет пробел после opening brackets/quotes;
- для китайского языка куски конкатенируются без принудительных пробелов;
- для ru/en между обычными surface pieces добавляется пробел, если его нет на границе.

Это простая output spacing policy, не tokenizer detokenization model и не grammar engine. Китайский отдельный commit исправил вставку пробелов между generated units без пробелов.

Результат включает:
- итоговый text;
- continuation как срез после исходного prompt;
- generated_units и generated_words;
- stop_reason, language, graph_schema, database path.

stderr печатает diagnostics и database_read_only=true. Exit code 2 означает ноль выданных units; ошибки SQLite/format/prompt приводят к exit code 1.

### 10.8. Что генератор не делает и как его следует оценивать

Он не запрашивает context_records, чтобы извлечь и перепечатать готовые sentence strings. Новые последовательности строятся по directed relation graph и recursive composite expansion; это не sentence retrieval output.

При этом quality limits существенны:
- переходы выбираются из существующих learned outgoing edges; нет полноценного открытого vocabulary или свободного lexical generation;
- если последний seed token неизвестен, fallback отсутствует;
- модель не проверяет subject/verb agreement, syntactic roles, tense, referents, factual consistency или discourse;
- left-context reranking использует только dyadic shells и sparse scalar relation weights;
- нет learned LM probability distribution или token-level cross-entropy objective;
- EOS learned as boundary transition, но принудительный grammatical sentence ending не гарантирован;
- result diversity/repetition/sentence quality не измеряются автоматически;
- документация рекомендует отдельно измерять repeatability, sentence-boundary accuracy, diversity, coherence и prompt adherence, но в этой ветке нет runnable evaluator для этих метрик.

Поэтому DG_05 — важный переход от graph retrieval к graph-conditioned continuation, но не полноценная conversational assistant и не доказательство качественной языковой генерации.

### 10.9. История 7 commits ветки

| Коммит | Что добавлено/изменено |
|---|---|
| [f981a799](https://github.com/YearOR365/RFS2_Prototype/commit/f981a799) | Добавлен read-only HEL graph text generator |
| [642369a6](https://github.com/YearOR365/RFS2_Prototype/commit/642369a6) | PowerShell launcher |
| [a0be2ed1](https://github.com/YearOR365/RFS2_Prototype/commit/a0be2ed1) | Architecture note и статус экспериментального генератора |
| [d690bb39](https://github.com/YearOR365/RFS2_Prototype/commit/d690bb39) | Китайские generated units больше не разделяются вставленными пробелами |
| [6150d40d](https://github.com/YearOR365/RFS2_Prototype/commit/6150d40d) | Numeric arguments сериализуются с InvariantCulture |
| [ebf71257](https://github.com/YearOR365/RFS2_Prototype/commit/ebf71257) | Context reranking ограничен 96 candidates; проверяется minimum generation length |
| [49d9ccfd](https://github.com/YearOR365/RFS2_Prototype/commit/49d9ccfd) | PowerShell использует fully-qualified invariant culture |

### 10.10. Что добавлено/заменено и чего нет

- DG_05 добавляет только генерацию и launcher/documentation; graph ontology, trainer, relation weights, RFS2 format и checkpoint не изменены.
- Все чтения SQLite read-only; при генерации graph не обучается и не мутирует.
- RFS2 не расширен: генератор не открывает .rfs2 напрямую, не использует .rfsrf/DOMAIN_REF/TRANSFORM и не регистрирует executor в generic ComputeGraphRuntime.
- Transformer/attention/LM head/AdamW отсутствуют; отдельного neural decoder не появилось.
- Нет benchmark, тестового набора генерации, quality gate или proof-of-quality: запуск на целевой Windows-машине не выполнялся по статусу ветки.

### 10.11. Источники этой записи

- [Ветка HEL DG 0.5 Graph Text Generator](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-generator-01-graph-decoder-2026-12-28)
- [Сравнение 7 commits с DG_04](https://github.com/YearOR365/RFS2_Prototype/compare/f59207e01415a043c70f1792b108dec05270556411db51afba11708fabd230dd...49d9ccfdde5e0c337ceed9f7849c87b2775fc100ceb6ce30e158813b3910dac7)
- [DG_05 graph generator design](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-generator-01-graph-decoder-2026-12-28/docs/architecture/HEL_DG_05_GRAPH_TEXT_GENERATOR_RU.md)
- [DG_05 generator source](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-generator-01-graph-decoder-2026-12-28/experiments/HEL_DG_05_GENERATOR.py)
- [DG_05 PowerShell launcher](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-generator-01-graph-decoder-2026-12-28/experiments/HEL_DG_05_GENERATE.ps1)

---

## 11. Следующая ветка аудита

Следующей будет feature/hel-fractal-instruct-rfs2-2026-12-28. Это отдельная neural instruction-model line; её нужно изучить независимо от Dynamic Growth graph generator: архитектуру causal model, training objective, tokenizer/byte representation, context handling, optimizer, adaptation/growth, RFS2 lineage/checkpoint/recovery, generation/evaluation and branch evolution. Не считать, что DG_05 graph generator стал decoder-ом этой модели без доказательств ancestry и source changes. После разбора раздел 11 будет записан в main.


## 11. Ветка 10 — HEL Fractal Instruct Causal v1: byte-level instruction LM with recursive causal context pyramid

**Ветка:** [feature/hel-fractal-instruct-rfs2-2026-12-28](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-instruct-rfs2-2026-12-28)  
**Tip:** [b6935291658d](https://github.com/YearOR365/RFS2_Prototype/commit/b6935291658d001ecf16884a39b304526e119be8116e6b715f34ac8bd8763256), 2026-12-28 20:09:00 UTC.  
**Прямая база:** commit [7a6e09fbb1ed](https://github.com/YearOR365/RFS2_Prototype/commit/7a6e09fbb1edf6979eb11e6e0732385379e3d164310d0e9e9f1bd14e1fedb02f) — tip feature/hel-elastic-fractal-rfs2-2026-12-28. Первый instruct commit e3605fd85127 имеет именно этот parent.  
**История:** 58 branch-only commits поверх Elastic Fractal; compare показывает 7 добавленных файлов и одно маленькое изменение rfs2/hel_native_store.py. Это отдельная causal/instruction model line, построенная на более ранней RFS2 native store infrastructure, а не переименованный Dynamic Growth или DG_05 generator.  
**Что реально добавлено:** model, RFS2 dataset preparer, train loop, checkpoint/optimizer/RNG persistence, causal incremental generation, gated append-only width/rank growth, optional read-only DG_05 memory evidence.  
**Статус проверки:** исходники, storage API, data preparation, config, trainer, generator и коммит-история статически изучены. Наличие кода и профиля GTX1650 не является доказательством завершённого training acceptance на пользовательской машине; для аппаратной производительности/качества нужны actual training logs.

### 11.1. Позиция этой модели среди предыдущих HEL-линий

Эту ветку нельзя объединять с тремя уже изученными направлениями:

- **HEL Fractal Learning Engine 0.1** — pure recursive byte-composition prototype с FractalGraphFlow и multi-scale next-byte loss, без self-attention.
- **HEL Fractal 0.2 shared-kernel 200M** — единое fractal state width 4080 и глобально shared matrices/operators, также без Transformer-style attention.
- **HEL Dynamic Growth 0.1–0.5** — SQLite graph of surfaces/senses/contexts/composites и sparse scalar relation learning; DG_05 выбирает graph continuation.
- **HEL Fractal Instruct Causal v1** — собственная autoregressive byte language model: learned recursive context summaries **и causal multi-head attention**, instruction answer masking, AdamW, model growth и native immutable RFS2 checkpoint lineage.

Это одна из первых веток в рассмотренной истории, где fractal mechanism стал частью полноценной обучаемой causal instruction LM. При этом FractalMerge — не вся модель: attention, FFN, embedding, LayerNorm и LM head являются отдельными обычными neural modules.

### 11.2. Архитектура HEL Fractal Instruct

**[CODE]** Основная реализация: hel/fractal_instruct.py; architecture id и storage format — HEL-FRACTAL-INSTRUCT-CAUSAL-v1.

Базовая конфигурация из HEL_FRACTAL_INSTRUCT_GTX1650.json:

| Параметр | Значение |
|---|---:|
| Embedding/model width | 384 |
| Attention heads | 6 |
| FF multiplier | 3 |
| Initial fractal causal blocks | 4 |
| Fractal rank каждого base block | 96 |
| Dropout | 0.05 |
| Training window | 384 bytes |
| Base steps | 8,000 |
| Growth rounds | 2 |
| Steps per growth candidate | 1,200 |
| Growth width increment | 48 |
| Growth rank increment | 16 |

По числу tensor elements из FractalCausalBlock/config базовая модель имеет примерно **6,418,948 trainable parameters**. Это арифметика форм по исходному коду, а не runtime benchmark. Принимаемый рост увеличивает width и rank очередного блока; архитектурная политика не задаёт глобальный hard depth/width ceiling, но фактические ресурсы ограничиваются per-run admission budget.

**Byte vocabulary:**
- IDs 0–255 — исходные UTF-8 bytes;
- EOS_ID=256;
- BOS_ID=257;
- PAD_ID=258;
- размер выходного vocabulary — 259.
Нет BPE, SentencePiece или отдельного subword tokenizer. Prompt/answer передаются в модель как UTF-8 byte stream.

### 11.3. Один FractalMerge на блок — композиция по всем узлам и масштабам

Каждый FractalCausalBlock содержит собственный FractalMerge. Внутри этого блока тот же merge law применяется к каждому complete aligned binary subtree на всех уровнях; отдельной матрицы на каждый token position или внутренний node нет.

Для children left/right строится общий relation vector:

joined = left*r0 + right*r1 + (left*right)*r2 + (left+right)*r3

Далее:
- left_factor имеет shape [rank, width];
- right_factor имеет shape [width, rank];
- relations — четыре обучаемых channel-wise коэффициента;
- один bias width;
- low-rank projection joined → rank → width;
- результат tanh(...) × 2^-0.5.

Это low-rank shared operator, но он не общий для всей модели: каждый causal block имеет свой FractalMerge, соответствующий ширине/рангу именно этого блока.

### 11.4. Causal context pyramid и event ordering

Для входной последовательности длиной N bytes block строит:
- уровень 0: N raw byte states;
- уровень 1: floor(N/2) pair summaries;
- уровень 2: floor(N/4) summaries;
- дальше — все полные aligned binary subtrees, пока длина уровня не станет меньше 2.

События получают:
- right-edge timestamp — позицию последнего byte, вошедшего в subtree;
- recursive level — глубину объединения;
- sinusoidal time encoding;
- 0.25 × sinusoidal level encoding.

Позиция не хранится в learned embedding table фиксированной длины: _sinusoidal() вычисляет encoding для произвольных positions/levels.

**Causality — важный контракт:**
- все raw tokens и summaries сортируются по timestamp stable sort;
- raw token на right edge расположен раньше summary events с тем же timestamp;
- causal attention mask допускает только event keys, расположенные не позже текущего query event;
- следовательно, summary, заканчивающийся на позиции t, не может изменить prediction raw token t, но будет доступен более поздним tokens;
- в incremental generation новые raw token и все summary carry events добавляются/обрабатываются по одному в том же порядке.

Это не просто pooling контекста в начале модели; summary nodes становятся отдельными time-stamped events в causal attention sequence.

### 11.5. Полная структура FractalCausalBlock

Порядок вычисления по коду:

1. input_projection: Identity, когда input width совпадает с текущим block width; Linear при расширении между growth blocks. Для expansion matrix и bias изначально устроены так, чтобы сохранить общий предыдущий каналовый путь.
2. FractalMerge: строит complete aligned subtree events.
3. sinusoidal(time) + 0.25 × sinusoidal(level) добавляется к events.
4. Pre-attention LayerNorm.
5. QKV linear projection и split по attention heads.
6. Causal scaled dot-product multi-head self-attention по всем доступным events.
7. Attention output projection + scaled residual.
8. Pre-FF LayerNorm.
9. GELU feed-forward width → width*ff_mult → width.
10. Второй scaled residual.
11. Наружу возвращаются hidden states соответствующих raw token events; internal summary events используются как context K/V.

У каждого block есть отдельный обучаемый scalar residual_scale, применяемый к attention и FFN residual branches.

**Attention остаётся полноценным causal attention.** Ветка не заменяет его одним fractal tree. Fractal summary events увеличивают контекстные представления и дают attention возможность выбирать между raw bytes и multi-scale summaries.

### 11.6. Attention memory и вычислительный предел

Ветка использует torch.nn.functional.scaled_dot_product_attention. Query events обрабатываются chunk-ами по 128 строк:
- Q/K/V для event sequence формируются;
- каждый query chunk сравнивается со всем causal prefix в K/V;
- chunk output сохраняется, затем конкатенируется.

Это уменьшает memory для временной attention score/workspace по сравнению с материализацией всего [events, events] результата, но **не превращает attention в sparse/linear attention**. Все допустимые keys по-прежнему рассматриваются; compute complexity по event count остаётся квадратичной по порядку величины. Входные 384 bytes — training window config, а не архитектурный max-context. На generation длина ограничивается реальным KV-cache budget и ресурсами запуска, а не learned position table.

### 11.7. Instruction target preparation: учится отвечать, не копировать prompt

HEL_FRACTAL_INSTRUCT_PREPARE_RFS2.py принимает JSONL records из распространённых схем:
- instruction / input / output;
- question / answer;
- prompt / completion;
- common chat messages/conversations с system/user/assistant roles;
- text/document/content с task marker для continuation.

Формируется текстовый prompt template с markers вроде ### Система:, ### Инструкция:, ### Контекст:, ### Ответ:. Затем prompt и answer кодируются UTF-8 bytes в один record:

BOS + prompt_bytes + answer_bytes + EOS

В RFS2 dataset хранятся:
- dataset.tokens_u16 — compact token stream;
- dataset.record_offsets — U64 offsets records;
- dataset.answer_ranges — U64 target start/end per record;
- dataset.split — U8 train/validation marker.

В RAM token stream загружается как uint16, а конкретные batch windows переводятся в int64 непосредственно перед model forward. Это экономит RAM относительно постоянного int64 corpus tensor.

**Dedup и leakage prevention:**
- exact prompt + answer duplicate удаляется до записи;
- split определяется content-addressed SHA-256 только по prompt prefix;
- все записи с одинаковым prompt попадают в один split, даже если имеют разные answers;
- validation share — 10% по sha256(prompt)[:8] mod 100;
- если train или validation partition пуст, подготовка прерывается;
- если доля распознанных JSONL records (с учётом exact duplicates) ниже 80%, RFS2 archive не создаётся;
- metadata фиксирует source SHA, record counts, parse ratio, duplicate count, unsupported rows, token count и split policy.

Это защищает от прямого пересечения идентичных prompt-групп между train/validation. Это не доказательство отсутствия semantic paraphrase leakage между разными prompt strings.

### 11.8. Loss masking и training sampler

Training windows имеют sequence_bytes=384, batch size выбирается conservative hardware-aware routine, default config оставляет batch_size=0 для auto selection (в коде обычно 1–2).

Для каждого record:
- случайно выбирается окно длиной до 384 bytes, которое обязательно пересекается с answer target;
- примерно половина окон пытается включить как можно больше instruction prefix;
- другая половина покрывает более поздние части длинных answers;
- inputs содержат prompt и предшествующие answer bytes;
- target bytes за пределами [answer_start, answer_end) выставляются в -100;
- answer_end включает EOS target.

Следовательно, loss считается по assistant answer bytes и EOS, а prompt bytes — только conditioning context, не target для копирования. Это key difference от обычного causal language modeling на всём concatenated text.

Sampling идёт по instruction records с replacement; это не полный token-wise pass по корпусу на каждом step.

### 11.9. Objective, optimizer и schedule

**[CODE]**
- loss — categorical cross entropy over 259 output IDs, но с ignore_index=-100, чтобы prompt/padding не участвовали;
- logits приводятся к FP32 для loss;
- optimizer — torch.optim.AdamW;
- base LR 0.0003;
- weight decay 0.01;
- warmup 300 steps;
- cosine decay, с нижним ограничением 5% от текущего learning rate;
- max gradient norm 1.0;
- optional CUDA FP16 autocast + GradScaler; CPU path без autocast;
- RNG отдельно закрепляет torch CPU, sampler generator и CUDA generator.

В config также есть eval_seed=43117, чтобы validation subset/windows можно было воспроизводить при неизменных dataset revision и sampler rules.

### 11.10. Validation и base quality gate

Validation:
- берёт validation split с prompt-group SHA-256 separation;
- по умолчанию оценивает максимум 96 records;
- sample выбирается фиксированным eval seed;
- по каждому record случайно выбирается answer-intersecting window;
- считает summed loss и число assistant target bytes, затем mean_loss = total_loss / target_tokens;
- отдельно считает short / medium / long strata по полной длине serialized record относительно 384-byte window.

Репорт включает mean nats/byte, target token count, examples и stratum losses. Non-finite mean/stratum loss приводит к отказу от публикации revision.

Base-quality gate из metadata:

mean_loss < log(256) − 0.02

Если baseline не побит хотя бы на 0.02 nats/byte, checkpoint остаётся в RFS2 для resume, но growth не запускается.

**Nuance in generation resolver:** CLI generation defaults to revision=best; этот путь берёт best_revision из latest metadata и проверяет base_quality_gate_passed выбранной revision. Но resolve_model_revision(..., "latest") возвращает latest непосредственно, до этой проверки. Поэтому явный запуск с revision=latest обходит base-quality gate, тогда как default best её применяет. Это поведение текущего кода, не рекомендованное использование.

### 11.11. Gated append-only width/rank growth

Базовые четыре blocks имеют width=384/rank=96. Candidate rounds:
- rank увеличивается на 16 за round;
- block width увеличивается на 48;
- первый candidate в default profile — width 432/rank 112;
- следующий, если предыдущий принят, — width 480/rank 128.

Новый block создаётся так, чтобы минимально нарушить текущую функцию:
- input expansion matrix zero-initialized, на общем subspace затем ставится identity;
- residual_scale=0.02;
- новый output LayerNorm копирует старые norm weight/bias в существующие каналы, новые channels получают weight=1/bias=0;
- новый LM head сначала zero-initialized и копирует прежнюю output projection в первые старые channels.

До аллокации вычисляется candidate parameter estimate и memory admission:
- persistent estimate = 16 bytes/parameter (FP32 parameter + gradient + Adam first and second moments);
- добавляется heuristic activation estimate от candidate width, batch и event length;
- GPU candidate должен поместиться в 60% текущей free VRAM;
- CPU candidate должен поместиться в 50% available RAM;
- при провале resource gate candidate block не аллоцируется и сразу записывается rejected-resource-budget.

**Isolated candidate training:**
- все ранее существующие parameters frozen;
- backbone blocks выполняются under torch.no_grad() и eval mode;
- trainable только candidate block, replacement final LayerNorm и new LM head;
- existing AdamW instance/moments для backbone сохраняются, candidate получает новый param group с LR 0.00015;
- hard-example pool строится из максимум 256 train records: они оцениваются на training split, сортируются по loss, берутся худшие 35%;
- candidate обучается 1,200 steps.

**Acceptance gates:**
- validation improvement ≥ 0.003 nats/byte;
- никакая измеренная short/medium/long stratum не должна регрессировать более чем на 0.04;
- candidate должен был пройти resource budget до allocation/training;
- для accepted candidate history записывает rank, width, train examples, baseline/candidate loss, improvement, resource report и gates.

Если candidate отвергнут:
- удаляется новый block;
- восстанавливаются прежние final_norm и lm_head;
- candidate Adam state и param group удаляются;
- ранее опубликованная модель остаётся активной.

Если принят:
- новый block остаётся;
- старые output Norm/head параметры удаляются из optimizer param groups;
- новая архитектура и новый output head становятся активными;
- в RFS2 фиксируется новая model revision.

Важно: validation comparison использует фиксированный eval seed и тот же validation split, но в этой ветке нет отдельного третьего final test set. eval_examples=96 — sampled validation, а не полный validation scan.

### 11.12. RFS2 dataset — immutable token store

Data Family: hel.fractal-instruct.dataset; format marker HEL-FRACTAL-INSTRUCT-RFS2-DATA-v1.

Это отдельная immutable RFS2 family, независимая от model family. Native store пишет большие TensorPayloads потоковыми блоками по 4 MiB. Dataset manifest SHA связан с model checkpoint; resume запрещён, если:
- dataset revision не совпадает;
- source SHA-256 dataset metadata не совпадает.

В archive хранятся четыре логических tensor payloads (tokens, record offsets, answer ranges, split IDs). Dataset metadata находится в embedded FamilyGraph внутри RFS2 archive.

### 11.13. RFS2 model checkpoint: immutable sparse tensor lineage

Model Family: hel.fractal-instruct.model; model format HEL-FRACTAL-INSTRUCT-CAUSAL-v1.

RFS2HelStore сохраняет:
- immutable .rfs2 archive per revision;
- embedded FamilyGraph envelope как U8 tensor __rfs2_family_graph__;
- model_config, parameter count, active block count;
- global step, training status, stage cursor;
- validation report/best loss/base quality gate;
- dataset revision + source SHA;
- growth history;
- training config and GradScaler state metadata;
- neural parameters;
- AdamW step/exp_avg/exp_avg_sq tensors;
- CPU RNG, sampler RNG and optional CUDA RNG.

**Sparse tensor revisions:**
- начальный revision сохраняет все parameters и optimizer tensors;
- обычные full base checkpoints также могут сохранять полное состояние;
- growth candidate при accepted publication передаёт changed_parameter_names, поэтому новая revision пишет только изменённые tensors candidate block/head/norm и соответствующие optimizer states;
- неизменённые logical tensors разрешаются через parent revision lineage;
- при rejected candidate revision может содержать только новое RNG state и metadata/growth history, не копируя заново все прежние веса;
- FamilyGraph содержит tensor heads текущей revision; unresolved logical names ищутся вверх по parent_revision, пока inherit_existing=true.

RFS2HelStore.commit():
1. проверяет immutable revision identity/parent;
2. строит pending archive;
3. пишет только переданные tensor payloads потоково;
4. записывает embedded FamilyGraph и typed tensor refs с dtype/shape/SHA;
5. финализирует archive;
6. открывает его обратно через RFS2Reader, делает verify_all() и проверяет round-trip graph revision/parent/tensor heads;
7. публикует на final path через os.replace; существующие revisions не перезаписываются.

Это не .rfsrf recursive compressed weight graph и не native GPU execution of compressed leaves. Model tensors хранятся как обычные RFS2 tensors; fractal computation выполняется Python/PyTorch HELFractalInstructModel. RFS2 обеспечивает immutable storage, sparse tensor inheritance, identity/provenance и recovery.

### 11.14. Exact training resume

При resume trainer:
- выбирает latest RFS2 model revision;
- восстанавливает model config и все видимые tensors через FamilyGraph lineage;
- требует exact dataset revision и source SHA;
- восстанавливает AdamW moments/step для видимых parameters;
- восстанавливает CPU RNG, sampler RNG и CUDA RNG;
- восстанавливает GradScaler state из metadata;
- читает training_status и training_progress;
- продолжает base-training cursor, additional-base mode либо growth rounds completed, а не предполагает, что все checkpoints относятся к одинаковому training stage.

Step-zero model/optimizer/cursor сохраняются в RFS2 **до начала первого training step**. Base training делает validated checkpoints по interval 4,000 steps; есть отдельные revisions на base-trained, growth accepted/rejected и training-complete boundaries.

Growth candidate training в исходной ветке не пишет periodic candidate checkpoint каждый local step: публикация candidate result происходит по итогам его отдельного training round. Поэтому прерывание внутри candidate training может потребовать повторить этот growth round, даже если base checkpoint уже сохранён.

### 11.15. Generation: strict UTF-8 + incremental fractal/KV state

HEL_FRACTAL_INSTRUCT_GENERATE_RFS2.py:
- по умолчанию выбирает best revision;
- строит instruction prompt template либо принимает raw prompt;
- добавляет BOS перед prompt bytes;
- делает один model.prefill() и получает per-layer KV caches + binary-prefix stacks;
- дальше каждый сгенерированный byte проходит model.advance(), не пересчитывая весь prompt.

**FractalStreamStack:** per-layer binary counter хранит максимум O(log N) полных aligned subtree nodes. При добавлении нового byte выполняются merge carries только для тех levels, где уже занят уровень. Новый raw token event обрабатывается первым; далее summary events добавляются в cache последовательно.

**FractalKVCache:**
- key/value tensors хранятся по слоям;
- capacity растёт геометрически (обычно doubling);
- перед resize проверяет per-layer byte budget, включая одновременное существование старого и нового buffer;
- total cache budget распределяется между active blocks;
- generation report возвращает actual KV length per layer и budget.

**UTF8Constraint:** sampler разрешает только допустимые UTF-8 start/continuation bytes; не позволяет overlong sequences, UTF-16 surrogate encoding или code points за U+10FFFF. EOS разрешён только в complete UTF-8 state. Если max_new_bytes заканчивается внутри multibyte codepoint, остаток незавершённой последовательности отбрасывается до строгого UTF-8 decode.

Default generation: max_new_bytes=512, temperature=0.8, top_k=40, seed=20261228. CUDA auto выбирается, если доступно хотя бы 768 MiB; cache budget — до 50% свободной VRAM, с верхним cap 1.5 GiB; CPU default cache budget — 1 GiB.

### 11.16. Optional RFS2 DG_05 evidence — retrieval augmentation, not neural merge

Commit 41eb8115 добавил необязательное graph-dir:
- открывается RFS2GraphRepository family hel.dynamic-growth;
- выбирается latest или explicit graph revision;
- query graph получает prompt, language, evidence limit и expansion depth;
- neighbouring sentence evidence и selected sentences вставляются как text section ### Контекст: перед ### Инструкция:.

Генератор отчётно сохраняет graph revision, evidence source IDs/hashes/byte offsets и matched domains.

Это retrieval augmentation через prompt text. Ни DG_05 graph weights, ни SQLite semantic graph не сливаются с neural weights HEL Fractal Instruct; генерация всё равно выполняется causal byte LM. При отсутствии graph-dir модель работает самостоятельно.

### 11.17. Ключевая история 58 commits

Ниже — важнейшие изменения, сгруппированные по архитектурному результату; полный список находится в compare link ниже.

| Коммит(ы) | Что добавлено/изменено |
|---|---|
| [e3605fd8](https://github.com/YearOR365/RFS2_Prototype/commit/e3605fd851279ea495c38a0e07f642e7e67d7ee858305f7a6b139679543c439c) | Добавлен causal fractal instruction language model |
| [cafb631c](https://github.com/YearOR365/RFS2_Prototype/commit/cafb631c78a4) | Streaming JSONL → immutable RFS2 dataset preparation |
| [a8346c74](https://github.com/YearOR365/RFS2_Prototype/commit/a8346c744446) | RFS2-only dataset/model checkpoint storage |
| [bcd08005](https://github.com/YearOR365/RFS2_Prototype/commit/bcd08005124e) | RFS2-native training и gated fractal depth growth |
| [c232d4fd](https://github.com/YearOR365/RFS2_Prototype/commit/c232d4fddafc), [54674759](https://github.com/YearOR365/RFS2_Prototype/commit/54674759c762) | Exact optimizer step persistence и periodic validated checkpoints |
| [f37ba2bb](https://github.com/YearOR365/RFS2_Prototype/commit/f37ba2bb607e) | Incremental cached fractal generation |
| [e41d3070](https://github.com/YearOR365/RFS2_Prototype/commit/e41d30702477) | Blocks могут увеличивать width/rank без global depth cap |
| [4a728b5c](https://github.com/YearOR365/RFS2_Prototype/commit/4a728b5cadd9), [fbd4a576](https://github.com/YearOR365/RFS2_Prototype/commit/fbd4a57643ff) | Strict causal event ordering и stable causal summary attention |
| [01424727](https://github.com/YearOR365/RFS2_Prototype/commit/014247274413), [16e7df3b](https://github.com/YearOR365/RFS2_Prototype/commit/16e7df3bd6c7) | Query-chunked attention и compact uint16 RFS2 token stream |
| [0c900283](https://github.com/YearOR365/RFS2_Prototype/commit/0c9002839e55), [64ef64a9](https://github.com/YearOR365/RFS2_Prototype/commit/64ef64a98d8c), [b092b592](https://github.com/YearOR365/RFS2_Prototype/commit/b092b59248f3) | Scaler state, exact base-stage cursor and resumable growth-round progress |
| [024eb064](https://github.com/YearOR365/RFS2_Prototype/commit/024eb0649698), [f8bfb161](https://github.com/YearOR365/RFS2_Prototype/commit/f8bfb161f224), [148f694b](https://github.com/YearOR365/RFS2_Prototype/commit/148f694b9fed), [12d5faa5](https://github.com/YearOR365/RFS2_Prototype/commit/12d5faa5cc07) | Sparse FamilyGraph tensor heads, changed-only model/optimizer writes and inherited RFS2 tensor restoration |
| [3fb6fe92](https://github.com/YearOR365/RFS2_Prototype/commit/3fb6fe92311a) | Sparse RFS2 model delta revisions for both accepted and rejected growth |
| [521a3d63](https://github.com/YearOR365/RFS2_Prototype/commit/521a3d63718c) | Prompt-group split to prevent exact instruction identity leakage |
| [f09e783a](https://github.com/YearOR365/RFS2_Prototype/commit/f09e783a246e) | Resume requires exact immutable RFS2 dataset revision |
| [762804f4](https://github.com/YearOR365/RFS2_Prototype/commit/762804f4cd2a), [8c75e587](https://github.com/YearOR365/RFS2_Prototype/commit/8c75e5873add) | Per-growth host/GPU resource admission before candidate allocation |
| [41eb8115](https://github.com/YearOR365/RFS2_Prototype/commit/41eb811541e3) | Optional read-only DG_05 evidence retrieval in Fractal Instruct prompt |
| [6811f6e4](https://github.com/YearOR365/RFS2_Prototype/commit/6811f6e4d4fa), [49dabcdf](https://github.com/YearOR365/RFS2_Prototype/commit/49dabcdf844c) | Generation base-quality gate and step-zero initial model/optimizer/cursor commit |
| [2f177182](https://github.com/YearOR365/RFS2_Prototype/commit/2f177182aafe) | Pre-allocation memory preflight for dynamic growth candidates |

### 11.18. Что было удалено/заменено и чего эта ветка не делает

**Что заменено/добавлено относительно Elastic Fractal parent:**
- добавлена отдельная trainable causal instruction LM; прежняя Elastic Fractal line не удаляется из repository;
- pure fractal-composition path расширен causal event attention + FFN;
- byte-only prediction training заменён assistant-target masked instruction training;
- фиксированная конфигурация блоков расширена append-only width/rank growth с gated candidate publication;
- обычный single-file mutable checkpoint подход заменён immutable RFS2 family revisions + sparse logical tensor inheritance;
- модельное/оптимизаторное состояние и RNG сохраняются в RFS2; dataset тоже хранится в собственной RFS2 family.

**Не реализовано или не доказывается этим кодом:**
- .rfsrf не является физическим форматом хранения этих neural weights; применяются обычные RFS2 tensor payloads и FamilyGraph lineage.
- RFS2 metadata/FamilyGraph не исполняют neural graph сами: inference использует Python/PyTorch HELFractalInstructModel.
- FractalMerge не устраняет attention; полноценный causal multi-head attention остаётся.
- Dynamic Growth semantic graph не встроен в веса; только optional evidence text context.
- Нет доказательства, что default 8,000+2×1,200 step GTX1650 profile реально завершался на целевой машине.
- Нет независимого третьего final test suite в этой ветке; acceptance опирается на prompt-group validation sample и per-stratum loss.
- Нет global context guarantee без ресурсного бюджета: attention compute растёт с числом events, а KV cache ограничивается памятью.
- revision=latest в текущем resolver обходит generation base-quality gate; default best gate-check делает.

### 11.19. Проверенные источники

- [Ветка HEL Fractal Instruct RFS2](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-instruct-rfs2-2026-12-28)
- [Compare: 58 commits от Elastic Fractal parent до Instruct tip](https://github.com/YearOR365/RFS2_Prototype/compare/7a6e09fbb1edf6979eb11e6e0732385379e3d164310d0e9e9f1bd14e1fedb02f...b6935291658d001ecf16884a39b304526e119be8116e6b715f34ac8bd8763256)
- [HEL Fractal Instruct model](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-rfs2-2026-12-28/hel/fractal_instruct.py)
- [RFS2 storage/checkpoint implementation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-rfs2-2026-12-28/hel/fractal_instruct_storage.py)
- [RFS2 training loop](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-rfs2-2026-12-28/experiments/HEL_FRACTAL_INSTRUCT_TRAIN_RFS2.py)
- [RFS2 dataset preparation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-rfs2-2026-12-28/experiments/HEL_FRACTAL_INSTRUCT_PREPARE_RFS2.py)
- [Generation and incremental KV/fractal cache](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-rfs2-2026-12-28/experiments/HEL_FRACTAL_INSTRUCT_GENERATE_RFS2.py)
- [GTX1650 configuration](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-rfs2-2026-12-28/experiments/HEL_FRACTAL_INSTRUCT_GTX1650.json)
- [RFS2 native immutable HEL store](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-rfs2-2026-12-28/rfs2/hel_native_store.py)

---

## 12. Следующая ветка аудита

После базовой HEL Fractal Instruct 0.1 следующей нужно изучить feature/hel-fractal-instruct-adaptive-batch-rfs2-2026-12-29, затем сравнить с её соседними variants:
- feature/hel-fractal-instruct-aggressive-batch-rfs2-2026-12-29;
- feature/hel-fractal-instruct-full-data-fast-rfs2-2026-12-29.

Для каждой ветки нужно определить parent/base revision и конкретное отличие: batch sizing/gradient accumulation, data coverage/sampling, optimizer schedule, evaluation and validation gates, RFS2 revision lineage. Не объединять несколько вариантов в одно «ускорение Instruct» без анализа diff. Сохранить каждый вариант в main отдельным разделом до перехода к следующему.


## 12. Ветка 11 — HEL Fractal Instruct adaptive-batch / full-target epochs: exact answer coverage + throughput-calibrated batch

**Ветка:** [feature/hel-fractal-instruct-adaptive-batch-rfs2-2026-12-29](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-instruct-adaptive-batch-rfs2-2026-12-29)  
**Tip:** [16bc0256669b](https://github.com/YearOR365/RFS2_Prototype/commit/16bc0256669bbb63237b07edbec4d8afd8a62dea8c3813162a50ae3cc53e0ce2), 2026-12-29 06:28:33 UTC.  
**База:** HEL Fractal Instruct Causal v1 tip b6935291658d... из раздела 11.  
**История:** **47 branch-only commits** поверх базовой Instruct, без commits позади базы; в compare шесть modified files, новых model/data subsystems нет. Изменены trainer, модельный forward fast path, storage/generation resolver, config и architecture note.  
**Статус:** исходники и compare статически проверены. Обновлённая branch documentation прямо помечает реализацию как prototype/static source review; обучение и запуск на целевой Windows-машине не подтверждены. Калибровочный throughput — алгоритм измерения, а не приведённый в репозитории успешный benchmark конкретной машины.

### 12.1. Суть изменений — это новая training/data policy, не новая архитектура

Модель остаётся той же HEL Fractal Instruct Causal v1:
- width=384, 6 heads, FF multiplier=3;
- 4 начальных fractal blocks, rank=96;
- та же byte vocabulary из 259 IDs;
- тот же FractalMerge, causal summary events, attention/FFN, width/rank growth;
- те же два RFS2 families: immutable dataset и immutable model lineage.

DG/Instruct branch не получила новый layer type, новый tokenizer или новый RFS2 wire format. Главная смена — **каждый assistant target byte покрывается детерминированным disjoint window schedule**, вместо случайного выбора записей/окон с replacement. Вторая смена — runtime calibration batch size по фактическому forward/backward throughput и свободной VRAM.

Сопутствующие изменения: ускорен event-attention forward, усилены quality gates на все revision selectors, добавлено точное сохранение data-window cursor при resume и полная held-out evaluation на границах эпох.

### 12.2. Полное покрытие assistant targets: единица обучения — target window

Новая функция build_target_windows() делит каждый answer range на последовательные, непересекающиеся target ranges. EOS уже включён в answer range при подготовке dataset.

Для sequence_bytes=384:
- context_bytes = floor(384/2) = 192;
- target_stride = 384 − 192 = 192;
- каждый target window содержит максимум 192 байта ответа/EOS;
- входное окно содержит до 192 предшествующих bytes контекста плюс target-предсказания, в сумме до 384 input positions;
- следующая target window начинается сразу после конца предыдущей — target bytes не перекрываются;
- последняя часть ответа может быть короче 192 bytes.

Формально для record с target interval [answer_start, answer_end):
- windows: [answer_start + k×192, min(answer_start + (k+1)×192, answer_end));
- input start: max(0, target_start − 192);
- loss mask: только абсолютные target positions данного окна.

Это даёт важное различие с базовой Instruct: prompt и предыдущие answer bytes продолжают использоваться как causal conditioning, но в течение одной эпохи каждый byte assistant answer и EOS становится target ровно один раз. В контексте следующего окна могут повторно присутствовать уже обработанные байты, однако они не получают повторный loss target.

### 12.3. Детерминированные полные эпохи и resume cursor

Trainer сначала строит списки train_windows и validation_windows. Каждая запись — tuple (record_id, target_start, target_end). Порядок окон внутри эпохи создаётся отдельной seed permutation:

epoch_seed = data_order_seed + epoch_index × 1,000,003

В training loop:
1. Создаётся одна deterministic randperm для всего train_windows list.
2. Выбирается следующий contiguous batch из этой permutation.
3. Data cursor увеличивается на фактическое число выбранных windows.
4. После достижения конца permutation epoch увеличивается, cursor сбрасывается в 0 и следующая эпоха получает новую permutation.
5. Checkpoint сохраняет data_epoch, data_cursor, data_order_seed и data_order_policy.

Resume может изменить batch_size, не меняя sample schedule: cursor измеряется в **уже потреблённых target windows**, а не в количестве optimizer steps или номере batch. Trainer рассчитывает remaining updates для нового batch size через оставшееся число target windows. Сами window partitions и порядок остаются такими же.

При этом sequence_bytes менять нельзя: он определяет геометрию target window/context split. Resume с другой длиной окна отклоняется, если в checkpoint уже есть полный window cursor.

Полное покрытие не означает, что каждая запись получает один input forward без повторов: длинный ответ разбивается на несколько windows, а каждый target window имеет собственный causal prefix. Но именно target-byte ownership не перекрывается.

### 12.4. Векторизованная сборка batch и compact token memory

RFS2 archive продолжает хранить dataset.tokens_u16 как U16. При загрузке token bytes отображаются как signed int16 tensor:
- все фактические token IDs лежат в диапазоне 0…258;
- signed int16 представляет их без потерь;
- размер остаётся 2 bytes/token;
- выбранные windows переводятся в int64 только при сборке конкретного batch.

Для полного target-window path make_batch():
- формирует tensor references на record_id/target_start/target_end;
- index_select получает offsets и answer ranges пачкой;
- вычисляет starts/usable lengths матричными операциями;
- собирает flattened absolute input/target indices;
- индексирует общий token tensor и reshapes в batch;
- padding получает PAD_ID;
- целевые позиции вне своего target interval получают ignore_index=-100;
- CUDA path pin_memory() + non_blocking transfer.

Старый record-level random-crop path сохранён для hard-example mining во время growth; он не является базовым полным epoch sampler.

В результате исчез Python loop по каждой строке в обычной training batch construction. Это уменьшает CPU overhead и использует заданный torch CPU thread pool; не меняет байтовый формат RFS2 dataset.

### 12.5. Adaptive batch calibration: измерение реального forward/backward, а не слепое увеличение batch

Default config:
- batch_size=0 → auto calibration;
- auto_batch_max_size=8;
- batch_safety_free_fraction=0.45;
- batch_reference_size=2;
- batch_lr_scale_cap=1.0;
- batch_throughput_tolerance=0.05;
- batch_probe_repeats=3.

CUDA calibration path:
1. Пробует batches из набора 1, 2, 4, 6, 8, 10, 12, 16, ограниченного config max и числом windows.
2. Перед кандидатом очищает gradients/cache, синхронизирует CUDA и измеряет baseline allocated/reserved memory/free VRAM.
3. Делает один untimed warmup полного make_batch → pinned transfer → model forward → loss → backward path.
4. Выполняет три timed repetitions того же пути; optimizer.step() не вызывается, AdamW moments/weights не меняются.
5. Измеряет peak allocated/reserved; candidate проходит memory gate, если дополнительный peak ≤ 45% free VRAM на старте probe.
6. Считает input bytes/sec и выбирает **наименьший batch, который находится в пределах 5% лучшего измеренного throughput**.
7. CPU/CUDA RNG states восстанавливаются после каждого candidate и после всей процедуры.

На CPU throughput probe не выполняется: batch ограничивается доступной RAM с консервативной нормой 2 GiB на одну batch row и заданным maximum.

Калибровка не равна полному benchmark optimizer step: timed path включает сборку batch, копирование, forward и backward, но не AdamW update. Она также выполняет короткое число повторов; результаты могут зависеть от lazy kernels, драйвера, фоновой нагрузки/температуры и доступной памяти. Реальный peak VRAM дополнительно логируется уже на training steps.

**Почему выбирается smallest-near-peak:** максимальный batch не всегда желателен. Если batch=8 лишь немного быстрее batch=4, выбран будет 4 — так сохраняется больше optimizer updates на тот же объём данных и не теряется время на крупный batch без заметной пропускной способности.

### 12.6. Learning-rate schedule привязан к числу target windows

В full-data path warmup/cosine schedule больше не привязан только к локальному optimizer step:
- completed_windows = epoch × number_of_train_windows + cursor;
- warmup_total_windows = warmup_steps × reference_batch_size;
- cosine progress = completed_windows / schedule_total_windows;
- LR обновляется при каждом optimizer step на основании уже обработанного количества windows.

Это сохраняет положение LR schedule при resume с новым batch size: размер batch может изменить количество оставшихся optimizer calls, но не сбрасывает data progress.

Default GTX 1650 profile ставит batch_lr_scale_cap=1.0. Поэтому batch growth не увеличивает base LR. Reference batch size сохраняется в training_config; optimizer AdamW moments и full-data cursor восстанавливаются. Config допускает более высокий user-defined cap (до валидационного ограничения кода), но default profile его не использует.

В CUDA path AdamW создаётся с foreach=True, если установленная PyTorch build поддерживает эту реализацию; при TypeError/RuntimeError используется обычный AdamW fallback. Это снижает launch overhead для множества parameter tensors, но само по себе не даёт подтверждённого speedup без runtime benchmark.

### 12.7. Attention forward fast path: считать outputs только для raw byte queries

В базовой версии каждый event (raw token и fractal summary) был query в attention, хотя на выходе block далее использовались только raw-token output states. DG_Adaptive оптимизирует это:

- все events по-прежнему формируются;
- Q/K/V вычисляются для всех events, поскольку summary events остаются K/V context;
- query tensor выбирается только по raw token positions;
- attention output/FFN выполняются только для raw-token queries;
- K/V всех summary events остаются доступными для causal attention.

Результат эквивалентен прежнему forward по использованным выходам: summary query-side transformer outputs не потреблялись следующим block/head и поэтому их можно пропустить. В incremental generation та же логика применяется: все new events добавляются в per-layer KV cache в causal order, но attention+FFN query output выполняется только для первого event — нового raw byte.

**Single-call vs chunked SDPA:**
- оценивается dense score mask workspace: batch × heads × token_queries × event_keys × 4 bytes;
- если оценка ≤ 32 MiB, используется один SDPA call на все raw token queries;
- иначе строится bounded boolean causal mask на 128 query rows за раз, с сохранением того же event-causal mask.

Это уменьшает количество SDPA launches на коротком training window и исключает ненужные summary queries. При длинном контексте chunking остаётся. Это не меняет causal attention на sparse attention: каждый raw-byte query всё ещё может читать весь допустимый prior event prefix; асимптотика attention по event count остаётся квадратичной по порядку величины.

### 12.8. Validation: sampled monitor checkpoints, полный held-out gate

Новая политика различает два уровня validation.

**Intermediate monitor:**
- каждые 4,000 global steps;
- sample size checkpoint_eval_windows=1,024;
- deterministic eval seed;
- используется для мониторинга промежуточного training checkpoint;
- такой report имеет full_split=false, поэтому не может стать quality-approved best revision.

**Complete held-out evaluation:**
- в конце каждой полной training epoch;
- строит validation windows для всего validation split;
- оценивает все окна, target bytes и length strata;
- report имеет full_split=true только если число оценённых окон равно числу validation windows;
- growth baseline/candidate сравниваются на complete held-out windows;
- best_revision меняется только на полной validation report и когда выполнен minimum training-step gate.

Base quality gate требует одновременно:
1. global_step ≥ min_quality_steps (default 4,000);
2. validation_report.full_split == true;
3. mean loss < log(256) − 0.02 nats/byte.

Growth acceptance:
- baseline и candidate используют complete held-out split;
- improvement ≥ 0.003 nats/byte;
- никакая short/medium/long stratum не должна регрессировать более чем на 0.04;
- candidate проходит pre-allocation resource budget.

Это сильнее исходной Instruct v1, где 96-record sampled validation использовалась для acceptance. В DG_Adaptive default eval_examples=0 означает full evaluation, а checkpoint_eval_windows отдельно используется только для дешёвого intermediate monitor.

### 12.9. Quality-gate resolver исправлен для всех revision selectors

В этой ветке resolve_model_revision() сначала разрешает selector:
- latest → latest archive;
- best → best_revision из latest metadata;
- конкретная revision string → точная immutable revision.

Затем **для всех трёх случаев** проверяются:
- global_step ≥ minimum stored min_quality_steps;
- validation_report.full_split == true;
- base_quality_gate_passed == true.

Это исправляет поведение базовой Instruct v1, где selector latest возвращался до проверки quality. Теперь нельзя обойти gate просто указав --revision latest или точный revision ID. Checkpoint, который ещё не прошёл полный held-out gate, остаётся доступен для resume, но generation resolver его не публикует.

### 12.10. Resume from base Instruct v1: legacy transition is explicit

Checkpoint старой Instruct v1 может иметь sampled validation report и не иметь data_order_policy/data_epoch/data_cursor.

На resume DG_Adaptive:
- требует точно тот же immutable RFS2 dataset revision и source SHA;
- восстанавливает model/AdamW/RNG/GradScaler из sparse FamilyGraph lineage;
- не считает старый sampled validation comparable с новым full-window loss metric;
- сбрасывает legacy best pointer/score как несопоставимый;
- сначала вычисляет полный held-out baseline на точных восстановленных весах;
- создаёт metadata-only RFS2 revision с пустым changed_parameter_names: прежние weights/optimizer tensors наследуются от parent;
- если full-data cursor отсутствовал, переводит старую training stage в explicit full-data coverage mode и выполняет полные passes; для старого completed checkpoint перед дальнейшим growth сначала выполняется новая полная data coverage.
- legacy sampled run продолжает с консервативно уменьшенным learning rate (×0.5) при переходе к новой full-data training policy.

Таким образом, resume — не утверждение, что старая random-with-replacement training history была полным epoch. Это явная миграция на новую единицу data coverage и новый full-validation baseline.

### 12.11. RFS2 lineage и metadata

Wire/archive format не меняется: те же HEL native immutable RFS2 dataset/model families, обычные tensor payloads и embedded FamilyGraph.

В model revision дополнительно фиксируются:
- batch_size и batch_reference_size;
- batch_lr_scale и batch_selection policy;
- sequence_bytes;
- base_epochs и steps_per_epoch;
- data_order_policy и data_order_seed;
- min_quality_steps и checkpoint_eval_windows;
- GradScaler state;
- data_epoch/data_cursor;
- full_split state в validation_report;
- optimizer tensors, CPU/sampler/CUDA RNG state.

Неизменённые model/optimizer tensors всё так же наследуются по parent revision lineage. Metadata-only baseline revision не дублирует прежние model weights.

### 12.12. Изменения 47 commits — важные этапы

| Коммит(ы) | Что добавлено/изменено |
|---|---|
| [fd1531a7](https://github.com/YearOR365/RFS2_Prototype/commit/fd1531a73843) | Single-call causal SDPA fast path для bounded fractal windows |
| [8e25dbe6](https://github.com/YearOR365/RFS2_Prototype/commit/8e25dbe6500e) | Полные проходы по всем training records с resumable epoch cursor |
| [dec76caf](https://github.com/YearOR365/RFS2_Prototype/commit/dec76cafd57f) | Quality gate обязателен для всех generation revision selectors |
| [f93d97ff](https://github.com/YearOR365/RFS2_Prototype/commit/f93d97ff4079), [9924d3d6](https://github.com/YearOR365/RFS2_Prototype/commit/9924d3d6fb26) | Partition complete assistant targets into non-overlapping windows; каждый target byte участвует в loss |
| [a15d0adc](https://github.com/YearOR365/RFS2_Prototype/commit/a15d0adc86f4), [4007aaf2](https://github.com/YearOR365/RFS2_Prototype/commit/4007aaf243d6) | Cursor/global-step geometry и half-context/half-target window policy |
| [9946c0ef](https://github.com/YearOR365/RFS2_Prototype/commit/9946c0ef7e04), [f879e39c](https://github.com/YearOR365/RFS2_Prototype/commit/f879e39c7604) | Full held-out evaluation at epoch checkpoints; полный split обязателен для quality gate |
| [ce7de676](https://github.com/YearOR365/RFS2_Prototype/commit/ce7de6767632), [b0d9f1d9](https://github.com/YearOR365/RFS2_Prototype/commit/b0d9f1d97966), [d79174c0](https://github.com/YearOR365/RFS2_Prototype/commit/d79174c0e448) | 1,024-window intermediate monitor, reuse complete validation reports, growth only after full validation |
| [91890c7f](https://github.com/YearOR365/RFS2_Prototype/commit/91890c7f6ef4), [3df8ea97](https://github.com/YearOR365/RFS2_Prototype/commit/3df8ea971d00) | Exact shuffle seed/resume and block legacy sampled revisions from generation |
| [83f7a0dd](https://github.com/YearOR365/RFS2_Prototype/commit/83f7a0dd62de), [8a6a046d](https://github.com/YearOR365/RFS2_Prototype/commit/8a6a046d81b7), [ed3fdd29](https://github.com/YearOR365/RFS2_Prototype/commit/ed3fdd291e54) | Runtime batch calibration, peak CUDA memory telemetry, 4GB GTX 1650 profile |
| [5876bc44](https://github.com/YearOR365/RFS2_Prototype/commit/5876bc441ba2), [aeb05ba1](https://github.com/YearOR365/RFS2_Prototype/commit/aeb05ba1c70b) | Benchmark candidate batches and choose smallest near-peak throughput option |
| [c9c9adbc](https://github.com/YearOR365/RFS2_Prototype/commit/c9c9adbca3e5), [84bb2450](https://github.com/YearOR365/RFS2_Prototype/commit/84bb2450e27c) | U16 RFS2 tokens viewed losslessly as int16 in RAM; no auto batch LR increase in default profile |
| [58f816d8](https://github.com/YearOR365/RFS2_Prototype/commit/58f816d8a887), [29c1a8c0](https://github.com/YearOR365/RFS2_Prototype/commit/29c1a8c052ae) | Full held-out baseline revision before adaptive-batch resume; preserve full-data transition from legacy checkpoint |
| [9b7c0cf5](https://github.com/YearOR365/RFS2_Prototype/commit/9b7c0cf57100), [16bc0256](https://github.com/YearOR365/RFS2_Prototype/commit/16bc0256669b) | Safe fail if minimum batch does not fit; restore missing best pointer only from complete validation baseline |

Full list: [compare base Instruct → adaptive-batch 47 commits](https://github.com/YearOR365/RFS2_Prototype/compare/b6935291658d001ecf16884a39b304526e119be8116e6b715f34ac8bd8763256...16bc0256669bbb63237b07edbec4d8afd8a62dea8c3813162a50ae3cc53e0ce2).

### 12.13. Что заменено и чего эта ветка не доказывает

**Заменено/добавлено относительно базовой Instruct v1:**
- random record/window sampling with replacement → seeded full permutation of disjoint assistant-target windows;
- loss coverage по случайным answer crops → каждый assistant target byte/EOS ровно один раз за эпоху;
- batch auto formula → runtime forward/backward/VRAM calibration;
- per-row Python batch construction → vectorized indexing and pinned transfers;
- attention на всех event queries → attention query outputs только для raw token positions, summaries остаются K/V context;
- single-call-only/chunked-only path → thresholded SDPA fast path plus bounded 128-query fallback;
- sample-only generation quality gate → full-split + min-step + loss gate for best/latest/exact revisions;
- checkpoint progress только stage/local steps → exact target-window cursor and deterministic epoch order.

**Не изменено:**
- fractal causal architecture, base block dimensions/ranks, model vocabulary;
- AdamW and isolated growth procedure at high level;
- immutable RFS2 format, sparse tensor inheritance and parent lineage;
- external DG05 evidence remains optional text retrieval, not model-weight fusion.

**Не доказано/не реализовано:**
- target Windows machine tests/training and measured throughput;
- конкретный optimum batch size на GTX1650 до реального запуска;
- гарантия, что optimizer.step() memory overhead совпадёт с forward/backward probe (калибровка напрямую optimizer.step() не выполняет);
- infinite context/linear-time attention — attention arithmetic/KV memory still grow with event count;
- semantic paraphrase leakage checks beyond deterministic same-prompt group split;
- independent third final test set — quality gates use full held-out validation split, not a separate third corpus.

### 12.14. Источники этой записи

- [Ветка HEL Fractal Instruct adaptive-batch](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-instruct-adaptive-batch-rfs2-2026-12-29)
- [Compare 47 commits с базовой Instruct](https://github.com/YearOR365/RFS2_Prototype/compare/b6935291658d001ecf16884a39b304526e119be8116e6b715f34ac8bd8763256...16bc0256669bbb63237b07edbec4d8afd8a62dea8c3813162a50ae3cc53e0ce2)
- [Updated Instruct architecture/training guide](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-adaptive-batch-rfs2-2026-12-29/docs/architecture/HEL_FRACTAL_INSTRUCT_RFS2_RU.md)
- [Adaptive trainer](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-adaptive-batch-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_TRAIN_RFS2.py)
- [Causal model fast path](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-adaptive-batch-rfs2-2026-12-29/hel/fractal_instruct.py)
- [RFS2 storage and full-split quality resolver](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-adaptive-batch-rfs2-2026-12-29/hel/fractal_instruct_storage.py)
- [Updated GTX 1650 profile](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-adaptive-batch-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_GTX1650.json)

---



## 13. Ветка 12 — HEL Fractal Instruct aggressive-batch: wider CUDA probe and smaller throughput tolerance

**Ветка:** [feature/hel-fractal-instruct-aggressive-batch-rfs2-2026-12-29](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-instruct-aggressive-batch-rfs2-2026-12-29)  
**Tip:** [2305fb5eb8e8](https://github.com/YearOR365/RFS2_Prototype/commit/2305fb5eb8e84a1f91c811744bda5a852202ee8ccc2856c10d0cf73d3ba25255), 2026-12-29 06:51:36 UTC.  
**Прямая база:** adaptive-batch tip 16bc0256669b... Первый branch commit 230b740357f1 прямо имеет parent adaptive-batch tip. Compare подтверждает **3 новых коммита**, без commits позади базы. Изменены только три файла: config, trainer и architecture note.  
**Статус:** исходники и вся branch delta статически проверены. В документации этой ветки указано, что обучение и запуск на target Windows PC не выполнялись; поэтому aggressive параметры — заданная политика калибровки, а не доказанный лучший batch для GTX 1650.

### 13.1. Это не новая версия модели

Ветка не меняет:
- HELFractalInstructModel и FractalCausalBlock;
- FractalMerge, causal summary event order, attention mask и SDPA fast path;
- width=384, 6 heads, FF multiplier=3, 4 initial blocks rank=96;
- byte vocabulary, instruction dataset, disjoint target-window partitioning и full-data epochs;
- optimizer type, base/growth LR, LR scale cap;
- validation policy, held-out quality gates, model growth acceptance;
- RFS2 dataset family/model family, FamilyGraph lineage, tensor names, checkpoint schema или resume cursor.

Это отдельный hardware-calibration profile поверх adaptive-batch training implementation. Смысл слова aggressive здесь строго ограничен: **увеличить область batch candidates, разрешить больший measured memory increment и выбирать batch ближе к measured peak throughput**.

### 13.2. Точные изменения config относительно adaptive-batch

| Параметр | Adaptive-batch (раздел 12) | Aggressive-batch |
|---|---:|---:|
| auto_batch_max_size | 8 | 32 |
| batch_safety_free_fraction | 0.45 | 0.75 |
| batch_throughput_tolerance | 0.05 (5%) | 0.01 (1%) |
| batch_probe_repeats | 3 | 5 |
| batch_reference_size | 2 | 2 |
| batch_lr_scale_cap | 1.0 | 1.0 |
| batch_size | 0 (auto) | 0 (auto) |
| base_epochs | 2 | 2 |
| sequence_bytes | 384 | 384 |
| intermediate validation monitor | 1,024 windows | 1,024 windows |
| complete validation | every epoch | every epoch |

Other model/training settings remain unchanged: base LR 0.0003, growth LR 0.00015, warmup 300, weight decay 0.01, gradient clipping 1.0, min quality steps 4,000, growth rounds 2, growth steps 1,200, growth improvement 0.003, max stratum regression 0.04, AMP enabled in auto CUDA mode.

### 13.3. Candidate batches and selection logic

The underlying calibration function now has an upper default of 32 and probes the ordered candidate list:

1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32

The list is clipped by:
- configured auto_batch_max_size;
- number of available target windows.

For each candidate the code:
1. Clears gradients/cache and synchronizes CUDA.
2. Captures baseline allocated/reserved memory and current free VRAM.
3. Performs one untimed warmup through batch assembly, transfer, forward, loss and backward.
4. Performs five timed repetitions of the same forward/backward path.
5. Measures peak allocated and peak reserved memory above baseline.
6. Accepts the candidate only when the extra peak fits within 75% of free VRAM sampled at the beginning of that candidate's probe.
7. Stops probing at the first candidate that exceeds the budget or triggers CUDA OOM; it does not continue to test larger candidates after a failed candidate.
8. Among the successful candidates, chooses the **smallest batch whose measured input throughput is within 1% of the fastest safe candidate**.

The 75% value is not "use 75% of total VRAM". It is an admission ceiling computed from the currently free VRAM at the time of each probe, with at least 25% of that free amount left outside the measured extra-memory budget. Existing model/optimizer allocations and any other process GPU usage are outside the additional-peak amount used for this check.

### 13.4. What "aggressive" changes operationally

Compared with adaptive-batch:
- the calibration may test batches up to four times larger than the prior maximum;
- it is allowed to use a larger fraction of currently free VRAM for the measured extra peak;
- five timed repetitions make throughput estimate less sensitive to one short run than three repetitions, though still not a full sustained benchmark;
- 1% tolerance is narrower than 5%, so it is more willing to choose a larger batch when throughput is measurably closer to the peak;
- because candidates are tested in increasing order and the scan stops at the first unsafe size, a large-batch OOM prevents testing any later candidate; all previously measured safe candidates remain eligible;
- batch-related LR scale remains capped at 1.0. The aggressive batch does **not** automatically increase learning rate to compensate for the larger batch;
- target-window cursor still counts individual disjoint target windows, so changing batch size on resume does not repeat/skip training targets;
- full epoch, validation, growth and RFS2 persistence remain inherited from adaptive-batch.

The CPU calibration branch is unchanged: it uses RAM-based conservative sizing and does not run the CUDA throughput probe. This aggressive profile therefore primarily affects CUDA runs, including the GTX1650 target profile.

### 13.5. Exact 3-commit history

| Коммит | Что внесено |
|---|---|
| [230b7403](https://github.com/YearOR365/RFS2_Prototype/commit/230b740357f1303d4496ffb1d51698db600c6575510ef20d789210a7b0779f0c) | Разрешён aggressive CUDA batch calibration для GTX 1650; расширены верхние limits и memory budget |
| [b6385d87](https://github.com/YearOR365/RFS2_Prototype/commit/b6385d87d5eb7652076f07043fbd3dabe858196afcaacc67df52b8580f8c7db7) | Добавлены candidate batches вплоть до 32 |
| [2305fb5e](https://github.com/YearOR365/RFS2_Prototype/commit/2305fb5eb8e84a1f91c811744bda5a852202ee8ccc2856c10d0cf73d3ba25255) | Документирована aggressive GTX1650 batch calibration |

Полный diff: [adaptive-batch → aggressive-batch (3 commits)](https://github.com/YearOR365/RFS2_Prototype/compare/16bc0256669bbb63237b07edbec4d8afd8a62dea8c3813162a50ae3cc53e0ce2...2305fb5eb8e84a1f91c811744bda5a852202ee8ccc2856c10d0cf73d3ba25255).

### 13.6. Чего эта ветка не доказывает

- Она не доказывает, что batch=32 помещается на GTX 1650 4GB: максимум 32 — верхняя граница списка кандидатов, а не фиксированный выбранный batch.
- Она не содержит измерения реального выбранного batch, throughput, peak CUDA VRAM или полного training wall time на пользовательской карте.
- Calibration не вызывает optimizer.step(); memory peak на самом optimizer update может отличаться от probe.
- Пять коротких повторов не заменяют sustained thermal/throughput benchmark.
- Более крупный batch меняет число optimizer updates на эпоху, хотя LR schedule и resume cursor привязаны к числу target windows; это intentional geometry-preserving schedule, но не эмпирическое доказательство той же optimization trajectory.
- Learning rate не масштабируется автоматически вверх, потому что batch_lr_scale_cap остаётся 1.0.
- Не меняются ни architecture, ни RFS2 wire/storage semantics, ни model parameter count. Это **только более агрессивная калибровка batch size**.

### 13.7. Проверенные источники

- [Ветка HEL Fractal Instruct aggressive-batch](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-instruct-aggressive-batch-rfs2-2026-12-29)
- [Compare: 3 commits от adaptive-batch tip](https://github.com/YearOR365/RFS2_Prototype/compare/16bc0256669bbb63237b07edbec4d8afd8a62dea8c3813162a50ae3cc53e0ce2...2305fb5eb8e84a1f91c811744bda5a852202ee8ccc2856c10d0cf73d3ba25255)
- [Aggressive GTX1650 config](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-aggressive-batch-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_GTX1650.json)
- [Aggressive adaptive trainer](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-aggressive-batch-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_TRAIN_RFS2.py)
- [Aggressive Instruct documentation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-aggressive-batch-rfs2-2026-12-29/docs/architecture/HEL_FRACTAL_INSTRUCT_RFS2_RU.md)

---



## 14. Ветка 13 — HEL Fractal Instruct full-data-fast: full answer-byte coverage + causal SDPA fast path

**Ветка:** [feature/hel-fractal-instruct-full-data-fast-rfs2-2026-12-29](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-instruct-full-data-fast-rfs2-2026-12-29)  
**Tip:** [2daaf739e9b9](https://github.com/YearOR365/RFS2_Prototype/commit/2daaf739e9b98ca59cbd9ed9248a9acf307fbc539e465b65ecc71b4c8dbc74d9), 2026-12-29 05:16:37 UTC.  
**База:** исходная HEL Fractal Instruct Causal v1 tip b6935291658d... Compare показывает **30 branch-only commits**, без commits позади базы.  
**Историческое положение:** это не потомок aggressive-batch. Tip full-data-fast является предком adaptive-batch tip: adaptive-batch добавляет к нему ещё 17 коммитов, а aggressive-batch добавляет 3 коммита поверх adaptive. Это исторический срез одной последовательной линии: Instruct v1 → full-data-fast → adaptive-batch → aggressive-batch.  
**Статус:** исходники на tip этой ветки, config, docs и compare проверены. Documentation branch прямо говорит, что обучение и запуск на target Windows PC не выполнялись.

### 14.1. Что эта версия добавила к исходной Instruct v1

Full-data-fast сохраняет саму модельную архитектуру HEL Fractal Instruct Causal v1, но делает два больших изменения в работе:

1. **Полное, непересекающееся покрытие assistant targets.** Вместо выборки random crops с replacement каждый assistant target byte и EOS распределяются по окнам, которые посещаются в каждой эпохе в фиксированной seeded permutation.
2. **Fast causal attention path.** Summary events остаются K/V context, но их query-side attention/FFN outputs больше не вычисляются, поскольку следующие блоки и LM head используют только raw-byte positions. Для небольших окон применяется один SDPA call, а для больших сохраняется chunked causal mask.

Параллельно усиливается validation: полный held-out target-window set проверяется на epoch boundary; промежуточные checkpoints используют только monitor sample. Все selectors generation проходят общий trained-step/full-split/base-quality gate.

Это не новая архитектура, не новый FractalMerge, не новый optimizer и не новый RFS2 archive format.

### 14.2. Полное покрытие ответа как training objective

При sequence_bytes=384:
- context_bytes = 192;
- target_stride = 192;
- каждый answer range, включая EOS, делится на непересекающиеся target windows по максимум 192 byte;
- для каждого target window берётся до 192 предшествующих bytes контекста;
- loss mask выставляется только на целевой участок и EOS;
- prompt bytes остаются conditioning context, а не loss targets.

Train sampler создаёт детерминированную permutation всего массива target windows для каждой эпохи. Seed для epoch задаётся как data_order_seed + epoch_index × 1,000,003. Training progress в RFS2 сохраняет data_epoch/data_cursor/data_order_seed/data_order_policy. Поэтому прерывание может быть восстановлено с конкретной позиции внутри permutation, а не только с начала эпохи или случайно выбранной записи.

Главный смысл этой смены: при завершённой эпохе каждый byte assistant answer и EOS был exactly once loss target. Контекстные байты могут повторяться в соседних input windows, но они не получают повторный loss target за пределами принадлежащего им окна.

### 14.3. Static hardware-aware batch selection — верхняя граница 2

В этой ветке уже есть автоматический batch selection, но это **не runtime throughput calibration**.

Когда batch_size=0:
- CUDA: считывается текущая free VRAM; от неё берётся 40% как budget;
- estimated event count = 2 × sequence_bytes;
- строится эвристическая оценка attention workspace: 128 × events × heads × 4 × estimated_layers × 3;
- per-example estimate — максимум из 384 MiB и attention estimate;
- итоговый CUDA batch ограничивается диапазоном 1…2 по отношению budget/per_example;
- CPU path ограничивается max 2 и оценкой 3 GiB RAM на одну batch row.

При config sequence_bytes=384, 6 heads, 4 initial blocks + 2 planned growth rounds, верхняя граница автоматического batch остаётся 2. Пользователь может передать явный --batch-size, тогда heuristic sizing обходится и возвращается requested batch.

В этой точке нет:
- candidate probe sizes 1/2/4/6/8...;
- timed forward/backward throughput comparison;
- peak allocated/reserved memory measurement для каждого кандидата;
- safety threshold в процентах measured extra peak на каждый batch;
- выбора самого маленького batch within 5% or 1% от peak throughput.

Эти механизмы появились в следующих 17 adaptive-batch commits (раздел 12), а затем были расширены до batch 32 в aggressive-batch (раздел 13).

### 14.4. Resume cursor жёстко связан с batch geometry

Full-data-fast сохраняет:
- exact immutable dataset revision + source SHA;
- data_order_seed;
- data_epoch и data_cursor;
- sequence_bytes;
- batch_size;
- optimizer tensors/moments;
- sampler/CPU/CUDA RNG and GradScaler state.

При resume, если checkpoint уже содержит full-data cursor, код требует совпадения как sequence_bytes, так и batch_size с сохранённой training configuration. Иначе resume отклоняется. Это предотвращает повтор/пропуск окон в прежней cursor geometry, но одновременно не позволяет автоматически подобрать другой batch при продолжении.

В adaptive-batch следующие 17 commits изменили этот контракт:
- cursor остаётся в target-window units;
- remaining optimizer updates пересчитываются под новый batch;
- learning-rate schedule привязывается к consumed target windows, поэтому изменение batch не смещает warmup/cosine progress;
- перед batch change создаётся/reuses complete validation baseline.

Именно отсутствие этой гибкости — одно из конкретных отличий full-data-fast от adaptive-batch.

### 14.5. LR schedule и optimizer на этом этапе

- Optimizer — AdamW, CUDA foreach=True если backend поддерживает; иначе обычный AdamW fallback.
- Base learning rate 0.0003; growth learning rate 0.00015; weight decay 0.01; warmup 300 steps; gradient clip 1.0.
- В full-data-fast warmup/cosine schedule обновляется по local optimizer step, а не по числу consumed target windows.
- Так как checkpoint cursor требует тот же batch_size, data geometry и optimizer-step schedule продолжаются в сохранённой конфигурации.
- Для legacy checkpoint без data_order_policy базовый LR уменьшается вдвое при переходе от старого random-with-replacement sampler к новой полной data coverage. Это снижает скачок LR при смене training semantics.

В adaptive-batch это будет изменено: LR schedule перейдёт к target-window progress, чтобы batch size мог безопасно меняться между resume.

### 14.6. Attention fast path и его математическая граница

В каждом FractalCausalBlock:
- Q/K/V вычисляются для всех raw-token и summary events;
- query tensor выбирается только для raw byte token positions;
- summary events остаются keys/values, доступными causal queries;
- query-side attention output и FFN для summary events пропускаются, так как их hidden outputs не потребляются следующим block или LM head;
- raw token queries сохраняют прежний causal event mask.

Выбирается SDPA path по оценке mask workspace:

workspace = batch × heads × token_queries × event_keys × 4 bytes

- если workspace ≤ 32 MiB, выполняется один dense causal SDPA call;
- иначе строится bounded mask на 128 query rows за раз, с тем же causal constraint.

В incremental generation аналогичная оптимизация: новый raw byte event получает attention+FFN query output, а все same-position recursive summary events добавляются в KV cache как K/V без отдельного query-side output.

Это устраняет вычисления, чей результат не используется, и уменьшает число SDPA calls для short windows. Но это **не sparse attention и не linear attention**: каждый raw-byte query всё ещё может читать все доступные causal prior keys; event-level attention compute остаётся квадратичным по порядку величины.

### 14.7. Validation и generation gate уже стали строгими

Config:
- eval_examples=0 → полный validation split;
- checkpoint_eval_windows=1024 → промежуточный monitor sample;
- checkpoint_interval=4000;
- min_quality_steps=4000.

При промежуточном checkpoint:
- если data cursor не на epoch boundary, оценивается до 1,024 held-out target windows;
- если epoch завершена, оцениваются все held-out target windows и report получает full_split=true.

Base-quality gate требует:
1. global_step ≥ 4,000;
2. full_split validation report;
3. mean loss ниже log(256) − 0.02 nats/byte.

Рост разрешён только после полного held-out evaluation. Candidate сравнивается с baseline на полном validation target-window set:
- improvement ≥ 0.003 nats/byte;
- никакая измеренная short/medium/long stratum не должна регрессировать более чем на 0.04;
- memory/resource admission проверяется до allocation candidate.

Изменённый resolver в этой ветке применяет quality gate ко всем revision selectors: latest, best и exact revision string. Step-zero или sampled-only checkpoint остаётся доступен для resume, но generation не должна принимать его как опубликованную модель.

### 14.8. Resume старых checkpoint: явный переход к full-data coverage

Если старый Instruct v1 checkpoint не содержит data_order_policy/cursor:
- его старый sampled validation score признаётся несопоставимым с новым full-window loss metric;
- best pointer и best score очищаются;
- base LR уменьшается вдвое;
- для legacy checkpoint, который ещё был в base-training stage, full-data coverage начинается с сохранённого global/stage cursor;
- для legacy checkpoint, уже отмеченного как base-trained/growth-accepted/training-complete, trainer выполняет полные configured data passes до нового growth decision.

Это лучше, чем объявлять прежнюю случайную выборку полным проходом. После полного validation baseline создаётся RFS2 revision с обновлённым metadata/cursor; неизменённые model/optimizer tensors наследуются от parent по FamilyGraph.

### 14.9. RFS2 persistence на full-data-fast tip

Никакого нового RFS2 archive format здесь нет:
- immutable RFS2 dataset family и model family сохраняются;
- dataset содержит token stream, record offsets, assistant target ranges, split IDs и source provenance;
- model revisions используют embedded FamilyGraph, обычные tensor payloads и sparse logical tensor inheritance;
- model weights, AdamW moments, CPU/sampler/CUDA RNG, GradScaler state, validation report, best revision, stage cursor и full-data cursor сохраняются в RFS2;
- generation loads requested logical tensors через FamilyGraph lineage and verifies archive integrity.

Ветка добавляет строгий gate на revision selection и full-data cursor metadata; она не переводит веса в .rfsrf и не исполняет сжатые RFS2 references непосредственно GPU kernels.

### 14.10. Что именно добавили 30 commits этой исторической версии

| Коммит(ы) | Что добавлено/исправлено |
|---|---|
| [fd1531a7](https://github.com/YearOR365/RFS2_Prototype/commit/fd1531a73843), [c8dc1e78](https://github.com/YearOR365/RFS2_Prototype/commit/c8dc1e78c95c) | Single-call causal SDPA для bounded windows и описание fast path |
| [8e25dbe6](https://github.com/YearOR365/RFS2_Prototype/commit/8e25dbe6500e), [c90df59f](https://github.com/YearOR365/RFS2_Prototype/commit/c90df59f31c2) | Полное детерминированное прохождение training records и resumable epoch order |
| [dec76caf](https://github.com/YearOR365/RFS2_Prototype/commit/dec76cafd57f), [f3524e42](https://github.com/YearOR365/RFS2_Prototype/commit/f3524e429811) | Quality gate для всех revision selectors и выбор exact immutable revisions |
| [c62c7f8c](https://github.com/YearOR365/RFS2_Prototype/commit/c62c7f8c5bb4), [9214dc35](https://github.com/YearOR365/RFS2_Prototype/commit/9214dc3552eb) | Пропуск unused summary query outputs в обычном и streaming generation forward |
| [f93d97ff](https://github.com/YearOR365/RFS2_Prototype/commit/f93d97ff4079), [9924d3d6](https://github.com/YearOR365/RFS2_Prototype/commit/9924d3d6fb26) | Непересекающиеся target windows; loss по каждому assistant target byte/EOS |
| [a15d0adc](https://github.com/YearOR365/RFS2_Prototype/commit/a15d0adc86f4), [4007aaf2](https://github.com/YearOR365/RFS2_Prototype/commit/4007aaf243d6) | Cursor geometry and half-context/half-target window split |
| [9946c0ef](https://github.com/YearOR365/RFS2_Prototype/commit/9946c0ef7e04), [f879e39c](https://github.com/YearOR365/RFS2_Prototype/commit/f879e39c7604) | Full held-out evaluation at epoch boundaries and full-split quality gate |
| [ce7de676](https://github.com/YearOR365/RFS2_Prototype/commit/ce7de6767632), [1b33704d](https://github.com/YearOR365/RFS2_Prototype/commit/1b33704de5da) | 1,024-window checkpoint monitor sample |
| [674b45da](https://github.com/YearOR365/RFS2_Prototype/commit/674b45daff73), [b0d9f1d9](https://github.com/YearOR365/RFS2_Prototype/commit/b0d9f1d97966), [d79174c0](https://github.com/YearOR365/RFS2_Prototype/commit/d79174c0e448) | Preserve best revision, reuse complete validation reports, growth only after full validation |
| [91890c7f](https://github.com/YearOR365/RFS2_Prototype/commit/91890c7f6ef4), [8cbb2651](https://github.com/YearOR365/RFS2_Prototype/commit/8cbb2651fe4b), [3df8ea97](https://github.com/YearOR365/RFS2_Prototype/commit/3df8ea971d00) | Exact data-order seed, bounded long-context masks, block legacy sampled revisions from generation |
| [89c14084](https://github.com/YearOR365/RFS2_Prototype/commit/89c14084c17d), [d1033d92](https://github.com/YearOR365/RFS2_Prototype/commit/d1033d9241db), [c0d3f881](https://github.com/YearOR365/RFS2_Prototype/commit/c0d3f881a159) | Safe legacy full-data transition and trained-step gate |
| [504282a0](https://github.com/YearOR365/RFS2_Prototype/commit/504282a01bbe), [2daaf739](https://github.com/YearOR365/RFS2_Prototype/commit/2daaf739e9b9) | Safe serialization/restoration of unset or non-finite best validation loss |

Полный список: [compare Instruct v1 → full-data-fast (30 commits)](https://github.com/YearOR365/RFS2_Prototype/compare/b6935291658d001ecf16884a39b304526e119be8116e6b715f34ac8bd8763256...2daaf739e9b98ca59cbd9ed9248a9acf307fbc539e465b65ecc71b4c8dbc74d9).

### 14.11. Сопоставление трёх последовательных этапов

| Свойство | Full-data-fast | Adaptive-batch | Aggressive-batch |
|---|---|---|---|
| Tip | 2daaf739e9b9 | 16bc0256669b | 2305fb5eb8e8 |
| Branch-only commits от предыдущей точки | 30 от Instruct v1 | +17 | +3 |
| Полное покрытие answer targets | Да | Да | Да |
| Full held-out validation at epoch boundary | Да | Да | Да |
| Fast causal SDPA path | Да | Да | Да |
| Автоматический batch | Static memory heuristic, max 2 | Measured probe, max 8 | Measured probe, max 32 |
| VRAM extra-peak budget | 40% free VRAM heuristic | 45% free VRAM | 75% free VRAM |
| Throughput tolerance | Нет probe | 5% | 1% |
| Timed probe repeats | Нет | 3 | 5 |
| Batch size change on same resume cursor | Rejected | Supported with window-based schedule | Supported |
| Batch-related LR scaling | Нет probe | Cap 1.0 default | Cap 1.0 default |
| RFS2 wire/schema | Same immutable tensor families | Same | Same |
| Target Windows training verified | No | No | No |

**Interpretation:** full-data-fast is the functional transition that established exact answer-byte coverage and strict full-held-out validation. Adaptive-batch adds measured throughput/VRAM calibration and flexible resume geometry. Aggressive-batch only widens the batch probe and increases its allowed memory/throughput aggressiveness. Эти три branch names описывают последовательные состояния одного development lineage, а не три независимые neural architectures.

### 14.12. Что эта ветка не доказывает

- Full-data-fast does not contain measured GPU batch calibration; auto batch is an estimate capped at 2.
- A 2-epoch training configuration is the default when base_epochs=2; base_steps=8000 is only used when base_epochs=0 or when CLI overrides step target. It is not necessarily 8,000 optimizer steps in the default two-epoch path.
- Resume with saved full-data cursor requires same batch_size and sequence_bytes; adaptive-batch later relaxes only batch_size.
- The branch docs say target Windows training/tests were not run; throughput and GPU memory behavior remain unverified.
- Complete validation is a stronger gate than Instruct v1 sampled validation, but it is still the held-out validation split, not a separate third final test set.
- RFS2 remains immutable tensor/optimizer/RNG persistence and sparse FamilyGraph lineage, not .rfsrf compressed neural weight execution.

### 14.13. Проверенные источники

- [Ветка HEL Fractal Instruct full-data-fast](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-instruct-full-data-fast-rfs2-2026-12-29)
- [Compare: 30 commits от базовой Instruct v1](https://github.com/YearOR365/RFS2_Prototype/compare/b6935291658d001ecf16884a39b304526e119be8116e6b715f34ac8bd8763256...2daaf739e9b98ca59cbd9ed9248a9acf307fbc539e465b65ecc71b4c8dbc74d9)
- [Compare: следующие 17 commits до adaptive-batch](https://github.com/YearOR365/RFS2_Prototype/compare/2daaf739e9b98ca59cbd9ed9248a9acf307fbc539e465b65ecc71b4c8dbc74d9...16bc0256669bbb63237b07edbec4d8afd8a62dea8c3813162a50ae3cc53e0ce2)
- [Full-data-fast architecture and training guide](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-full-data-fast-rfs2-2026-12-29/docs/architecture/HEL_FRACTAL_INSTRUCT_RFS2_RU.md)
- [Full-data-fast trainer](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-full-data-fast-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_TRAIN_RFS2.py)
- [Full-data-fast config](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-full-data-fast-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_GTX1650.json)
- [Causal SDPA fast path](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-full-data-fast-rfs2-2026-12-29/hel/fractal_instruct.py)
- [RFS2 quality resolver](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-full-data-fast-rfs2-2026-12-29/hel/fractal_instruct_storage.py)

---



## 15. Ветка 14 — HEL Fractal Prefix Memory (FPM): bounded dyadic prefix frontier вместо растущего KV

**Ветка:** [feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29)  
**Tip:** [403c81a3bb97](https://github.com/YearOR365/RFS2_Prototype/commit/403c81a3bb973c1e231f57df8d585d175b01bf6da4216ccd8d38f5d41efcf425), 2026-12-29 09:20:51 UTC.  
**Прямая база:** aggressive-batch tip [2305fb5eb8e8](https://github.com/YearOR365/RFS2_Prototype/commit/2305fb5eb8e84a1f91c811744bda5a852202ee8ccc2856c10d0cf73d3ba25255).  
**История:** ровно **5 branch-only commits** поверх aggressive-batch. Compare показывает 4 добавленных файла, 4 изменённых файла и один новый GitHub Actions workflow. Существующие trainable tensor names/shapes не заменялись.  
**Статус:** реализован исследовательский FPM attention/cache path и read-only A/B benchmark harness. GPU/Windows acceptance не подтверждён. GitHub CPU smoke workflow пытался запуститься, но завершился на checkout до запуска Python-тестов; точная причина приведена ниже.

### 15.1. Суть: модель не стала другой сетью, изменился способ представлять старую историю

FPM — новая политика работы с causal context для существующей HEL Fractal Instruct Causal v1.

Важное отличие от предыдущей Instruct:
- раньше каждый block строил fractal summary pyramid, но в attention одновременно оставались все raw byte events и все summary events;
- старые сводки дополняли историю, но не заменяли собой удалённые raw K/V;
- следовательно, event sequence и KV cache продолжали расти вместе с длиной истории.

FPM впервые использует fractal tree как **компактное покрытие префикса**. Старый префикс представляется набором непересекающихся обученных FractalMerge summaries, а исходные raw states сохраняются только для локального хвоста около текущего query tile.

Это изменение attention/memory execution policy, не новый tokenizer, не новый block type и не новая модельная линия вроде DG_05.

### 15.2. Параметры модели не меняются

**[CODE]** В FPM не добавлены, не удалены и не переименованы trainable parameters:
- embedding и LM head имеют прежние имена и формы;
- каждый FractalCausalBlock содержит прежние FractalMerge, QKV, attention output, FFN, LayerNorm и residual scale;
- rank/width/base block count остаются прежними;
- число элементов state_dict при одинаковом model growth state не меняется.

Базовый GTX1650 profile по-прежнему:
- width=384;
- heads=6;
- FF multiplier=3;
- initial blocks=4;
- base rank=96;
- dropout=0.05;
- sequence_bytes=384;
- рост width/rank остаётся прежней append-only политикой.

Поэтому warm-start возможен без преобразования матриц/тензоров. Существующие weights и AdamW tensors восстанавливаются напрямую. Однако одинаковые веса при dense и FPM дают разные представления доступной истории, то есть одинаковые tensor shapes не означают одинаковую вычислительную функцию или сопоставимые старые validation scores.

### 15.3. FPM задаётся тремя policy parameters

В model_config добавлены/сохраняются:
- attention_mode: dense или fractal-prefix;
- fractal_local_window (W);
- fractal_query_tile (T).

В config этого branch:
- attention_mode = dense;
- fractal_local_window = 64;
- fractal_query_tile = 128.

Следовательно, FPM здесь **не включается автоматически**. Значение dense сохраняет контрольный путь. Чтобы проверить FPM, режим задаётся явно через trainer CLI или сохраняется в соответствующем model revision.

Старые RFS2 checkpoints без этих policy fields загружаются как dense с W=64/T=128 по умолчанию. При этом loader реконструирует модель из metadata checkpoint, а не переопределяет сохранённую topology текущим JSON config. Простое изменение GTX1650 JSON не переводит уже сохранённую модель в FPM.

### 15.4. Геометрия prefix cover

Пусть:
- W — число raw bytes, сохраняемых перед началом query tile;
- T — длина query tile;
- q — абсолютная позиция очередного raw byte;
- s = floor(q/T) × T — начало его tile.

Тогда граница сжатого префикса:

c(q) = max(0, s − W)

Пример с W=64 и T=128:
- первый tile начинается в 0: c=0, весь этот tile остаётся raw;
- tile с началом 128: c=64, первые 64 byte уже можно заменить prefix summary;
- tile с началом 256: c=192, префикс [0,192) заменяется dyadic summaries, а последние 64 byte перед tile и текущий tile остаются raw.

Prefix interval [0,c) раскладывается функцией _canonical_prefix_cover() на левостороннее каноническое dyadic cover:
- каждый node aligned к размеру 2^level;
- intervals не пересекаются;
- объединение nodes покрывает [0,c) точно, без пробелов;
- узлы идут слева направо;
- число nodes не превышает число единичных битов длины префикса, то есть O(log c).

Например, префикс длины 192 может быть представлен двумя блоками: один интервал длиной 128 и следующий интервал длиной 64. Это не один общий summary всего прошлого: разные части префикса представлены разными обученными поддеревьями.

### 15.5. Как FPM меняет набор K/V для каждого query tile

В режиме fractal-prefix forward каждого block выполняет:

1. Применяет input projection и строит fractal events только до максимальной границы сжатого префикса, необходимой данному input batch.
2. Определяет raw token event positions.
3. Для каждого query tile строит каноническое prefix cover для cutoff этого tile.
4. Собирает объединение summary events, используемых всеми tile covers данного batch.
5. Проецирует Q только для raw byte events.
6. Проецирует K/V только для raw byte events и summary events из этого объединения.
7. Для каждого tile выбирает K/V канонического prefix cover и raw bytes от cutoff до конца текущего query tile.
8. Строит boolean causal mask: prefix summaries доступны полностью, raw key разрешён только если его абсолютная позиция не правее соответствующего query.
9. Выполняет scaled_dot_product_attention только для raw byte queries.
10. Применяет attention output, residual и FFN для raw token outputs, которые идут в следующий block и затем в LM head.

**Selective K/V — отдельная оптимизация.** Неиспользуемые fractal summary levels не проходят K/V projection. Summary events не имеют отдельного query-side attention/FFN output, потому что следующие blocks и LM head получают только raw byte states. Dense-reference сохраняется как контрольная реализация.

Это не просто замена полной causal mask на локальную. FPM сокращает также количество K/V событий, которые реально хранятся/проецируются и доступны запросу.

### 15.6. Почему в FPM нет одного глобального summary token

У каждого prefix interval есть собственный node с:
- скрытым состоянием, полученным обученным FractalMerge;
- абсолютным right-edge timestamp;
- recursive level;
- проекциями key/value;
- интервалом исходных bytes, который node покрывает неявно через canonical cover.

Смысловая/геометрическая граница сохраняется в дереве: крупный node покрывает большую старую область, соседний меньший node — отдельную следующую область. Ни один byte не представлен сразу несколькими overlapping prefix entries.

Позиционные признаки по-прежнему вычисляются из timestamp и level через прежний sinusoidal encoding. Новая обучаемая position table или router не добавлены.

### 15.7. Prefix state для incremental generation

В dense path каждый layer хранит:
- FractalStreamStack для построения новых recursive summaries;
- FractalKVCache, в котором raw и fractal events остаются с момента начала генерации.

В FPM вместо этого каждый layer хранит FractalPrefixMemoryState:

| Поле | Смысл |
|---|---|
| prefix_nodes | binary frontier: непересекающиеся dyadic subtrees, покрывающие весь сжатый префикс [0,prefix_length) |
| local | deque исходных hidden/key/value entries после границы prefix |
| prefix_length | число исходных bytes, покрытых frontier |
| position | следующая абсолютная позиция генерации |
| local_window/query_tile | W/T policy |
| max_bytes/_resident_bytes | runtime memory budget и фактический учёт resident tensors |

На prefill:
- вычисляется последний cutoff для последнего input byte;
- prefix cover reconstructs нужные pyramid nodes;
- для каждого prefix node сохраняются hidden + K/V;
- все raw bytes после cutoff копируются в local deque;
- проверяется, что prefix cover точно покрывает объявленную длину и memory budget.

На каждом следующем byte:
1. Проверяется, что state.position совпадает с абсолютной позицией вызова.
2. Вычисляется новый cutoff по текущему query tile.
3. Если tile не сменился, local tail просто растёт на один raw entry.
4. При продвижении cutoff старые raw entries извлекаются из deque по порядку.
5. Каждый evicted hidden state вставляется в binary frontier: если уровень свободен, leaf сохраняется; если уровень занят, два дочерних состояния объединяются тем же обученным block.fractal operator. Carry продолжается вверх, пока не найдётся свободный уровень.
6. Для финального merged node добавляется timestamp/level encoding и вычисляется K/V. Промежуточные merge results, которые сразу становятся дочерними для следующего carry, отдельно в K/V cache не сохраняются.
7. Текущий raw byte получает Q/K/V и attends к prefix frontier + оставшемуся raw local tail + current byte.
8. Новый raw hidden/K/V помещается в local deque.

Таким образом, число resident K/V entries каждого layer становится O(W+T+log N), где N — длина всей уже сгенерированной последовательности. Число original bytes, представленных frontier, может быть огромным, но их resident representation — небольшой набор summary nodes.

Memory budget учитывает не только key/value tensors, но также hidden states, которые понадобятся для будущих FractalMerge carries. В HELFractalInstructModel.prefill() общий cache budget делится между активными blocks. При превышении per-layer budget state выбрасывает MemoryError; FPM не обещает бесконечную память.

### 15.8. FPM не делает attention бесплатным

FPM уменьшает доступный key set с полной истории событий до:
- O(log N) prefix summary nodes;
- до W+T raw local entries.

Но остаются:
- каждый raw byte проходит embedding, QKV query, attention output, FFN и LM head;
- при tile eviction вычисляются FractalMerge carries и K/V для новых frontier nodes;
- SDPA работает по selected K/V и boolean mask, это не специализированный sparse CUDA kernel;
- generation всё ещё выполняет работу на каждом новом byte;
- prefill строит общую recursive pyramid до максимальной необходимой cutoff и union selected summary K/V.

Для sequence length 384, W=64/T=128 docs оценивают около 766 events для dense path; FPM ограничивает raw key suffix примерно 192 bytes плюс несколько prefix nodes на query tile. Это оценка числа доступных events, а не benchmark throughput.

**Нельзя переводить уменьшение attention interactions в тот же коэффициент ускорения всей эпохи.** FractalMerge, FFN, backward, AdamW, target-window gathering, H2D transfers, CUDA launch overhead, validation и RFS2 commits остаются. Документ ветки прямо требует измерять throughput, peak VRAM, GPU utilization, время эпохи и quality strata на конкретной SM75/PyTorch/CUDA сборке.

### 15.9. Warm-start и RFS2 — что сохраняется, а что нет

**Постоянное состояние остаётся в RFS2:**
- model tensors;
- AdamW moment tensors/steps;
- CPU/sampler/CUDA RNG;
- exact dataset revision and source SHA;
- data-window cursor and training stage;
- validation report/best revision;
- attention policy и W/T в model_config/training_config;
- growth history и model revision lineage.

**Не сохраняется в RFS2:**
- текущий per-layer FractalPrefixMemoryState;
- его local deque;
- prefix frontier hidden/K/V entries;
- временные prefill/advance caches.

Эти объекты создаются заново в памяти процесса при inference. Они не являются новой model family или checkpoint format.

FPM не использует .rfsrf и не сохраняет K/V как DOMAIN_REF/TRANSFORM/residual tensors. Модельные weights остаются обычными immutable RFS2 tensor payloads с существующим FamilyGraph sparse inheritance. Python/PyTorch runtime по-прежнему загружает weights в CPU/GPU memory и выполняет neural operations.

### 15.10. Переключение dense ↔ FPM: совместимость и найденный code/documentation gap

Документация ветки предписывает менять attention policy на границе эпохи, чтобы весь проход данных не перемешивал разные memory policies. При изменении attention_mode/W/T:
- старые веса загружаются без преобразования;
- optimizer moments восстанавливаются по прежним именам/формам;
- старый validation score сбрасывается как несопоставимый;
- выполняется новая полная held-out validation под новой attention policy;
- новая best revision допускается только после нового quality gate.

**Проверка фактического trainer выявила важное расхождение:** код проверяет data_cursor=0 при изменении sequence_bytes, потому что тогда меняется геометрия target windows. Но при изменении только attention_mode, fractal_local_window или fractal_query_tile отдельной проверки data_cursor=0 нет. Ветка записывает новую policy, сбрасывает старый validation/best score, выполняет полную validation baseline и сохраняет новую metadata revision, но может продолжить обучение с существующего ненулевого cursor.

Поэтому требование «переключать FPM только на границе эпохи» в документации строже, чем реальная проверка trainer. Это не следует скрывать: для аккуратного эксперимента использовать epoch boundary вручную; в коде данной ветки строгий guard внимания отсутствует. Sequence-byte geometry guard, напротив, реализован явно.

### 15.11. Smoke tests и A/B benchmark: что проверяется и что реально произошло

В ветке добавлены два инструмента.

**HEL_FRACTAL_PREFIX_MEMORY_SMOKE.py** проверяет:
- canonical prefix cover для всех длин от 0 до 2048 без перекрытий, дыр и неправильного alignment;
- forward shape и конечность loss/градиентов;
- отсутствие влияния будущих bytes на более ранние logits;
- совпадение logits полного forward и prefill;
- parity между prefill/advance и полным forward на последовательных generated bytes;
- прохождение нескольких query-tile boundaries;
- ограничение local deque и prefix_length/local length invariant;
- соблюдение resident memory budget.

Это небольшой тест на модели width=96, heads=6, FF=2, two blocks rank24, W=8/T=16. Он проверяет алгоритмические свойства, но не реальную скорость или пригодность target GTX1650.

**HEL_FRACTAL_PREFIX_MEMORY_BENCHMARK.py**:
- загружает один RFS2 model revision и immutable dataset revision;
- сравнивает dense и fractal-prefix на тех же target windows;
- запускает batch candidates (по умолчанию 4, 8, 12, 16, 20, 24, 32);
- измеряет input bytes/s и дополнительный peak allocated/reserved memory;
- делает forward/backward, но не optimizer.step();
- восстанавливает CPU/CUDA RNG после каждой измеряемой конфигурации;
- не изменяет weights, optimizer state, RFS2 revisions или external checkpoints.

Следовательно, benchmark — read-only A/B throughput probe, а не полное training epoch acceptance. Даже успешный benchmark не заменяет обучение/validation под FPM.

**Фактический GitHub Actions результат:**
- Добавлен workflow .github/workflows/hel-fpm-smoke.yml, который запускает только CPU smoke на ubuntu-latest/Python 3.11.
- Run ID: 52480848290, commit event: b30a4fdfc47e....
- GitHub Actions job cpu-smoke завершился conclusion=failure на шаге Checkout.
- Лог checkout пытался получить raw commit SHA как удалённый ref и получил сообщение: fatal: couldn't find remote ref b30a4fdfc47e....
- Python setup, установка CPU PyTorch и шаг Run fractal memory smoke tests были skipped.
- На более позднем tip 403c81a3bb97 отдельного push workflow run нет.

**Правильная интерпретация:** это не провал assertions FPM и не подтверждение ошибки в математике. Это failed CI checkout; сами smoke assertions этим run не выполнялись. В этой ветке нет подтверждённого CPU smoke PASS, CUDA smoke PASS, GTX1650 A/B результатa или target Windows training. Документация самой ветки и условия принятия это также подчёркивают.

### 15.12. Изменения 5 commits ветки

| Коммит | Что добавлено/изменено |
|---|---|
| [ebe7fc3f](https://github.com/YearOR365/RFS2_Prototype/commit/ebe7fc3f9acb4cf91bc5b5074408d015fb8ca0874b67eb1351cf434ee7fee414) | Добавлен экспериментальный fractal-prefix attention/cache path с warm-start совместимостью RFS2 |
| [10c9d592](https://github.com/YearOR365/RFS2_Prototype/commit/10c9d5921bb73cb8529c1fa6a03be9065d04103e2c15bbc7881a3b522b6848f0) | Оптимизирована сборка prefix pyramid, добавлены runtime policy diagnostics |
| [b30a4fdf](https://github.com/YearOR365/RFS2_Prototype/commit/b30a4fdfc47ec442e3f5560b6b114696e0f4a168545913c79cb6cecd74becd65) | Добавлены CPU smoke script и GitHub Actions workflow |
| [e5eda54a](https://github.com/YearOR365/RFS2_Prototype/commit/e5eda54a9c2c7281b20756feb0f233e228ea20d2c99231a4302fbbdca05f585b) | Исправлена форма incremental token state между blocks: нормализация [batch,width] и [batch,1,width] |
| [403c81a3](https://github.com/YearOR365/RFS2_Prototype/commit/403c81a3bb973c1e231f57df8d585d175b01bf6da4216ccd8d38f5d41efcf425) | Исправлен import dataset family в benchmark, checkpoint interval сокращён до 1,000 шагов |

### 15.13. Что заменено и чего FPM не делает

**Добавлено/заменено:**
- dense all-history K/V policy получила экспериментальную fractal-prefix alternative;
- растущий generation KV cache заменён per-layer binary prefix frontier + bounded raw tail в режиме FPM;
- все summary K/V заменены на selected summary nodes, реально используемые prefix covers;
- query-side computation summary events пропускается, K/V summary events сохраняются;
- в model_config/RFS2 записываются attention_mode/W/T, а old checkpoints остаются dense по умолчанию.

**Не удалено:**
- dense attention path остаётся в коде как контрольная/совместимая policy;
- обычные FractalKVCache/FractalStreamStack остаются для dense generation;
- FractalMerge, QKV/FFN/LayerNorm/LM head и trainable parameter tensor shapes остаются прежними;
- RFS2 Archive format, tensor schemas, FamilyGraph lineage и dataset family не меняются.

**Не реализовано/не доказано:**
- content-adaptive prefix retrieval/router; текущий cover полностью геометрический;
- sparse/fused native CUDA attention kernels;
- compressed .rfsrf neural-weight execution;
- сохранение FPM runtime frontier в RFS2;
- измеренный speedup/VRAM benefit на GTX1650;
- пройденный CPU smoke run: CI checkout failed before the test command;
- CUDA smoke, full FPM training acceptance и full held-out comparison;
- строгий code-level enforcement epoch-boundary при изменении только attention policy.

### 15.14. Источники этой записи

- [Ветка HEL Fractal Prefix Memory Evolution](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29)
- [Compare: 5 commits от aggressive-batch tip](https://github.com/YearOR365/RFS2_Prototype/compare/2305fb5eb8e84a1f91c811744bda5a852202ee8ccc2856c10d0cf73d3ba25255...403c81a3bb973c1e231f57df8d585d175b01bf6da4216ccd8d38f5d41efcf425)
- [FPM architecture and RFS2 evolution note](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29/docs/architecture/HEL_FRACTAL_PREFIX_MEMORY_EVOLUTION_RFS2_RU.md)
- [FPM model implementation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29/hel/fractal_instruct.py)
- [RFS2 checkpoint/storage policy](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29/hel/fractal_instruct_storage.py)
- [FPM smoke checks](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29/experiments/HEL_FRACTAL_PREFIX_MEMORY_SMOKE.py)
- [Dense vs FPM read-only benchmark](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29/experiments/HEL_FRACTAL_PREFIX_MEMORY_BENCHMARK.py)
- [CPU GitHub Actions workflow](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29/.github/workflows/hel-fpm-smoke.yml)
- [Actual CPU smoke workflow run](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52480848290)

---



## 16. Ветка 15 — HEL Fractal Tile Fusion FP32: fused block completion + cached event geometry

**Ветка:** [feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29)  
**Tip:** [8b2e64d139df](https://github.com/YearOR365/RFS2_Prototype/commit/8b2e64d139dfc3e3ee9ed30bd370629ab06d6ea59fb5869e1aa69bad0e511982), 2026-12-29 11:39:44 UTC.  
**Прямая база:** FPM branch tip [403c81a3bb97](https://github.com/YearOR365/RFS2_Prototype/commit/403c81a3bb973c1e231f57df8d585d175b01bf6da4216ccd8d38f5d41efcf425). Compare показывает **18 branch-only commits**, без commits позади базы; в compare — 4 новых файла и 5 modified files.  
**Историческое положение:** это runtime-optimization continuation поверх FPM, а не новая модель и не новая память. Следующая ветка train-step-profiler — уже потомок этого tip на 7 коммитов; selected-event-projection ответвляется ещё на 7 коммитов после profiler.  
**Статус:** исходники, diff, CPU workflow runs и target-PC performance notes проверены. CPU smoke имеет успешные CI runs. В архитектурном документе записаны также результаты GTX1650 CUDA smoke и read-only benchmark; полного training/held-out acceptance всё ещё недостаточно, чтобы объявить оптимизацию окончательно принятой.

### 16.1. Суть: те же FPM tiles, меньше повторной работы вокруг них

Tile Fusion не меняет математический способ выбора prefix summaries или локального causal suffix. В каждом query tile по-прежнему свой вид памяти:
- свой canonical dyadic prefix cover;
- свой cutoff;
- свой набор K/V keys;
- своя causal mask.

Ускорение относится к двум повторяющимся накладным расходам:

1. После tile-specific attention теперь объединяются attended outputs всех query tiles, а общий остаток block выполняется одним вызовом.
2. Event order/index maps/prefix covers/key maps/causal masks кэшируются в небольшом process-local LRU, вместо повторной сборки их каждый forward.

Дополнительно изменён профиль GTX1650: config переключён с AMP на FP32 по результатам target-PC A/B benchmark. Это hardware execution profile, не изменение архитектуры или RFS2 tensor precision schema.

### 16.2. Fused block completion: какие операции объединяются

В предыдущем FPM коде путь был:

tile attention → _finish(tile events, attended)

для каждого query tile отдельно. _finish выполняет:
- transpose/contiguous/view attention output;
- attention output linear projection;
- residual addition с residual_scale и dropout;
- LayerNorm для FFN input;
- FFN input projection;
- GELU;
- FFN output projection;
- второй residual update и dropout.

В новой реализации:
1. tile-specific SDPA выполняется отдельно, потому что query tiles действительно имеют разные допустимые K/V views;
2. attended chunks конкатенируются по query/event dimension;
3. raw token event states выбираются в исходном порядке;
4. _finish вызывается **один раз для всей последовательности raw-byte queries данного block**.

Это корректно по данным: attention_out и FFN работают над последним feature dimension и не смешивают разные sequence positions. Поэтому уже рассчитанные attention outputs можно объединить, затем применить тот же pointwise block tail к каждой позиции.

**Что не fusion:** SDPA calls разных FPM tiles не становятся одним общим attention operation. У разных tiles разные visible prefixes/local key ranges и masks, так что отдельный attention вызов на каждый tile остаётся.

### 16.3. Математическая эквивалентность и dropout nuance

Smoke test содержит явную reference реализацию прежнего per-tile completion и сравнивает её с fused path:
- две копии одного model state работают в eval mode;
- для обеих используются одинаковые inputs/targets;
- logits сравниваются с rtol=2e-5, atol=2e-5;
- cross-entropy loss сравнивается тем же допуском;
- после backward сравниваются все существующие parameter gradients с rtol=3e-4, atol=3e-5.

Dropout в parity test выключен, чтобы проверить именно алгебраическую эквивалентность completion path.

**Во время training с dropout остаётся важное различие:** одна большая joined tensor получает другой набор/порядок случайной dropout mask, чем несколько отдельных tile tensors. Распределение dropout остаётся прежним, architecture/weights не меняются, но exact stochastic trajectory/RNG consumption не обязаны быть идентичными прежнему per-tile implementation. Это не ошибка паритета, а следствие объединения tensor operations; acceptance требует оценивать held-out quality, а не ожидать побитового совпадения training run.

### 16.4. FractalEventGeometry: кэшируются только детерминированные индексы

Добавлены структуры FractalTileLayout и FractalEventGeometry и функция _get_fractal_event_geometry().

В кэш входят:
- общий event ordering;
- отсортированные timestamp/level vectors;
- raw-token event positions;
- event positions каждого recursive level;
- для FPM — selected event IDs и event-to-KV mapping;
- на каждый query tile — query range, K/V key indices и boolean causal mask.

Cache key включает:
- device identity (CUDA device index нормализуется явно);
- input sequence length;
- summary_count;
- prefix_mode;
- local_window;
- query_tile.

**LRU ограничен 8 entries.** При попадании ключ переносится в конец очереди; при превышении capacity вытесняется самый старый geometry record.

Важно, что кэшируются только геометрические данные:
- нет hidden states;
- нет raw/summary activations;
- нет FractalMerge results;
- нет K/V projections;
- нет Q/K/V learned output tensors;
- нет model weights или gradients.

Каждый forward всё равно строит data-dependent recursive values, добавляет positional encoding и заново вычисляет Q/K/V. Следовательно, кэш не может случайно переиспользовать значения от предыдущего batch или других weights. Он убирает повторные arange/sort/index-map/prefix-cover/mask constructions.

Кэш одинаково используется dense и FPM mode: для dense ключ имеет prefix_mode=false и нулевые W/T; для FPM policy parameters входят в key, поэтому geometry разных W/T не смешивается.

**Persistence:** geometry cache — process-local bounded runtime metadata. Он не включён в RFS2 checkpoint, не создаёт sidecar и автоматически строится снова после рестарта.

### 16.5. Pyramid construction теперь использует готовую геометрию

_build_fractal_events() получил optional geometry parameter:
- когда geometry не передана, helper получает её через общий cache;
- learned merges по каждому уровню всё равно пересчитываются;
- значения levels конкатенируются и переупорядочиваются индексом geometry.order;
- timestamps/levels/token positions/event positions берутся из кэша;
- глубина value pyramid должна совпасть с cached event_positions_by_level, иначе возникает явная ошибка.

Для FPM summary_count вычисляется по последнему query tile: строится только та часть pyramid, которая нужна для максимального cutoff всех tiles данной sequence. Старые FPM event maps, создававшиеся отдельной функцией внутри каждого forward, удалены как superseded; их responsibility перешла в FractalEventGeometry.

### 16.6. FP32 profile на GTX 1650: это не новая модельная точность хранения

Ветка меняет GTX1650 config:
- amp: true → false;
- checkpoint_interval=1000 сохраняется;
- model dimensions, FPM W=64/T=128, batch auto limit 32 и aggressive resource headroom сохраняются;
- training LR, weight decay, growth increments, target-window/data-order policy и held-out quality thresholds не меняются.

Benchmark documentation сообщает measured target-PC throughput:

| Режим | Batch | Input throughput | Дополнительный peak |
|---|---:|---:|---:|
| FPM, AMP | 16 | 8,597 B/s | 556 MiB |
| FPM, FP32 / no AMP | 16 | 28,502 B/s | 916 MiB |
| FPM, FP32 / no AMP | 20 | 27,941 B/s | 1,190 MiB |
| FPM, FP32 / no AMP | 24 | 28,415 B/s | 1,418 MiB |
| FPM, FP32 / no AMP | 32 | 27,824 B/s | 1,878 MiB |

При batch 16 указанная no-AMP скорость примерно в 3.3 раза выше AMP; дополнительный peak памяти на 360 MiB выше. Batch24 находится примерно в 0.3% от batch16 throughput, но использует ещё около 502 MiB additional peak. Batch16 — наиболее экономичный вариант среди тех, что дают практически пиковую измеренную скорость.

**Оговорка измерения:** AMP вариант замерен тремя repetitions, FP32/no-AMP — пятью. Это target-PC A/B evidence из architecture note, но не абсолютно одинаковый repeat protocol. Эти numbers — input bytes/sec и additional peak для benchmark forward/backward path, а не end-to-end optimizer-step/epoch throughput.

Это hardware profile decision. Model weights и optimizer tensors продолжают храниться в прежних FP32 RFS2 tensors; не введены новый dtype marker, quantized weight format или новые kernel semantics.

### 16.7. Precision switch при resume требует новой validation baseline

В trainer добавлен отдельный resume_amp_changed:
- при resume сравнивается сохранённое training_config.amp с текущим AMP/FP32 setting;
- если они отличаются, ранее сохранённый validation report/best revision score очищается для нового run lineage;
- прежние immutable RFS2 revisions не меняются и остаются доступны;
- model tensors, AdamW moments, RNG и training cursor восстанавливаются;
- выполняется новая complete held-out baseline validation под новой precision policy до публикации новой best revision.

Это обоснованно: численные результаты AMP и FP32 не следует автоматически считать одной и той же validation trajectory. Старые revision artifacts не удаляются, но их old quality score не принимается как baseline новой precision run.

### 16.8. Benchmark-only доступ к revision, не прошедшей generation quality gate

В read-only benchmark добавлен explicit option profile-unvalidated-revision:
- разрешает профилировать только named immutable revision ID;
- selector best/latest запрещён для этого override;
- report явно пишет base_quality_gate_passed, full_validation и override flag;
- benchmark по-прежнему read-only и не пишет новые RFS2 revisions;
- обычный generator и resolve_model_revision quality gate не меняются.

Это позволяет измерить kernel/throughput кандидата, который ещё не принят качественным gate, не превращая профилирование в способ опубликовать непроверенную модель.

### 16.9. GitHub smoke workflow: ранняя ошибка и исправленный запуск

История CI в этой ветке важна, поскольку первые runs завершались на уровне repository checkout, а не в FPM code:

- Runs 52510501565, 52510764480 и 52510999667 завершились на Checkout.
- В job log видно: runner создаёт обычный SHA-1 Git repository, а RFS2 GitHub repository использует SHA-256 object format; git fetch завершался сообщением “mismatched algorithms: client sha1; server sha256”.
- Следовательно, Python setup/compile/smoke stages в этих runs были skipped. Это инфраструктурная несовместимость Git checkout, не провал FPM assertions.

Commit 91b033a8 изменил workflow:
- вместо actions/checkout используется GitHub API source tarball по branch ref;
- затем проверяется наличие model/smoke source files;
- устанавливается Python 3.11 и CPU-only PyTorch;
- выполняется py_compile runtime/trainer/smoke modules;
- запускается FPM CPU smoke.

После этого:
- [Run 52511401747](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52511401747) завершился success: source snapshot, Python install, CPU PyTorch, py_compile и smoke command прошли; лог содержит HEL FRACTAL PREFIX MEMORY SMOKE PASS, device=cpu, test model parameters=209,666, W=8/T=16.
- [Run 52512692695](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52512692695) тоже завершился success; дополнительно в py_compile включён A/B benchmark script, после чего CPU smoke снова дал PASS.

**Это достоверный CPU CI PASS.** Workflow не включает CUDA device и не запускает A/B benchmark; GTX1650 CUDA evidence отдельно указано в architecture note как target-PC result. Успешная CPU smoke не доказывает CUDA kernel behavior или training quality.

### 16.10. Фактические target-PC проверки, указанные в документации branch

Architecture note фиксирует следующие experiment observations:
- FPM CPU smoke прошёл.
- FPM CUDA smoke прошёл на NVIDIA GeForce GTX 1650.
- Incremental CUDA generation из revision model-v000012-step-000036000 завершилась; получено 256 корректных UTF-8 bytes и четырёхслойный KV/prefix-cache report. Сам текст не был coherent, поэтому это runtime correctness, не language-quality pass.
- RFS2 checkpoint commit на global step 37,000 после 1,000-step continuation завершился успешно.
- Read-only no-AMP A/B benchmark завершён на GTX 1650 с числами из таблицы выше.

Ветка всё равно оставляет оптимизацию в статусе implementation candidate. Полное training acceptance требует:
1. optimizer-step/epoch throughput, а не только forward/backward bytes/sec;
2. конечные loss и gradient values на продолжении обучения;
3. проверенный checkpoint/resume after precision switch;
4. complete full-held-out validation против pre-optimization FPM baseline на том же dataset/eval protocol;
5. generation на новой quality-approved RFS2 revision с отдельной оценкой качества текста.

Эти target-PC results записаны в branch architecture note; GitHub Actions подтверждает CPU path, но не заменяет user GPU/quality acceptance.

### 16.11. История 18 commits ветки — ключевые изменения

| Коммит | Что добавлено/исправлено |
|---|---|
| [82771d15](https://github.com/YearOR365/RFS2_Prototype/commit/82771d152ecc7107418b611b0bd2734920a8c7278f8b9eddf6537e348f28445d) | Fused FPM tile completion и cache deterministic event geometry |
| [beb50067](https://github.com/YearOR365/RFS2_Prototype/commit/beb500677c03c80d2b3079b9a4ab6df0e23e97a47f71fd421ed9b7e1b0ea36e4) | Проверка fused forward/gradient parity относительно legacy per-tile finish |
| [4d6e939f](https://github.com/YearOR365/RFS2_Prototype/commit/4d6e939f2ab8853e38af38ae2b49f4a15e53af86bddc2b05587578005e16d611) | GTX1650 profile переключён на FP32/no-AMP по measured runtime evidence |
| [9e6209dc](https://github.com/YearOR365/RFS2_Prototype/commit/9e6209dce862968ef1e65a575b6d124e8ff1516e16d05704551b5c4da206af9a) | Первый tile-fusion CPU workflow run |
| [586a0e74](https://github.com/YearOR365/RFS2_Prototype/commit/586a0e744bb46e3f39227024a9c37eee856c9baf8f218c924c5b1d7cacade301) | Документирована runtime optimization/RFS2 continuity |
| [1fe553e4](https://github.com/YearOR365/RFS2_Prototype/commit/1fe553e4e83c81f24869061c2e76747a510e78ba5ecc8a00a68a7317a552c18b) | Улучшены gradient-parity failure diagnostics |
| [0f1925c7](https://github.com/YearOR365/RFS2_Prototype/commit/0f1925c78c177efcb0ff57b6d349fdaba6dd8f8ed43ff2e9e4149912275ee5d2) | При AMP/FP32 resume change требуется свежая full validation baseline |
| [fcfa2c70](https://github.com/YearOR365/RFS2_Prototype/commit/fcfa2c7076087170fd4d8ce568be0b8a0736df141400ee5a1ba6e62ec5511ad0) | Удалён superseded per-forward FPM event-map builder; geometry теперь централизована |
| [91b033a8](https://github.com/YearOR365/RFS2_Prototype/commit/91b033a899afd91f29cb4fa54302fcc3f3966f9a8cca018434ed2ca9db6d1e73) | Workflow переведён с Git checkout на GitHub API source snapshot для SHA-256 repo |
| [1c3fd78e](https://github.com/YearOR365/RFS2_Prototype/commit/1c3fd78e27cc700a44a1b3c2a990e47b929852c1955b9d019800e91909c6cbfb) | Добавлен benchmark-only profiling override для явно указанной unvalidated revision; generation gate не ослабляется |
| [4f269f41](https://github.com/YearOR365/RFS2_Prototype/commit/4f269f41ea029250953c27bfb10ae84c0fb61fa2c925158ecf66adbbf65e5878) | Benchmark script добавлен в py_compile CPU workflow |
| [8b2e64d1](https://github.com/YearOR365/RFS2_Prototype/commit/8b2e64d139dfc3e3ee9ed30bd370629ab06d6ea59fb5869e1aa69bad0e511982) | Зафиксированы profiling-only overrides и branch documentation |

Полный список: [compare FPM → tile-fusion (18 commits)](https://github.com/YearOR365/RFS2_Prototype/compare/403c81a3bb973c1e231f57df8d585d175b01bf6da4216ccd8d38f5d41efcf425...8b2e64d139dfc3e3ee9ed30bd370629ab06d6ea59fb5869e1aa69bad0e511982).

### 16.12. Что заменено и чего эта ветка не делает

**Заменено/добавлено относительно FPM:**
- повторное построение event ordering/index maps/prefix tile layouts/masks заменено восьмиэлементным LRU geometry cache;
- per-tile attention + per-tile _finish заменены per-tile attention + concatenate + single block-tail finish;
- default GTX1650 training autocast FP16 заменён на FP32/no-AMP по preliminary target benchmark;
- resume распознаёт precision policy changes и требует новую full validation baseline;
- CPU workflow получил SHA-256-compatible source retrieval through GitHub API;
- A/B benchmark получил explicit profile-only override для immutable RFS2 revisions, не прошедших generation gate.

**Не изменено:**
- FractalMerge и все trainable model tensor shapes;
- FPM prefix cover W/T, selected prefix summaries и raw local suffix;
- dense/FPM attention modes и checkpoint metadata policy;
- standard immutable RFS2 tensor payloads, optimizer/RNG persistence и FamilyGraph sparse lineage;
- general training objective, full target windows, LR schedule и growth acceptance thresholds.

**Не следует утверждать:**
- что SDPA tiles были полностью объединены в один attention operation — они остаются раздельными;
- что geometry cache stores learned activations/KV — он stores only index/mask tensors;
- что FP32 является новым model dtype/storage format — это execution autocast choice;
- что A/B bytes/sec равно epoch throughput — benchmark не выполняет optimizer.step();
- что CUDA FPM path покрыт GitHub Actions — workflow только CPU;
- что runtime/UTF-8 success означает coherent language generation или полный quality acceptance.

### 16.13. Проверенные источники

- [Ветка HEL Fractal Tile Fusion FP32](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29)
- [Compare: 18 commits от FPM tip](https://github.com/YearOR365/RFS2_Prototype/compare/403c81a3bb973c1e231f57df8d585d175b01bf6da4216ccd8d38f5d41efcf425...8b2e64d139dfc3e3ee9ed30bd370629ab06d6ea59fb5869e1aa69bad0e511982)
- [HEL runtime optimization and RFS2 note](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29/docs/architecture/HEL_FRACTAL_RUNTIME_OPTIMIZATION_RFS2_RU.md)
- [FPM architecture note](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29/docs/architecture/HEL_FRACTAL_PREFIX_MEMORY_EVOLUTION_RFS2_RU.md)
- [Tile-fused model/event geometry](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29/hel/fractal_instruct.py)
- [Trainer and resume precision gate](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_TRAIN_RFS2.py)
- [FP32 GTX1650 configuration](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_GTX1650.json)
- [FPM smoke and fused parity](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29/experiments/HEL_FRACTAL_PREFIX_MEMORY_SMOKE.py)
- [Read-only FPM benchmark](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29/experiments/HEL_FRACTAL_PREFIX_MEMORY_BENCHMARK.py)
- [Successful CPU smoke run 1](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52511401747)
- [Successful CPU smoke run 2](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52512692695)

---



## 17. Ветка 16 — HEL Fractal Train-Step Profiler: read-only RFS2 restore + real optimizer-step timing

**Ветка:** [feature/hel-fractal-train-step-profiler-rfs2-2026-12-29](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-train-step-profiler-rfs2-2026-12-29)  
**Tip:** [6ae65ba3ec72](https://github.com/YearOR365/RFS2_Prototype/commit/6ae65ba3ec7240dbb84e70dc09ad00580a5d79331204b875fa0c6d57124a9a7e), 2026-12-29 12:00:27 UTC.  
**Прямая база:** Tile Fusion FP32 tip [8b2e64d139df](https://github.com/YearOR365/RFS2_Prototype/commit/8b2e64d139dfc3e3ee9ed30bd370629ab06d6ea59fb5869e1aa69bad0e511982). Compare подтверждает **7 branch-only commits**, без commits позади базы.  
**Изменения в дереве:** добавлены profiler script и архитектурный документ; trainer получил 7 строк timing instrumentation; CI workflow включает profiler в py_compile. Архитектура модели, state_dict tensor names/shapes, dataset schema и RFS2 storage format не менялись.  
**Статус:** profiler source и CI run проверены. GitHub Actions успешно скомпилировал profiler и прогнал CPU FPM smoke; сам train-step benchmark в CI не запускается. GPU/GTX1650 profiling result для этой ветки как сохранённый benchmark output не обнаружен.

### 17.1. Назначение — измерить полный optimizer step, а не только forward/backward

Предыдущий FPM benchmark измерял forward/backward и input bytes/sec, но не включал реальное обновление AdamW weights/moments. Из-за этого нельзя было понять, сколько времени тратится:
- на подготовку batch на CPU;
- pinned memory;
- H2D transfer;
- forward;
- loss;
- backward;
- unscale/gradient clipping;
- AdamW update.

DG_Profiler добавляет отдельный инструмент для этой диагностики. Он не заменяет trainer, не меняет модель и не создаёт постоянного checkpoint. Цель — увидеть фактическую стоимость одного полного шага, после чего выбирать следующую оптимизацию по измеренному bottleneck.

### 17.2. Что profiler восстанавливает из RFS2

Новый entrypoint: experiments/HEL_FRACTAL_TRAIN_STEP_PROFILE_RFS2.py.

Порядок:
1. Открывает HEL model family через RFS2HelStore.
2. Выбирает latest или конкретную immutable model revision.
3. Загружает embedded FamilyGraph для этой revision.
4. Берёт dataset_revision из model metadata; если пользователь указал другую revision, завершается с ошибкой.
5. Загружает именно этот immutable dataset revision.
6. Сверяет dataset source SHA-256 с model checkpoint metadata.
7. Восстанавливает model tensors через обычный HEL RFS2 loader.
8. Восстанавливает AdamW step/exp_avg/exp_avg_sq tensors для параметров, для которых state есть в revision lineage.
9. Создаёт GradScaler и in-memory profiling workload.

Таким образом, profiling относится к определённой паре model revision + dataset revision. Это не случайный local checkpoint и не другой dataset, выбранный по имени каталога.

**Важный нюанс optimizer fidelity:** learning rate берётся из сохранённого training_config, а weight_decay в текущем коде берётся из локального profiler config. Для строгого сопоставления запускать с тем же конфигом, что использовался при сохранении revision. Для AMP создаётся новый GradScaler, а не восстанавливается сохранённый scaler scale history. Следовательно, profiler воспроизводит model/AdamW moment state, но не гарантирует точное продолжение той же stochastic scaler trajectory.

### 17.3. Это настоящий full train-step, но только временная RAM-копия

StepProfiler.step() действительно выполняет:
- сбор batch через существующую make_batch();
- перенос inputs/targets;
- optimizer.zero_grad(set_to_none=True);
- model forward под сохранённой либо явно выбранной AMP policy;
- cross-entropy loss с ignore_index=-100;
- scaler.scale(loss).backward();
- scaler.unscale_();
- clip_grad_norm_ по активным параметрам;
- scaler.step(optimizer);
- scaler.update().

То есть в отличие от предыдущего FPM forward/backward benchmark, profiler **действительно вызывает AdamW update** и меняет weights и optimizer moments в оперативной памяти.

Но profiler не вызывает:
- RFS2Writer;
- RFS2HelStore.commit();
- save_revision();
- FamilyGraph update;
- dataset mutation;
- training cursor publication;
- quality-gate publication.

В документации и JSON report выставлены read_only=true, revision_written=false, dataset_modified=false, optimizer_state_persisted=false, training_cursor_consumed=false, quality_gate_modified=false.

После завершения процесса временные изменения модели и optimizer state исчезают. Исходная immutable revision остаётся неизменной.

### 17.4. Из каких данных собирается profiling batch

Профилировщик строит target windows из train split выбранного immutable RFS2 dataset с помощью той же build_target_windows(), что и реальный trainer.

- sequence_bytes берётся из training_config model revision;
- batch_size берётся из явного CLI override, иначе из сохранённого training_config, иначе из config;
- если batch больше числа доступных windows, он ограничивается доступным количеством;
- для workload выбирается фиксированный начальный набор target-window records;
- этот representative batch повторяется для нескольких измерений, а не проходится весь train split;
- локальный CPU sampler имеет собственный seed.

Это микроbenchmark representative workload, а не эпоха обучения и не измерение data coverage. Input throughput в отчёте считается как examples × sequence_bytes / elapsed wall time. Это padded/allocated input-window byte rate, а не количество уникальных assistant target bytes, обработанных за эпоху.

### 17.5. Warmup не входит в итоговые измерения

CLI default:
- device=cuda;
- steps=10;
- warmup_steps=3;
- batch_size=0 означает использовать сохранённый batch size;
- optimizer implementation=foreach;
- можно явно задать AMP или no-AMP;
- optional Chrome trace.

Перед измеряемой частью:
1. выполняются заданные warmup steps;
2. CUDA синхронизируется;
3. измерительные накопители очищаются;
4. CUDA peak memory stats сбрасываются;
5. фиксируются baseline allocated/reserved memory.

После этого выполняются только measured steps. Поэтому compile/lazy initialization/warmup activity не включаются в средние timings.

### 17.6. CPU host timing и CUDA event timing — разные шкалы

Profiler отдельно считает host time и GPU stream time.

**Host timing:**
- batch_assembly_cpu;
- pin_memory_cpu;
- zero_grad_and_step_setup и прочие Python/host участки.

**CUDA events:**
- h2d_transfer;
- forward;
- loss;
- backward;
- unscale_and_gradient_clip;
- adamw_update.

CUDA stages измеряются парой CUDA events вокруг каждой операции; после measured steps выполняется torch.cuda.synchronize(). В CPU mode те же phase wrappers используют perf_counter.

Report содержит:
- mean wall milliseconds per step;
- input bytes per second;
- host stage milliseconds;
- GPU stream stage milliseconds;
- суммы и percentage shares GPU stage time;
- peak allocated/reserved and extra peak memory;
- model revision, global_step, dataset revision/SHA, device/GPU, batch, sequence length, AMP mode и optimizer implementation.

**Нельзя просто сложить host и GPU columns:** CUDA операции асинхронно ставятся в stream; CPU batch preparation/host enqueue может перекрываться с уже поставленной в очередь GPU работой. Документация и JSON report прямо предупреждают об этом. End-to-end wall time измеряется отдельно.

### 17.7. AdamW variants: какие реализации можно сравнить

make_profile_optimizer() поддерживает три варианта:
- foreach — torch.optim.AdamW с foreach=True на CUDA; default path;
- loop — foreach=False и fused=False, обычный per-parameter update;
- fused — fused=True, только CUDA; если установленная PyTorch build/GPU не поддерживает его, profiling завершается ошибкой.

Каждый запуск заново загружает одинаковую immutable model revision и одинаковые saved AdamW moments. Поэтому отдельные запуски можно сопоставлять по одной и той же исходной model/optimizer state.

Сравнивать корректно только при одинаковых:
- model revision;
- dataset revision/SHA;
- sequence_bytes;
- batch size;
- device;
- AMP/no-AMP policy;
- warmup/measured steps;
- CPU threads и внешней нагрузке.

Fused optimizer здесь — только диагностический эксперимент. Он не становится новым training default автоматически и не меняет production trainer optimizer policy.

### 17.8. Operator trace — отдельные дополнительные steps

Опциональный Chrome trace через torch.profiler:
- CPU activity всегда включена;
- CUDA activity добавляется при CUDA device;
- record_shapes=true;
- profile_memory=true;
- with_stack=false;
- после trace экспортируется JSON, который можно открыть в Perfetto/Chrome trace viewer;
- в report добавляются top 30 operators по self CPU time или self CUDA time, включая calls, self time and memory.

Trace выполняет дополнительные steps после основного timing. Они также меняют только текущую RAM-копию модели/optimizer state. Сам trace JSON — внешний диагностический файл, не RFS2 checkpoint и не часть состояния HEL.

### 17.9. Validation и RFS2 checkpoint duration — отдельный wall-clock instrumentation

В реальном trainer добавлена запись:

[TRAIN CHECKPOINT TIMING] global=... validation_and_rfs2_commit_ms=...

Таймер начинается непосредственно до on_checkpoint() и заканчивается после callback. Поэтому он включает выполняемые на этой checkpoint boundary validation и immutable RFS2 commit.

- На промежуточном checkpoint validation может быть sampled monitor windows.
- На epoch boundary выполняется full held-out validation, затем соответствующая RFS2 revision commit.
- В train log этот callback занимает часть общего wall-clock времени и влияет на общий input_rate.
- Время финальной validation/growth evaluation вне обычного checkpoint callback не включено в этот конкретный timer.

Таким образом, инструмент разделяет два разных вопроса:
1. сколько стоит один optimizer train step;
2. сколько wall time добавляет validation + checkpoint persistence.

Сам profiler не выполняет и не симулирует RFS2 commit; он измеряет только train step. Checkpoint callback timer живёт в настоящем trainer и измеряет реальный wall time при фактической записи revision.

### 17.10. Что profiler сознательно не делает

- Не выполняет полную эпоху и не измеряет convergence.
- Не проверяет качество candidate model и не меняет best_revision.
- Не вызывает generation quality gate и не публикует модель.
- Не коммитит optimizer updates обратно в RFS2.
- Не тестирует cross-revision sparse tensor write/dedup/compaction.
- Не сравнивает CUDA graph, custom kernels или fused FractalMerge сам по себе; trace только показывает, какие operators дороги.
- Не делает вывод о качестве языка или FPM memory policy.
- Не измеряет validation + RFS2 archive time в самом profiler process; этот участок измеряет timer в train loop.
- Не гарантирует точный match локального weight_decay/GradScaler state, если пользователь запускает его с config, отличным от конфигурации checkpoint.

Профилировщик должен ответить «где тратится время/память?» — но не «насколько лучше стала модель?».

### 17.11. CI и что действительно прошло

Для commit 6ae65ba3 workflow run [52515992229](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52515992229) завершился success.

В job cpu-smoke:
- source tarball скачан через GitHub API, с учётом SHA-256 repository object format;
- установлен Python 3.11 и CPU-only PyTorch;
- py_compile завершился success для model, trainer, smoke, benchmark и нового train-step profiler;
- CPU FPM smoke завершился PASS: device=cpu, test model parameters=209,666, W=8/T=16.

**Граница CI:** сама команда HEL_FRACTAL_TRAIN_STEP_PROFILE_RFS2.py в GitHub Actions не исполнялась. CI проверяет её компиляцию и запускает CPU FPM smoke; он не доказывает работу optimizer variants на GTX1650 и не даёт train-step timing numbers.

### 17.12. История 7 commits ветки

| Коммит | Что добавлено/изменено |
|---|---|
| [7bec22bb](https://github.com/YearOR365/RFS2_Prototype/commit/7bec22bb587d2c1a0b0f891c07d6b27884e877042a7c5fed829fce0367f4dcb4) | Добавлен read-only RFS2 full training-step profiler |
| [34d4ffed](https://github.com/YearOR365/RFS2_Prototype/commit/34d4ffedb2feb7bfd0d728c27a8d6fefd22e175a9d539bd9f36b655b9229ba12) | Profiler включён в CPU workflow compilation |
| [ad6d72d6](https://github.com/YearOR365/RFS2_Prototype/commit/ad6d72d630005ec3798a004a1b926c6f71f7fd985cc41f7c31c0da10a30cd928) | Warmup исключён из измерений |
| [ead6878f](https://github.com/YearOR365/RFS2_Prototype/commit/ead6878fdbf3d6d94d1ea41c1a84c15616e19439f8af58cdbfbec7c7cda22d63) | Измерение validation + RFS2 checkpoint wall time |
| [bdad24ed](https://github.com/YearOR365/RFS2_Prototype/commit/bdad24edf7c37c361fffe2ce6757b16cf8f5c7eef092e486925bafddd464934e) | Документирован read-only RFS2 train-step profiler |
| [e9921293](https://github.com/YearOR365/RFS2_Prototype/commit/e9921293417f645badc6fad300da88ca3fca12958eb38c0c93ef281f2cdf303c) | Исправлены PowerShell path examples |
| [6ae65ba3](https://github.com/YearOR365/RFS2_Prototype/commit/6ae65ba3ec7240dbb84e70dc09ad00580a5d79331204b875fa0c6d57124a9a7e) | CI run против финального read-only profiler |

Полный diff: [tile-fusion → train-step-profiler (7 commits)](https://github.com/YearOR365/RFS2_Prototype/compare/8b2e64d139dfc3e3ee9ed30bd370629ab06d6ea59fb5869e1aa69bad0e511982...6ae65ba3ec7240dbb84e70dc09ad00580a5d79331204b875fa0c6d57124a9a7e).

### 17.13. Что заменено и чего profiler не меняет

**Добавлено:**
- отдельный read-only RFS2 train-step profiling entrypoint;
- измерение реального AdamW update в короткоживущем процессе;
- separate host and CUDA-event timing;
- peak allocated/reserved memory report;
- foreach/loop/fused optimizer experiment selector;
- optional Chrome operator trace;
- checkpoint callback wall timer в настоящем trainer;
- CI py_compile coverage нового profiler.

**Не изменено:**
- HELFractalInstructModel и FractalMerge;
- dense/FPM attention policies и tile-fusion behavior;
- model tensor shapes/names и trainable parameter count;
- dataset token/window schema;
- AdamW default training policy;
- RFS2 Archive format, immutable dataset/model families and sparse FamilyGraph lineage;
- training cursor, best pointer, quality gate и generation behavior.

**Ключевая граница:** profiler меняет временные in-memory weights/optimizer moments, но не сохранённое состояние. Это диагностический инструмент, не training branch и не RFS2 revision producer.

### 17.14. Источники этой записи

- [Ветка HEL Fractal Train-Step Profiler](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-train-step-profiler-rfs2-2026-12-29)
- [Compare: 7 commits от Tile Fusion](https://github.com/YearOR365/RFS2_Prototype/compare/8b2e64d139dfc3e3ee9ed30bd370629ab06d6ea59fb5869e1aa69bad0e511982...6ae65ba3ec7240dbb84e70dc09ad00580a5d79331204b875fa0c6d57124a9a7e)
- [Train-step profiler documentation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-train-step-profiler-rfs2-2026-12-29/docs/architecture/HEL_FRACTAL_TRAIN_PROFILING_RFS2_RU.md)
- [Read-only profiler source](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-train-step-profiler-rfs2-2026-12-29/experiments/HEL_FRACTAL_TRAIN_STEP_PROFILE_RFS2.py)
- [Trainer checkpoint timing instrumentation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-train-step-profiler-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_TRAIN_RFS2.py)
- [CPU workflow run](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52515992229)

---



## 18. Ветка 17 — HEL Fractal Selected-Event Projection: tokens-first event layout for FPM

**Ветка:** [feature/hel-fractal-selected-event-projection-rfs2-2026-12-29](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-selected-event-projection-rfs2-2026-12-29)  
**Tip:** [18668b1d3b45](https://github.com/YearOR365/RFS2_Prototype/commit/18668b1d3b45551e6d4d334f3d502b1914fb6baf23edd91c39d14fb10176cbf8), 2026-12-29 15:56:31 UTC.  
**Прямая база:** profiler tip [6ae65ba3ec72](https://github.com/YearOR365/RFS2_Prototype/commit/6ae65ba3ec7240dbb84e70dc09ad00580a5d79331204b875fa0c6d57124a9a7e). Compare подтверждает **7 branch-only commits**, без commits позади базы.  
**Изменения:** 1 новый architecture note, обновлённый FPM smoke suite, изменённый hel/fractal_instruct.py и добавленный trigger branch в workflow. Модельный параметрический контракт и RFS2 checkpoint schema не меняются.  
**Статус:** исходники, reference implementation, event-count assertions и CI run проверены. CPU GitHub Actions smoke завершился PASS. CUDA/GTX1650 A/B throughput для именно этой ветки не опубликован; заявленные 10–12 ms — гипотеза из trace, а не измеренный результат.

### 18.1. Суть: selected events переносятся в tokens-first layout до positional encoding и LayerNorm

Предыдущий FPM path уже знал, какие summary nodes нужны различным tile prefix covers, и выбирал их для K/V. Но до этого выбора runtime:
1. строил полную time-sorted event tensor из raw bytes и всех recursive summaries;
2. переставлял все события во временной порядок;
3. добавлял positional/level encoding всем event activations;
4. применял attention LayerNorm ко всем событиям;
5. затем отдельно выбирал raw Q positions и selected K/V positions.

Новый path сразу после построения values_by_level собирает:
- все raw byte states в исходном порядке;
- только уникальные summary nodes, реально используемые хотя бы одним tile prefix cover.

Получается tokens-first sequence:

raw byte 0 ... raw byte N-1 | selected summary node 0 ... selected summary node M-1

Позиции raw bytes становятся прямым диапазоном 0…N−1. Summary key/value позиции идут после него; для связки со старой recursive pyramid сохраняется event_to_kv map.

Позиционные признаки, LayerNorm и Q/K/V вычисляются только для этого выбранного набора событий. Dense mode и полный time-sorted reference path остаются в коде.

### 18.2. Как выбираются уникальные summary nodes

Геометрия продолжает использовать прежние параметры FPM:
- local window W;
- query tile T;
- cutoff конкретного tile;
- canonical dyadic prefix cover для [0, cutoff).

Для каждого tile:
1. вычисляется его query_start/query_end;
2. строится prefix cover cutoff = max(0, query_start − W);
3. level-0 entries не добавляются в summary set, поскольку исходные raw tokens уже представлены в первых N positions;
4. остальные пары node_level/node_index вставляются в общий set.

После обхода tiles:
- set превращается в уникальный список;
- nodes сортируются детерминированно по правой границе исходного временного interval и затем по level;
- event_positions_by_level отображает каждый выбранный summary node обратно на позицию в полной recursive pyramid;
- event_to_kv переводит позицию полного reference event sequence в новую tokens-first K/V позицию;
- tile key_indices собираются из prefix summary positions и raw positions от cutoff до query_end;
- causal mask разрешает все prefix summaries и только raw key positions не правее соответствующего query time.

Так один summary node, используемый несколькими tile views, попадает в K/V tensor только один раз.

### 18.3. Фактическое число событий: trace для 384 / 64 / 128

Для production-layout, указанного в тесте:
- raw sequence length = 384;
- local_window = 64;
- query_tile = 128;
- полный event geometry содержит 574 позиции: 384 raw byte events + 190 summary events;
- в трёх tile prefix covers используется только 3 уникальных summary nodes;
- tokens-first event sequence содержит 387 позиций: 384 raw bytes + 3 selected summary nodes.

Это не фиксированная константа FPM. Числа относятся только к геометрии 384/64/128 и подтверждены отдельными assertions в smoke suite.

**Что именно уменьшилось:** time-sorted event tensor, positional/level additions, attention LayerNorm и activation positions для неиспользуемых summary events сокращаются с 574 до 387.

### 18.4. Важная граница: полная FractalMerge-пирамида всё ещё вычисляется

Нельзя трактовать event count 574 → 387 как сокращение всех fractal computation operations.

В _build_fractal_events():
- сначала создаётся values_by_level;
- затем по всем полным, aligned binary levels выполняется существующий learned FractalMerge;
- все значения уровней остаются в values_by_level;
- selected_only=True лишь собирает в event sequence исходные tokens и значения выбранных summary nodes.

Поэтому:
- все 190 summary values в полной пирамиде по-прежнему вычисляются;
- число FractalMerge calls/GEMMs само по себе не сокращается этой веткой;
- не уменьшается rank или число обучаемых матриц;
- branch не делает content-based pruning дерева до merge.

Экономия возникает **после построения recursive values**: полный merged activation stream не конкатенируется и не сортируется для FPM; ненужные summaries не получают positional encoding и LayerNorm.

### 18.5. Q/K/V projection: точная разница со старым FPM path

Предыдущий FPM implementation уже не выполнял query projection для всех summary nodes: он передавал raw token positions как Q positions, а selected-event positions как K/V positions. Однако перед разбором Q/K/V весь time-sorted event tensor проходил через LayerNorm.

Старый путь:
- LayerNorm для 574 событий;
- Q input собирается через index_select raw positions;
- K/V input собирается через index_select selected event positions;
- Q linear получает 384 raw positions;
- K/V linear получает 387 selected positions.

Новый путь:
- event tensor уже содержит 384 raw + 3 selected summaries в tokens-first order;
- positional/level encoding и LayerNorm выполняются только для 387 selected events;
- Q берётся прямым срезом первых 384 positions;
- K/V вычисляются для всех 387 tokens-first events;
- query и residual tensors не требуют извлечения raw token positions из полного time-sorted event sequence.

Поэтому здесь корректнее говорить о **selected-event preparation/projection path** и сокращении ненужной normalization/materialization, а не утверждать, будто число Q/K/V linear rows изменилось с 574 на 387: в предыдущем FPM коде Q и K/V линейные операции уже были ограничены нужными позициями. Новая версия убирает дорогую обработку промежуточного полного event tensor и лишние gather paths.

### 18.6. Tile attention, FPM policy и incremental generation остаются прежними

После подготовки tokens-first Q/K/V:
- каждый tile по-прежнему выбирает собственные selected_key/selected_value через tile.key_indices;
- каждый tile использует прежнюю boolean causal mask;
- scaled_dot_product_attention вызывается отдельно для каждого tile;
- attended chunks соединяются по query dimension;
- затем вызывается прежний fused block tail один раз.

Не меняются:
- W/T cutoff geometry;
- canonical dyadic prefix cover;
- tile query ranges;
- доступность старого prefix и локального raw suffix;
- Fractal Tile Fusion;
- dense reference path.

Incremental generation продолжает использовать FractalPrefixMemoryState, binary frontier и local deque. Selected-event projection — это путь batched forward/prefill для FPM, а не новый отдельный generation cache. forward_step_prefix по-прежнему двигает prefix frontier и обновляет state по одному raw byte.

### 18.7. Parameter, model и RFS2 compatibility

Эта оптимизация не добавляет/удаляет/переименовывает:
- FractalMerge parameters;
- QKV/attention/FFN/LayerNorm parameters;
- embedding/LM head;
- optimizer state tensor names;
- model_config attention_mode/W/T fields;
- RFS2 archive format и embedded FamilyGraph schema.

Следовательно:
- прежние immutable model revisions могут быть загружены без tensor migration;
- optimizer moments совместимы по тем же именам/формам;
- model parameter count не меняется;
- RFS2 checkpoint не должен хранить selected-event activations/geometry;
- event_to_kv, selected summaries, tile masks и tokens-first mapping — детерминированная process-local geometry cache.

Dense mode продолжает использовать full time-sorted event path; branch не меняет его численный reference.

### 18.8. Reference parity: что именно сравнивается

Smoke suite сохраняет _legacy_full_event_fpm_forward() как независимый reference:
1. Строит полный event stream через _build_fractal_events(selected_only=False).
2. Добавляет positional/level encodings ко всем событиям.
3. Выполняет старый Q/K/V selective gather через raw token positions и geometry.selected_events.
4. Выполняет tile SDPA на тех же per-tile keys/masks.
5. Объединяет attended outputs и вызывает тот же block finish.

Новая implementation и reference сравниваются для двух policy/sequence combinations:
- W=8, T=16, length=43 — небольшая геометрия с большим числом tile boundaries;
- W=64, T=128, length=384 — production GTX1650 geometry.

Тестирует:
- logits, rtol=3e-5, atol=3e-5;
- cross-entropy loss с тем же tolerance;
- gradients каждого named parameter, rtol=5e-4, atol=5e-5;
- gradients входных embedding activations с тем же tolerance;
- exact selected events, token-first mapping, summary node times/levels;
- каждый tile key-index layout и boolean causal mask.

Dropout в parity tests выключен, чтобы проверить детерминированное соответствие математического execution path. Это не требует побитового совпадения stochastic dropout masks при training.

### 18.9. Остальные smoke invariants продолжают проверяться

Общий smoke suite дополнительно проверяет:
- canonical prefix cover для длин 0…2048 без holes/overlaps;
- fused block-tail parity;
- конечные forward loss и gradients;
- отсутствие влияния будущих bytes на earlier logits;
- совпадение full forward и prefill;
- совпадение incremental advance с полным forward на последовательных bytes и нескольких tile boundaries;
- prefix frontier/local deque invariants;
- resident memory budget.

Модель в тесте — небольшая CPU/CUDA test config: width=96, heads=6, FF=2, two blocks rank24, dropout=0, W=8/T=16. Для geometry/parity отдельно прогоняется и 384/64/128 production layout.

### 18.10. CI: фактический CPU PASS

На final branch commit [18668b1d](https://github.com/YearOR365/RFS2_Prototype/commit/18668b1d3b45551e6d4d334f3d502b1914fb6baf23edd91c39d14fb10176cbf8) GitHub Actions run [52557873069](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52557873069) завершился success.

В job cpu-smoke:
- source tarball downloaded through GitHub API;
- Python 3.11 и CPU-only PyTorch установлены;
- py_compile завершился success для HEL model, trainer, smoke, benchmark и train-step profiler;
- Run fractal memory smoke tests завершился success;
- stdout содержит: HEL FRACTAL PREFIX MEMORY SMOKE PASS, device=cpu, parameters=209,666, local_window=8, query_tile=16.

Это успешная проверка алгоритмического parity path на CPU. Она не доказывает CUDA timing/VRAM benefit на GTX1650. В этой ветке нет опубликованного target-PC A/B throughput result для selected-event projection; оценка 10–12 ms в architecture note прямо названа гипотезой, а не измеренным результатом.

### 18.11. История 7 commits ветки

| Коммит | Что добавлено/изменено |
|---|---|
| [fe12a793](https://github.com/YearOR365/RFS2_Prototype/commit/fe12a7937c71940dd363cae75c96790edc97d9a68884785ad3c2f94c97522283) | Выборочная обработка selected fractal memory events в FPM |
| [add1382d](https://github.com/YearOR365/RFS2_Prototype/commit/add1382d46c0a0c8a4fe23eb428475162dbc9ff68ad2995c7e0c3b3b3e396ab5) | Parity tests выбранного пути против full-event reference |
| [53d1058d](https://github.com/YearOR365/RFS2_Prototype/commit/53d1058dbe3dc3f1f21270b274388a58945ae1792f24a3f2d153c8d1eec89444) | CI smoke включён для selected-event branch |
| [e697c302](https://github.com/YearOR365/RFS2_Prototype/commit/e697c3022e721d4356e058ec238d94dfa3c44f9283e9cba31165beb627c4dda7) | Описан selected-event execution path |
| [89dde706](https://github.com/YearOR365/RFS2_Prototype/commit/89dde706f190c6bf63ebbb8a47ad6d9cb1640464f8c880064bdd4cacbcb491e6) | Full event builder сохранён как явный reference/default |
| [2c38e941](https://github.com/YearOR365/RFS2_Prototype/commit/2c38e941e189c0c04fdbc0a012710c2b4d42969d8bb529d49284b0e28ff45860) | Проверены tokens-first geometry и causal masks |
| [18668b1d](https://github.com/YearOR365/RFS2_Prototype/commit/18668b1d3b45551e6d4d334f3d502b1914fb6baf23edd91c39d14fb10176cbf8) | Зафиксированы assertions 574 → 387 для trace-grounded 384-byte geometry |

Полный diff: [train-step-profiler → selected-event-projection (7 commits)](https://github.com/YearOR365/RFS2_Prototype/compare/6ae65ba3ec7240dbb84e70dc09ad00580a5d79331204b875fa0c6d57124a9a7e...18668b1d3b45551e6d4d334f3d502b1914fb6baf23edd91c39d14fb10176cbf8).

### 18.12. Что заменено и чего эта ветка не делает

**Заменено/добавлено:**
- полный time-sorted event activation tensor для FPM заменён tokens-first raw + unique-selected-summary tensor;
- positional/level encoding применяется только к реально используемым FPM events;
- LayerNorm не обрабатывает unused summary event positions;
- raw query positions берутся прямым token-prefix slice;
- добавлен event_to_kv mapping, чтобы каждый tile продолжал ссылаться на прежний prefix cover;
- старый full event path сохранён для dense/reference и parity tests.

**Не изменено:**
- полная binary FractalMerge pyramid и число merge nodes;
- обучаемые parameters, model dimensions и ranks;
- FPM W/T, canonical prefix semantics, tile-specific causal masks;
- Tile Fusion block-tail behavior;
- incremental FractalPrefixMemoryState generation;
- RFS2 Archive format, tensor/optimizer/RNG persistence и FamilyGraph lineage.

**Не следует утверждать:**
- что 574 → 387 сокращает число FractalMerge operations — нет, все summary levels по-прежнему вычисляются;
- что линейное число Q/K/V projection rows до и после обязательно сократилось: предыдущий FPM path уже выбирал raw Q и selected K/V positions; новая версия в основном устраняет full-event materialization/position/LayerNorm и gather overhead;
- что branch доказывает 10–12 ms экономии — это пока trace-based hypothesis;
- что CPU CI PASS равен CUDA/GTX1650 acceptance или полному training quality gate.

### 18.13. Проверенные источники

- [Ветка HEL Fractal Selected Event Projection](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-selected-event-projection-rfs2-2026-12-29)
- [Compare: 7 commits от profiler tip](https://github.com/YearOR365/RFS2_Prototype/compare/6ae65ba3ec7240dbb84e70dc09ad00580a5d79331204b875fa0c6d57124a9a7e...18668b1d3b45551e6d4d334f3d502b1914fb6baf23edd91c39d14fb10176cbf8)
- [Selected-event architecture note](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-selected-event-projection-rfs2-2026-12-29/docs/architecture/HEL_FRACTAL_SELECTED_EVENT_PROJECTION_RFS2_RU.md)
- [Selected-event model implementation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-selected-event-projection-rfs2-2026-12-29/hel/fractal_instruct.py)
- [Selected-event parity/smoke tests](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-selected-event-projection-rfs2-2026-12-29/experiments/HEL_FRACTAL_PREFIX_MEMORY_SMOKE.py)
- [Successful CPU smoke run](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52557873069)

---

## 19. Ветка 18 — HEL Adaptive Fractal Capacity Governor: управление ёмкостью и корпусом

**Ветка:** [feature/hel-fractal-adaptive-capacity-evolution-rfs2-2026-12-29](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-adaptive-capacity-evolution-rfs2-2026-12-29)  
**Вершина:** [65dc0b7e39caa0c30964aea58063e66360e2cdce0b171f39403b003261d8c74b](https://github.com/YearOR365/RFS2_Prototype/commit/65dc0b7e39caa0c30964aea58063e66360e2cdce0b171f39403b003261d8c74b)  
**База:** Selected-Event Projection, commit 18668b1d3b45551e6d4d334f3d502b1914fb6baf23edd91c39d14fb10176cbf8.  
**История:** 136 коммитов поверх этой базы; 23 изменённых файла в сравнении.  
**Статус:** экспериментальная реализация AFCG v1; реальный выигрыш качества, throughput и VRAM требует целевых A/B на корпусе и GPU.

### 19.1. Что меняется, а что остаётся прежним

**[CODE]** Это развитие HEL Fractal Instruct, а не новая нейросетевая архитектура. Сохраняются byte-level словарь, causal attention, FractalMerge, бинарная пирамида, FPM, selected-event path, существующий model format и RFS2 model family. Начальная конфигурация линии — 4 блока, width 384, 6 attention heads, FFN multiplier 3, FractalMerge rank 96, 6 418 948 параметров.

Новая часть — управление тем, когда имеет смысл предлагать дополнительный блок, какой ширины/ранга должен быть кандидат, на каких данных его обучать и как переносить уже обученную модель на новую immutable dataset revision. Это не семантический маршрутизатор FPM и не автоматическое увеличение модели только из-за размера файла.

### 19.2. Adaptive Fractal Capacity Governor (AFCG)

**[CODE + DOC]** В hel/fractal_capacity.py добавлен детерминированный planner. Он выдаёт бюджет кандидатов, а не команду обязательно добавить столько блоков.

Профиль датасета строится по полезным assistant-target bytes, считая EOS, после дедупликации. Используются статистические прокси:

- разнообразие prompt-групп;
- нормированная byte entropy ответов;
- entropy domain/topic labels;
- распределение уникальных записей по source;
- occupancy trigram sketch;
- вариативность длины ответов.

Составной diversity signal использует веса 0.28 / 0.22 / 0.16 / 0.13 / 0.10 / 0.11 соответственно. Data-quality factor уменьшает полезную нагрузку при низком parse ratio и большом числе дублей: Q = parse_ratio × (1 − 0.35 × duplicate_ratio). Объёмный сигнал насыщается логарифмически относительно 512 MiB, поэтому увеличение файла в десять раз не даёт десятикратного capacity budget. Информационная нагрузка объединяет объём, diversity и quality через кубический корень.

Затем planner использует только полную held-out validation: спрос определяется нормированной mean loss и дисбалансом short/medium/long strata. Pressure = information_load × validation_demand. Ни sampled validation, ни один только размер файла не должны разрешать рост.

**Граница интерпретации:** diversity и information load — инженерные эвристики, а не измерения понимания, смысла или реальной новизны знаний. Высокая byte entropy сама по себе может соответствовать шуму.

### 19.3. Предложения ширины/ранга и resource admission

**[CODE]** Количество кандидатов ограничивается max-growth-rounds (код допускает диапазон 0…32). Ширина кандидата масштабируется по diversity и округляется до кратности числу attention heads; FractalMerge rank также корректируется по diversity. До создания нового блока оцениваются параметры, градиенты, два AdamW moments и activation memory. Для CUDA ресурсная политика использует configurable fraction свободной VRAM; в сохранённой конфигурации growth_vram_free_fraction = 0.90. Кандидат не выделяется, пока preflight не подтвердит допустимость.

Для публикации остаются независимые gates: полная held-out validation, улучшение mean loss не менее 0.003 nats/byte, регрессия ни одной из validation strata более 0.04 и прохождение resource budget. Планировщик может предложить ноль блоков; кандидат, не прошедший проверку, не становится новой архитектурой.

**Несовпадение документа и конфигурации:** architecture note в разделе 5 указывает max_growth_rounds = 8 и pressure floor = 0.18. Проверенный committed GTX1650 JSON содержит max_growth_rounds = 2 и adaptive_growth_minimum_pressure = 0.08. Поэтому для фактического запуска значения JSON/CLI имеют приоритет над этим фрагментом документации; запись не должна выдавать 8/0.18 за действующую конфигурацию.

### 19.4. Composite RFS2 datasets и provenance

**[CODE]** Новый multi-source preparer принимает несколько повторяющихся --source и создаёт одну immutable revision в hel.fractal-instruct.dataset. Точные prompt/answer дубликаты удаляются глобально между источниками. Совпадающие instruction prompts остаются в одной split-группе, чтобы ответы одного prompt не просачивались между train и validation.

В RFS2 metadata записываются source manifest, SHA-256 исходных файлов, число уникальных записей, split-статистика и capacity profile. На уровне записей сохраняются source index (U16) и исходная строка файла (U64). Для корпуса требуется достаточная доля распознаваемых строк (нижняя граница 80%). Старый loader продолжает читать базовые dataset tensors и игнорирует дополнительные provenance tensors.

Подготовка по-прежнему использует RAM для чтения/дедупликации/упаковки: это не out-of-core pipeline для корпусов, превышающих доступную память.

### 19.5. Dataset transition и source-balanced curriculum

**[CODE]** Обычный resume продолжает требовать точную dataset revision и source SHA. Добавлен отдельный opt-in --allow-dataset-transition. Он разрешён только с опубликованной model revision на границе эпохи (data_cursor = 0), вне незавершённого growth candidate.

При переходе веса, AdamW moments, RNG и global_step сохраняются; dataset cursor сбрасывается, выполняется новая полная held-out baseline, пересчитывается capacity plan и фиксируется from/to revision+SHA в model FamilyGraph metadata. Старые dataset/model revisions не переписываются.

Новая dataset campaign строится с provenance-aware curriculum: все target windows новых источников проходят полное покрытие, прежние источники остаются в replay, а hard examples отбираются с учётом source/length strata, чтобы длинные документы или один источник не занимали всю сложную выборку. В checked GTX1650 config dataset_transition_replay_ratio = 0.25, growth_hard_record_fraction = 0.20, growth_hard_replay_ratio = 0.25 и growth_full_corpus_epochs = 1. Конфигурация также задаёт один размораживаемый существующий блок и backbone LR multiplier 0.10 для последующего full-corpus growth path.

Resume восстанавливает сохранённый curriculum из RFS2; если точную конфигурацию источников/окон восстановить нельзя, код должен отказать, а не молча поменять порядок или охват.

### 19.6. Выравнивание train/inference context

**[CODE]** Добавлены общий builder hel/fractal_context.py и rollout helper hel/fractal_rollout.py. Генератор использует ту же byte-context policy, что и training windows: target positions не должны сдвигаться из-за другого усечения контекста. Генерация учитывает BOS, prompt, предыдущие answer bytes и границы окон. UTF-8 state machine не допускает публикацию некорректного полного UTF-8 текста; self-conditioning отдельно умеет переносить неполный scalar boundary между соседними байтовыми окнами без подмены gold target.

Это устраняет рассогласование «тренировались на одном контексте — генерируем из другого». Это не изменение FractalMerge/FPM геометрии и не новый tokenizer.

### 19.7. Self-conditioned continuation — отдельный экспериментальный runner

**[CODE]** experiments/HEL_FRACTAL_INSTRUCT_SELF_CONDITION_RFS2.py выполняет транзакционное продолжение обучения на последнем опубликованном RFS2 checkpoint. Для части подходящих окон он генерирует предыдущую часть ответа самой HEL и подставляет её в context; целевой фрагмент остаётся исходным gold target. Это exposure/self-conditioning experiment, а не RL: в коде нет reward model, policy gradient или обучения по reward.

Параметры runner по умолчанию: 600 шагов, LR 2e-5, warmup 30, rollout probability от 0.10 до 0.35, generation sample 24 примера, минимум 8 реально использованных rollouts. Принятие требует полной held-out validation, отсутствия общей регрессии более 0.005, отсутствия недопустимой регрессии по strata и прироста word-level ROUGE-L свободной генерации не менее 0.005. При отклонении веса не публикуются, parent optimizer/scaler lineage и RNG восстанавливаются; создаётся metadata-only revision с исходной моделью.

**[NOT VERIFIED]** Наличие runner и gates не доказывает, что конкретная HEL checkpoint прошла self-conditioning acceptance. Нужен сохранённый accepted report и соответствующая RFS2 revision.

### 19.8. История и ограничения этой линии

136 коммитов включают AFCG, composite dataset/provenance, boundary-safe dataset transitions, source/length-aware curriculum, тренинг на полном curriculum с hard replay, training-aligned generation, UTF-8 constrained rollout и self-conditioning. История также содержит отдельные этапы импорта/оценки внешних корпусов; финальная ветка содержит последующую очистку corpus-specific экспериментальных файлов и публичных идентификаторов источников. Поэтому нельзя считать удалённые исследовательские corpus scripts частью финального runtime.

**Не изменено:** byte vocabulary, основной HEL block topology, FPM policy, selected-event math, RFS2 archive/container format. **Не доказано:** что AFCG лучше fixed growth по итоговой loss, что дополнительные блоки реально улучшили HEL, что новая curriculum дала выигрыш на целевой GPU, или что self-conditioning принята на конкретном checkpoint.

### 19.9. Проверенные источники

- [Ветка Adaptive Capacity](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-adaptive-capacity-evolution-rfs2-2026-12-29)
- [Compare: 136 commits от Selected-Event Projection](https://github.com/YearOR365/RFS2_Prototype/compare/18668b1d3b45551e6d4d334f3d502b1914fb6baf23edd91c39d14fb10176cbf8...65dc0b7e39caa0c30964aea58063e66360e2cdce0b171f39403b003261d8c74b)
- [AFCG architecture note](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-adaptive-capacity-evolution-rfs2-2026-12-29/docs/architecture/HEL_FRACTAL_ADAPTIVE_CAPACITY_EVOLUTION_RFS2_RU.md)
- [Capacity planner](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-adaptive-capacity-evolution-rfs2-2026-12-29/hel/fractal_capacity.py)
- [RFS2 multi-source preparer](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-adaptive-capacity-evolution-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_PREPARE_MULTI_RFS2.py)
- [HEL trainer](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-adaptive-capacity-evolution-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_TRAIN_RFS2.py)
- [Self-conditioning runner](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-adaptive-capacity-evolution-rfs2-2026-12-29/experiments/HEL_FRACTAL_INSTRUCT_SELF_CONDITION_RFS2.py)

---

## 20. Ветка 19 — HEL Learning Memory Evolution: долговременная семантическая память и полный growth curriculum

**Ветка:** [feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30)  
**Вершина:** [36fba59e9c7575bc4ed70e4892dc7cae4ea6e3646bb119e7c75bec855f7e257c](https://github.com/YearOR365/RFS2_Prototype/commit/36fba59e9c7575bc4ed70e4892dc7cae4ea6e3646bb119e7c75bec855f7e257c)  
**База:** Adaptive Capacity, commit 65dc0b7e39caa0c30964aea58063e66360e2cdce0b171f39403b003261d8c74b.  
**История:** 19 коммитов поверх Adaptive Capacity; 12 изменённых файлов.  
**Статус:** код ingestion/retrieval реализован; финальный memory smoke workflow не прошёл проверку накопления источников. GPU/quality acceptance отсутствует.

### 20.1. Это не новая нейросеть и не изменение токенизатора

**[CODE + DOC]** Ветка прямо сохраняет HELFractalInstructModel, byte-level vocabulary, обучаемый FractalMerge, binary context pyramid, FPM и существующие RFS2 model checkpoints. Она не добавляет новый нейронный memory block в HEL и не меняет модельное parameter schema.

Главный новый слой — отдельная долговременная семантическая память в RFS2 family hel.fractal-instruct.memory. Для неё повторно используется существующий HEL Dynamic Growth graph и RFS2GraphRepository. Получаются три независимых вида долговременного состояния:

1. hel.fractal-instruct.model — модельные weights, optimizer/RNG, training cursor, validation и growth history.
2. hel.fractal-instruct.dataset — byte IDs, offsets, answer ranges, split, source provenance и dataset profile.
3. hel.fractal-instruct.memory — граф понятий/поверхностей/связей, контексты документов и предложений, source hashes и evidence spans.

Model checkpoint не становится автоматически базой фактов. Dataset не превращается в память без отдельного graph-ingestion запуска. Memory graph не заменяет веса HEL.

### 20.2. Как устроена memory graph

**[CODE]** Ветка не создала отдельные модули fractal_memory.py или fractal_learning_memory.py. Она использует hel/rfs2_graph.py, hel/dynamic_growth_rfs2.py и RFS2 lazy graph view из существующей линии DG05.

В RFS2 graph tables сохраняются, среди прочего:

- training_sources: source_id, source SHA-256, language, split, last_epoch и byte_count;
- surface/domain index и sense candidates;
- document/paragraph/sentence contexts и их members;
- OBSERVES, PRECEDES и другие graph edges;
- composite units, pair observations и feature weights;
- контекстные source spans с byte_start/byte_end.

DG05 ingestion разбивает документ на предложения и токены, создаёт surface/domain nodes, контексты и membership, наблюдает упорядоченные связи, формирует composite units и уточняет relation/feature weights. Это структурный графовый механизм; в этой реализации нельзя называть его vector database или retrieval по Transformer embeddings.

RFS2GraphRepository записывает graph deltas/snapshots как immutable revisions семейства. При восстановлении используется bounded lazy view по lineage; граф не экспортируется в отдельный pickle/SQLite как каноническое хранилище.

### 20.3. Первичная синхронизация корпуса в memory family

**[CODE]** Новый experiments/HEL_FRACTAL_INSTRUCT_SYNC_MEMORY_RFS2.py:

1. Загружает точную immutable dataset revision из hel.fractal-instruct.dataset.
2. Берёт только dataset.train_ids. Validation records в очередь не попадают.
3. Проверяет BOS, answer offsets, EOS и корректный UTF-8.
4. Формирует text из serialized prompt + assistant answer, source_id как content-addressed SHA-256 с language prefix, и source_sha256 для содержимого.
5. Сохраняет dataset revision, record_id и manifest hash в staging queue metadata.
6. Вызывает существующий experiments.HEL_DG_05_TRAIN_RFS2 с family ID hel.fractal-instruct.memory.

JSONL queue — временный воспроизводимый staging input, а не каноническая память. При успешном завершении очередь удаляется; если обучение графа падает, очередь и metadata сохраняются для точного retry. Фактическое состояние графа, связи и lineage коммитятся в RFS2.

### 20.4. Добавление следующего корпуса в существующую память

**[CODE]** DG05 trainer получил --allow-queue-transition. Новый queue SHA не принимается автоматически. Переход разрешается только при одновременном выполнении условий:

- явно передан --allow-queue-transition;
- предыдущая очередь имеет committed epoch_complete revision;
- next_document_index равен saved total_documents;
- новая очередь и dataset manifest проходят SHA/provenance checks.

При переходе в progress metadata записываются from/to queue SHA, from/to dataset manifest SHA, старое и новое число documents, completed epoch и transition policy. Новая очередь начинает следующий абсолютный epoch с cursor 0. Каждый batch коммитится как immutable RFS2 delta revision; завершение эпохи фиксируется отдельной metadata-only revision.

Таким образом, graph memory задумана как append/evolution lineage, а не перезаписываемый mutable JSONL индекс.

### 20.5. Retrieval при генерации HEL

**[CODE]** experiments/HEL_FRACTAL_INSTRUCT_GENERATE_RFS2.py теперь по умолчанию смотрит в experiments/hel_fractal_instruct_rfs2/memory_store, family hel.fractal-instruct.memory. Можно отключить retrieval через --no-memory или запросить конкретную graph revision.

Путь запроса:

1. Graph state получает prompt и language.
2. inspect_text определяет surface/domain IDs.
3. _expand_domains добавляет связанные узлы по feature weights и PRECEDES/HAS_SENSE edges; у feature links есть минимальный порог веса.
4. retrieve_evidence находит sentence contexts, ранжирует их по числу совпавших доменов, затем выбирает ограниченное число свидетельств.
5. Возвращаются sentence text, neighboring sentences, source_id, source SHA, byte span и matched-domain count.
6. При обычном prompt formatting генератор добавляет evidence в отдельный контекстный блок с инструкцией использовать его как справочный материал и не выдумывать отсутствующие факты.

Если memory store отсутствует, отчёт показывает not-initialized; если family пустая — empty; если память выключена — disabled. Это полезно: генератор не должен утверждать, что использовал знания, когда граф не инициализирован. Режим --raw-prompt оставляет prompt без добавленного wrapper/evidence context.

**Граница механизма:** это извлечение и подстановка текстовых фрагментов в prompt, а не обновление neural weights во время генерации, не онлайн-обучение и не доказательство корректности/полноты каждого возвращённого фрагмента.

### 20.6. Изменения в growth candidate training

**[CODE]** Ветка усилила механизм роста из предыдущего Adaptive Capacity:

- candidate pool теперь включает все training target windows плюс дополнительное предъявление hard windows; hard examples усиливают сложные места, но не заменяют полный корпус;
- число candidate steps достаточно для прохода полного пула (с учётом growth_full_data_epochs);
- по умолчанию размораживается последний существующий HEL block вместе с новым Fractal block/head/norm;
- backbone получает LR multiplier 0.10, новый candidate group — полный candidate LR;
- исторические AdamW moments размороженного backbone сохраняются;
- старые frozen blocks переводятся в eval mode, чтобы dropout не менял их представления;
- при принятии candidate optimizer groups очищаются от retired output norm/head;
- при отклонении удаляются candidate block и его optimizer group, затем восстанавливаются snapshots backbone weights и его AdamW state.

Последний пункт критичен: частично размороженный backbone изменяется во время обучения кандидата, поэтому rollback только нового блока был бы неполным. Ветка явно добавляет восстановление и backbone weights, и AdamW moments.

Проверенный GTX1650 config дополняет обучение параметрами growth_full_data_epochs = 1, growth_backbone_unfreeze_blocks = 1, growth_backbone_lr_multiplier = 0.10, growth_hard_example_oversample = 1.

### 20.7. Более строгий evidence gate для capacity

**[CODE]** В hel/fractal_capacity.py growth proposals теперь запрещаются для legacy dataset, если профиль построен только по приближённому размеру. Для ненулевого proposal budget требуется profile_confidence = measured и assistant_target_bytes_basis = deduplicated-assistant-target-bytes-including-eos. Иначе planner возвращает 0 с причиной measured-dataset-profile-required.

Это более строгий gate: недостаточно знать приблизительный token count; измеренный provenance-preserving профиль должен быть записан вместе с dataset revision.

### 20.8. Plain-text pretraining split fix

**[CODE]** Оба instruction preparers исправлены для записей plain-text continuation. У таких документов синтетический prompt один и тот же ("Продолжи текст"). Если группировать split только по hash(prompt), все документы получают одну split identity и корпус может схлопнуться в одну partition.

Теперь instruction examples по-прежнему группируются по prompt hash, а plain-text docs получают split identity из prompt + separator + document content. Точные prompt/answer duplicates удаляются до split. Это исправление data split, оно не меняет модельные веса и не меняет byte tokenizer.

### 20.9. Prefill/decode timing diagnostics

**[CODE]** Последний commit добавляет perf_counter timing для model.prefill и incremental decode; на CUDA измерения синхронизируются до чтения wall clock. В output/report печатаются prefill input byte-tokens/s (включая BOS), decode generated byte-tokens/s и output bytes/s, prefill/decode/total seconds, device/GPU и cache state. EOS не включается в число generated bytes.

Это диагностический лог, а не результат A/B: в ветке нет доказательства, что memory retrieval повысил качество, уменьшил latency или ускорил работу GTX1650. Retrieval сам по себе добавляет работу graph query и дополнительные prompt bytes.

### 20.10. Фактическая проверка и найденная проблема

**[EXPERIMENT — FAILURE]** Финальный GitHub Actions run на branch tip 36fba59e завершился failure: [run 52708731592](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52708731592), job cpu-smoke.

Из job log и smoke source подтверждено:

- первоначальная подготовка dataset и первичный memory import прошли достаточно далеко, чтобы тест перейти к проверке второго dataset transition;
- проверка наличия ровно одного queue transition прошла;
- затем проверка training_sources завершилась AssertionError: в graph statistics получено 30, тогда как test ожидал 19 train records второй composite dataset;
- до последующей проверки epoch_complete и graph query тест не дошёл.

**[NOT VERIFIED]** Причина расхождения 30 vs 19 по одному логу не установлена. Нельзя объявлять его безвредной ошибкой самого smoke-test или, наоборот, доказанным повреждением графа без отдельного разбора row accounting и повторного запуска после исправления. Также не подтверждён полный successful end-to-end memory transition/retrieval workflow на финальном commit.

### 20.11. Что добавлено, что не заменено

**Добавлено:** отдельная RFS2 semantic memory family; детерминированная train-only ingestion queue; source-addressed graph nodes; immutable graph queue transitions; автоматический evidence retrieval в генераторе; full-pool growth candidate training; частичное размораживание backbone с пониженным LR; полноценный rollback backbone и AdamW; measured-profile gate; корректная split identity для plain-text documents; prefill/decode telemetry.

**Не заменено и не изменено:** HEL neural architecture, byte vocabulary/special IDs, FractalMerge, FPM window/tile semantics, selected-event projection, RFS2 model family и base dataset tensor schema. Memory graph не внедрён внутрь нейросети; он работает как отдельный retrieval context source.

**Не доказано:** полная успешность append memory transition, генерационное качество с retrieval, реальный прирост HEL от новых блоков, стабильность self-conditioning/growth на целевом GPU и итоговый throughput. CPU smoke failure не является acceptance.

### 20.12. Проверенные источники

- [Ветка Learning Memory Evolution](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30)
- [Compare: 19 commits поверх Adaptive Capacity](https://github.com/YearOR365/RFS2_Prototype/compare/65dc0b7e39caa0c30964aea58063e66360e2cdce0b171f39403b003261d8c74b...36fba59e9c7575bc4ed70e4892dc7cae4ea6e3646bb119e7c75bec855f7e257c)
- [Learning-memory architecture note](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30/docs/architecture/HEL_FRACTAL_LEARNING_MEMORY_EVOLUTION_RFS2_RU.md)
- [Memory sync / queue builder](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30/experiments/HEL_FRACTAL_INSTRUCT_SYNC_MEMORY_RFS2.py)
- [Memory smoke test](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30/experiments/HEL_FRACTAL_INSTRUCT_MEMORY_SMOKE_RFS2.py)
- [Generator with semantic retrieval](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30/experiments/HEL_FRACTAL_INSTRUCT_GENERATE_RFS2.py)
- [RFS2 graph implementation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30/hel/rfs2_graph.py)
- [DG05 graph trainer with queue transitions](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30/experiments/HEL_DG_05_TRAIN_RFS2.py)
- [Final memory smoke failure](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52708731592)

## 21. Ветка 20 — RFS2-native HEL Store Core: immutable tensor storage substrate

**Ветка:** [feature/hel-rfs2-native-store-core-2026-12-28](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-rfs2-native-store-core-2026-12-28)  
**Вершина:** [338bfe028487463c417fd13691d5ebfe267d80fa0ad7989a0b17d704dae0936a](https://github.com/YearOR365/RFS2_Prototype/commit/338bfe028487463c417fd13691d5ebfe267d80fa0ad7989a0b17d704dae0936a)  
**База сравнения:** feature/hel-rfs2-native-memory-learning-2026-12-28, commit 55ef0e613cc7cdefb07e22d045d6a6884e79213cb4d0ce962e7962052230a50c. Эта базовая ветка сама по себе остаётся отдельной неизученной строкой аудита; здесь фиксируется только её последующее изменение.  
**История:** 7 коммитов и 4 изменённых файла поверх указанной базы.  
**Статус:** реализован начальный RFS2-native storage substrate (этап N1). Это не завершённая миграция HEL DG4 и не полноценный RFS2-native training/generation runtime.

### 21.1. Назначение ветки

**[CODE + DOC]** Ветка создаёт универсальную основу долговременного хранения HEL — модуль rfs2/hel_native_store.py. Его задача: хранить именованные tensor payloads в неизменяемых RFS2 revisions, связывать их с родительскими revisions через FamilyGraph и проверять целостность перед публикацией.

Это storage layer, а не новая нейросетевая архитектура. Он не реализует semantic graph schema, HEL-specific domain/sense/edge learning, миграцию старой DG4 базы, новый trainer или генеративный Executor. Архитектурный документ прямо называет это N1 — initial RFS2-native storage substrate; следующие этапы N2–N7 оставлены как дальнейшая работа.

Базовая линия до этого хранила DG4 graph и relation weights в SQLite, а файл latest.rfs2 использовался как упакованный checkpoint snapshot. Ветка меняет целевое место истины для новых долговременных tensor objects, но не переносит автоматически уже существующую SQLite DB в новый формат.

### 21.2. TensorPayload и потоковая запись

**[CODE]** Добавлены:

- TensorPayload: logical name, dtype, shape, iterable blocks, codec и per-tensor metadata;
- tensor_from_bytes(): convenience constructor для небольших уже материализованных payloads;
- RFS2HelStore: commit, read, list и integrity APIs для одной family.

Большие tensors можно передавать генератором блоков. RFS2Writer.add_tensor_stream() принимает непрерывный row-major byte stream, проверяет, что фактический byte count точно соответствует dtype × shape, и ограниченно переупаковывает входные блоки в RFS2 chunks. Базовые defaults store: max_chunk_bytes = 4 MiB, DEFLATE level 6; codec по умолчанию у TensorPayload — deflate.

Потоковый writer считает SHA-256 полного raw tensor. Сам RFS2 writer записывает chunks с SHA-256 и CRC32, а descriptor tensor содержит dtype, shape, nbytes и raw_sha256. Повторяющиеся chunks могут дедуплицироваться Writer внутри одного создаваемого архива по hash и codec. Это не означает автоматическую chunk-level дедупликацию между разными .rfs2 файлами.

### 21.3. FamilyGraph и неизменяемые revisions

**[CODE]** Каждая revision создаётся отдельным archive. Имя файла формируется из короткого SHA-256 family_id и отдельного SHA-256 revision ID; исходное имя family не используется как физический путь.

В архиве находятся:
- изменённые logical tensors этой revision;
- служебный FamilyGraph envelope как отдельный U8 tensor с именем __rfs2_family_graph__;
- manifest с форматом HEL-RFS2-NATIVE-STORE, schema version, family_id, revision, parent_revision и количеством изменённых tensors.

FamilyGraph сериализуется в canonical JSON bytes, но хранится внутри RFS2 как tensor, а не как внешний JSON sidecar. Отдельный mutable HEAD-файл не создаётся.

Для каждого нового tensor создаётся tensor_ref node со ссылкой provider=rfs2, URI owning archive, key, revision/version, dtype, shape и SHA-256. В metadata FamilyGraph хранится cumulative tensor_heads: соответствие logical name текущему node. При commit от родителя неизменённые tensor_ref nodes наследуются, а payload bytes остаются в архиве-владельце предыдущей revision — копировать их в новый archive не требуется.

Новая FamilyGraph revision намеренно переносит только текущие tensor heads, а не все старые executor nodes и READS edges. Затем создаётся актуальный executor node и READS edges к видимым tensor heads. Исторические графы остаются внутри своих immutable archives.

### 21.4. Commit, atomic publication и чтение

**[CODE]** Commit path устроен так:

1. Проверяет revision ID, отсутствие уже существующего archive с тем же ID и корректность parent revision.
2. Создаёт временный pending archive в том же store directory.
3. Потоково записывает только supplied TensorPayloads.
4. Строит FamilyGraph с обновлённым tensor_heads и executor READS edges.
5. Сохраняет FamilyGraph внутрь архива.
6. Вызывает RFS2Writer.finalize(), повторно открывает pending archive через RFS2Reader, запускает verify_all() и round-trip проверки FamilyGraph.
7. Только после успешной проверки публикует archive через os.replace() в окончательный revision path.

При обычной ошибке до публикации pending file удаляется, parent archive не переписывается. Один и тот же revision ID нельзя повторно записать. Параллельные writers должны использовать разные revision IDs.

Чтение:
- list_tensors() показывает логические tensor heads, даже если payload физически лежит в parent archive;
- iter_tensor_chunks() позволяет читать крупный tensor частями;
- read_tensor() возвращает весь payload как bytes и поэтому материализует его в памяти;
- verify_revision() проверяет текущий archive и все архивы, на которые ссылаются видимые tensor heads, включая dtype/shape/SHA descriptors;
- latest_revision() сканирует family archives, ищет единственный leaf revision и отказывает, если lineage разветвился на несколько heads.

URI проверки запрещают абсолютные и traversal-подобные значения; URI дополнительно должен соответствовать ожидаемому hash-prefix family и находиться непосредственно в store root. При загрузке graph проверяются store format/schema version, family_id, revision/parent_revision и типы tensor_heads entries.

**Важно о branches:** store поддерживает явное указание parent_revision для candidate branches, но latest_revision() не выбирает победителя между разошедшимися heads. При нескольких leaf revisions он выдаёт ошибку; revision/candidate нужно выбирать явно.

### 21.5. Остановка SQLite-canonical DG4 training

**[CODE]** В experiments/HEL_DG_04_TRAIN.py в начало main() добавлен немедленный SystemExit. CLI сообщает, что DG4 заморожена, поскольку её canonical graph всё ещё записывается через SQLite. Новый DG4 run и resume через старый SQLite backend запрещены этим entrypoint.

Legacy artifacts — latest.rfs2 и domain_graph.sqlite3 — требуется сохранять до подтверждённой read-only миграции. Эта ветка не выполняет экспорт, не доказывает соответствие старого и нового graph state и не разрешает удалить legacy SQLite. В ней добавлен storage primitive, но не migration tool.

### 21.6. Изменение старого composite lookup path

**[CODE / regression-risk observation]** Коммит 6e08cfb7 удаляет из experiments/HEL_DG_01_MODEL.py ранее добавленный bounded LRU composite lookup (лимит 16 384 пары). Взамен _compose_units() при каждом вызове вызывает _known_composites(), который выполняет SELECT всей таблицы composites и материализует полный Python dict пар.

Это не ускорение и не уменьшение private memory: полный набор composites снова загружается на каждый вызов composition path. Сам commit называет это удалением SQLite hotpath patch из migration branch. Для legacy SQLite training path это следует считать потенциальным повторным memory/latency риском, а не новой оптимизацией. В DG4 CLI training при этом отдельно отключён.

### 21.7. История 7 коммитов

| Коммит | Изменение |
|---|---|
| [a2bbe791](https://github.com/YearOR365/RFS2_Prototype/commit/a2bbe7913a7fa5ab88ab6231cf42a20922e46a34ecb63f57ead8ad615162c7b6) | Добавлен immutable RFS2-native HEL tensor store — RFS2HelStore и TensorPayload. |
| [4af46427](https://github.com/YearOR365/RFS2_Prototype/commit/4af464272b6e14f919473b217f6d05a291cfb1e52e7e621a7d672f312036a918) | Усилены проверки путей хранилища и границ FamilyGraph. |
| [557628c4](https://github.com/YearOR365/RFS2_Prototype/commit/557628c4710b880cede88c7eb33c092532ebf7f194d15a7fa9773020da21a44d) | Добавлены проверки tensor stream hashes и ссылок на revisions. |
| [105e8081](https://github.com/YearOR365/RFS2_Prototype/commit/105e8081513f53cc8fef6913f02fa8172baa42ed8d6842352ccae8074b8e4491) | DG04 SQLite trainer выведен из эксплуатации до RFS2-native migration. |
| [06008a7f](https://github.com/YearOR365/RFS2_Prototype/commit/06008a7fcf2db0b9b6e09570a767a640cbfa2b20e2c6693474c5242535c68da3) | FamilyGraph revisions ограничены актуальными tensor heads, чтобы граф не рос за счёт копирования всей исторической topology. |
| [6e08cfb7](https://github.com/YearOR365/RFS2_Prototype/commit/6e08cfb78e710f248b8657f6182fdecd7a8779d2b5bac269aa4321e81877c7b7) | Удалён SQLite composite hotpath LRU patch; возвращено построение полного composites dict. |
| [338bfe02](https://github.com/YearOR365/RFS2_Prototype/commit/338bfe028487463c417fd13691d5ebfe267d80fa0ad7989a0b17d704dae0936a) | Обновлён статус реализации RFS2-native architecture. |

### 21.8. Найденная проблема и проверка

**[CODE REVIEW — POTENTIAL BUG; runtime reproduction отсутствует]** В RFS2HelStore._archive_name() физическое имя archive строится как hel-{family_hash}__rev-{revision_hash}.rfs2. Но commit() при попытке создать новую root revision без parent проверяет наличие старых файлов через glob с шаблоном {family_id}__*.rfs2. Эти шаблоны не совпадают с фактическим форматом archive names. Следовательно, проверка «parent_revision обязателен после первой revision» может не заметить уже существующие family archives и разрешить создать второй root.

latest_revision() позднее обнаружит несколько leaf heads и откажется выбирать latest, поэтому дефект не означает автоматического тихого выбора неправильной ветви. Но guard, который должен был предотвращать второй root в момент commit, статически выглядит неработающим. Требуется отдельный regression test и исправление; runtime reproducer в этой ветке не запускался.

**[EXPERIMENT / CI]** GitHub Actions API не вернул workflow runs для этой ветки. В сравнении 7 commits нет добавленных test files или workflow changes. Архитектурный документ также прямо оставляет round-trip/integrity stress gate открытым. Поэтому source review подтверждает наличие реализации, но не PASS round-trip, нагрузочного теста, measured RAM или throughput.

### 21.9. Что не добавлено и какие этапы остались впереди

**Добавлено:** потоковый immutable tensor storage; встроенный FamilyGraph; tensor-head inheritance по архивной lineage; проверки hashes/shape/dtype/URI; atomic publication после integrity verification; чтение logical tensors по chunks; запрет запуска DG04 SQLite trainer.

**Не добавлено в этой ветке:**
- versioned HEL semantic graph schema и typed domain/evidence/edge tensors (N2);
- RFS2-native worker delta shards, bounded local accumulators и batched coordinator merge (N3);
- read-only export/validation миграции старой DG4 SQLite state (N4);
- RFS2-native generative Executor с train/resume/generate acceptance (N5);
- controlled self-improvement runtime и candidate publication gates (N6);
- измеренный storage/performance planner (N7).

Не изменены neural parameterization, FractalMerge, byte vocabulary, генератор HEL Fractal Instruct и фактическое состояние legacy DG4 checkpoint. Storage API здесь универсален и сам по себе не знает, как интерпретировать HEL semantic concepts или выполнять inference.

### 21.10. Проверенные источники

- [Ветка RFS2 native store core](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-rfs2-native-store-core-2026-12-28)
- [Compare: 7 commits поверх native-memory-learning base](https://github.com/YearOR365/RFS2_Prototype/compare/55ef0e613cc7cdefb07e22d045d6a6884e79213cb4d0ce962e7962052230a50c...338bfe028487463c417fd13691d5ebfe267d80fa0ad7989a0b17d704dae0936a)
- [RFS2HelStore implementation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-rfs2-native-store-core-2026-12-28/rfs2/hel_native_store.py)
- [RFS2 Writer streaming API](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-rfs2-native-store-core-2026-12-28/rfs2/writer.py)
- [RFS2 Reader integrity API](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-rfs2-native-store-core-2026-12-28/rfs2/reader.py)
- [Native memory / generation architecture and N1–N7 gates](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-rfs2-native-store-core-2026-12-28/docs/architecture/HEL_RFS2_NATIVE_MEMORY_GENERATION_SELF_IMPROVEMENT_RU.md)
- [DG04 storage and migration audit](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-rfs2-native-store-core-2026-12-28/docs/reports/HEL_DG04_STORAGE_MEMORY_AND_RFS2_MIGRATION_AUDIT_RU.md)

## 22. Ветка 21 — RFS2-native HEL Memory / Generation / Self-Improvement: архитектурное решение

**Ветка:** [feature/hel-rfs2-native-memory-learning-2026-12-28](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-rfs2-native-memory-learning-2026-12-28)  
**Вершина:** [55ef0e613cc7cdefb07e22d045d6a6884e79213cb4d0ce962e7962052230a50c](https://github.com/YearOR365/RFS2_Prototype/commit/55ef0e613cc7cdefb07e22d045d6a6884e79213cb4d0ce962e7962052230a50c)  
**Родитель:** 3b29b42629c67e460f653349ffa4cb800b4e00361459413a44ce260bbaa882dc — DG04 hotpath-cache-fix.  
**История:** один коммит, один добавленный файл, 354 строки документации; исполняемый код в этой ветке не менялся.  
**Статус:** архитектурная спецификация и план миграции; не реализация RFS2-native HEL memory/generator/trainer.

### 22.1. Главный смысл ветки

**[DOC / DESIGN]** Ветка фиксирует архитектурное решение: долговременное состояние HEL должно храниться в RFS2 ecosystem, а SQLite не должна оставаться canonical store, checkpoint format, worker seed, event log или источником восстановления модели.

В целевой durable state входят:
- generative Executor weights/parameters;
- domain/concept/relation/composite payloads;
- исходное evidence и адресуемые context spans;
- observations и sparse relation parameters;
- optimizer, training config/state, RNG и resume cursor;
- model version, provenance, source hashes и Family lineage;
- изолированные self-improvement candidates и независимые validation results.

RAM caches, временные массивы и worker-local scratch допускаются как восстанавливаемые рабочие структуры, но не как источник истины.

Это архитектурное правило на будущее. В этой ветке не сделана миграция SQLite state в RFS2 и не реализовано сохранение перечисленных компонентов в новом формате.

### 22.2. Диагноз старой DG 0.4

**[DOC / AUDIT CLAIM]** Документ описывает существующий DG 0.4 путь так:

1. Активные semantic graph и relation parameters находятся в domain_graph.sqlite3.
2. Каждый worker получает отдельную seed SQLite DB; часть graph tables копируется, feature_weights используется отдельно.
3. Workers добавляют context/member/edge/provenance/event rows в локальные shard DB.
4. Один serial canonical reducer переносит shard rows в центральную SQLite DB.
5. Checkpoint делает полный SQLite backup и помещает его как один U8 tensor внутрь .rfs2.
6. Resume извлекает этот U8 tensor обратно в SQLite.

Поэтому RFS2 в этой версии описан как оболочка над snapshot, а не активное адресуемое хранилище graph/tensor objects.

В документе приведены исторические измерения владельца: domain_graph.sqlite3 8.155 GiB, latest.rfs2 2.188 GiB, восемь worker DB примерно по 1.137 GiB каждая, каталог experiments 23.87 GiB. Эти числа — содержимое архитектурного аудита/инвентаризации, а не независимый повторный замер в рамках этой проверки ветки.

Причина разрастания — многократная материализация производных сущностей на токен: surface/base/unit memberships, contexts, edges, relation observations, sense candidates, provenance и secondary indexes. Документ требует уменьшать повторную материализацию, но сохранять исходные evidence refs и byte spans.

### 22.3. Предлагаемая физическая схема RFS2

**[DESIGN]** HEL graph должен раскладываться на versioned tensor objects и immutable shards, связанные FamilyGraph:

- Domain columns: stable IDs, kinds, flags, label offsets/UTF-8 labels.
- Edge columns: source, target, type, role, weight.
- Composite columns: left/right/output/depth.
- Sorted/CSR-style indexes для выборочного чтения.
- Evidence: source identity/hash/license/language/split и byte spans.
- Contexts: document/paragraph/sentence/token ranges со ссылками на source segments.
- Sparse relations: source domain, role, feature domain, weight, positive/negative counts и соответствующие optimizer state.
- Generator: param.*, optimizer.*, state.rng.*, state.training.*, model config, tokenizer/byte revision и dataset hashes.

Ветка не утверждает, что такая HEL schema уже существует. В тексте прямо сказано, что dtype/shape/packing должны быть определены отдельной versioned schema до реализации.

### 22.4. Incremental write path вместо полной перепаковки

**[DESIGN]** Поскольку RFS2 Writer создаёт immutable archive и не редактирует готовый .rfs2 на месте, предложена модель append-by-revision:

1. Workers читают общий frozen immutable base.
2. Каждый worker хранит только bounded local accumulators и новые columnar deltas.
3. Worker пишет собственный временный RFS2 shard, а не полную копию graph.
4. Coordinator проверяет schema, checksums, provenance, ID ranges и resource budgets.
5. Deltas объединяются sorted/k-way/batched merge, не Python row-by-row upserts.
6. Новая FamilyGraph revision наследует прежние segments и добавляет новые.
7. Новый archive проходит integrity и semantic schema gates.
8. Активная generation публикуется атомарно после проверок.
9. Старые revisions остаются доступны для pin/rollback; compaction и garbage collection — отдельные reachability/retention operations.

Это план целевого процесса. В текущем branch commit worker RFS2 delta writer, batched reducer, active pointer publisher и compaction planner не добавлялись.

### 22.5. Resource policy и производительность

**[DESIGN]** Resource planner должен учитывать измеренные worker private peak bytes, shared read-only working set, Python object overhead, temporary arrays, decode buffers, local delta, coordinator merge, CUDA context/tensors/VRAM и safety reserve.

Отвергается подход, при котором память оценивается как base_db_size / workers с искусственным потолком или по одному SQLite cache_size. Число workers должно выбираться по полной производительности, а не максимизироваться само по себе.

Метрики, которые документ предлагает собирать: documents/s, tokens/s, unique relation updates/s, worker private peak, shared working set, reducer throughput, bytes written per source MB, metadata overhead, cold/warm read amplification, checkpoint latency и VRAM peak. В этой ветке benchmark harness и измерения не добавлены.

### 22.6. Генерация: что признаётся baseline, а что отвергается

**[DOC]** Документ отделяет генерацию от простого graph-link continuation:

- HEL Fractal 0.2 200M описана как raw UTF-8 byte autoregressive model с next_byte_logits, sampling и named RFS2 tensor state. Её checkpoint path предлагается использовать как возможный baseline генеративного Executor.
- При этом в самой спецификации указаны width=4080, context_bytes=256 и отсутствие подтверждённых training/quality/peak-VRAM результатов на GTX 1650.
- DG 0.5 graph-link continuation с несвязными продолжениями прямо объявлена недостаточной как конечный языковой генератор.

Целевой генератор должен объединять context resolver, обучаемый generative Executor, decoder с EOS/repetition/context controls, critic и retrieval/evidence grounding. Retrieval не должен подменять генерацию копированием найденных предложений.

Эта ветка не меняет модель Fractal 0.2, не добавляет новый decoder или critic и не содержит нового generation benchmark.

### 22.7. Self-improvement — только кандидатный lifecycle

**[DESIGN + EXISTING SCAFFOLD]** Описан контролируемый цикл:

Observe → Analyze → Discover → Propose → Train → Critic/Validate → Commit → Publish или Quarantine → Rollback.

Кандидат должен обучаться из разрешённых по лицензии source datasets с provenance и независимым held-out split. Новая revision не перезаписывает активную. Непрошедший quality/regression/safety/resource gate кандидат остаётся unpublished.

Ветка ссылается на rfs2/learning_pipeline.py, где код уже задаёт trusted trainer/evaluator callbacks, проверяет source SHA/license/purpose, требует disjoint train/evaluation source IDs и content hashes, требует gates provenance/schema/held-out_quality/regression/safety/resource_budget и разделяет создание candidate и явную публикацию. Но этот pipeline — общий scaffold для agent/skill candidates, а не подключённый HEL generative self-training runtime. В проверенном коде публикация вызывается отдельно через publish_candidate() и не происходит автоматически при create_candidate().

### 22.8. Что реально представляла собой HELMemoryCatalog на этой стадии

**[CODE, inherited from parent]** Уже существовал rfs2/hel_memory.py с HELMemoryCatalog и типами памяти working / episodic / semantic / skill. Он хранит provenance-bearing data refs, source refs, confidence, owner_scope, tags и promotion history. Working memory требует TTL; explicit promote переносит запись в episodic/semantic/skill и фиксирует source record ID.

Важная граница: это каталог ссылок и metadata, а не хранилище model weights, raw conversation/evidence payloads или semantic tensors. У него есть JSON save()/load() с SHA-256 envelope и atomic file replace; следовательно, это metadata catalog file, но не RFS2-native payload store. Документ сам называет каталог reference-only и требует, чтобы durable payloads были восстановимы из RFS2.

hel/experimental_core_starter__rfs2_adapter.py в этой ветке явно placeholder: он экспортирует только WeightFamilyStore protocol и предписывает изучить реальные RFS2 APIs перед реализацией адаптера.

### 22.9. План миграции DG 0.4 и этапы N0–N7

**[DESIGN]** Документ фиксирует migration как read-only export из старой SQLite базы. В качестве сохранённой точки он указывает последнюю успешную DG4 revision: batch 3, queue cursor 25/57; batch 4 .work не считается committed canonical memory и должен отдельно проходить inventory/reuse validation. Это утверждение взято из документа ветки; в ходе этого branch audit локальный владелец данных не проверялся.

Последовательность этапов:

| Этап | Содержание | Gate |
|---|---|---|
| N0 | Freeze legacy DG4, сохранить committed checkpoint и source provenance | Известны последняя committed revision и queue provenance |
| N1 | Bounded DG4 hotpath cache patch | Static review плюс отдельные локальные speed/private-memory measurements |
| N2 | Versioned HEL graph schema и selective Reader | Round-trip, integrity, unknown-schema fail-closed, bounded memory |
| N3 | Shared immutable base, local RFS2 worker deltas, sorted merge | Deterministic merge, failed-shard isolation, measured memory |
| N4 | Read-only DG4 migration | Hashes, graph stats, provenance и retrieval parity |
| N5 | RFS2-native generative Executor | Train/resume/generate из RFS2 и held-out quality |
| N6 | Controlled self-improvement | Independent gates, quarantine и rollback |
| N7 | Storage/performance planner | Измеренный выигрыш без потери evidence или quality |

**Реальная стадия на branch tip:** в коде уже был bounded LRU cache для DG01 composite lookup (лимит 16 384 пар), но сама ветка не добавляла этот код — он наследуется от родителя feature/hel-dg04-hotpath-cache-fix. Также в experiments/HEL_DG_04_TRAIN.py на этой ветке entrypoint main() ещё не остановлен: он продолжает строить parser и потенциально запускать DG04. Поэтому запрет нового SQLite-canonical training в спецификации пока не был fail-closed enforcement. Позже это enforcement добавила следующая ветка feature/hel-rfs2-native-store-core, где в main() появился немедленный SystemExit.

### 22.10. Что ветка добавила, чего не реализовала

**Добавлено в этой ветке:** один архитектурный документ на 354 строки, описывающий правила durable RFS2 state, target graph layout, worker delta flow, resource accounting, generation stack, self-improvement lifecycle, DG04 migration и acceptance gates.

**Не добавлено/не реализовано этой веткой:** RFS2 native tensor store; HEL semantic graph schema; DG04 migration code; RFS2 delta workers/reducer; integrated Fractal Executor; Critic; HEL self-improvement runtime; performance/compaction planner; CI/tests/benchmarks.

**Не следует утверждать:** что SQLite уже заменена RFS2; что DG04 в этой ветке технически заблокирована; что memory catalog содержит знания/веса в RFS2; что HEL Fractal 0.2 прошла GTX1650 acceptance; что DG5 graph continuation — полноценный generator; что candidate lifecycle автоматически обучает и публикует HEL.

### 22.11. Проверенные источники

- [Ветка RFS2 native memory learning](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-rfs2-native-memory-learning-2026-12-28)
- [Единственный commit: архитектурная спецификация](https://github.com/YearOR365/RFS2_Prototype/commit/55ef0e613cc7cdefb07e22d045d6a6884e79213cb4d0ce962e7962052230a50c)
- [HEL RFS2-native memory/generation/self-improvement design](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-rfs2-native-memory-learning-2026-12-28/docs/architecture/HEL_RFS2_NATIVE_MEMORY_GENERATION_SELF_IMPROVEMENT_RU.md)
- [HEL memory reference catalog](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-rfs2-native-memory-learning-2026-12-28/rfs2/hel_memory.py)
- [Controlled LearningPipeline scaffold](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-rfs2-native-memory-learning-2026-12-28/rfs2/learning_pipeline.py)
- [RFS2 adapter placeholder](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-rfs2-native-memory-learning-2026-12-28/hel/experimental_core_starter__rfs2_adapter.py)
- [DG04 storage audit](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-rfs2-native-memory-learning-2026-12-28/docs/reports/HEL_DG04_STORAGE_MEMORY_AND_RFS2_MIGRATION_AUDIT_RU.md)

## 23. Ветка 22 — HEL DG04 Hotpath Cache Fix: bounded recursive-composite lookup и storage audit

**Ветка:** [feature/hel-dg04-hotpath-cache-fix-2026-12-28](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-dg04-hotpath-cache-fix-2026-12-28)  
**Вершина:** [3b29b42629c67e460f653349ffa4cb800b4e00361459413a44ce260bbaa882dc](https://github.com/YearOR365/RFS2_Prototype/commit/3b29b42629c67e460f653349ffa4cb800b4e00361459413a44ce260bbaa882dc)  
**База сравнения:** HEL DG04 Resource-Aware tip f59207e01415a043c70f1792b108dec05270556411db51afba11708fabd230dd.  
**История:** 4 commits, 2 файла, непосредственно поверх DG04 Resource-Aware.  
**Статус:** bounded cache реализован в коде; storage audit дополнен. Измеренного throughput/RSS улучшения и тестового acceptance в ветке нет.

### 23.1. Что именно исправлялось

**[CODE]** В HEL DG01 recursive composition helper _compose_units() нуждается в поиске уже известных composite pairs (left_domain_id, right_domain_id) в SQLite table composites.

До hotpath изменений _known_composites() при каждом вызове заново читал всю таблицу и строил полный Python dict. Поскольку composition вызывается на каждом предложении, это повторяло полный SQL scan и выделение graph-sized dictionary на протяжении ingestion. При множестве composites это создаёт лишнее CPU время и private memory pressure.

### 23.2. Первая версия: полный cache на время graph revision

**[CODE — COMMIT e8fb56116a4c]** Сначала добавили _known_composites_cache, который:
- строился лениво по первому запросу;
- повторно использовался на следующих предложениях;
- инвалидировался, когда promote_composites() создавал новые composite domains.

Это устранило повторный full scan на каждом предложении, но держало полный набор composites в Python memory каждого worker. Для больших графов и множества spawned workers такой cache сам становился существенным источником памяти.

### 23.3. Итоговая версия: bounded LRU и indexed point lookups

**[CODE — COMMIT 1dcb14ba4898]** Полный dict заменён на OrderedDict:
- максимум 16 384 ключей;
- ключ — пара domain IDs;
- значение — (composite_domain_id, depth) или None для отрицательного результата;
- cache hit переносит элемент в конец, реализуя LRU;
- cache miss выполняет параметризованный SQLite запрос по (left_domain_id, right_domain_id) — индексу/составному primary key таблицы;
- при создании хотя бы одного нового composite весь локальный LRU очищается, чтобы новые связи сразу стали видны.

Итоговый компромисс: вместо одного потенциально огромного словаря каждый worker держит bounded cache часто встречаемых положительных и отрицательных pair lookups. Cold/evicted lookups по-прежнему обращаются к SQLite; это не elimination of database reads и не in-memory graph.

**Что не меняется:** сам graph остаётся в SQLite, таблица composites и её schema не заменяются; порядок recursive composition и значения IDs не меняются; RFS2 checkpoint path, DG04 serial canonical reducer и seed DB design остаются прежними. Cache меняет только lookup path.

### 23.4. Storage/memory audit DG04

**[DOC]** Commit 3d3aa1c1f909 добавил отдельный отчёт HEL_DG04_STORAGE_MEMORY_AND_RFS2_MIGRATION_AUDIT_RU.md; commit 3b29b42629 обновил его после очередного inventory и уточнения cache design.

Документ описывает:
- SQLite canonical graph и relation weights;
- полный SQLite snapshot, который на checkpoint превращается в один U8 tensor .rfs2;
- таблицы context_records, context_members, domain_edges, feature_weights, pair_observations, sense candidates и provenance как причины того, что graph rows многократно превышают исходный корпус;
- worker seed DB copies и serial row-by-row reducer;
- ограничения оценки private memory, когда SQLite cache_size и формула base_db_size / workers используются как прокси RSS;
- целевую замену SQLite canonical state на typed RFS2 objects, immutable deltas и FamilyGraph refs.

Исторические числа, внесённые в финальный отчёт:
- domain_graph.sqlite3: 8.155 GiB;
- latest.rfs2: 2.188 GiB;
- experiments: 23.87 GiB;
- восемь крупных worker files примерно по 1.137 GiB каждый (суммарно около 9.096 GiB).

Сами worker paths в инвентаризации были обрезаны PowerShell formatting, поэтому связь восьми больших файлов с восемью seed DB названа сильным, но не абсолютно подтверждённым соответствием. Отчёт не делает table-level dbstat attribution.

Это историческая owner inventory, зафиксированная в docs commit, а не новый независимый замер, выполненный во время настоящего аудита ветки.

### 23.5. Границы resource и CUDA claims

**[DOC / CODE CONTEXT]** DG04 resource executor использует adaptive CPU/RAM/GPU planning, но отчёт подчёркивает, что heuristic budget не является измеренным per-worker private peak. SQLite cache_size 32 MiB ограничивает только SQLite page cache, а не Python objects, seed copies, temporary arrays и process private memory.

CUDA в DG04 ускоряет только числовые sparse relation-gradient chunks. Tokenization, context creation, SQLite writes, provenance merge и большая часть graph growth остаются CPU. Поэтому нельзя переносить CUDA label на весь pipeline как доказательство GPU acceleration.

### 23.6. Четыре коммита ветки

| Коммит | Изменение |
|---|---|
| [e8fb5611](https://github.com/YearOR365/RFS2_Prototype/commit/e8fb56116a4c58d1aab494682182ab535cb52cbb9027e4b508a3cb16b76bac58) | Добавлен lazy full composites dictionary cache с invalidation после promotion; убраны повторные scans на каждое предложение, но появился graph-sized memory footprint. |
| [3d3aa1c1](https://github.com/YearOR365/RFS2_Prototype/commit/3d3aa1c1f909b6e686c4ca3ba55c4f4e7) | Добавлен DG04 storage/memory/migration audit. |
| [1dcb14ba](https://github.com/YearOR365/RFS2_Prototype/commit/1dcb14ba48983fb0c185e6385ddb8e65ef711062eb6d5e02eebd648c81493e4f) | Полный dict заменён bounded LRU capacity 16 384 и indexed point lookups. |
| [3b29b426](https://github.com/YearOR365/RFS2_Prototype/commit/3b29b42629c67e460f653349ffa4cb800b4e00361459413a44ce260bbaa882dc) | Обновлены owner inventory numbers и описание bounded cache; явно оставлены не выполненными dbstat attribution, per-worker private-byte measurements, тесты и физическая migration. |

### 23.7. Проверки и ограничения

**[NOT VERIFIED]** В GitHub Actions API для этой branch ref workflow runs не обнаружены. В compare четырёх commits нет добавления test files или benchmark harness. Storage audit прямо указывает, что tests/training/benchmark в его рамках не запускались.

Поэтому подтверждено кодом:
- full-table dictionary lookup заменён cache-backed indexed SQLite point lookup;
- cache bounded 16 384 entries;
- cache очищается после новых composites.

Не подтверждено экспериментом:
- фактическое снижение per-worker RSS;
- ускорение ingestion в documents/s или tokens/s;
- влияние на общий DG04 training wall-time;
- оптимальность лимита 16 384 для конкретного корпуса;
- снижение общего размера SQLite или RFS2 checkpoint.

**Не решено этой веткой:** seed DB copies, serial SQLite reducer, row-level persistence, full SQLite snapshot checkpoint, RFS2-native typed graph, migration, native generation. Эти задачи остаются в следующих архитектурных ветках.

### 23.8. Проверенные источники

- [Ветка DG04 Hotpath Cache Fix](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-dg04-hotpath-cache-fix-2026-12-28)
- [Compare: 4 commits поверх DG04 Resource-Aware](https://github.com/YearOR365/RFS2_Prototype/compare/f59207e01415a043c70f1792b108dec05270556411db51afba11708fabd230dd...3b29b42629c67e460f653349ffa4cb800b4e00361459413a44ce260bbaa882dc)
- [DG01 model composite cache implementation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dg04-hotpath-cache-fix-2026-12-28/experiments/HEL_DG_01_MODEL.py)
- [DG04 storage/memory audit](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dg04-hotpath-cache-fix-2026-12-28/docs/reports/HEL_DG04_STORAGE_MEMORY_AND_RFS2_MIGRATION_AUDIT_RU.md)

## 24. Ветка 23 — HEL Dynamic Growth RFS2-native Integration: typed graph, migration, workers, generation

**Ветка:** [feature/hel-dynamic-rfs2-native-integration-2026-12-28](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-dynamic-rfs2-native-integration-2026-12-28)  
**Вершина:** [50d29f1205bf5fe7f875b5789dbbadad3bde4a09bd1096004ffa6670e00f0a25](https://github.com/YearOR365/RFS2_Prototype/commit/50d29f1205bf5fe7f875b5789dbbadad3bde4a09bd1096004ffa6670e00f0a25)  
**База сравнения:** main commit e82e996d08eee5ec06599114f98a0b285d45b56d0d8309b4a28ee347285ef5d6.  
**История:** 185 commits, 28 изменённых файлов от указанной точки. Последний commit ветки меняет только architecture note, но branch tip содержит всю реализацию, собранную в предыдущих коммитах этой линии.  
**Статус:** исходники RFS2-native graph/migration/worker/reducer/generation и candidate lifecycle присутствуют. Локальная миграция, обучение, generation, benchmark и HEL-specific CI acceptance в этой ветке не подтверждены.

### 24.1. Что представляет собой эта версия HEL

**[CODE + DOC]** Это переход HEL Dynamic Growth от DG01–DG04 SQLite-canonical графа к RFS2-native типизированной памяти. Главный результат — отдельная реализация HEL graph schema v2 поверх RFS2 tensor store, а не просто сохранение старой SQLite DB в один архив.

Здесь важно различать три разных объекта:

1. Семантический HEL graph — домены, surface forms, senses, contexts, composites, evidence и разреженные relation weights.
2. RFS2 FamilyGraph — immutable revisions, parent lineage и ссылки на физические tensor payloads.
3. Генеративный Fractal Executor — отдельная byte-level нейросеть со своими весами и checkpoint.

Они связываются в application code, но не становятся одной универсальной исполняемой нейросетью. RFS2 Reader читает и проверяет tensors; HEL-specific Python modules интерпретируют содержимое graph schema и запускают Fractal model.

### 24.2. Масштаб изменений и основные этапы истории

**[GIT]** От e82e996d08... до tip 50d29f1205... — 185 commits и 28 файлов в compare. В истории видны следующие крупные этапы:

- перенос/адаптация FamilyGraph и HEL native store к актуальному RFS2;
- исправления immutable revision root detection и sparse tensor-head lineage;
- schema-v2 typed HEL graph, columnar SQLite migration и derived query indexes;
- изолированные observation workers, reducer и batch-level delta commits;
- lazy RFS2 lineage reader, bounded chunk/descriptor/reader caches и sorted-key pruning;
- read-only DG4 checkpoint/source parity verification;
- HEL graph-grounded generation через Fractal 0.2;
- typed RFS2 agent candidate registry и evidence-gated publish/rollback lifecycle;
- retirement старых SQLite DG01–DG04 runtime entrypoints;
- отдельный clean-start pipeline и инструкция для запуска с пустой RFS2 graph family.

Ветку нельзя свести к её последнему документационному commit: практически все исполняемые изменения были добавлены раньше в той же 185-commit линии.

### 24.3. HEL-DYNAMIC-GRAPH-RFS2 schema v2

**[CODE]** В hel/rfs2_graph.py определена versioned schema HEL-DYNAMIC-GRAPH-RFS2, schema version 2. Основные таблицы:

- domains и surface_index — идентичность доменов и нормализованных словоформ;
- contexts и members — document/paragraph/sentence и привязка слов/смыслов к позициям и byte spans;
- edges и edge_deltas — типизированные связи и аддитивные изменения count/weight;
- senses, sense_candidates, sense_occurrences — контекстные гипотезы смыслов, их поддержка и происхождение;
- composites и pair_observations — рекурсивно возникающие единицы и исходные наблюдения пар;
- feature_weights — разреженные обучаемые F64 relation weights;
- training_sources и graph_meta — source hashes, язык, split, epoch, cursor и конфигурация;
- agent_versions, agent_active, agent_lifecycle_events — жизненный цикл зарегистрированных кандидатов;
- вторичные индексы domain_context_index, surface_context_index, paragraph_sentence_index, domain_identity_index, context_source_index и sense_candidate_index.

Числовые колонки хранятся отдельными typed tensors U8/U16/U32/U64/I64/F64. Текст — offsets U64 + UTF-8 bytes U8. Для nullable-полей хранится отдельная validity mask U8. Это позволяет читать столбцы и диапазоны независимо; вместо сериализации всей graph таблицы в один JSON или SQLite blob используются адресуемые RFS2 tensor objects.

В этой версии delta и snapshot — разные revision types. В delta хранятся только новые/изменённые строки, а edge_deltas добавляются к предыдущим edge values. Snapshot содержит полное состояние своих typed tables и начинает новый storage root для чтения, сохраняя parent revision как provenance.

### 24.4. Immutable RFS2 graph revisions и исправления native store

**[CODE]** RFS2GraphRepository публикует:
- delta revision через commit_delta();
- полный typed snapshot через commit_snapshot();
- импортированный legacy base через commit_legacy_import().

Rows сортируются по известным TABLE_SORT_KEYS; для таблиц в metadata записываются row_count, schema, sort_fields, sort_min и sort_max. _encode_table() создаёт именованные column tensors и validity masks, используя потоковые блоки. Семантика entity updates — last-write-wins; relation edges накапливают additive deltas.

В этой ветке исправлена проблема предыдущего native-store core:
- root-archive guard теперь ищет физический шаблон hel-{family_hash}__rev-*.rfs2, а не несуществующий {family_id}__*.rfs2;
- tensor-head inheritance по умолчанию sparse: каждая revision хранит только локально изменённые tensor heads;
- _resolve_tensor_head() ищет logical tensor проходом по revision lineage;
- старый tensor node заменяется новым только в новой revision; прежний immutable archive остаётся в истории;
- executor READS edges создаются для новых/изменённых tensors, не для каждого исторического payload на каждом commit;
- latest_revision() использует компактные revision/parent ID sets и отпускает FamilyGraph object на каждой итерации;
- явный inherit_existing=False начинает независимый snapshot/import root, а revision_chain останавливается на таком root.

Это предотвращает квадратичное размножение FamilyGraph reference maps по мере роста числа delta revisions. Оно не означает, что физические старые archives автоматически удаляются: это immutable lineage и требует отдельного retention/compaction решения.

### 24.5. Worker / reducer — разделение наблюдения и изменения графа

**[CODE]** hel/observation_worker.py не загружает HEL graph и не открывает SQLite. Worker получает отдельный document и создаёт собственный RFS2 observation shard:

- Unicode surface segmentation и NFC + casefold нормализация;
- абзацы и предложения с исходными позициями;
- абсолютные UTF-8 byte offsets для document/paragraph/sentence/token;
- исходные surface form и normalized surface;
- source_id, source SHA-256, language, document index и epoch;
- RFS2 typed arrays с integrity verification перед возвратом результата.

Для абсолютных byte offsets строится character-to-byte offset array за один проход по тексту. Это избегает повторного UTF-8 re-encoding каждого префикса документа.

experiments/HEL_DG_05_TRAIN_RFS2.py:
1. Проверяет queue SHA-256, количество документов и optional dataset manifest SHA.
2. Принимает только train-only document queue; каждая запись должна иметь source_id, language и text или path.
3. Запускает observation workers через multiprocessing spawn; worker count означает число независимых observers, а не реплик полного graph.
4. Проверяет соответствие shard path, integrity, document index, source ID/SHA, language и epoch входному документу.
5. Сортирует shards по document index и обрабатывает их одним reducer/coordinator.
6. Коммитит один immutable RFS2 delta per batch вместе с cursor/progress metadata.
7. Удаляет временный workdir только после успешного commit; при ошибке сохраняет его как scratch для диагностики/retry.
8. В конце epoch коммитит отдельную metadata-only completion revision.

Параллельное исполнение ограничено наблюдением документов. Канонический HEL graph меняет один reducer, поэтому нет конкурирующих записей в одну активную graph revision.

### 24.6. Семантическое learning в dynamic graph

**[CODE]** HELDynamicGraphState строит graph не как словарь готовых ответов, а из отдельных наблюдений:

- surface/domain IDs создаются по языку и нормализованной форме;
- sentence contexts сохраняют parent, source SHA и byte region;
- context members связывают surface, выбранный base unit, sense и recursively composed units;
- OBSERVES фиксирует наблюдение домена в контексте;
- PRECEDES сохраняет упорядоченные связи;
- relation feature weights обучаются по left/right context roles и dyadic distances, с положительными и negative samples;
- sense candidates накапливают контекстную поддержку, затем могут продвигаться в senses;
- повторяемые соседние domain pairs становятся composite nodes после порогов occurrence/document support;
- relation weights могут обновляться на следующих epochs.

Повторное ingestion того же source_id с тем же SHA не должно создавать второе независимое evidence для того же источника/byte span и повторно увеличивать support counts. При последующих разрешённых epochs relation learning может продолжаться, но независимое evidence остаётся source-deduplicated. Один source_id с другим SHA запрещается.

**Граница:** это статистический/символьный динамический граф с обучаемыми sparse relation weights и структурными relations, а не Transformer embedding space, vector database или доказанное понимание текста.

### 24.7. Bounded lazy RFS2GraphView

**[CODE]** hel/legacy_view.py предоставляет единое чтение legacy-import base и последующих typed delta/snapshot segments:

- decompressed chunk cache по умолчанию 32 MiB;
- shared RFS2 Reader pool с максимумом 16 одновременно открытых архивов;
- revision metadata cache с максимумом 4 entries;
- table descriptor cache с максимумом 16 entries;
- таблицы и колонки материализуются лениво;
- row access использует offsets/chunk ranges и binary search по sorted indexes;
- sort_min/sort_max позволяют пропускать revisions, чей key range не пересекается с query;
- entity lookup идёт newest-first, edge deltas суммируются;
- hot lookups domain support, pair evidence, feature weights и edges обслуживаются отдельными bounded LRUs;
- advance_to_revision() добавляет committed child delta без повторного открытия старой lineage.

Полный graph не разворачивается в миллионы Python dict при обычном открытии revision. Read-only DG4 base используется как immutable first segment; новые RFS2 deltas добавляются поверх него.

**Ограничение:** каждая revision остаётся отдельным immutable archive. Ветка явно не завершает streaming snapshot compactor. Текущий HELDynamicGraphState.compact() отказывает при lazy legacy lineage, так как попытка материализовать его в RAM небезопасна. Для долгих кампаний число архивов и read amplification будут расти, пока отдельный streaming compactor не реализован и не проверен.

### 24.8. Read-only migration DG4 SQLite → typed RFS2

**[CODE]** ReadOnlySQLiteMigrator в hel/rfs2_columns.py — единственная точка, где эта ветка открывает старую SQLite graph. Она использует mode=ro, PRAGMA query_only=ON и trusted_schema=OFF, запрещает непустой WAL и удерживает read transaction.

Если передан legacy DG4 checkpoint, migrator:
- проверяет весь RFS2 container и chunks;
- проверяет model_format, ожидаемое имя graph U8 tensor, shape/size и embedded payload SHA-256;
- извлекает SQLite backup во временный spool;
- выполняет SQLite integrity_check обеих баз;
- проверяет точный набор из 16 поддерживаемых постоянных таблиц;
- сверяет table schemas, типы, primary-key order и все rows в ограниченных fetchmany batches;
- сравнивает логическое содержимое, а не сырые SQLite file hashes, так как checkpoint содержит connection.backup() snapshot;
- экспортирует таблицы в типизированные tensors и сортированные вторичные индексы;
- сохраняет source/checkpoint SHA, row counts, dataset manifest, training cursor/config и происхождение в RFS2 metadata;
- повторно проверяет размер/SHA source и отсутствие нового WAL перед immutable commit.

Text/blob columns раскладываются в offsets + payload + validity mask; numeric — в typed values + validity mask. Большие spools находятся во временном каталоге, который можно выбрать через --temp-dir. SQLite source/checkpoint не переписываются и не удаляются.

**Gate:** это код строгой миграции, но в этой ветке не было физического запуска на пользовательской DG4 DB. Логическая parity для конкретной локальной базы, скорость, свободное место и итоговый row-count parity остаются непроверенными.

### 24.9. Clean start: новый граф предпочтительнее legacy migration

**[DOC + CODE]** Финальный pipeline launcher HEL_DG_RFS2_PIPELINE.bat меняет рекомендуемую эксплуатационную последовательность:

1. Создать новый experiments/hel_dynamic_growth_05/rfs2_native.
2. Взять старую DG03/DG04 training queue JSONL и её metadata как read-only input source.
3. Запустить HEL_DG_05_TRAIN_RFS2 без resume revision — новая пустая RFS2 graph family.
4. Продолжать только её единственный latest leaf.
5. Обучение генератора Fractal 0.2 запускать отдельным пунктом.
6. Generation разрешать только когда и graph, и trained Fractal checkpoint существуют.

Начальные параметры launcher консервативны: один worker и один document per batch. Перед запуском проверяются queue/metadata existence и пустота native output dir. Пункт resume не импортирует DG4 cursor и не подхватывает старый SQLite state.

Legacy migration остаётся отдельным optional path для тех, кому нужно сохранить committed DG4 knowledge. Важное эксплуатационное правило документа: не удалять прежнюю DG04 папку, пока не сохранены queue JSONL, metadata и исходные corpora/manifest, поскольку queue лежит внутри неё.

Старые experiments/HEL_DG_01_MODEL.py, HEL_DG_01_TRAIN.py, HEL_DG_02_EXECUTOR.py, HEL_DG_02_TRAIN.py, HEL_DG_03_TRAIN.py, HEL_DG_04_RESOURCE_EXECUTOR.py и HEL_DG_04_TRAIN.py заменены retirement stubs, которые завершаются ошибкой и направляют на read-only migrator или DG05 RFS2 trainer. Это fail-closed retirement SQLite training path, а не удаление старых пользовательских SQLite DB.

### 24.10. Отдельная нейросеть: HEL Fractal 0.2 около 200M parameters

**[CODE]** Ветка включает отдельный HEL Fractal 0.2 byte autoregressive model. Это не последующая HEL Fractal Instruct Transformer и не сама semantic graph.

Архитектура:
- вход — raw UTF-8 bytes (0…255), без BPE и обучаемой таблицы 256 embeddings;
- восемь ordered bit lanes, каждая с двумя source states;
- bit_base_domains — по одной общей width×width matrix на каждый из 8 bit lanes;
- один FractalComposer с четырьмя width×width kernels: ordered left, ordered right, pair interaction, carry sum;
- тот же composer переиспользуется на всех узлах bit tree и context tree;
- level_bias — малые scale-specific residuals; node-specific и position-specific matrices отсутствуют;
- 256 byte prototypes выводятся рекурсивно из 16 binary source domains;
- readout — similarity logits между context state и derived byte prototypes.

Для committed config width=4080, context_bytes=256. При этой конфигурации:
- bit_atoms = 65 280 parameters;
- bit_base_domains = 133 171 200;
- four composer kernels = 66 585 600;
- level_bias = 179 520;
- query_gain/query_shift/query_bias/logit_scale = 12 241;
- всего **200 013 841 trainable parameters** (из размеров параметров кода/config, не из сохранённого trained checkpoint).

Эта модель не использует Transformer, attention, BPE, Adam или AdamW. Долгий контекст строится бинарным recursive composition; обучение использует multi-scale continuation losses по span 1,2,4,…,256 bytes.

### 24.11. Fractal 0.2 training и checkpoint

**[CODE]** experiments/HEL_FRACTAL_02_200M_TRAIN_RFS2.py использует отдельный raw byte dataset metadata format HEL-FRACTAL-BYTE-DATA-v1 и три языковые split streams: ru/en/zh. Файлы должны находиться внутри data root, проходить size и SHA-256 checks; metadata SHA-256 фиксируется в checkpoint и проверяется при resume.

Committed GTX1650 config:
- 50 000 шагов;
- batch size 1;
- context 256 bytes;
- learning rate 0.003;
- FP32;
- evaluation каждые 1000 шагов;
- save каждые 5000 шагов;
- 2 sampled evaluation batches на каждый язык;
- data по умолчанию memory-mapped CPU; CUDA-resident только при явно заданном gpu_data_limit_mb, достаточном для всех streams.

FractalGraphFlow — custom direct-gradient update, а не Adam: global grad clipping, per-parameter-group learning-rate multipliers, L2 для matrices, scale-coupling regularizer для level biases. Optimizer moments не нужны и не сохраняются. Checkpoint сохраняет named F32 parameter tensors, RNG CPU/CUDA, step, best sampled validation mean, bytes_seen, config, dataset metadata hash и per-language train/validation stream hashes.

Запись идёт во временный pending RFS2 archive, затем проверяется verify_all(), model format, step и суммарный parameter tensor element count; только после проверки выполняется atomic replace. Resume проверяет архитектурный config и точный dataset metadata SHA и восстанавливает RNG.

**Валидационное ограничение:** eval_batches=2 означает sampled windows, а не exhaustive pass по всему validation byte stream. Поэтому best.rfs2 выбирается по небольшому стохастическому validation sample, а не по полному точному corpus loss. В коде нет отдельного held-out generation benchmark или гарантии качества.

### 24.12. Graph-grounded generation: мост памяти к Fractal

**[CODE]** HELGenerationExecutor:
1. загружает отдельно Fractal RFS2 checkpoint;
2. открывает HEL RFS2 graph revision и lazy view;
3. интерпретирует prompt через известные surface/sense domains;
4. расширяет graph relations по feature weights >0.15 и PRECEDES/HAS_SENSE;
5. извлекает ограниченное число sentence evidence contexts и provenance;
6. вставляет отобранные evidence lines вместе с request/answer wrapper в локальный 256-byte context Fractal;
7. авторегрессионно предсказывает следующий byte.

При production-style вызове можно передать agent ID/version: executor требует active published agent и совпадение SHA-256 локального checkpoint с registry artifact SHA. В ином случае checkpoint передаётся напрямую как экспериментальная настройка.

**Ограничения генератора:** max_new_bytes — фиксированный лимит цикла; в Fractal 0.2 нет EOS stopping contract, byte sampler не контролирует завершённость UTF-8 scalar, output decode использует errors=replace. Evidence context wrapper в текущем коде русскоязычный и для English/Chinese запроса также содержит «Свидетельства из памяти HEL / Запрос / Ответ». Поэтому наличие ru/en/zh training streams не доказывает multilingual instruction behavior. 256-byte local context — настройка этого Fractal executor, а не общий лимит всей HEL.

### 24.13. Candidate registry и controlled self-improvement

**[CODE + NOT VERIFIED END-TO-END]** В hel/rfs2_self_improvement.py реализованы RFS2AgentCatalog и RFS2LearningPipeline.

TrainingSource и EvaluationSource должны иметь source ID, URI, SHA-256, license ID, attribution, permitted purposes и non-empty provenance. Training purpose и evaluation purpose проверяются отдельно. Train/eval sources и content hashes должны быть disjoint. Trainer ID и evaluator ID должны различаться; зарегистрированные callbacks считаются trusted application code.

Trainer обязан вернуть TrainingArtifact с URI формата rfs2:// и SHA-256 immutable archive. Evaluator обязан вернуть quality score, evidence ID, timestamp, metrics и boolean gates. Registry требует provenance/schema/held-out_quality/regression/safety/resource_budget gates. Для публикации все required gates и все переданные дополнительные gates должны быть true. Публикация candidate, deprecation предыдущей версии и rollback — явные lifecycle commits в RFS2, а не автоматическое действие при завершении training callback.

**Граница:** в репозитории есть orchestrator/callback API и registry logic, но нет встроенного HEL Fractal trainer/evaluator callback, который сам тренирует улучшенный generator artifact и доказывает качество. Документ прямо говорит, что callbacks приложение должно зарегистрировать явно. Конкретный end-to-end candidate creation → evaluation → publish → generation → rollback в этой ветке не запускался.

### 24.14. Что заменено и что не изменено

**Заменено/добавлено:**
- долговременная HEL graph state переносится из SQLite-canonical DG04 path в typed RFS2 revisions;
- добавлены schema-v2 typed columns, validity masks, secondary indexes и lineage-aware lazy Reader;
- graph observations идут через независимые RFS2 worker shards и один deterministic reducer;
- DG4 legacy migrator — read-only export с checkpoint/source parity;
- старые DG01–DG04 CLI/runtime stubs fail-closed;
- добавлены RFS2 Fractal 0.2 checkpoints и graph-grounded generation;
- добавлен RFS2 candidate registry/lifecycle;
- pipeline default стал clean native start из queue, без автоматического импорта DG4.

**Не следует смешивать:**
- Fractal 0.2 (shared bit-domain recursive byte model) — отдельная neural model;
- HEL Dynamic Growth — обучаемый доменный/контекстный граф;
- последующая HEL Fractal Instruct causal Transformer — другой model branch и другая архитектура.

### 24.15. Найденные ограничения и проверки

**[CODE REVIEW — PERFORMANCE RISK]** read_document_batch() каждый раз открывает JSONL queue с начала и пропускает строки до start_index. При множестве небольших batches уже прочитанный префикс перечитывается снова. Для большого N это может давать близкое к O(N² / batch_size) суммарное сканирование очереди. Это видно из control flow; фактическое wall-time влияние не измерялось. Улучшение — сохранять byte offset/cursor в queue metadata или держать один проверенный поток открытым с безопасным resume offset.

**[CODE REVIEW — LINEAGE LIMIT]** Delta revisions сохраняются неизменяемыми; streaming compactor отсутствует. compact() отказывает для lazy legacy lineage, чтобы не загружать весь граф в RAM. Следовательно, рост числа revisions и read amplification — известная незакрытая задача.

**[NOT VERIFIED / EXPERIMENT]**
- GitHub Actions API для branch ref не вернул runs; в branch tree нет HEL-specific smoke/test suite. Присутствующие test files относятся к отдельному W16 runtime-hardening треку.
- Architecture note на branch tip прямо говорит: локальное обучение, физическая DG4 миграция и generation не запускались; automated/manual tests не запускались; статически просмотрены исходники.
- Нет доказанной пользовательской DG4 row parity, measured worker RSS, documents/s/tokens/s, storage bytes/source MB или checkpoint latency.
- Нет подтверждённого 4 GiB GTX1650 full Fractal training run, peak VRAM report, generation quality по RU/EN/ZH или независимого генерационного evaluation.
- Нет доказанного принятого candidate artifact и end-to-end agent lifecycle с callbacks.

Наличие мигратора/генератора/registry в исходниках означает code presence, но не эксплуатационную приемку. Не объявлять весь RFS2-native pipeline production-ready только по факту наличия этих модулей.

### 24.16. Проверенные источники

- [Ветка HEL Dynamic RFS2-native Integration](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-dynamic-rfs2-native-integration-2026-12-28)
- [Compare: 185 commits от main baseline e82e996d](https://github.com/YearOR365/RFS2_Prototype/compare/e82e996d08eee5ec06599114f98a0b285d45b56d0d8309b4a28ee347285ef5d6...50d29f1205bf5fe7f875b5789dbbadad3bde4a09bd1096004ffa6670e00f0a25)
- [HEL RFS2-native architecture and clean-start guide](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/docs/architecture/HEL_DG_RFS2_NATIVE_INTEGRATION_RU.md)
- [HEL typed graph schema and repository](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/hel/rfs2_graph.py)
- [Columnar SQLite read-only migration](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/hel/rfs2_columns.py)
- [HEL observation worker](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/hel/observation_worker.py)
- [DG05 RFS2 trainer/reducer](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/experiments/HEL_DG_05_TRAIN_RFS2.py)
- [Lazy graph lineage Reader](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/hel/legacy_view.py)
- [RFS2-native Fractal 0.2 model](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/hel/fractal_02_200m.py)
- [Fractal 0.2 training config](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/experiments/HEL_FRACTAL_02_200M_GTX1650.json)
- [Graph-grounded generation Executor](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/hel/generation.py)
- [RFS2 candidate/self-improvement lifecycle](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/hel/rfs2_self_improvement.py)
- [Clean-start RFS2 pipeline launcher](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/HEL_DG_RFS2_PIPELINE.bat)

## 25. Ветка 24 — HEL Elastic Fractal: additive language-specialist experts в RFS2

**Ветка:** [feature/hel-elastic-fractal-rfs2-native-2026-12-28](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-elastic-fractal-rfs2-native-2026-12-28)  
**Вершина:** [7a6e09fbb1edf6979eb11e6e0732385379e3d164310d0e9e9f1bd14e1fedb02f](https://github.com/YearOR365/RFS2_Prototype/commit/7a6e09fbb1edf6979eb11e6e0732385379e3d164310d0e9e9f1bd14e1fedb02f)  
**База:** feature/hel-dynamic-rfs2-native-integration-2026-12-28, commit 50d29f1205bf5fe7f875b5789dbbadad3bde4a09bd1096004ffa6670e00f0a25.  
**История:** 144 commits и 9 изменённых файлов поверх Dynamic RFS2-native Integration; 329 commits / 35 файлов от общей baseline e82e996d08...  
**Статус:** исходники отдельной Elastic Fractal модели, trainer, generator, RFS2 artifacts и language routing присутствуют. В Actions для branch ref — 0 runs; архитектурный документ прямо говорит, что обучение, inference, benchmark и test suite на целевой машине не выполнялись.

### 25.1. Почему это новая модель, а не увеличение Fractal 0.2

**[CODE + DOC]** Ветка не пытается расширить фиксированную HEL Fractal 0.2 (около 200M параметров). Она добавляет другой генеративный Executor — HEL Elastic Fractal: набор отдельных рекурсивных byte experts, которые растут добавлением новых ветвей.

Это отдельная архитектура от двух соседних линий:

- **Fractal 0.2 (200M):** один shared binary source-domain encoder/composer, выведенные byte prototypes и прямой gradient flow; без embedding table, attention и Adam.
- **Elastic Fractal:** отдельный эксперт со своей byte embedding table, low-rank recursive operator и 256-logit readout; эксперты суммируют logits.
- **HEL Fractal Instruct:** более поздняя causal Transformer-подобная модель с FractalMerge, attention, FPM и instruction-only loss. Её модельное состояние и параметры этой веткой не заменяются.

Поэтому названия «Fractal» общие, но структуры, обучающие алгоритмы и checkpoint contracts разные. Elastic не является новой версией 200M-модели с просто увеличенным width.

### 25.2. Один Elastic Fractal expert: точная параметризация

**[CODE]** hel/elastic_fractal.py определяет FractalExpert(width, rank):

- nn.Embedding(256, width) — обучаемый вектор для каждого raw byte ID 0…255;
- left_factor формы [rank, width];
- right_factor формы [width, rank];
- четыре channel-wise relation_coefficients формы [4, width];
- relation_bias длины width;
- readout — Linear(width, 256);
- обучаемый scalar mix_gain.

Рекурсивное объединение двух ordered children сначала смешивает четыре relation terms:

\[
z = a_L \odot L + a_R \odot R
    + a_P \odot (L \odot R)
    + a_C \odot (L + R)
\]

Затем применяет два общих low-rank projections и нелинейность:

\[
M(L,R,\ell)=
\frac{\tanh(W_R(W_L z)+b)}
{\sqrt{1+0.05\ell}}
\]

Один и тот же pair of low-rank factors используется на каждой глубине дерева внутри конкретного expert. Четыре полные независимые width×width matrices на каждом node не создаются.

Число trainable parameters:

\[
N(w,r)=512w+2wr+5w+257
\]

При стартовых width=256, rank=64 получается **165 377 параметров**. Это точное число по shapes в исходнике, а не результат обучения или измерение качества. Новые ветви могут иметь свои width и rank.

Odd rightmost leaf переносится на следующий recursive level без слияния. Код реализует batch encode() и отдельные incremental stream states для generation/teacher forcing.

### 25.3. Additive ensemble и deterministic language routing

**[CODE]** HELDynamicFractalModel хранит nn.ModuleList отдельных experts, список expert_language_scopes и active_count. В конце списка может существовать не более одного изолированного candidate.

- Первый expert — универсальный (language_scope = None).
- Growth candidate получает конкретный language scope.
- Для запроса языка ru router выбирает universal expert и все active experts, у которых scope ru.
- Для en/zh выбирается соответствующий universal + language-specific набор.
- Если language не передан в низкоуровневый loader, выбираются только universal branches.

Каждый выбранный expert выдаёт 256 logits; executor складывает их:

\[
\mathrm{logits}(x,\lambda)=
\sum_{e\in\{\mathrm{universal}\}\cup
\{\mathrm{specialist}:\mathrm{scope}(e)=\lambda\}}
\mathrm{logits}_e(x)
\]

Это не softmax mixture и не learned gating. language_scope — deterministic router key, а не семантический классификатор. Все matching specialists запускаются; нет top-k selection внутри одного языка. Поэтому inference cost растёт с количеством принятых experts именно для запрошенного языка.

Typed RFS2 FamilyGraph фиксирует model executor → language router CALLS, router → active experts ROUTES_TO, expert → branch artifact READS. Loader сверяет router policy, active branch catalogue, scope, hashes, width/rank/parameter count и набор ROUTES_TO edges. Это защищает от расхождения executable branch catalogue и его RFS2 graph description.

### 25.4. Incremental recursive context: arbitrary byte length и O(log N) append

**[CODE]** У каждого expert есть два stream-state вида:

- FractalExpertStreamState — один context при генерации;
- FractalExpertBatchStreamState — batch contexts при teacher-forced training/evaluation.

Они хранят complete power-of-two subtrees в binary frontier. Начальный context раскладывается на блоки по битам длины. При добавлении байта выполняется binary-counter carry: сливаются только затронутые уровни. В отличие от повторного encode() всего prompt после каждого output byte, один append требует O(log N) recursive merges.

У модели нет schema-поля с фиксированным maximum context length. Ограничения происходят из выбранного training curriculum и execution memory budget. Training default uses byte context curriculum 32…1024; generation default truncates only initial prompt/evidence to 4096 bytes, после чего context растёт append-only. Budget 0 означает весь исходный prompt.

**Не путать:** отсутствие архитектурного context cap не означает бесконечную генерацию без RAM/VRAM расходов. Initial tree preflight может отказать или разместить experts на CPU, если prompt слишком велик для доступного бюджета.

### 25.5. Training objective и custom FractalMomentum

**[CODE]** Trainer experiments/HEL_ELASTIC_FRACTAL_TRAIN_RFS2.py использует teacher-forced contiguous next-byte sequences. Один update предсказывает до prediction_steps=8 последовательных target bytes: после каждого предсказания gold byte добавляется в incremental context tree для следующего шага. Это увеличивает число target bytes на optimizer update по сравнению с one-target training.

Данные загружаются из HEL-FRACTAL-BYTE-DATA-v1:
- metadata.json фиксирует для каждого языка train/validation relative file, byte count и SHA-256;
- проверяются symlink/path traversal, размер и SHA каждого split stream;
- train/validation language sets должны совпадать;
- одинаковый SHA train и validation по языку запрещается;
- streams открываются через torch.from_file; в execution device попадают sampled batches, а не весь корпус.

Батчи выбираются случайными start positions с replacement. Это не sequential epoch traversal, не гарантия ровно одного посещения каждого byte и не один полный проход по корпусу на определённое число шагов.

Вместо Adam/AdamW используется собственный FractalMomentum:
- momentum default 0.85;
- weight decay default 0.0001 применяется к matrix parameters;
- global gradient clipping;
- non-finite gradient, velocity или parameter приводит к отказу update;
- per-parameter velocity tensors сохраняются только для незавершённого candidate.

Параметры оптимизатора не являются частью active experts после публикации. Это не optimizer-free training: momentum нужен для candidate, но после accepted branch его state не требуется и не сохраняется.

### 25.6. Base quality gate и growth policy

**[CODE]** Начальный universal expert должен пройти held-out baseline:

\[
L_{\mathrm{uniform}}=\ln(256)
\]

При default min_base_improvement_vs_uniform=0.01 каждый язык должен иметь validation loss:

\[
L_\lambda \le \ln(256)-0.01
\]

Проверка идёт отдельно по каждой language stream; один хороший язык не компенсирует провал другого. До прохождения gate generator не публикуется.

После базового expert growth выбирает язык с наибольшей текущей held-out loss. Новый candidate получает:
- language scope выбранного языка;
- width, растущий с числом уже принятых experts: initial_width × (1 + 0.125 × accepted_count), округлённый до кратности 8;
- rank = width // 4 (минимум 8);
- начальный residual mix_gain=0.10;
- LR default 0.7× base LR;
- обучение только на data stream своего языка; existing experts frozen/no-grad.

Candidate сравнивается с active model до добавления candidate. Для acceptance нужны:
- конечная validation loss;
- улучшение macro mean не менее min_growth_improvement=0.003;
- регрессия ни по одному языку не более max_language_regression=0.08.

Candidate оценивается после округления его весов в F16 → F32 runtime representation. Это существенный порядок: acceptance проверяет те значения, которые реально будут опубликованы в F16, а не более точный F32 checkpoint. Принятый expert становится immutable active branch; отвергнутый удаляется из ModuleList и routing catalogue, его метрики остаются в growth history.

Growth rounds — per-invocation budget, default 3. После resume можно запускать новые циклы; общего лимита параметров в коде нет. Два подряд failed growth proposals (default max_failed_growth=2) останавливают текущий invocation, но не запрещают последующий resume.

### 25.7. Precision, RFS2 layout и resume

**[CODE]** Storage policy разделяет deployed active branches и in-progress candidates:

| Объект | Хранение | Runtime/обучение |
|---|---|---|
| Accepted expert weights | F16 RFS2 tensors | F32 |
| Candidate weights | F32 RFS2 tensors | F32 |
| Candidate SGD momentum | F32 RFS2 tensors | F32 |
| Model architecture/catalogue | JSON metadata tensors внутри RFS2 revision | Проверяется loader |
| latest.rfs2 / best.rfs2 | Маленькие RFS2 pointer archives с target SHA/revision | Разрешение immutable manifest |

Каждый expert artifact — отдельный immutable .rfs2. Каждая model revision содержит architecture/branch catalogue, typed FamilyGraph, training stage/cursor, global step, bytes_seen, dataset metadata and split hashes, validation/growth history, parent revision and Python/PyTorch RNG state. latest.rfs2 и best.rfs2 не хранят веса — это проверяемые указатели на immutable revision archive.

Interrupted candidate сохраняется F32 вместе с его momentum и RNG, чтобы resume не квантизировал промежуточные updates. Accepted branch сохраняется F16. Если candidate отвергнут, его статус/артефакт убираются из текущего executable catalogue, а старые immutable revisions сами по себе не перезаписываются.

### 25.8. CPU/GPU/RAM placement

**[CODE + DOC]** Resource planner:
- device=auto выбирает CUDA, если доступно не менее 768 MiB свободной VRAM; иначе CPU;
- batch_size=0 на CUDA выбирает консервативное значение от свободной VRAM, clamp 1…8; на CPU — 2…8 в зависимости от thread count;
- cpu_threads=0 означает все logical cores, видимые Python;
- candidate может идти на CUDA, если estimated weights/activations плюс 768 MiB reserve помещаются; multiplier оценки candidate parameters — 128×;
- при CPU fallback candidate проходит RAM preflight: parameter_count × 4 × 128 bytes, ограничение 65% доступной RAM;
- уже принятые specialists обычно держатся на host RAM во время обучения нового candidate; candidate занимает accelerator;
- при inference подгружаются universal + specialists запрошенного языка; router branches других языков не загружаются;
- если weights + prompt tree не помещаются с reserve, expert остаётся на CPU;
- если estimated host working set для experts/context слишком велик, inference завершается MemoryError.

Это conservative heuristic, а не measured peak/RSS/VRAM profile. Множитель 128× — оценка рабочего набора для CPU candidate training, не фактический расход, доказанный benchmark. В ветке нет GTX1650 peak VRAM report.

### 25.9. Проверяемый dataset revision transition

**[CODE]** Обычный resume требует те же dataset metadata SHA и per-language train/validation stream hashes. Опциональный --allow-dataset-revision принимается только если candidate stage = idle. Изменение корпуса во время незавершённого base/growth candidate запрещено — нужно сначала продолжить его с исходными данными.

При разрешённом переходе в growth history записываются старый/новый metadata SHA, split hashes, language sets и global_step. Веса уже опубликованных experts остаются immutable; validation best score сбрасывается до infinity, поскольку loss на разных dataset revisions несопоставима. Исторический best.rfs2 pointer не удаляется автоматически; новый corpus campaign должен заработать новый best результат отдельно.

### 25.10. Graph-grounded generation и DG05 retrieval

**[CODE]** HELElasticGenerationExecutor добавлен в hel/generation.py, при этом прежний HELGenerationExecutor остаётся привязан к Fractal 0.2.

Elastic generation:
1. загружает только universal + matching language experts;
2. при необходимости открывает отдельный DG05 RFS2 semantic graph;
3. извлекает sentence evidence по prompt через graph query;
4. добавляет найденные evidence fragments к prompt;
5. строит initial per-expert recursive context state;
6. авторегрессионно предсказывает raw byte, применяя UTF-8 allowed mask;
7. добавляет каждый сгенерированный byte во все выбранные expert stream states.

Sampler валидирует UTF-8 leading/continuation bytes и специальные диапазоны для E0/ED/F0/F4. Если max_new_bytes заканчивается посередине multibyte scalar, incomplete trailing scalar отбрасывается; возвращаемый text декодируется strict UTF-8. Лимит max_new_bytes всё же фиксирует максимум вывода; в модели не описан обучаемый EOS stopping token.

**Ограничение multilingual retrieval wrapper:** prompt wrapper в текущем коде использует русские строки «Контекст памяти HEL», «Запрос», «Ответ» независимо от language. Поэтому наличие specialist branches для en/zh не означает, что retrieval-instruction wrapper языково локализован. Без graph store модель может генерировать и без retrieval.

### 25.11. История 144 коммитов: ключевые изменения

| Этап | Что появилось или было исправлено |
|---|---|
| Начало | Placeholder → независимые recursive Fractal experts, trainer и RFS2 revision lifecycle |
| Low-rank compute | Четыре ordered relation terms + shared two-factor low-rank operator |
| Generation state | Incremental binary frontier, O(log N) append для generation и batched teacher forcing |
| Training | До 8 contiguous target bytes/update, custom momentum, finite-gradient checks, RNG/cursor resume |
| Quality gates | Base проходит uniform-byte baseline для каждого языка; growth проходит macro improvement и per-language regression gates |
| Language experts | Weakest-language proposal, universal + matching specialists, deterministic typed FamilyGraph routing |
| Resource placement | Candidate device preflight, CPU/GPU split, offload accepted experts, per-request language loading |
| RFS2 precision | Candidate F32 + F32 momentum, accepted F16, acceptance на deployed precision |
| History | Explicit model-owned compactor, retention latest/best/recent revisions, safe preservation unknown/unrecognized archives |
| Dataset transition | Verified new corpus only at idle boundary; reset incomparable best score, retain historical pointer |
| Final fixes | CUDA→CPU context move synchronization; candidate removal corrected for nn.ModuleList via actual del |

Важные отдельные коммиты:
- [d4f72d1d](https://github.com/YearOR365/RFS2_Prototype/commit/d4f72d1d2609) — Elastic Fractal model and RFS2 lifecycle;
- [9e757bff](https://github.com/YearOR365/RFS2_Prototype/commit/9e757bffb361) — resource-aware trainer and validation-gated growth;
- [4f3e5a9c](https://github.com/YearOR365/RFS2_Prototype/commit/4f3e5a9ce5c4) — shared four-relation low-rank operator;
- [b30b9c41](https://github.com/YearOR365/RFS2_Prototype/commit/b30b9c415e47) — final candidate validation at published F16 precision;
- [df8fe452](https://github.com/YearOR365/RFS2_Prototype/commit/df8fe45205c0) — language-scoped routing;
- [01847c42](https://github.com/YearOR365/RFS2_Prototype/commit/01847c421ec3) — explicit RFS2 model-history compactor;
- [98096e82](https://github.com/YearOR365/RFS2_Prototype/commit/98096e82ce70) — verified corpus revision transition at idle boundary;
- [6ecb9e60](https://github.com/YearOR365/RFS2_Prototype/commit/6ecb9e603b0d) — CUDA-to-CPU expert context synchronization fix;
- [7a6e09fb](https://github.com/YearOR365/RFS2_Prototype/commit/7a6e09fbb1edf6979eb11e6e0732385379e3d164310d0e9e9f1bd14e1fedb02f) — candidate discard correction for PyTorch ModuleList.

### 25.12. Проверки, ограничения и claims not verified

**[NOT VERIFIED / EXPERIMENT]**
- GitHub Actions API вернул 0 workflow runs для этой branch ref.
- В найденной architecture note прямо записано: training, inference, benchmark и test suite не запускались при подготовке ветки.
- Нет подтверждённых целевых GTX1650 measurements: throughput, host RAM peak, VRAM peak, context-length curve.
- Нет измеренного качества сгенерированного текста RU/EN/ZH; нет доказательства GPT-level/general-assistant quality.
- Нет сохранённого accepted training report / trained best.rfs2 от реального corpus run в этой ветке, подтверждающего, что первый expert прошёл uniform gate или что языковые specialists были приняты.
- Отсутствие dedicated Elastic workflow/tests means code presence and static source review are not runtime acceptance.

**Измерительный предел validation:** по default evaluator использует 12 sampled batches на каждом из трёх выбранных context lengths и языке; prediction_steps=8, batch size 4. Это детерминированная по RNG seed выборка, но не полный exact evaluation по всем bytes validation split. Выбор лучшей revision и growth acceptance поэтому зависят от ограниченного validation sample; полно-корпусный независимый evaluation остаётся отдельной необходимой проверкой.

**Не следует утверждать:**
- что Elastic Fractal — обновлённая Fractal 0.2 или HEL Fractal Instruct;
- что язык выбирается learned semantic router — routing здесь deterministic по language_scope;
- что experts гарантированно улучшают все языки: acceptance допускает регрессию до 0.08 per language;
- что модель не имеет лимита исполнения: architecture не задаёт фиксированный context cap, но memory/VRAM budgets всё равно ограничивают run;
- что RFS2 history удаляется автоматически: pruning opt-in and explicit only;
- что byte model уже является готовым general-purpose assistant или что качество/скорость доказаны на целевой машине.

### 25.13. Проверенные источники

- [Ветка HEL Elastic Fractal RFS2-native](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-elastic-fractal-rfs2-native-2026-12-28)
- [Compare: 144 commits поверх Dynamic RFS2-native Integration](https://github.com/YearOR365/RFS2_Prototype/compare/50d29f1205bf5fe7f875b5789dbbadad3bde4a09bd1096004ffa6670e00f0a25...7a6e09fbb1edf6979eb11e6e0732385379e3d164310d0e9e9f1bd14e1fedb02f)
- [HEL Elastic Fractal architecture note](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-elastic-fractal-rfs2-native-2026-12-28/docs/architecture/HEL_ELASTIC_FRACTAL_RFS2_RU.md)
- [Elastic model, experts, stream states and RFS2 storage](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-elastic-fractal-rfs2-native-2026-12-28/hel/elastic_fractal.py)
- [RFS2 Elastic trainer and growth gates](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-elastic-fractal-rfs2-native-2026-12-28/experiments/HEL_ELASTIC_FRACTAL_TRAIN_RFS2.py)
- [Elastic generation and optional DG05 retrieval](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-elastic-fractal-rfs2-native-2026-12-28/hel/generation.py)
- [GTX1650 profile](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-elastic-fractal-rfs2-native-2026-12-28/experiments/HEL_ELASTIC_FRACTAL_GTX1650.json)
- [Explicit RFS2 history compactor](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-elastic-fractal-rfs2-native-2026-12-28/experiments/HEL_ELASTIC_FRACTAL_COMPACT_RFS2.py)
- [Windows Elastic Fractal pipeline](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-elastic-fractal-rfs2-native-2026-12-28/HEL_ELASTIC_FRACTAL_PIPELINE.bat)

## 26. Ветка 25 — HEL Fractal Evaluation: независимый multi-scale test, ablations и byte diagnostics

**Ветка:** [feature/hel-fractal-evaluation-2026-12-27](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-evaluation-2026-12-27)  
**Вершина:** [68175f159c0ddb655f88ac9201c53aaf215bb584bc1e850df6e8383d590827e4](https://github.com/YearOR365/RFS2_Prototype/commit/68175f159c0ddb655f88ac9201c53aaf215bb584bc1e850df6e8383d590827e4)  
**База feature delta:** HEL Fractal Learning Engine 0.1 prototype, commit bc811c7204563936c0adabe86401a25e4cb34cf91c67dfa665f59c55b428fe37.  
**История самой evaluation-добавки:** 8 commits, 4 изменённых файла. В сравнении с более ранним общим merge-base 6263ab72 ветка выглядит как 548 commits ahead / 25 behind main; это cumulative history нескольких подсистем, не восемь evaluation-коммитов и не восемь сотен новых строк оценщика.  
**Статус:** независимый evaluator и diagnostic tools присутствуют в коде; для branch ref Actions runs = 0. Сохранённого независимого evaluation report или подтверждённого тестового корпуса в ветке нет.

### 26.1. Реальная граница этой ветки

**[GIT]** Собственный дифф от HEL Fractal prototype tip состоит из восьми последовательных коммитов:

1. Добавлен независимый checkpoint evaluator.
2. Добавлен протокол оценки.
3. Оценщик очищен/упрощён.
4. Генератор получил UTF-8 prompt-file и raw byte capture.
5. Добавлены validation byte-distribution diagnostics.
6. Диагностика исправлена для использования того же window sampler, что trainer.
7. Добавлена prompt-context/logit sensitivity диагностика.
8. Вывод генерации и сохранение UTF-8 текста исправлены для Windows console.

В этих восьми commits **не менялись** HELFractalModel, FractalComposer, FractalGraphFlow trainer, byte dataset builder или GTX1650 model profile. Эти файлы присутствуют в branch snapshot как унаследованная часть Fractal 0.1, но evaluation feature их не перепроектирует.

### 26.2. Independent checkpoint evaluator

**[CODE]** Новый experiments/HEL_FRACTAL_01_EVALUATE.py загружает уже созданный RFS2 checkpoint через load_fractal_rfs2() и не создаёт optimizer, не продолжает обучение и не записывает checkpoint обратно.

Пользователь предоставляет отдельное дерево test_raw с тремя обязательными языковыми каталогами: ru, en, zh. В каждом каталоге читаются .txt файлы:
- запрещаются symlink для language directory и отдельных документов;
- содержимое читается как UTF-8-SIG;
- CRLF/CR нормализуются в LF, края документа strip() очищаются;
- документы короче context_bytes + 1 игнорируются;
- каждый включённый документ получает relative path, нормализованный byte count и SHA-256 в test_sources manifest.

Default context Fractal 0.1 — 128 bytes, поэтому минимальный размер документа для evaluator — 129 UTF-8 bytes.

Для каждого языка evaluator строит множество всех возможных contiguous starts внутри каждого отдельного документа. Затем с fixed seed выбирает до 1024 уникальных starts без replacement. Окно имеет context_bytes + 1 байт; оно не пересекает границы двух документов. Длинные документы имеют больше возможных start positions и, соответственно, больший вес при uniform sampling по всем valid starts.

**Граница независимости:** evaluator сам не сверяет SHA test documents с train/validation source manifest и не доказывает отсутствие повторов между корпусами. Независимость является обязательным условием протокола и ответственностью подготовки test_raw. Скрипт сохраняет hashes, чтобы проверку можно было провести отдельно, но автоматический cross-split duplicate gate в нём отсутствует. Hash в test manifest относится к нормализованному UTF-8 содержимому после newline conversion и strip(), а не к исходному физическому файлу побайтно.

### 26.3. Multi-scale evaluation: какие именно величины считаются

**[CODE]** Для каждого sampled window evaluator один раз кодирует bytes контекста и затем последовательно проходит все recursive context scales. Для Fractal 0.1 с context_bytes=128 это spans:

1, 2, 4, 8, 16, 32, 64 и 128 bytes.

На каждом уровне оцениваются:
- cross-entropy в nat на target byte;
- byte perplexity = exp(loss);
- top-1 byte accuracy;
- число учтённых target bytes.

Для каждой шкалы targets берутся как batch[:, span::span]; encoded nodes соответствующего уровня оцениваются теми же 256 recursively derived byte prototypes. После оценки очередного масштаба nodes объединяются с соответствующим context-node residual для следующего масштаба.

Отчёт также считает multi_scale_mean_loss и multi_scale_mean_top1_accuracy как простое среднее восьми scale-level averages. Каждый масштаб получает одинаковый вес в macro mean, даже если на нём существенно меньше target bytes.

**Критически важная интерпретация:** multi_scale_mean_loss и его exp нельзя выдавать за обычную next-byte perplexity стандартной causal language model. Span 1 и span 128 используют разные уровни рекурсивного контекста и разное число target positions. Протокол прямо требует сравнивать каждый scale отдельно и использовать aggregate как показатель исходной multi-scale objective.

Это оценка teacher-forced continuation, а не свободного текста: для каждого окна модель видит context и получает правильные byte targets на всех узлах соответствующего дерева.

### 26.4. Архитектурные диагностики и inference-time ablation

**[CODE]** architecture_diagnostics() измеряет:
- norm общей composer.base_rule;
- norm каждого level residual;
- residual/base norm ratio;
- cosine similarity между базовым и эффективным оператором base + residual;
- norm каждого bit-node residual;
- norm каждого context-node residual.

Документ кода отдельно предупреждает, что эти нормы/cosines не оценивают formal fractal dimension и сами по себе не доказывают функциональную важность residual.

Флаг --ablate создаёт четыре временных inference-only варианта:
- no_scale_residuals;
- no_bit_node_residuals;
- no_context_node_residuals;
- no_all_residuals.

Для каждого варианта evaluator загружает исходный state_dict, обнуляет выбранную группу residual parameters и повторяет оценку на тех же test windows. Считается delta_loss_vs_baseline. После завершения ablations исходный state_dict восстанавливается. Изменения не коммитятся в RFS2 и не сопровождаются повторным обучением.

Положительный delta означает ухудшение после отключения группы на конкретном test corpus; отрицательный — что на этом sample отключение улучшило loss. Это counterfactual внутри конкретного checkpoint, а не доказательство, что повторное обучение без этой группы даст тот же результат.

### 26.5. Validation diagnostics — не независимый test

**[CODE]** Новый experiments/HEL_FRACTAL_01_DIAGNOSE.py использует существующие load_byte_streams() и sample_windows() из Fractal trainer. Он намеренно открывает только split=validation и проверяет dataset metadata SHA из checkpoint.

Для каждого языка на повторно сэмплированных validation windows и каждой scale собирает:
- cross-entropy, byte perplexity, top-1 accuracy;
- accuracy наиболее частого target byte как простой frequency baseline;
- разницу top1_minus_frequency_baseline;
- predictive entropy;
- среднюю top-1 probability;
- среднюю probability byte 0x20 SPACE;
- top-10 prediction/target histograms;
- небольшие teacher-forced примеры с фактическим next byte и top-12 вероятностями.

Это помогает обнаружить byte-distribution collapse, чрезмерную вероятность пробела, слабую точность на отдельных scales или чрезмерно уверенное распределение. Но это не новая validation выборка, не held-out test и не самостоятельная оценка качества генерации.

Sampler этого diagnostic повторяет trainer window API и выбирает windows случайно с replacement. Поэтому одни и те же позиции могут повториться; зафиксированный seed даёт воспроизводимую последовательность выборки, но не гарантирует 1024 уникальных окна.

### 26.6. Prompt context sensitivity

**[CODE]** DIAGNOSE принимает optional --prompt-dir с файлами ru.txt, en.txt и zh.txt. Каждый prompt кодируется UTF-8, ограничивается последними context_bytes и, если короче, дополняется слева ASCII spaces до фиксированной длины.

Для каждого prompt скрипт сохраняет:
- prompt byte count и SHA-256;
- последний 32-byte context tail в hex;
- min/max/std logits;
- argmax byte;
- top-20 probabilities;
- полный logits vector внутри временной структуры.

Затем сравниваются prompt pairs: одинаков ли SHA prompt, max/mean absolute logits difference, cosine similarity и exact identity logits.

Эта функция отвечает на узкий вопрос: меняется ли следующий-byte logit vector при изменении последних context bytes конкретных prompt examples. Она не доказывает semantic understanding или устойчивость к paraphrase, поскольку сравнение основано на нескольких вручную подготовленных prompts и одном fixed-length context tail. Если разные prompts имеют одинаковые последние 128 bytes, модель закономерно выдаст одинаковые logits.

В JSON report полный internal logits vector исключается; остаётся summary с top-k и pairwise metrics.

### 26.7. Generation I/O fixes

**[CODE]** experiments/HEL_FRACTAL_01_GENERATE.py теперь принимает mutually exclusive --prompt или --prompt-file. Prompt file читается UTF-8-SIG, symlink/нефайл отклоняются. Добавлены:
- --save-bytes для точного raw generated continuation;
- --save-text для UTF-8 text file;
- JSON-escaped console output через ensure_ascii=True для Windows terminals с несовместимой code page.

Скрипт сохраняет исходные generated bytes, отдельно проверяет UTF-8 validity и отмечает incomplete final sequence. Для decoded display/save использует errors=replace. Это безопаснее для Windows console и сохраняет возможность inspect raw bytes, но не превращает Fractal 0.1 sampler в UTF-8-constrained generator: неверные byte sequences по-прежнему возможны, а неполный последний multibyte scalar отмечается в status.

### 26.8. История 8 коммитов

| Коммит | Изменение |
|---|---|
| [027515cc](https://github.com/YearOR365/RFS2_Prototype/commit/027515ccce3c07540ac6b734c0238000bfb3b049c8c8616d8c3590c3326b7fb6) | Независимая multi-scale evaluation уже обученного Fractal checkpoint по отдельным UTF-8 documents |
| [d8e50709](https://github.com/YearOR365/RFS2_Prototype/commit/d8e50709e664795cdd670ccc7d5edf3e101ef5e9a866247c91dc5db5cdf71866) | Подробный Windows/PowerShell evaluation protocol и независимый test_raw layout |
| [6be577e6](https://github.com/YearOR365/RFS2_Prototype/commit/6be577e61cf8a103dc3aba740e2ff03bc3e560c406bbc4b65bab27a303236530) | Cleanup evaluator script |
| [d84db18e](https://github.com/YearOR365/RFS2_Prototype/commit/d84db18e78dc2f28151c48c46494667745ec69d81b53f2e230100688ced1646a) | UTF-8 prompt-file input, raw byte capture и сохранение текста generation |
| [39848b0a](https://github.com/YearOR365/RFS2_Prototype/commit/39848b0a904d24fcab832d95e28b231b6603c2182cce7e0772b6238a8d128bf4) | Validation byte distribution, predictive entropy, frequency baseline и histograms |
| [f8022514](https://github.com/YearOR365/RFS2_Prototype/commit/f80225146e7c1de53378c1711e2283397aff7507e6fba5f5253244045c457c38) | Validation diagnostic переведён на trainer sampler, чтобы соответствовать его window semantics |
| [09d962f4](https://github.com/YearOR365/RFS2_Prototype/commit/09d962f409330c60de5abc9ae36639355be5d44dfbcb8d40cb45501503a25953) | Prompt-context logit signatures и попарное сравнение чувствительности |
| [68175f15](https://github.com/YearOR365/RFS2_Prototype/commit/68175f159c0ddb655f88ac9201c53aaf215bb584bc1e850df6e8383d590827e4) | Windows console output исправлен через JSON escaping; добавлено явное UTF-8 text saving |

### 26.9. Проверки и фактическое состояние

**[NOT VERIFIED / EXPERIMENT]**
- GitHub Actions API вернул 0 workflow runs для branch ref.
- Ветвь не добавляет dedicated automated test suite для evaluator/diagnostics.
- В tree branch нет independent test corpus, отчёта HEL-FRACTAL-EVALUATION-v1 или подтверждённого output от целевого GTX1650 запуска.
- Evaluation protocol — инструкция по самостоятельной подготовке корпуса и запуску; сам по себе он не означает, что test выполнен.
- Ни evaluation script, ни diagnostic не проверяют качество естественного диалога, рассуждения, factual knowledge или semantic memory.
- В этой ветке нет сохранённого benchmark, доказывающего GPU performance или улучшение качества после ablation.

**Практические ограничения:**
1. Независимость test data задаётся процедурой пользователя, а не автоматически проверяется against train/validation provenance.
2. Sampling test windows без replacement уникален по start positions, но не даёт равного веса каждому документу; длинные документы предоставляют больше возможных окон.
3. Многомасштабное среднее нельзя подменять одной conventional next-byte perplexity.
4. Validation diagnostics переиспользуют существующий validation split и sampler с replacement; это не независимый test.
5. Ablation выполняется без retraining и не доказывает причинную полезность residual groups в альтернативно обученной модели.
6. Generator может выдавать invalid/incomplete UTF-8; raw bytes сохраняются, а decoded text использует replacement.

### 26.10. Что именно добавлено и что не менялось

**Добавлено:** независимый multi-scale evaluator для RFS2 checkpoint; source manifest/hash по test documents; per-span cross-entropy/PPL/top-1; architecture residual diagnostics; четыре inference-time ablations; validation distribution/predictive entropy/space diagnostics; prompt-to-logit comparisons; UTF-8 prompt file/raw capture/text output для генератора; Windows-safe console output.

**Не изменено этими восемью commits:** HELFractalModel architecture, FractalComposer math, FractalGraphFlow training algorithm, byte tokenizer/data format, RFS2 parameter tensors/checkpoint schema и base GTX1650 training config.

### 26.11. Проверенные источники

- [Ветка HEL Fractal Evaluation](https://github.com/YearOR365/RFS2_Prototype/tree/feature/hel-fractal-evaluation-2026-12-27)
- [Compare: 8 commits поверх Fractal prototype tip](https://github.com/YearOR365/RFS2_Prototype/compare/bc811c7204563936c0adabe86401a25e4cb34cf91c67dfa665f59c55b428fe37...68175f159c0ddb655f88ac9201c53aaf215bb584bc1e850df6e8383d590827e4)
- [Independent evaluation protocol](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-evaluation-2026-12-27/docs/experiments/HEL_FRACTAL_01_EVALUATION_PROTOCOL_RU.md)
- [Independent Fractal checkpoint evaluator](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-evaluation-2026-12-27/experiments/HEL_FRACTAL_01_EVALUATE.py)
- [Validation byte-distribution and prompt diagnostic](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-evaluation-2026-12-27/experiments/HEL_FRACTAL_01_DIAGNOSE.py)
- [UTF-8 prompt and byte/text generation I/O](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-evaluation-2026-12-27/experiments/HEL_FRACTAL_01_GENERATE.py)
- [Fractal 0.1 architecture and training contract](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-evaluation-2026-12-27/docs/architecture/HEL_FRACTAL_LEARNING_ENGINE_RU.md)

## 27. Ветка 26 — Local RFS2_AI recursive_family.py snapshot: архивная копия W16.1 RFSRF

**Ветка:** [analysis/local-rfs2-ai-snapshot-2026-12-26](https://github.com/YearOR365/RFS2_Prototype/tree/analysis/local-rfs2-ai-snapshot-2026-12-26)  
**Вершина:** [a9b36560163db1c784951d2ac48ae32e8b912ec95b4b43deca5f82b25ea36046](https://github.com/YearOR365/RFS2_Prototype/commit/a9b36560163db1c784951d2ac48ae32e8b912ec95b4b43deca5f82b25ea36046)  
**Родитель:** 6263ab725232fd4a327f516ec22ac682fd918a965954762b76bd787c4d6eee7e.  
**История самой ветки:** один commit, один добавленный файл, 1 469 строк.  
**Статус:** source snapshot; не новая реализация RFS2 и не изменение активного runtime. В snapshot обнаружена более старая версия Reader без текущей синхронизации доступа.

### 27.1. Что ветка фактически добавила

**[GIT]** Единственный commit с сообщением «Add local RFS2_AI recursive family source snapshot» добавляет путь:

    local_snapshot/RFS2_AI/rfs2/recursive_family.py

Размер на branch tip: 1 469 строк / 65 284 bytes; blob SHA-256 Git object: e8451475d80a8aa52e7dbc7dff4bf97d24b6e5f98180cde57b5c132619061e10.

Ни один активный файл rfs2/ в этом commit не меняется. Файл лежит именно в local_snapshot/, поэтому его назначение — сохранить копию исходника из локального проекта RFS2_AI внутри репозитория, а не заменить исполняемый rfs2/recursive_family.py.

### 27.2. Какой механизм сохраняет snapshot

**[CODE — ARCHIVAL SOURCE]** Снимок содержит W16.1 RFS Recursive Family Graph (RFSRF1), отдельный контейнер для двух версий tensor family. Его операции:

- split — рекурсивно разбить многомерную область по самой длинной оси до достижения leaf budget;
- leaf — сохранить ограниченный raw или DEFLATE tile с обратимым transform;
- xor — восстановить target tile как base XOR delta;
- ref — сослаться на уже сохранённый идентичный leaf.

Физический формат:
- magic RFSRF1\\r\\n, отдельный header с длиной manifest;
- JSON manifest с graph nodes, tensor descriptors, версиями и build stats;
- payload из leaf blocks;
- 32-byte SHA-256 footer всего архива.

Это отдельный формат RFS Recursive Family. Он **не является** RFS2 .rfs2 archive и не является старым .rfsrec; snapshot docstring прямо указывает, что RFSRF independent от существующего RFS2 container и .rfsrec.

### 27.3. Построение двухверсийного архива

**[CODE — ARCHIVAL SOURCE]** RFSRecursiveFamilyWriter по умолчанию создаёт две версии: base и target; labels должны быть разными и ограничены ASCII letters/digits/._-, максимум 80 символов.

Builder может принимать:
- пары NumPy arrays через add_tensor_pair();
- пары Safetensors tensors через add_safetensors_pair() и build_recursive_family_from_safetensors().

В обоих вариантах base/target должны совпадать по tensor names, dtype и shape. Schema changes не допускаются в этой версии. Safetensors path использует safe_open(..., framework="pt", device="cpu") и region/slice reads, то есть не обязан материализовать весь checkpoint целиком.

Рекурсивное разбиение:
- default leaf size 1 MiB;
- max graph depth 128;
- max tensor rank 16;
- longest-axis split с midpoint floor;
- per-leaf raw size ограничен leaf budget.

На каждом terminal region writer строит base bytes, target bytes и bytewise XOR delta. Он сравнивает encoded delta с encoded full target; XOR выбирается только когда delta_encoded_size + 96-byte node overhead меньше full_target_encoded_size. Иначе хранится отдельный full target leaf.

Следовательно, XOR здесь — lossless storage representation для двух конкретных версий, а не learned transformation и не универсальный compression guarantee. Если target значительно отличается от base или delta хуже сжимается, writer выбирает full target.

### 27.4. Lossless leaf transforms и heuristic search

**[CODE]** Leaf search поддерживает sampled и exhaustive:
- default — sampled;
- default sample — 64 KiB, minimum 4 KiB;
- default DEFLATE level 6;
- для небольших leaves или scalar shape используется _best_leaf() напрямую;
- для больших 1D/2D/прочих tiles sample shape сохраняет 2D row geometry или использует flat sample;
- на sample оцениваются reversible transforms, выбираются 2 лучших, к ним всегда добавляется identity;
- shortlisted transforms прогоняются уже на полном tile, и сохраняется лучший encoded result.

Sampled search — эвристика, а не exhaustive global minimum. Но это не lossy compression: после encoding вызывается _decode_encoded_leaf(), который проверяет точное равенство исходным bytes, raw size, SHA-256 и CRC32. Для каждого нового leaf существует внутренняя encode/decode exactness check.

Dedup key — (dtype, shape, raw_sha256). Идентичный leaf с такой же schema превращается в ref node вместо повторной записи payload. Это exact object reuse, а не semantic similarity.

### 27.5. Atomic archive finalization и build report

**[CODE]** Payload сначала пишется во временный .payload.tmp. На finalize:
1. Вычисляется manifest и проверяется MAX_MANIFEST_BYTES = 128 MiB.
2. Payload spool расширяется in-place, bytes сдвигаются назад блоками по 4 MiB, чтобы освободить место для header/manifest/footer без второго полного payload copy.
3. Записываются header и manifest.
4. Считается SHA-256 всего содержимого кроме footer.
5. Digest записывается в 32-byte footer, вызываются flush и fsync.
6. Временный файл закрывается и публикуется через os.replace().

Writer отказывается перезаписывать существующий archive без explicit overwrite=True. Build report включает bytes, archive SHA-256, число tensor/leaf/split/XOR/ref nodes, standalone recursive payload estimate и family payload savings.

Эти family_payload_savings_percent сравнивают фактически записанный общесемейный payload со standalone recursive payload estimate из этого же build. Это не сравнение с исходными Safetensors files и не универсальное обещание такого же процента для другой пары checkpoints.

### 27.6. Random-access Reader и streaming linear runtime

**[CODE — ARCHIVAL SOURCE]** Reader:
- по умолчанию проверяет SHA-256 footer при open;
- валидирует manifest format/version, точный размер файла, version graph и node DAG;
- проверяет dtype/shape/offsets/raw sizes/hash metadata для leaf, split, xor и ref nodes;
- имеет default decoded-leaf LRU 64 MiB;
- поддерживает read_region_bytes(version,name,region) с region slices step=1;
- рекурсивно посещает только intersecting split children, декодирует leaf, применяет XOR dependencies и пересобирает requested region;
- read_tensor() проверяет logical tensor SHA-256 после полной реконструкции;
- iter_tensor_blocks() выдаёт row blocks/1D blocks и проверяет итоговую длину и полный tensor SHA-256.

RFSRecursiveFamilyRuntime использует persistent Reader для нескольких linear operations. stream_linear() передаёт iter_tensor_blocks() в rfs2.runtime.stream_linear_from_chunks, чтобы выполнять projection над потоковыми weight chunks. Bias в этом коде собирается в bytearray полностью, поэтому streaming weight path не означает, что все operands/outputs гарантированно bounded-memory.

### 27.7. Snapshot не равен текущему active Reader

**[CODE REVIEW — MATERIAL DIFFERENCE]** Сравнение local_snapshot/RFS2_AI/rfs2/recursive_family.py с rfs2/recursive_family.py на том же branch tip показывает, что файлы не идентичны:

| | Local snapshot | Active module |
|---|---:|---:|
| Строки | 1 470 с завершающим newline | 1 456 |
| Blob SHA | e8451475d80a8aa52e7dbc7dff4bf97d24b6e5f98180cde57b5c132619061e10 | 7648da1f915658139a47a35eba234dfcd1307f1325707842dd6c2cec92a808e9 |

Существенное отличие: snapshot не содержит threading import, _io_lock = threading.RLock() в Reader и critical sections вокруг:
- footer verification;
- read_region_bytes() (seek, leaf reads и shared LRU updates);
- close().

Live rfs2/recursive_family.py добавляет RLock, защищающий один seekable file handle и shared cache от конкурентных операций. Остальной source diff в основном совпадает; отдельно поменялся только комментарий pragma: no cover у CLI entrypoint.

Поэтому local_snapshot/... нельзя использовать как более свежую или каноническую замену active module. Он архивирует вариант до этой concurrency hardening правки. Для runtime следует ориентироваться на активный rfs2/recursive_family.py и его текущую версию, а snapshot трактовать как historical source evidence.

### 27.8. Соседний W16.10-D-B01 on-disk RFSRF GPU probe — отдельное подтверждение

**[EXPERIMENT — DOCUMENTED USER PASS, NOT A TEST OF THIS SNAPSHOT COMMIT]** В дереве этой ветки есть документ W16_10_D_B01_ON_DISK_RFSRF_GPU_INTEGRATION_RU.md и probe w16_10_db01_on_disk_rfsrf_gpu_probe.py. Это соседний W16.10 runtime-hardening трек, не добавленный commit данной snapshot-ветки.

Документ сообщает user-run PASS:
- временный .rfsrf создан production RFSRecursiveFamilyWriter;
- production RFSRecursiveFamilyReader проверил footer/manifest;
- синтетическая fixture имела 2 tensors по 2 MiB, 4 Target XOR leaves, 0 Target FULL leaves;
- W16.7 применил 4 MiB XOR на четырёх 1 MiB CUDA tiles, CPU fallback 0;
- fault после второго Target commit вызвал W16.6 reverse rollback second → first;
- оба Base SHA-256 совпали, восстановлены два trust tokens, RESTORED_BASE;
- reader.verify_all() прошёл для base и target.

Запись содержит UTC 2026-12-18T04:42:15.626671+00:00, статус PASS_ON_DISK_RFSRF_GPU_TRANSACTION_INTEGRATION, exit code 0 и archive SHA-256 488ae92eeb50c9a50b84b05cf8b0c4cac4dfb467d9a0b4b804b41fce0d95b150.

**Границы PASS:** payloads были синтетическими, но использовались настоящие on-disk writer/reader/footer/manifest/payload decode и CUDA apply/rollback. В документе прямо сказано, что W16.9 chunk-hash overlay, concurrent inference visibility и full W16.10-D acceptance этим не закрыты. Этот user report не доказывает, что архивная копия в local_snapshot прошла проверку или совпадает с текущим live module.

### 27.9. Проверки самой ветки

**[GIT / NOT VERIFIED]**
- Единственное собственное изменение branch — добавление snapshot-файла.
- GitHub Actions API для branch ref вернул 0 workflow runs.
- Ветка не добавляет test/benchmark source к snapshot commit.
- Ближайший W16.10-D-B01 report — отдельная документированная user-run проверка, область которой уже и отличается от проверки snapshot file.
- Никакой performance comparison snapshot vs active module в ветке нет.

### 27.10. Что именно добавлено и что не изменено

**Добавлено:** одна archival копия RFSRecursiveFamily W16.1 source — recursive split/leaf/xor/ref graph, двухверсионное exact XOR storage, sampled/exhaustive reversible transforms, leaf dedup, SHA/CRC/footer integrity, region Reader, row-block iteration и streamed linear integration code.

**Не изменено:** активный rfs2/recursive_family.py, RFS2 .rfs2 archive format, RFS2 FamilyGraph, HEL Dynamic Growth, neural model weights/trainers или GPU runtime. Commit не подключает snapshot к импорту Python и не заставляет runtime использовать его.

**Не следует утверждать:** что этот commit сам добавил RFSRF algorithm; что .rfsrf является .rfs2; что sampled codec search глобально оптимален; что XOR всегда выгоднее full target; что local snapshot новее active Reader; что соседний W16.10 probe является CI тестом этой ветки.

### 27.11. Проверенные источники

- [Ветка Local RFS2_AI snapshot](https://github.com/YearOR365/RFS2_Prototype/tree/analysis/local-rfs2-ai-snapshot-2026-12-26)
- [Единственный commit snapshot](https://github.com/YearOR365/RFS2_Prototype/commit/a9b36560163db1c784951d2ac48ae32e8b912ec95b4b43deca5f82b25ea36046)
- [Added archival snapshot file](https://github.com/YearOR365/RFS2_Prototype/blob/analysis/local-rfs2-ai-snapshot-2026-12-26/local_snapshot/RFS2_AI/rfs2/recursive_family.py)
- [Active Recursive Family module on the same branch](https://github.com/YearOR365/RFS2_Prototype/blob/analysis/local-rfs2-ai-snapshot-2026-12-26/rfs2/recursive_family.py)
- [W16.10-D-B01 on-disk RFSRF integration report](https://github.com/YearOR365/RFS2_Prototype/blob/analysis/local-rfs2-ai-snapshot-2026-12-26/experiments/w16_10_runtime_hardening/W16_10_D_B01_ON_DISK_RFSRF_GPU_INTEGRATION_RU.md)
- [W16.10-D-B01 probe source](https://github.com/YearOR365/RFS2_Prototype/blob/analysis/local-rfs2-ai-snapshot-2026-12-26/experiments/w16_10_runtime_hardening/w16_10_db01_on_disk_rfsrf_gpu_probe.py)

## 28. Ветка 27 — Fractal Pattern Discovery, RFSRF2 Lossless Encoder и F4 Controlled-Loss CPU prototype

**Ветка:** [feature/fractal-pattern-discovery](https://github.com/YearOR365/RFS2_Prototype/tree/feature/fractal-pattern-discovery)  
**Вершина:** [c20b9a1531263829de6e125d0afaa0489197ae80fd0cdf744a11ebf49b036e66](https://github.com/YearOR365/RFS2_Prototype/commit/c20b9a1531263829de6e125d0afaa0489197ae80fd0cdf744a11ebf49b036e66)  
**Общая точка сравнения:** 93cb3dda9d266823bdc8ec6a6061b2c075d832f1687b8a4d02a378c974d29578.  
**Масштаб cumulative diff:** 262 commits ahead от merge-base; 14 изменённых файлов. Это длинная инженерная линия с несколькими этапами, а не 262 коммита одного алгоритма.  
**Статус:** F2 discovery, F3 RFSRF2 writer/reader и изолированный F4 CPU reference prototype присутствуют в исходниках. Для branch ref GitHub Actions runs не обнаружены; документы прямо ограничивают результат статическим review — runtime acceptance не заявлен.

### 28.1. Что объединяет эта ветка

**[CODE + DOC]** Линия последовательно добавляет три слоя к RFS2:

1. F2 Pattern Discovery — анализ повторяемости/сходства блоков весов и создание кандидатов, но не запись архива.
2. F3 Lossless Fractal Encoder — точное представление повторяющихся областей через DOMAIN_REF, transform и byte-exact residual в отдельном RFSRF2 snapshot.
3. F4 Controlled-Loss — отдельный числовой контракт приближённых весов и CPU reference operations, которые могут выполнять линейный оператор без восстановления полной target matrix.

Нельзя сводить это к «сжатой нейросети, которая уже быстрее работает». F2 — offline screening; F3 — lossless storage prototype; F4 — isolated CPU reference arithmetic. F4 physical archive integration, optimized kernels, GPU и global planner в этой ветке не завершены.

### 28.2. F2 Pattern Discovery — поиск кандидатов, а не encoder

**[CODE]** rfs2/fractal_discovery.py работает с FractalBlock: ID блока, NumPy array/view, object/version, имя tensor, logical region и group. Блоки подаются в явном порядке; source должен предшествовать target. Это делает предложенные зависимости топологически упорядоченными и исключает циклы на discovery этапе.

Поддерживаются два source transform:
- identity;
- transpose для двумерных блоков, в том числе квадратных матриц.

Exact path строит canonical contiguous bytes, SHA-256 по dtype/shape/bytes, после hash match делает прямое byte comparison. Digest один не считается достаточным доказательством идентичности.

Approximate shortlist:
- до 128 равномерно распределённых sample values;
- mean-centering и RMS normalization;
- 64 deterministic sign projections с фиксированным seed;
- 8 LSH bands по 8 bits;
- учитываются обе полярности fingerprint, чтобы shortlist находил в том числе отрицательную affine-корреляцию.

Hamming similarity здесь — только поисковый фильтр, не ошибка реконструкции и не quality guarantee. Ограничения блоков, buckets, candidate count, pair evaluations и raw bytes предотвращают неограниченный рост поиска; если лимит исчерпан, report помечает search_truncated. Отсутствие кандидата после truncated search не доказывает отсутствие самоподобия.

Для lossless shortlist оценивается bytewise XOR residual после transform. Baseline и residual payload оцениваются действующим W16 _best_leaf helper; в estimated cost входят source reference и transform/residual metadata.

Для controlled-loss F2 отдельно анализирует конечные floating-point blocks, подбирая scalar affine alpha/bias и пробуя FP16 либо symmetric INT8 residual. Это только screening estimate, не сериализуемый codec contract. При стандартном max_relative_l2 = None варианты получают UNREVIEWED_ERROR_BUDGET и остаются encoder-ineligible. Без отдельного error budget, утверждённого под конкретную модель/workload, approximate вариант не должен автоматически допускаться к кодированию.

Параметры F2 по умолчанию включают 32 768 blocks, 16 GiB total input, 24 candidates per target, 100 000 pair evaluations и 4 GiB pair raw bytes; hard caps ограничивают максимальные значения. Индексы и block list всё ещё in-memory, поэтому это bounded offline analysis, но не полностью out-of-core поиск.

**Чего F2 не делает:** не пишет RFSRF archive, не изменяет tensor, не выполняет operator, не выбирает глобально оптимальный граф. Group — описательная metadata и не ограничивает candidate pools. Low-rank/SVD, sparse fitting, group-wise quantization и blockwise affine в discovery-модуле не реализованы. Нет external-memory LSH index или полного Reader-to-discovery streaming adapter.

### 28.3. F3 RFSRF2 — exact DOMAIN_REF над RFSRF1

**[CODE]** rfs2/recursive_family.py сохраняет прежний RFSRF1 и добавляет RFSRF2 manifest/version dispatch. В графе остаются split/leaf/xor/ref, добавляется domain_ref:

- source_node — ранее созданный graph node;
- source_locator — логическая ссылка на object/version/tensor/region/block;
- transform — identity либо transpose_2d;
- residual_node — exact XOR residual либо null, когда преобразованный source побайтно равен target;
- source/target digests и dtype/shape связаны с node contract.

DOMAIN_REF — это lossless dependency. Само имя «fractal» не означает семантическую близость: source candidate должен проходить точный dtype/shape/order validation, а остаток обязан восстановить точные исходные bytes.

Writer принимает блоки NumPy tensors, создаёт shape-aware rectangular tiles, выполняет F2 discovery, затем повторно оценивает shortlisted candidates по фактическому leaf encoding и marginal JSON node cost. Он greedy и local: сравнивает текущий target с доступными более ранними источниками, но не решает global graph optimization и source-lifetime policy.

F3 ограничен:
- один immutable snapshot/version на archive;
- append versions, branching, cross-archive source refs и external anchors не реализованы;
- только identity и transpose_2d;
- exact bytewise XOR residual; controlled-loss сюда не входит;
- graph depth и dependency depth ограничены, число nodes ограничено;
- build отчёт точно сверяет header + manifest + payload + footer с физическим размером файла.

Для Safetensors checkpoint добавлен disk-backed mmap spool. Он позволяет последовательно читать tensor blocks без полной checkpoint-копии в Python heap, но требует временного диска примерно под все uncompressed tensor payloads. Сам direct Writer принимает NumPy arrays и удерживает ссылки/views до finalize; это не является fully streaming, если вызывающая сторона передаёт целые материализованные arrays.

### 28.4. F3 Reader — region access и working-set admission

**[CODE]** RFSRecursiveFamilyReader сохраняет dispatch RFSRF1/RFSRF2, проверяет manifest/header/footer, graph DAG, depth, reachability, exact source locators, shapes, dtype, hashes и residual dependencies.

Region API:
- читает только пересекающиеся regions внутри SPLIT graph;
- восстанавливает LEAF/REF/XOR/DOMAIN_REF, включая mapping координат transpose_2d;
- поддерживает read_region_bytes(), read_region(), read_tensor() и iter_tensor_blocks();
- stream tiles идут row-major C-contiguous и режут oversized rows по внутренней оси;
- read_tensor() намеренно материализует весь tensor; region read материализует requested region.

Decoded-LEAF LRU имеет default 64 MiB. max_output_bytes ограничивает requested output, а optional max_working_bytes использует estimate_region_working_bytes() для preflight явных LEAF/XOR/DOMAIN_REF/transpose/SPLIT buffers и configured cache reservation. Это estimate, а не process-wide RSS hard cap:
- Python object overhead, allocator fragmentation и native zlib/NumPy workspaces не включены;
- in-flight decode buffer может существовать одновременно с retained cache;
- max_working_bytes применяется к отдельному region/tile, а не суммируется по параллельным запросам;
- полный bias и Torch clone, caller inputs, final output, stream carry buffer и параллельные operations остаются вне Reader budget.

F3 integrated point — RFSRecursiveFamilyRuntime и W16.2 streaming path: weight chunks передаются в stream_linear_from_chunks без полного чтения weight tensor в обычном Python caller. Но bias собирается целиком в bytearray, а carry buffer может вместить целую строку плюс следующий tile. Это ограниченный streaming integration point, а не доказательство bounded total model RAM.

### 28.5. F4 Controlled-Loss — отдельный RFSRF3_APPROX_BLOCK contract

**[CODE]** rfs2/fractal_approx.py определяет отдельную изолированную schema RFSRF3_APPROX_BLOCK, version 1. Она не добавлена в physical RFSRF2 Reader/Writer. Numeric payloads передаются decoder/operator как arrays, разрешённые будущим graph reader.

Контракт фиксирует:
- dtype F16/BF16/F32/F64;
- accumulator F32 для F16/BF16/F32 и F64 для F64;
- round-to-nearest-even;
- non-finite reject;
- error metric RELATIVE_FROBENIUS_L2_V1;
- descriptor source hash, target hash, transform, affine parameters, residual profile, payload keys и post-rounding quality report.

Математический вид:

\[
W \approx \alpha T(D) + b\mathbf{1}^{T} + R
\]

где R выбирается одним из профилей:

- AFFINE_ONLY — residual отсутствует;
- LOW_RANK — residual U Vᵀ, operator вычисляет U(VᵀX);
- SPARSE — residual COO rows/cols/values;
- QUANTIZED_DENSE — signed symmetric INT8 residual с zero point 0 и tensor/group scales.

Для bias отдельно различаются scalar-per-block и output-channel варианты. Последний в матричном operator даёт b(1ᵀX), а не обычный post-matmul layer bias.

### 28.6. F4 fitters и численный quality gate

**[CODE]** Реализованы отдельные CPU candidate fitters:

- LOW_RANK: caller задаёт rank; affine residual приближается truncated SVD. Факторы хранятся F32 (либо F64 для F64 weights). Автоматического rank search нет.
- AFFINE_ONLY: fit affine coefficients; candidate допустим только после post-rounding reconstruction check.
- SPARSE: сохраняется до caller-supplied max_nnz крупнейших по абсолютной величине residual entries; deterministic tie order, COO indices I32/I64.
- QUANTIZED_DENSE: signed INT8, symmetric scale, zero-point 0; scale может быть per tensor либо group-wise по axis 0/1.

Каждый fitter перед возвратом вызывает reference decoder на полном candidate block, применяет storage/output rounding и пересчитывает relative Frobenius L2, max abs, RMSE и cosine similarity. Candidate получает APPROVED только если измеренная после округления relative L2 не превышает переданный error_budget. Это проверка конкретной матрицы весов, не network-level validation и не доказательство сохранения качества генерации.

Default memory limits в этих isolated APIs: max_input_bytes 128 MiB, max_output_bytes 64 MiB, max_payload_bytes 128 MiB. Для больших matrices требуются tile/block orchestration и отдельный memory/compute planner.

### 28.7. F4 CPU reference operators и cost selector

**[CODE]** apply_approximate_linear() реализует CPU reference execution для affine base + residual profiles. Есть и apply_approximate_linear_group(): он может один раз посчитать source@X и переиспользовать product для нескольких совместимых targets, если caller передал descriptors с одним source hash/shape/transform/dtype.

Это не автоматический cache и не GPU kernel. Single-target path по-прежнему выполняет dense source matmul. Grouped API может сократить повторный source matmul только когда вызывающая сторона заранее собрала совместимую группу.

Отдельный select_approximate_candidate() сравнивает exact LEAF fallback с переданными approximate candidates. Он включает estimated storage, descriptor/payload/anchor bytes, аналитические FLOPs и scratch. Latency model явно NOT_ESTIMATED. Selector:
- per-block, не global graph planner;
- не учитывает полный RFSRF3 archive index/manifest роста, source lifetime и общую topology;
- выбирает approximate только при score строго ниже exact baseline; при равенстве остаётся exact.
Scratch estimate не включает BLAS workspace и весь process overhead.

**Важная численная граница:** CPU factorized expression не обязана совпадать побитно с decode_approximate_block() @ inputs, поскольку применение low-rank/quantized residual в operator использует заявленный accumulator/rounding contract, а не материализацию и повторное округление каждого элемента dense target weight. Это должно сравниваться по отдельному operator numerical contract, а не выдаваться за exact dense parity.

### 28.8. Изменения относительно обычного RFS2 и W16

В этой ветке:
- к существующему RFSRF1 добавлен отдельный RFSRF2 exact-domain-ref representation;
- добавлен F2 discovery module и публичные lazy exports в rfs2.__init__;
- Safetensors adapter дополнен disk-backed mmap/spool path;
- Reader/runtime получили RFSRF2 dispatch, exact source dependency resolution, region/tile path и per-tile working-set admission;
- W16.2 использует persistent Recursive Family Reader для mixed CPU/CUDA Pythia path;
- добавлен isolated F4 CPU reference module и per-block selector.

Не изменяется семантика .rfsrf в RFSRF1: его REF остаётся exact object/leaf reuse; DOMAIN_REF не подменяет REF. RFSRF2 — отдельная schema/version extension. RFS2 .rfs2 archive и FamilyGraph тоже не заменяются автоматически: .rfsrf — отдельный Recursive Family container.

### 28.9. Каноническая зрелость F0–F7 на branch tip

**[DOC / ROADMAP]**

| Этап | Что есть в исходниках | Что не закрыто |
|---|---|---|
| F0 Architecture & Mathematics | Спецификация и exact/approx contracts | Полный measured workset/acceptance contract |
| F1 Pattern Analyzer | Deterministic exact/LSH/affine discovery prototype | Representative checkpoint benchmarks, external-memory index |
| F2 Fractal Tensor Representation | RFSRF2 Writer, DOMAIN_REF, Safetensors spool | Runtime exactness/savings acceptance, append/branching, external anchors |
| F3 Region Decoder | Region/tile Reader, LRU, optional max_working_bytes | OS peak RAM, read amplification, concurrent working-set measurements |
| F4 Fractal Compute CPU | Fitters, decoder, CPU reference operators, grouped source reuse, per-block selector | Physical RFSRF3 archive, integrated runtime, optimized CPU kernels/global optimizer |
| F5 GPU Compute | Не реализован | CUDA kernels, VRAM planner, transfer policy and fallback |
| F6 Model Runtime | Partial W16.2 L1 streaming integration point | Full representation-aware model/runtime integration |
| F7 Adaptive RFS2 | Per-block selector prototype | Global planner, cross-block source lifetime and total latency objective |

### 28.10. Проверки, измерения и ограничения claims

**[NOT VERIFIED / EXPERIMENT]**
- GitHub Actions API вернул 0 workflow runs для branch ref.
- F2, F3 и F4 architecture documents говорят о static review; runtime execution, tests, builds, serialization/round-trip real files, benchmarks и GPU checks не выполнялись.
- Нет measured storage savings на реальном checkpoint; exact file-size reconciliation в коде — static implementation contract, не experimental result.
- Нет подтверждённых bounded process RAM/VRAM цифр; Reader working-set estimate не является RSS hard cap.
- Нет measured compute latency или inference speedup; DOMAIN_REF сам по себе не уменьшает FLOPs.
- Нет F4 GPU kernels, F5 runtime или полноценного global F7 planner.

**Не следует утверждать:**
- что F2 discovery уже является encoder;
- что F3 exact DOMAIN_REF уменьшает вычисления;
- что F4 numerical weight error guarantee автоматически сохраняет network output quality;
- что per-block selector — глобальный optimizer;
- что max_working_bytes ограничивает весь процесс;
- что W16.2 означает полное размещение Pythia на GPU;
- что F0–F4 прототипы прошли runtime acceptance.

### 28.11. Проверенные источники

- [Ветка Fractal Pattern Discovery](https://github.com/YearOR365/RFS2_Prototype/tree/feature/fractal-pattern-discovery)
- [F2 Pattern Discovery specification](https://github.com/YearOR365/RFS2_Prototype/blob/feature/fractal-pattern-discovery/docs/architecture/RFS2_FRACTAL_DISCOVERY_F2_RU.md)
- [F2 discovery implementation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/fractal-pattern-discovery/rfs2/fractal_discovery.py)
- [F3 Lossless Encoder specification and prototype status](https://github.com/YearOR365/RFS2_Prototype/blob/feature/fractal-pattern-discovery/docs/architecture/RFS2_FRACTAL_LOSSLESS_ENCODER_F3_RU.md)
- [RFSRF1/RFSRF2 Writer and Reader](https://github.com/YearOR365/RFS2_Prototype/blob/feature/fractal-pattern-discovery/rfs2/recursive_family.py)
- [F4 Controlled-Loss architecture and status](https://github.com/YearOR365/RFS2_Prototype/blob/feature/fractal-pattern-discovery/docs/architecture/RFS2_FRACTAL_APPROX_COMPUTE_F4_RU.md)
- [F4 CPU reference implementation](https://github.com/YearOR365/RFS2_Prototype/blob/feature/fractal-pattern-discovery/rfs2/fractal_approx.py)
- [Canonical F0–F7 roadmap](https://github.com/YearOR365/RFS2_Prototype/blob/feature/fractal-pattern-discovery/docs/roadmap/RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md)
- [W16.2 Pythia mixed CPU/CUDA runtime](https://github.com/YearOR365/RFS2_Prototype/blob/feature/fractal-pattern-discovery/rfs2/w16_2_recursive_runtime.py)

## 29. Ветка 28 — HEL fused INT4 CUDA runtime integration для SM75

**Ветка:** [hel/int4-cuda-runtime-integration](https://github.com/YearOR365/RFS2_Prototype/tree/hel/int4-cuda-runtime-integration)  
**Вершина:** [df7822c4a554ec127cd42e9a80e01cf0714d51e88373089de8521657be6e6677](https://github.com/YearOR365/RFS2_Prototype/commit/df7822c4a554ec127cd42e9a80e01cf0714d51e88373089de8521657be6e6677)  
**Первый INT4 commit:** [06cb550db50dc0b2cd3262420a7a0e668890fc1a2fa6d26a163bd5d3183615fc](https://github.com/YearOR365/RFS2_Prototype/commit/06cb550db50dc0b2cd3262420a7a0e668890fc1a2fa6d26a163bd5d3183615fc), 2026-12-17.  
**Последние commits:** security cleanup от 2026-12-20. Относительно текущего main ref на момент аудита — 2 commits ahead / 75 behind; compare показывает 0 изменённых файлов от общей точки merge-base. То есть это исторический ref, не актуальный head разработки.  
**Статус:** CUDA INT4 prototype, runtime patcher, real-weight parity scripts и user-run A/B reports присутствуют в repository tree. INT4 feature остаётся opt-in. Branch-specific GitHub Actions runs не найдены; результаты GTX1650 — сохранённые локальные user-run measurements, не CI reproduction.

### 29.1. Граница INT4 feature внутри широкой истории ветки

**[GIT]** Первый собственный INT4 commit добавляет standalone CUDA prototype. Дальнейшие commits в experiments/hel_int4_cuda_sm75/ последовательно добавляют:
- fused scalar INT4 decode/prefill CUDA operator;
- runtime installer и cached-extension backend;
- реальный RFS2 weight verifier;
- full-model A/B benchmark;
- vectorized Vec8 decode;
- vectorized prefill Tile4/Tile8 и отдельный эксперимент Tile16;
- offline adaptive dispatch calibration;
- last-token-only LM-head patcher и benchmark.

Финальная ветка содержит и более широкую W16.10 runtime-hardening историю RFS2, что видно по дереву rfs2/, experiments/w16_10_runtime_hardening/, source pins, reports и validation outputs. Это более широкая inherited/merged линия, а не часть INT4 CUDA operator. Её результаты не следует автоматически приписывать INT4, равно как INT4 speedup не доказывает приёмку W16.10 serving lifecycle.

Важная особенность репозитория: каталог experiments/hel_int4_cuda_sm75/ хранит experiment sources и patchers. В tree этого branch нет core/mistral/int4_runtime.py, core/mistral/mistral_model.py или core/mistral/text_generator.py. Поэтому runtime installation описана и автоматизирована patch script-ами для отдельного локального HEL application workspace; сам branch tree не содержит изменённого canonical application runtime.

### 29.2. RFS2 INT4 storage contract

**[CODE / VERIFIED CONTRACT]** CUDA operator повторяет storage layout RFS2 groupwise symmetric INT4:

- logical weight matrix flatten-ится row-major;
- packed weight — плоский uint8;
- low nibble содержит первый/even элемент, high nibble — второй/odd;
- nibble трактуется как signed two's-complement INT4; quantizer использует диапазон [-7, 7];
- scales — плоский FP32 array, одна scale на каждую группу из 128 последовательных flat elements;
- последний group при необходимости padding; исходные matrix dimensions берутся из metadata;
- dequant reference умножает signed INT4 на FP32 scale и затем приводит к requested compute dtype.

Kernel индексирует исходные packed bytes и scales прямо. Полная dequantized matrix на fused forward path не создаётся.

### 29.3. CUDA extension и supported shapes

**[CODE]** hel_int4_ext.cpp экспортирует:
- linear() — обычный runtime fused INT4 operator;
- linear_prefill_legacy() — контрольная scalar prefill реализация для A/B;
- linear_prefill_vec8() — экспериментальный vectorized prefill benchmark API с tile 4/8/16.

C++ boundary проверяет CUDA/device equality, x rank 2, flat uint8 qweight, flat FP32 scales, FP16/FP32 inputs, dimensions, positive even group size, packed byte count и scale count.

CUDA implementation включает:
- базовый scalar decode: одна CTA на output row и один input token;
- scalar prefill Tile4: одна CTA на output row и несколько token rows с повторным использованием decoded weights/scales;
- Vec8 decode: один aligned uint32 load для восьми INT4 values и 16-byte vector load для восьми FP16 activations;
- Vec8 Tile4/Tile8 prefill: decoded group weights переиспользуются для token rows;
- Vec8 Tile16: exposed benchmark candidate, но не normal runtime dispatch.

Production-style dispatch в hel_int4_linear_cuda() выбирает Vec8 decode только при:
- tokens == 1;
- FP16;
- group_size == 128;
- in_features % 2048 == 0.

Для multi-token prefill те же FP16/group/width requirements выбирают Vec8 Tile8. Остальные поддерживаемые shapes/dtypes идут через scalar decode или legacy Tile4 fallback. linear_prefill_vec8(..., token_tile=16) существует как benchmark entry point, но обычный linear() его не dispatch-ит.

### 29.4. Runtime patcher и безопасный fallback

**[CODE]** apply_hel_int4_runtime.py рассчитан на запуск из корня локального HEL application project. Он:
1. проверяет наличие core/mistral/int4_runtime.py и backend source;
2. проверяет ожидаемый импортный anchor и ровно один dequantize + F.linear block;
3. создаёт timestamped backup;
4. копирует hel_int4_cuda_backend.py в core/mistral/;
5. вставляет вызов try_fused_int4_linear() в forward path;
6. не меняет custom-autograd backward.

Patcher fail-closed при несовпадении ожидаемого source shape и не пишет файлы в таком случае. Повторный запуск распознаёт marker и не накладывает patch второй раз. Отдельный verifier сравнивает real q_proj/gate_proj/down_proj archive weights с dequantize + F.linear, а также проверяет конечный input gradient.

Backend:
- по умолчанию выключен через RFS2_USE_FUSED_INT4=0;
- загружает только уже собранный PyTorch extension из extension cache; не вызывает compiler во время chat startup;
- использует fused path только на CUDA compute capability 7.5, для FP16/FP32, совместимых rank/shape/device;
- для CPU, BF16, другой GPU architecture, отсутствующей extension или любой ошибки возвращает None, после чего caller остаётся на исходном dequantize + F.linear;
- не имеет fused backward: backward продолжает использовать прежнюю custom-autograd реализацию.

Именно эта граница важна: CUDA kernel — forward-only inference optimization, а не новая training kernel или замена формата весов.

### 29.5. Векторизованные kernels и реальные projection checks

**[CODE + USER-RUN REPORT]** Vec8 path рассчитан под FP16, group size 128 и ширину, кратную 2048. Его target — reduce integer unpack/scale/input load overhead, особенно в one-token decode и tiled prompt prefill.

Projection benchmark проходит все 98 двухмерных groupwise INT4 matrices в model.layers из реального ministral-3b-int4.rfs2. Для каждого projection строится baseline через unpack/dequantize + F.linear, затем сравнивается fused output на одинаковых inputs. Проверяются cosine similarity, relative RMSE и finite output; benchmark пишет CSV.

Ветка включает три разных evidence levels:
1. Synthetic tests — проверяют nibble order, group scale layout, arithmetic и CUDA build.
2. All-real-projection checks — сравнивают каждый из 98 real matrices.
3. Full-model A/B — проверяет, что runtime реально сделал ожидаемое количество fused calls и измеряет end-to-end fixed-work latency.

Tile16 не прошёл аналогичный full-model promotion по имеющимся материалам: он остаётся projection-only candidate и не заменяет validated Tile8.

### 29.6. Подтверждённый fixed-work GTX1650 benchmark

**[USER-RUN MEASUREMENT, NOT CI]** END_TO_END_AB_RESULTS.md содержит локальный GTX 1650 / SM75 report для RFS2 HEL 3B / Ministral 3B с существующим groupwise INT4 archive и SFT LoRA adapter:

- prompt: один и тот же formatted 53-token prompt;
- generated output: ровно 32 tokens;
- greedy decoding (temperature=0);
- один loaded model/adapter instance, KV reset между A/B;
- alternating baseline/fused order;
- четыре warmup tokens исключены;
- два измеряемых повтора на режим;
- baseline fused-call count = 0; fused = 3 234 успешных calls, что равно 33 forwards × 98 quantized projections.

| Метрика | Baseline | Vec8 decode + Tile8 prefill | Улучшение |
|---|---:|---:|---:|
| Prefill | 2.36910 s | 0.63358 s | **3.74×** |
| Generation | 41.27323 s | 1.48103 s | **27.87×** |
| Total fixed-work run | 43.64232 s | 2.11461 s | **20.64×** |
| Generation throughput | 0.77532 tok/s | 21.60686 tok/s | **27.87×** |
| End-to-end throughput | 0.73323 tok/s | 15.13286 tok/s | **20.64×** |
| Peak allocated VRAM | 2 197.79 MB | 2 086.06 MB | примерно −5.08% |

Это действительно end-to-end model run, а не сумма per-projection timing. Но измерение ограничено 53-token input, 32-token fixed output и двумя измеряемыми повторами. EOS маскировался только внутри benchmark loop, чтобы обе стороны выполнили одинаковый объём работы. Это не оценка качества диалога и не доказательство одинаковой latency на произвольной длине контекста.

Исторический предыдущий kernel report имел 8.41× total speedup; final Vec8 decode + Tile8 report заменяет его как более поздний результат. Оба сохранены в документе для истории, но их нельзя смешивать в один результат.

### 29.7. Prefill context sweep: масштабирование до 1024 tokens

**[USER-RUN MEASUREMENT, NOT CI]** Отдельный full-model prefill-only sweep использует тот же model/adapter instance, exact-length prefixes одного prompt, KV reset и две повтора на режим. Никакой decode/generation loop и dialogue-quality test не выполняются.

| Prompt | Baseline prefill | Fused prefill | Speedup | Fused throughput |
|---:|---:|---:|---:|---:|
| 128 tokens | 3.481 s | 1.443 s | **2.41×** | 88.7 tok/s |
| 256 tokens | 6.230 s | 2.926 s | **2.13×** | 87.5 tok/s |
| 512 tokens | 10.489 s | 5.943 s | **1.76×** | 86.2 tok/s |
| 1024 tokens | 20.243 s | 12.315 s | **1.64×** | 83.2 tok/s |

Logits parity в отчёте остаётся высокой: cosine около 0.999997; relative RMSE примерно 0.00091–0.00172. Peak allocated VRAM savings уменьшаются с ростом prompt, а на 1024 tokens обе стороны имеют одинаковые 2 656.95 MB. Это показывает diminishing relative speedup и меньший memory headroom на длинном prefill; сам sweep не определяет, какая именно non-INT4 часть стала bottleneck.

### 29.8. Adaptive dispatch profile

**[CODE / USER-RUN TOOLING; PROFILE FILE NOT PRESENT IN BRANCH TREE]** Backend имеет optional RFS2_INT4_DISPATCH=auto с offline calibration profile:
- profile привязан к schema version, exact GPU name/compute capability, PyTorch/CUDA versions и FP16;
- shape key — (in_features, out_features, group_size);
- calibration samples сортируются по token count и содержат baseline/fused latency и baseline temporary allocation;
- между измеренными token points применяется linear interpolation; extrapolation за пределы запрещена;
- baseline GEMM выбирается лишь когда его estimated latency минимум на 3% лучше fused;
- live VRAM guard требует 1.25 × measured baseline scratch + 256 MB reserve;
- runtime_validated_max_tokens ограничивает auto baseline choices full-model-validated диапазоном, по умолчанию до 1024 tokens;
- decode M=1, unsupported shapes/dtypes, unknown matrix shapes, отсутствующий/incompatible profile и out-of-range contexts сохраняют fused path при включённом fused flag.

Global feature остаётся default-off. Offline calibrator тестирует все 98 matrices и создаёт reports/hel_int4_dispatch_profile_sm75.json локально. Этот generated profile не находится в branch tree; его нельзя считать уже созданным или автоматически включённым только по наличию backend code.

### 29.9. Отдельная LM-head last-token optimization

**[CODE — OPTIONAL PATCHER; NO SAVED A/B RESULT FOUND]** Ветка дополнительно содержит apply_hel_lm_head_last_token.py: AST-based patcher для локальных core/mistral/mistral_model.py и text_generator.py.

Идея: после final hidden state вычислять/передавать в LM head только hidden_states[:, -1:, :], а не output logits для каждой позиции prompt. Патчер добавляет last_token_only=False к model API, по умолчанию сохраняет full-sequence behavior, а RFS2TextGenerator._forward просит last_token_only=True. Перед изменениями создаёт backup и выполняет AST/source validation. Training path по заявлению patcher не меняется.

benchmark_hel_lm_head_last_token.py сравнивает full-logits vs last-token-only при одинаковом prompt, требует 98 fused Tile8 calls в каждом режиме и проверяет parity последнего logits: cosine не ниже 0.99999 и relative RMSE не выше 0.001. В дереве найден source/benchmark script, но не найдено сохранённого result CSV/report, который подтверждал бы фактический выигрыш этой второй оптимизации. Поэтому **20.64× нельзя приписывать last-token patch**: этот результат получен с INT4 decode/prefill path; LM-head optimization остаётся отдельной возможностью без подтверждённого benchmark в этой ветке.

### 29.10. Scope и ограничения claims

**Подтверждено кодом и сохранёнными локальными отчётами:**
- signed groupwise INT4 layout и SM75 CUDA forward kernel;
- vectorized decode и Tile8 prefill dispatch для поддерживаемых FP16 shapes;
- default-off backend, cached extension load и reference fallback;
- real-weight projection parity и full-model fixed-work A/B report;
- separate prefill context sweep до 1024 tokens.

**Не подтверждено / остаётся ограниченным:**
- GitHub Actions API для branch ref не вернул runs; сохранённые результаты предоставлены владельцем из локального GTX1650 environment.
- Benchmark — две измеряемые повтора, один фиксированный 53-token prompt и 32-token completion; нет широкого dataset-level latency distribution.
- Не измерены разные batch sizes, конкурентные serving requests, многопользовательская нагрузка или длинный decode stream.
- Не проведено dialogue-quality/factuality/evaluation сравнение baseline и fused.
- Нет доказанной выгоды Tile16 в full-model runtime; нормальный dispatch остаётся Tile8.
- Adaptive profile generation — offline tool; committed profile artifact отсутствует.
- Last-token LM-head patcher/benchmark не имеет сохранённого report result.
- Feature default-off и требует локальной установки/валидации; не считать автоматически включённой на main.

**Не следует утверждать:** что branch заменяет RFS2 weight format; что forward-only CUDA operator ускоряет training/backward; что 20.64× справедливо для всех prompt/output lengths; что projection-only ratios равны end-to-end speedup; что Tile16 или adaptive profile уже приняты в постоянный default; что last-token LM-head optimization включена в recorded 20.64×.

### 29.11. Проверенные источники

- [Ветка HEL INT4 CUDA runtime integration](https://github.com/YearOR365/RFS2_Prototype/tree/hel/int4-cuda-runtime-integration)
- [Первый standalone CUDA prototype commit](https://github.com/YearOR365/RFS2_Prototype/commit/06cb550db50dc0b2cd3262420a7a0e668890fc1a2fa6d26a163bd5d3183615fc)
- [INT4 CUDA backend and adaptive dispatch](https://github.com/YearOR365/RFS2_Prototype/blob/hel/int4-cuda-runtime-integration/experiments/hel_int4_cuda_sm75/hel_int4_cuda_backend.py)
- [CUDA kernels](https://github.com/YearOR365/RFS2_Prototype/blob/hel/int4-cuda-runtime-integration/experiments/hel_int4_cuda_sm75/hel_int4_kernel.cu)
- [PyTorch C++ extension and guards](https://github.com/YearOR365/RFS2_Prototype/blob/hel/int4-cuda-runtime-integration/experiments/hel_int4_cuda_sm75/hel_int4_ext.cpp)
- [Safe local runtime installer](https://github.com/YearOR365/RFS2_Prototype/blob/hel/int4-cuda-runtime-integration/experiments/hel_int4_cuda_sm75/apply_hel_int4_runtime.py)
- [Real RFS2 weight parity verifier](https://github.com/YearOR365/RFS2_Prototype/blob/hel/int4-cuda-runtime-integration/experiments/hel_int4_cuda_sm75/verify_hel_int4_runtime_integration.py)
- [Full-model end-to-end A/B results](https://github.com/YearOR365/RFS2_Prototype/blob/hel/int4-cuda-runtime-integration/experiments/hel_int4_cuda_sm75/END_TO_END_AB_RESULTS.md)
- [Prefill context sweep results](https://github.com/YearOR365/RFS2_Prototype/blob/hel/int4-cuda-runtime-integration/experiments/hel_int4_cuda_sm75/PREFILL_CONTEXT_SWEEP_RESULTS.md)
- [Runtime integration and dispatch instructions](https://github.com/YearOR365/RFS2_Prototype/blob/hel/int4-cuda-runtime-integration/experiments/hel_int4_cuda_sm75/README_RUNTIME_INTEGRATION.md)
- [Last-token LM-head installer](https://github.com/YearOR365/RFS2_Prototype/blob/hel/int4-cuda-runtime-integration/experiments/hel_int4_cuda_sm75/apply_hel_lm_head_last_token.py)
- [Last-token LM-head A/B benchmark](https://github.com/YearOR365/RFS2_Prototype/blob/hel/int4-cuda-runtime-integration/experiments/hel_int4_cuda_sm75/benchmark_hel_lm_head_last_token.py)

## 30. Ветка 29 — RFS2 Core Container Validation: focused tests, CI и RAW/DEFLATE smoke benchmark

**Ветка:** [rfs2-core-validation-2026-12-29](https://github.com/YearOR365/RFS2_Prototype/tree/rfs2-core-validation-2026-12-29)  
**Вершина:** [224266a14b0f8e054903489b3b59b56a29bbca004d540e52bf79fde4f91f44df](https://github.com/YearOR365/RFS2_Prototype/commit/224266a14b0f8e054903489b3b59b56a29bbca004d540e52bf79fde4f91f44df)  
**Непосредственный родитель:** 64cbdaefce34e098da5909a83859c31e7855f3f7d757bacc4ddb15642eb1230a — добавление test module.  
**Собственная feature delta:** два commits / два файла: tests/rfs2_core_validation.py (231 строка) и .github/workflows/rfs2-core-validation.yml (68 строк). Последний commit добавляет workflow.  
**Cumulative history:** branch tip находится на длинной HEL/RFS2 линии; compare с текущим main от общего merge-base показывает 444 commits ahead / 28 behind. Это не число коммитов validation feature.  
**Статус:** branch-specific CI run существует и завершился success. Он запустил 6 unit tests: 5 passed и 1 expected failure; затем выполнил CPU RAW/DEFLATE benchmark и загрузил JSON artifact. Область тестов — базовый RFS2 container, не весь HEL graph / Fractal / W16 runtime.

### 30.1. Реальная добавка ветки

**[GIT]** Собственный смысл feature — выделить небольшой, изолированный correctness/benchmark suite для фундаментального контейнера RFS2 и запускать его отдельным GitHub Actions workflow.

Набор не меняет формат RFS2, Writer, Reader, codec implementation или HEL model. Он проверяет текущий baseline через публичные RFS2Writer/RFS2Reader API, делает временные архивы и отдельно измеряет простые RAW/DEFLATE сценарии.

В branch tree присутствует гораздо больше HEL/RFS2 source — это накопленная история от общего merge-base. Не следует считать, что validation commits переписали или повторно реализовали все эти модули: непосредственная feature delta — только test file и workflow.

### 30.2. Что покрывают шесть unit tests

**[CODE]** tests/rfs2_core_validation.py определяет класс RFS2CoreTests:

1. **RAW + DEFLATE round-trip:** записывает обычный RAW tensor и потоковый DEFLATE tensor из нескольких неодинаковых input blocks; проверяет read_tensor(), iter_tensor_chunks(), list_tensors() и verify_all(). Ожидается два tensors и несколько физических chunks.
2. **Exact chunk deduplication:** пишет payload ABCDABCD в двух одинаковых 4-byte chunks; проверяет, что Reader видит один уникальный physical chunk, а logical tensor size включает обе ссылки.
3. **Failed stream rollback:** намеренно передаёт поток с неправильным размером; проверяет ValueError, отсутствие повреждённых промежуточных chunks и возможность затем успешно записать другой tensor и finalize archive.
4. **Body/chunk corruption:** меняет один byte payload в готовом архиве; проверяет, что read_tensor() и verify_integrity() обнаруживают corruption.
5. **Header CRC corruption:** меняет byte в поле CRC32 фиксированного 96-byte header и проверяет, что Reader отклоняет файл с CRC32 error.
6. **Writer/Reader large-chunk compatibility:** проверяет, что default Reader способен открыть chunk, созданный Writer с размером больше 64 MiB. Этот test помечен unittest.expectedFailure, то есть ожидаемый дефект не переводит весь suite в красный статус.

В запуске CI:
- 5 tests завершились ok;
- 1 test завершился expected failure;
- unittest отчёт: Ran 6 tests in 0.602s, OK (expected failures=1).

Это полезный smoke/correctness слой для container fundamentals. Но шесть сценариев не являются exhaustive test suite для parser hardening, fuzzing, большого числа adversarial archives, concurrent Reader, crash recovery всего процесса, FamilyGraph revisions или HEL-specific schemas.

### 30.3. Подтверждённая несовместимость Writer и default Reader

**[KNOWN FAILURE — EXPLICITLY TESTED AS EXPECTED FAILURE]** Последний test документирует точное расхождение контрактов:

- RFS2Writer принимает любой положительный max_chunk_bytes; верхний предел 64 MiB не закреплён в его constructor.
- RFS2Reader по умолчанию использует max_chunk_raw_bytes = 64 × 1024 × 1024.
- Test создаёт один RAW chunk размером 64 MiB + 1 byte и пытается прочитать его default Reader.
- Reader отклоняет такой chunk на metadata admission ещё до read_tensor(), так как raw_size превышает reader limit.

Следовательно, Writer может сформировать архив, который default Reader не откроет, если caller задаст max_chunk_bytes выше 64 MiB. Это не просто hypothetic note: expectedFailure сохраняет воспроизводимый regression test, но не закрывает проблему.

Правильные варианты исправления должны согласовать общий format-level maximum между Writer и Reader либо ограничить Writer совместимым значением, либо потребовать явный Reader limit для таких архивов. До исправления нельзя утверждать безусловную совместимость всех допустимых Writer chunk sizes со значениями Reader по умолчанию.

### 30.4. Изоляция GitHub Actions workflow

**[CODE]** .github/workflows/rfs2-core-validation.yml:
- запускается на push только в branch rfs2-core-validation-2026-12-29;
- path filter включает tests/rfs2_core_validation.py и сам workflow file;
- uses ubuntu-latest, Python 3.11, timeout 15 минут;
- permissions ограничены contents: read;
- concurrency group общий, cancel-in-progress включён;
- source ZIP скачивается через codeload branch URL, затем распаковывается без обычного Git checkout;
- test runner получает source root через PYTHONPATH;
- correctness test и benchmark запускаются отдельными steps;
- benchmark JSON загружается как artifact с retention 7 days.

**Важный coverage gap:** path filter не включает rfs2/writer.py, rfs2/reader.py, rfs2/format.py и rfs2/codecs.py. Поэтому изменение core module без изменения test file/workflow само по себе не запустит этот workflow. Наличие теста ещё не означает, что каждая правка тестируемых модулей обязательно проходит через этот workflow.

**Source pinning gap:** workflow скачивает archive по имени branch, а не по immutable GITHUB_SHA. Run на исследованном commit выполнился на ожидаемом snapshot, однако при новом push в ту же ветку до завершения download теоретически может быть получен более новый branch state, чем commit, породивший event. Для строго воспроизводимой CI-проверки source URL лучше привязать к event SHA.

### 30.5. Фактический CI run

**[GITHUB ACTIONS — PASS]** Исследованный run:
- workflow: RFS2 Core Container Validation;
- run ID: 52514412849;
- tested head SHA: 224266a14b0f8e054903489b3b59b56a29bbca004d540e52bf79fde4f91f44df;
- job: core-validation, job ID 162467893247;
- result: completed / success;
- runner: Ubuntu 26.04 image, CPython 3.11.18;
- source archive downloaded: около 40.64 MiB;
- correctness step: 5 passed, 1 expected failure;
- RAW/DEFLATE benchmark: completed;
- benchmark artifact: rfs2-core-benchmark, artifact ID 18141471997, 582 bytes, retention 7 days.

Run date: 2026-12-29. Это реальный GitHub Actions run на branch tip, а не только README statement. Его зелёный статус нужно читать вместе с expectedFailure: workflow успешен, хотя один известный Writer/Reader mismatch остаётся воспроизводимым.

### 30.6. CPU benchmark: 8 MiB payloads

**[CI MEASUREMENT — SINGLE RUN]** Benchmark создаёт два payload:
- compressible: восемь MiB одинаковых байтов A;
- incompressible: восемь MiB deterministic pseudo-random bytes, seed 20261229.

Для каждого RFS2 codec RAW и DEFLATE измеряются archive size, write/read time, integrity time и throughput. Дополнительно строится plain-file baseline.

| Payload | Codec | Archive bytes | Archive/payload | Write MiB/s | Read MiB/s |
|---|---|---:|---:|---:|---:|
| Compressible | RAW | 1 049 257 | 0.1251 | 272.39 | 465.72 |
| Compressible | DEFLATE | 1 722 | 0.0002 | 267.71 | 348.01 |
| Incompressible | RAW | 8 390 647 | 1.0002 | 111.04 | 423.65 |
| Incompressible | DEFLATE | 8 393 287 | 1.0006 | 34.04 | 341.76 |

Для compressible RAW archive заметно меньше полного payload из-за dedup одинаковых 1 MiB chunks; DEFLATE дополнительно сжимает содержимое почти полностью. Для incompressible payload DEFLATE немного увеличивает archive size и имеет существенно меньшую write throughput, чем RAW — ожидаемая цена попытки сжать шумоподобные данные.

Plain-file baseline в том же run показал примерно 2.9–3.5 GiB/s write и 8.7–9.9 GiB/s read. Эти цифры не являются прямым fair comparison с RFS2 durability/verification path: plain-file branch benchmark не выполняет RFS2 manifest, chunk hash, container digest, fsync/atomic finalize и integrity checks. Результаты также получены одним run без warmup/repeated trials; использовать их как production performance guarantee нельзя.

CI artifact JSON содержит те же benchmark rows и среду: Linux, Python 3.11.18, payload 8 388 608 bytes, chunk 1 048 576 bytes.

### 30.7. Что эта ветка не доказывает

**[SCOPE LIMIT]** Этот workflow не:
- проверяет весь набор RFS2 FamilyGraph / native HEL store APIs;
- запускает DG05 train, Fractal 0.2/Elastic/Instruct training или generation;
- проверяет GPU/CUDA, Windows, GTX1650 runtime или INT4;
- тестирует W16.5–W16.10 serving lifecycle;
- выполняет fuzz/property-based тестирование manifest/header/index parsers;
- тестирует multi-process/concurrent Reader behavior;
- доказывает восстановление после реального power loss на разных filesystem;
- даёт повторяемый storage/throughput benchmark с confidence interval.

Успешный job подтверждает ровно то, что его steps исполнили базовые container tests и небольшой CPU RAW/DEFLATE benchmark на этом branch snapshot.

### 30.8. Проверенные источники

- [Ветка RFS2 Core Validation](https://github.com/YearOR365/RFS2_Prototype/tree/rfs2-core-validation-2026-12-29)
- [Test commit](https://github.com/YearOR365/RFS2_Prototype/commit/64cbdaefce34e098da5909a83859c31e7855f3f7d757bacc4ddb15642eb1230a)
- [Workflow commit](https://github.com/YearOR365/RFS2_Prototype/commit/224266a14b0f8e054903489b3b59b56a29bbca004d540e52bf79fde4f91f44df)
- [RFS2 core validation tests](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2-core-validation-2026-12-29/tests/rfs2_core_validation.py)
- [GitHub Actions workflow](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2-core-validation-2026-12-29/.github/workflows/rfs2-core-validation.yml)
- [Successful workflow run](https://github.com/YearOR365/RFS2_Prototype/actions/runs/52514412849)
- [Writer chunk-size contract](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2-core-validation-2026-12-29/rfs2/writer.py)
- [Reader default chunk-size limit](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2-core-validation-2026-12-29/rfs2/reader.py)
- [RFS2 format limits and header contract](https://github.com/YearOR365/RFS2_Prototype/blob/rfs2-core-validation-2026-12-29/rfs2/format.py)

## 31. Общая вершина 3e06a5b9 — W16.10 Runtime Hardening / Serving Generation / Security Scan

**Refs:** 13 имён веток, перечисленных в §1.2, все указывают на один и тот же SHA 3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626521cad6b49189cca9d1552.  
**Commit:** [security: scan all refs even when a branch has findings](https://github.com/YearOR365/RFS2_Prototype/commit/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626521cad6b49189cca9d1552), 2026-12-20.  
**Родитель:** aa883e24…. Собственный diff этого commit — только .github/workflows/security-scan.yml (+8/−2); остальные source files и W16.10 evidence входят в унаследованное дерево общей линии.  
**Отношение к baseline:** исходная вершина main e82e996d08… на 48 commits новее этой общей точки. Поэтому §31 фиксирует исторический общий W16.10 state, а не текущую HEL baseline.  
**Статус:** экспериментальная линия с реальными Windows/GTX1650 PASS на отдельных участках и отдельными CI PASS/FAIL. Полная W16.10-D fault matrix и production serving acceptance не пройдены.

### 31.1. Почему 13 веток — одна версия

**[GIT]** GitHub Branch API показывает 13 имён refs с одним и тем же 64-символьным commit SHA 3e06a5b9…. У этих refs совпадают commit object, parent list и tree. Следовательно, на их вершине нет тринадцати разных реализаций. Содержимое W16.10/RFS2 описывается здесь один раз; названия rfs2/w16-10-*, rfs2/unified-project, rfs2/master-roadmap, hel/int4-cuda-sm75-prototype и временная inspection ref — aliases общей вершины.

Сам commit меняет только security workflow: он переводит сканирование refs из fail-fast поведения в накопление списка неуспешных refs, чтобы сканер продолжал проверять остальные ветки и tags даже после обнаружения findings. Он не меняет сам RFS2 runtime или CUDA kernels.

### 31.2. Что такое W16.10 в этой линии

**[DOC + CODE]** W16.10 — набор последовательных экспериментальных этапов над RFS Recursive Family Runtime и serving/update lifecycle:

- **A — worker policy:** сравнить auto и фиксированное число decode workers, не меняя глобальный default.
- **B — phase timing / integrity comparison:** разделить время открытия Reader, footer/manifest, Base decode, Delta I/O/decode, GPU transfer/XOR, target hash и публикацию; сравнить GPU chunk SHA-256 с strict readback.
- **C — deferred parameter initialization:** проверить, можно ли пропускать ненужную случайную инициализацию nn.Parameter, если все параметры затем загружаются из доверенного Base checkpoint и проверяются по hash.
- **D — fault hardening:** исследовать частичные обновления параметров, ошибки Reader/worker/CUDA, rollback, cancellation, concurrent switch и cleanup.
- **E1 — RFS2 production bridge:** связать реальный .rfsrf Reader и W16.5 decoder/apply с отдельным приватным Target model и ServingGenerationRuntime.
- **E2 — GPU-accelerated bridge:** добавить W16.6 pinned transfer, W16.7 tiled GPU XOR, W16.8 GPU-resident provenance и W16.9 strict hash.
- **E3 — GPU chunk SHA-256:** вынести проверку чанков в CUDA extension и связать её с W16.9 trust metadata.
- **Serving Generation / Torch Executor:** удерживать неизменяемое поколение модели на время одного запроса и безопасно освобождать старые generation resources только после завершения всех readers.

Это экспериментальный план/кодовый трек, не одна готовая production-система. На вершине присутствуют реализации и прототипы нескольких этапов, но их execution evidence и интеграционная готовность различаются.

### 31.3. W16.10-A — worker policy

**[USER-RUN EXPERIMENT]** На Pythia-1.4B / GTX1650 сравнивались auto и workers=4: три measured runs на вариант, warmup отдельно. Медианный Target switch:
- auto: **10.083339 s**;
- workers=4: **10.298305 s**;
- auto приблизительно на 2.09% быстрее в этой серии.

Все шесть прогонов прошли: 292/292 parameter integrity, Target data D2H = 0, generated token IDs совпали, prefill/decode parity max absolute error = 0.0. Разница небольшая, поэтому решение документа — оставить auto для экспериментов и не менять глобальную worker policy по одной серии.

**Интерпретация:** это не доказательство, что auto быстрее на всех CPU, RAM, корпусах или моделях. Результат ограничен одной моделью/средой и тремя повторами на режим.

### 31.4. W16.10-B — GPU chunk SHA-256 против strict readback

**[USER-RUN EXPERIMENT]** Для трёх paired runs сравнивались два режима проверки Target:
- GPU chunk SHA-256: median hash stage **0.18795 s**, Target D2H **0 bytes**;
- strict readback: median hash stage **2.14994 s**, Target D2H **2,417,205,248 bytes**.

Медианный target switch: **9.15265 s** для GPU SHA против **9.86969 s** для strict readback. Полный parent-process wall time: около **111.909 s** и **112.174 s** соответственно — небольшая разница, потому что switch/hash stage является только частью запуска. GPU XOR pipeline wall: 0.64632 s против 2.458805 s в указанной диагностической серии.

В обоих режимах три прогона прошли integrity и inference parity; все 292 параметра проверены, GPU path не копировал Target tensor data обратно на CPU. Отдельные документы содержат phase timings и raw JSON/CSV под outputs/w16_10_runtime_hardening/.

**Границы:** полный процесс почти не ускорился, несмотря на ускорение hash stage и снижение D2H. Peak host RSS в этих отчётах не был полноценно измерен. Нельзя выдавать разницу switch или разницу hash stage за такой же end-to-end startup speedup.

### 31.5. W16.10-C — пропуск parameter initialization

**[USER-RUN EXPERIMENT]** Для Pythia-1.4B / GPT-NeoX проверен отдельный opt-in overlay: во время construction перехватываются torch.nn.init и Tensor in-place initialization методы, но no-op применяется только к storage уже зарегистрированных nn.Parameter. Structural buffers продолжают штатно создаваться. После construction модель заполняется Base weights из Recursive Family Graph и проходит независимую проверку.

Результат одной standard-builder reference и трёх measured candidate runs:
- standard model builder: **55.122397 s** (один baseline замер);
- candidate median: **0.953177 s**;
- builder-only speedup: **57.83×**, экономия около 98.27%.

После загрузки проверены 292 parameter SHA-256 относительно Base graph, все 73 HF model buffers против стандартного builder, 72 archived structural buffers и отдельный root RoPE buffer относительно 24 per-layer copies. Все измеряемые candidate runs завершились с ok=true; prefill/decode parity max absolute error = 0; token IDs совпали.

Но полный process wall составил **56.99–59.66 s**: 57.83× относится только к model-construction subphase, а не к полной загрузке/запуску модели. Baseline construction представлен одним замером, поэтому повторная paired серия была бы нужна для сильного performance claim.

**Решение:** overlay остался экспериментом. Документ явно запрещает превращать monkeypatch initializer APIs в global runtime default; для production нужен отдельный architecture-aware deferred/meta-parameter backend с учётом tied weights, buffers и полной Base verification.

### 31.6. W16.10-D — fault hardening: что нашли в реальном update path

**[SOURCE AUDIT]** Исходный W16.5–W16.9 путь обновлял модель по одному параметру за раз. W16.7 orchestration и W16.8 rollback умеют восстановить текущий in-flight tensor в некоторых ошибках, но это не равнозначно whole-model transaction. Если первый параметр уже Target, а второй выбрасывает exception, первый мог остаться Target. W16.9 добавляет post-apply chunk hash validation; до guarded D13 patch ошибка на этой границе могла оставить Target bytes и Target trust token после неуспешного post-apply metrics/hash этапа.

Source audit также зафиксировал:
- общий serving active_version / model-level commit pointer в этом старом runner отсутствовал;
- W16.5–W16.9 worker decode в штатном пути получает encoded bytes из вызывающего потока; этот worker pool не следует автоматически считать причиной гонки общего Reader file cursor;
- сам Reader всё же имеет общий seekable file handle, mutable cache/stats, а отдельной блокировки compound seek/read в проверенном snapshot не было;
- публичный user cancellation API и общая model transaction seam отсутствовали;
- cleanup ошибки в старом outer cleanup блоке могли скрываться широким try/except, без отдельного retryable warning state.

Поэтому изначальная D01–D14 matrix не могла быть честно объявлена пройденной только по per-tensor happy path.

### 31.7. W16.10-D — подтверждённые частные PASS

**[USER-RUN EXPERIMENTS]** Ветка содержит локальные отчёты, которые подтверждают отдельные fault boundaries:

- **D01/D02/D03/D07/D08:** на временном production-Writer .rfsrf проверялись footer corruption, encoded leaf payload corruption с повторно рассчитанным footer, неверный leaf SHA descriptor с повторно рассчитанным footer, short read и worker exception. Все пять пользовательских probes завершились PASS; Reader закрывался после I/O abort, worker futures дренировались.
- **D04/D05/D06:** после отдельного MSVC retry на GTX1650 D04 собрал/загрузил реальную CUDA SHA extension и прошёл KAT; injected SHA dispatch failure привёл к обратному W16.8 XOR, Base SHA был восстановлен, trust token инвалидирован/переоформлен согласно результату. D05 проверил начальный CUDA tile-allocation OOM с переходом на W16.6 fallback; это не физическое исчерпание всей VRAM. D06 injected host MemoryError во время второго Delta staging, rollback second → first, exact Base hashes и trust tokens восстановлены. Общий D04–D06 result — PASS_D04_D05_D06.
- **D13:** guarded local patch применялся только после exact SHA preconditions W16.7/W16.8/W16.9 и тестов. Затем 14/14 W16.9 CPU unit tests прошли. На GTX1650 targeted GPU integration probe проверил normal Target path и injected post-apply fault: обратный W16.8 CUDA XOR, W16.7 Base SHA readback, восстановление exact Base bytes и trust token. Результат PASS_GPU_D13_INTEGRATION_SEAM.
- **D-B-01 whole-model rollback feasibility:** reverse graph prototype и guarded W16.7 transaction patch проверялись на synthetic CPU tests; затем прошли GPU synthetic integration и on-disk RFSRF integration. Последний on-disk probe использовал настоящий production Writer и Reader, временный .rfsrf, verify_footer=True, cache_bytes=0, физическое чтение четырёх Target XOR leaves, два GPU XOR parameter updates и injected exception после Target commits. W16.6 восстановил Base в порядке second → first; reader.verify_all() прошёл для Base и Target. Tensor values были синтетическими, но archive/Reader/decoder/GPU/rollback path был реальным.

Эти PASS относятся к отдельным сценариям и конкретной среде Python 3.11.9 / PyTorch 2.5.1+cu121 / CUDA 12.1 / GTX1650 SM75. Они не означают, что весь D matrix принят.

### 31.8. W16.10-D — cancellation, generation leases и idempotent retirement prototype

**[CODE + USER-RUN CPU PROTOTYPE]** Ветка содержит отдельные standard-library prototypes:
- w16_10_d_transaction_coordinator_prototype.py;
- w16_10_serving_generation_isolation.py;
- w16_10_executor_generation_adapter.py;
- unit tests для D09/D10/D11/D12/D14 и request-scoped Executor GenerationLease.

Coordinator имеет process-local transaction states, staging object, worker leases, cancel checkpoints, explicit ready/commit, expected-generation CAS, generation read leases, retired-generation tracking и retryable post-commit cleanup. D14 хранит process-local CommitOutcome по transaction ID и fingerprint, чтобы duplicate commit не опубликовал generation второй раз; несовпадающий Base/Target/fingerprint отвергается.

User Windows prototype report:
- D09/D10/D11/D12/D14: **19/19 tests PASS**;
- request-scoped Executor GenerationLease adapter: **27/27 tests PASS**.

Проверялись cancel-wins/commit-wins и barrier contention; drain worker до staging cleanup; stale-base rejection и CAS; old-generation retention пока активен reader lease; один согласованный generation на весь request; post-commit cleanup failure/retry без отката Target; duplicate commit idempotency и transaction ID collision; synchronous/Future/stream iterator lease lifetime.

**Строгая граница доказательства:** coordinator и adapter используют synthetic Python payloads/callbacks; они не подключены к фактическому W16.5–W16.9 runtime, не deep-freeze произвольные PyTorch tensors и не дают durable exactly-once после process restart. 27/27 — не тестирование production TorchRequestExecutor на реальной HEL/Mistral model. Concurrent Reader seek/read/cache safety не закрыта этими lease tests.

### 31.9. Serving Generation и Torch Executor integration

**[CODE]** В дереве присутствуют:
- ServingGenerationRuntime: active artifact/generation pointer, request leases, staging builders, publish CAS, deferred retirement;
- BuildTicket: request-scoped build lease, cancel/checkpoint и candidate publish;
- RequestLease: закрепляет одну generation;
- TorchExecutorKernel / TorchRequestExecutor: проверяют независимость model tensor storage, удерживают request lease для синхронного результата, Future и streaming iterator, отдельно управляют request cache cleanup.

Unit test source содержит случаи, где:
- запрос, начавшийся до публикации, продолжает видеть прежнюю generation;
- новый запрос после publish видит Target;
- каждый request получает собственный cache;
- singleton cache reuse запрещается;
- Base model/executor нельзя переиспользовать как Target;
- cancellation/stale base отвергают позднего кандидата;
- old generation disposal ожидает окончания leases;
- concurrent readers не должны смешивать payload двух поколений;
- cleanup failure сохраняется и может быть повторён.

Но workflow files для serving isolation/integration используют отдельные commit-pinned source snapshots и не запускались на этой общей вершине. Кроме того, в D source trace W16.2 _load_model_from_recursive_graph() последовательно вызывал parameter.copy_() в одном model object; для настоящей atomic serving visibility нужен отдельный private Target model/executor и generation publication, а lease вокруг того же mutable model недостаточен.

### 31.10. W16.10-E1 — RFS2 production bridge

**[CODE / NOT CI-ACCEPTED]** w16_10_e1_rfs2_production_bridge.py связывает:
- production RFSRecursiveFamilyReader / footer verification;
- pinned source hashes;
- W16.5 _apply_recursive_version_to_model для Target private copy;
- полный schema/shape/dtype/parameter hash verification;
- Base tensor/storage identity guard;
- ServingGenerationRuntime CAS publish только после полного Target validation.

E1 test module содержит реальные временные .rfsrf fixtures от production Writer и проверки: private Target publication + Base preservation, wrong resident Base rejection, corrupted footer rejection и CUDA-resident private Target path (CUDA case skipped без GPU).

**Не интегрировано в E1:** W16.6 pinned transfer, W16.7 GPU tiled XOR, W16.8 GPU-resident path и W16.9 GPU chunk SHA. Это W16.5 correctness bridge, не полный GPU accelerated bridge. Локальный Windows/CUDA run в E1 report указан как следующий gate и не приложен как PASS.

GitHub Actions run 50647593809 на этой общей вершине завершился **FAIL на первом actions/checkout@v4 шаге**: checkout не смог fetch 64-символьный commit SHA как remote ref. Python setup, dependencies, compile и tests были skipped. Следовательно CI failure не является результатом failing E1 unit tests — они вообще не запускались в этом run.

### 31.11. W16.10-E2 — GPU-accelerated bridge

**[CODE / STATIC-CI ONLY]** w16_10_e2_gpu_accelerated_bridge.py строит следующую ступень над E1:
- проверяет source pins W16.6–W16.9;
- seed-ит W16.7 resident Base trust tokens после сверки hashes;
- умеет переключать W16.7 стандартный path, W16.8 GPU-resident provenance path и W16.9 strict GPU chunk SHA path;
- сравнивает кандидат с W16.5 reference/oracle;
- поддерживает явный fallback к W16.7 strict path, если W16.9 CUDA backend недоступен, либо fail-closed отказ при запрете fallback;
- проверяет приватность Target и Base invariants перед публикацией.

test_w16_10_e2_gpu_accelerated_bridge.py содержит сценарии W16.6 vs W16.5 oracle, W16.7 tiled CUDA XOR, W16.8 GPU-resident no-Target-readback и W16.9 strict/fallback behavior.

GitHub Actions run 50647598252 завершился **PASS**, но workflow выполнил только compileall и py_compile на source files. Он не запускает E2 unit tests, CUDA kernels или реальный .rfsrf GPU integration. Поэтому это static syntax validation, не GPU acceptance.

### 31.12. W16.10-E3 — GPU SHA-256

**[CODE / PARTIAL VALIDATION]** В дереве присутствуют:
- rfs2/cuda/sha256_chunks.cpp;
- rfs2/cuda/sha256_chunks.cu;
- W16.9 strict integration tests;
- E3 source pins / source bundle;
- CUDA validation BAT/PS1 scripts.

E3 source-static GitHub Actions run 50647608496 завершился **PASS**: скачал archive по immutable GITHUB_SHA, проверил шесть source pins, выполнил compileall/py_compile и один manifest/source integrity unittest. Он не компилирует CUDA extension.

Отдельный verified source-intake run 50647608547 завершился **FAIL** из-за одного несовпадения SHA:
- ожидаемый W16.9 rfs2/w16_9_gpu_integrity_runtime.py: fbbfeaa3…;
- фактический в main: 2413ce1c…;
- остальные пять pinned files прошли.  
Скрипт поэтому не создал/не импортировал verified source bundle commit; это source identity mismatch, а не результат functional GPU test.

Локальный Windows CUDA validation log outputs/w16_10_runtime_hardening/e3/RFS2_W16_10_E3_CUDA_VALIDATION_20261218_191417_322.log фиксирует:
- CUDA 12.1 / PyTorch 2.5.1+cu121 / GTX1650 SM75;
- сборка CUDA SHA extension остановилась на compile/Ninja failure;
- итог Ran 0 tests, RFS2_W16_10_E3_CUDA_RESULT=FAIL.

По этому log нельзя заявить, что E3 CUDA SHA kernel прошёл KAT или real chunk SHA test. Причину compiler failure надо проверять отдельно; saved log не является PASS.

### 31.13. Security scan всех refs

**[CODE + GITHUB ACTIONS]** security/SECURITY_RU.md запрещает публиковать credentials, local profile/project paths, hostname, username, email, IP/MAC и raw profiler traces с локальными metadata. security/scan_repository.py сканирует tracked files, printable strings и вложенные ZIP/RAR/7z архивы; по находке печатает только path label, rule ID и byte offset, не само значение.

Commit 3e06a5b9… изменяет .github/workflows/security-scan.yml, чтобы сканирование продолжалось по всем branch heads и tags даже после findings. Workflow:
1. получает main source snapshot через authenticated GitHub API;
2. сканирует main;
3. загружает ZIP snapshot каждой active branch/tag по SHA;
4. безопасно распаковывает и запускает тот же scanner отдельно по каждому ref;
5. собирает refs с findings и только в конце делает job fail.

Security scan run 50646919748 на этой общей вершине завершился **FAIL: 10 081 finding(s)**. По логам доминирует rule windows-user-path в сохранённых JSON/CSV/ZIP report artifacts на нескольких refs; это указывает на загрязнение опубликованных evidence локальными путями. Сам run не подтверждает, что все эти findings — credentials: основная выявленная категория — локальная path/PII metadata. Значения путей в журнал не переносить и не публиковать. Это всё равно privacy failure, требующий sanitize исторических artifacts и повторного полного scan.

### 31.14. Что реально можно считать принятым

| Область | Evidence на этой общей вершине | Чего это не доказывает |
|---|---|---|
| A worker policy | User Windows/GTX1650, 6/6 run outcomes, auto чуть быстрее workers=4 | Универсальный optimum worker count |
| B integrity/performance | Три paired runs; GPU SHA экономит D2H и ускоряет hash stage | Существенное end-to-end startup ускорение |
| C model construction | 57.83× builder-only на Pythia-1.4B; hashes/buffers/parity passed | 57× полное startup ускорение или production no-init backend |
| D01–D08, D13 | Отдельные user-run CPU/GPU/on-disk probes; D13 local patch + tests | Полная fault matrix и concurrent serving atomicity |
| D09–D12/D14 | 19/19 stdlib coordinator prototype; request adapter 27/27 | Production W16 runtime/Executor, durable transaction log |
| E1 | Private Target production Reader/W16.5 bridge source + tests | CI/Windows/CUDA acceptance; full W16.6–W16.9 path |
| E2 | GPU-accelerated bridge source and static syntax PASS | Unit test execution/real GPU archive path in this CI run |
| E3 | Source integrity/static syntax PASS | CUDA extension build/KAT/strict runtime acceptance |
| Security scan | Scanner workflow actively enumerates refs and tags | Clean repository state: run ended with 10,081 findings |

### 31.15. Главные открытые blockers

1. **D-B-01 / in-place model update:** synchronous whole-model reverse rollback was tested in synthetic CPU/GPU/on-disk fixtures, but concurrent inference readers do not yet get atomic snapshot visibility from the legacy mutable model.
2. **Serving integration:** generation manager/leases exist as prototype, but exact current local Executor and actual model integration must be source-pinned and tested. A lease around one mutable model is not a substitute for private Target publication.
3. **Reader concurrency:** the same Reader object still has shared file cursor and mutable caches; the isolated serving-generation lease tests do not test concurrent Reader seek/read or cache updates.
4. **Full fault matrix:** multiple fault cases passed, but D09–D14 acceptance in actual W16.5–W16.9 runtime is not complete; some tests prove only prototype/API semantics.
5. **E1 CI:** current SHA-256 object-format commit cannot be fetched by actions/checkout@v4 in this run; tests were skipped.
6. **E2 CI:** only syntax compile, no unit tests or CUDA.
7. **E3:** pinned source mismatch and failed local CUDA build leave strict GPU hash path unaccepted.
8. **Security:** 10,081 path findings show raw local metadata still exists in branch/tag evidence; sanitization and a new scan are needed.

### 31.16. Проверенные источники

- [Общая вершина 3e06a5b9](https://github.com/YearOR365/RFS2_Prototype/commit/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626521cad6b49189cca9d1552)
- [Все 13 refs с одинаковой вершиной — см. список в §1.2](https://github.com/YearOR365/RFS2_Prototype/branches/all)
- [W16.10 runtime hardening report](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626521cad6b49189cca9d1552/docs/reports/w16_10/W16_10_RUNTIME_HARDENING_RU.md)
- [W16.10-D fault hardening report](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626521cad6b49189cca9d1552/docs/reports/w16_10/W16_10_D_FAULT_HARDENING_DESIGN_RU.md)
- [W16.10-D source audit](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626cad6b49189cca9d1552/docs/reports/w16_10/W16_10_D_SOURCE_AUDIT_RU.md)
- [W16.10-E1 production bridge report](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626cad6b49189cca9d1552/experiments/w16_10_runtime_hardening/W16_10_E1_RFS2_PRODUCTION_BRIDGE_RU.md)
- [W16.10-E1 bridge implementation](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626cad6b49189cca9d1552/experiments/w16_10_runtime_hardening/w16_10_e1_rfs2_production_bridge.py)
- [W16.10-E2 GPU accelerated bridge](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626cad6b49189cca9d1552/experiments/w16_10_runtime_hardening/w16_10_e2_gpu_accelerated_bridge.py)
- [W16.10 serving generation isolation](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626cad6b49189cca9d1552/experiments/w16_10_runtime_hardening/w16_10_serving_generation_isolation.py)
- [W16.10 Torch Executor integration](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626cad6b49189cca9d1552/experiments/w16_10_runtime_hardening/w16_10_torch_executor_integration.py)
- [E1 GitHub Actions run — checkout failed before tests](https://github.com/YearOR365/RFS2_Prototype/actions/runs/50647593809)
- [E2 GitHub Actions run — static syntax PASS](https://github.com/YearOR365/RFS2_Prototype/actions/runs/50647598252)
- [E3 source static GitHub Actions run — PASS](https://github.com/YearOR365/RFS2_Prototype/actions/runs/50647608496)
- [E3 verified source intake run — SHA mismatch](https://github.com/YearOR365/RFS2_Prototype/actions/runs/50647608547)
- [Security scan run — FAIL, 10,081 findings](https://github.com/YearOR365/RFS2_Prototype/actions/runs/50646919748)
- [Security policy](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626521cad6b49189cca9d1552/security/SECURITY_RU.md)
- [Security scanner](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626521cad6b49189cca9d1552/security/scan_repository.py)
- [E3 local Windows CUDA validation log (failed build; no tests ran)](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626521cad6b49189cca9d1552/outputs/w16_10_runtime_hardening/e3/RFS2_W16_10_E3_CUDA_VALIDATION_20261218_191417_322.log)

## 32. Ветка 30 — исходный main baseline e82e996d: RFS2 Core, W15/W16, HEL DG04 guide и F2 discovery

**Ветка:** [main](https://github.com/YearOR365/RFS2_Prototype/tree/main) на момент начала аудита.  
**Вершина:** [e82e996d08eee5ec06599114f98a0b285d45b56d0d8309b4a28ee347285ef5d6](https://github.com/YearOR365/RFS2_Prototype/commit/e82e996d08eee5ec06599114f98a0b285d45b56d0d8309b4a28ee347285ef5d6), 2026-12-28 09:19:15 UTC.  
**Родитель:** 6263ab725232fd4a327f516ec22ac682fd918a965954762b76bd787c4d6eee7e.  
**Собственный commit:** добавлен только документ docs/architecture/HEL_DG_04_TRAINING_GUIDE_RU.md — 169 строк изменений.  
**История относительно общей вершины 3e06a5b9:** 48 commits впереди, 12 изменённых файлов. Это развитие канонической mainline до исходного baseline: security-audit, unified static audit, архитектурные документы, F2 read-only discovery и её CLI/budget/provenance hardening, затем DG04 guide.  
**Статус:** исходный baseline статически изучен. Он содержит RFS2 Archive/Family/Recursive Family и W15/W16 исходники, но не является готовым HEL production package или завершённым serving stack. В собственном последнем commit baseline добавлена только документация; код DG04 в этой точке не поставляется как готовая локальная реализация.

### 32.1. Что представляет собой эта точка main

**[GIT + DOC]** Это первая зафиксированная каноническая main вершина, относительно которой журнал начал сопоставлять разошедшиеся HEL/RFS2 feature refs. Она уже включает три большие линии:

1. **RFS2 storage core:** .rfs2 archive, codecs, Reader/Writer, Safetensors adapter.
2. **Versioned model weights:** Family Base + bytewise XOR Delta; отдельный RFSRF1 recursive family graph; W15/W16 CPU/GPU runtime.
3. **HEL experiments and F2 research:** HEL INT4/GTX1650 экспериментальные материалы, W16.10 hardening evidence, F2 read-only pattern discovery и архитектурный roadmap.

В 48 commits между общей вершиной 3e06a5b9 и этим baseline в main были добавлены/обновлены 12 файлов. Самые крупные изменения этой mainline:
- security audit workflow и deduplication branch scans;
- единый static source audit RFS2;
- архитектурная память и Master/Development roadmaps;
- F2 fractal discovery как read-only source analysis;
- публичный lazy API для discovery, CLI, content digests, source identity, search/input budgets и корректное поведение при truncation;
- финальное уточнение provenance/residual contract;
- HEL DG04 installation/resume guide.

Это не одна новая модель или один encoder. Это интегрированная инфраструктурная точка с несколькими исследовательскими треками разной степени готовности.

### 32.2. Базовый бинарный формат .rfs2

**[CODE]** rfs2/format.py, writer.py, reader.py и codecs.py составляют отдельный single-model tensor archive:

- magic: RFS2 CRLF 1A LF;
- format version: major 2, minor 0;
- fixed header: 96 bytes, little-endian;
- header CRC32 расположен на byte offset 84;
- footer marker: RFS2END! плюс 32-byte SHA-256 digest;
- body состоит из canonical JSON manifest, encoded tensor chunks и canonical JSON chunk index;
- поддерживаемые dtype включают BOOL, signed/unsigned integer types и F16/BF16/F32/F64;
- базовые codecs: RAW и DEFLATE.

Format constants ограничивают manifest и index по 64 MiB, tensor entries — 2 000 000, chunks — 8 000 000. Writer по умолчанию использует chunk size 4 MiB и DEFLATE level 6.

RFS2Writer поддерживает как add_tensor() для уже материализованного буфера, так и add_tensor_stream() для последовательности byte blocks. Потоковый вход повторно режется на dtype-aligned chunks, считает tensor SHA-256, а физические identical chunks deduplicate по raw digest + codec. При ошибке добавления одного tensor Writer truncates spool до checkpoint и удаляет созданные для неудачного tensor chunks из индекса, чтобы можно было продолжить запись остальных корректных tensors.

Finalization собирает manifest/index, пишет body digest/footer во временный файл, вызывает flush()/fsync() и публикует через os.replace(). Это снижает риск частично записанного финального имени; само по себе это не доказывает crash durability на любой файловой системе или fsync каталога.

RFS2Reader проверяет header/CRC, геометрию секций, manifest/index schema, dtype/shape/nbytes, chunk IDs/offsets/ranges, ссылки tensors на chunks и footer marker. На каждом chunk decode проверяются SHA-256 и CRC32; целый tensor SHA проверяется при полном чтении. Полная body integrity проверяется отдельным вызовом verify_integrity() или verify_all(), а не только фактом успешного открытия Reader.

**Важный предел baseline:** Writer принимает любой положительный max_chunk_bytes, тогда как Reader default max_chunk_raw_bytes равен 64 MiB. Значит, caller может записать chunk больше 64 MiB и получить архив, который default Reader отклонит при metadata admission. Это несогласованность Writer/Reader контрактов; отдельный expected-failure test позднее зафиксирован в §30.

### 32.3. Два различных семейных формата: Family XOR и RFSRF1

**[CODE]** Baseline содержит два различных решения, которые нельзя объединять под словом Family.

**RFS2 Family XOR** находится в rfs2/family.py и хранится внутри стандартного .rfs2:
- вход — два Safetensors checkpoint: Base и Target;
- tensor names, dtype и shape должны полностью совпадать;
- физически сохраняются Base tensor и bytewise XOR Delta;
- metadata связывает logical tensor name, version labels, dtype/shape/size и Base/Target/Delta SHA-256;
- проверка реконструирует Target как Base XOR Delta по блокам и сверяет все три хеша;
- источник открывается read-only, чтение выполняется блоками, что позволяет не держать целиком два исходных checkpoint в Python heap.

Это строго LOSSLESS representation на уровне исходных bytes. XOR не является floating-point subtraction или обучаемым преобразованием; он сохраняет точные биты, включая special values и integer/bool payloads. На этой версии Family — пара Base/Target, а не общий произвольный N-version branching graph. Изменение tensor schema не поддерживается.

**RFS Recursive Family Graph RFSRF1** находится в rfs2/recursive_family.py и является отдельным .rfsrf container:
- magic RFSRF1 CRLF, собственный header/manifest/payload и SHA-256 footer;
- graph nodes: SPLIT, LEAF, XOR, REF;
- SPLIT рекурсивно разбивает tensor region;
- LEAF сохраняет RAW/DEFLATE tile с reversible transform;
- XOR восстанавливает Target region из Base и Delta;
- REF переиспользует уже существующий exact leaf;
- writer умеет принимать NumPy tensor pairs и Safetensors source slices;
- для leaf сравниваются reversible transforms и выбирается закодированный вариант; encoded leaf проверяется обратным decode и exact equality;
- reader проверяет footer/manifest, версии, graph DAG, offsets, shapes, dtype, hashes и может читать отдельные regions либо итерировать tensor blocks;
- RFSRecursiveFamilyRuntime использует persistent Reader и ограниченный LRU decoded-leaf cache; W16.2 может потреблять streamed rows/blocks для linear projections.

RFSRF1 на baseline также ориентирован на две версии base/target; он не является .rfs2 Family и не является .rfsrec. Append/N-version branching, cross-archive source anchors и полноценная serving publication в этом формате не следует считать реализованными на основании наличия graph reader.

**Отдельно .rfsrec:** rfs2/w16_recursive_codec.py реализует RFSRC1 recursive matrix codec с reversible transforms/leaf encoding и собственным reader/writer. Это третий самостоятельный форматный трек; он не заменяет .rfsrf и не входит автоматически в .rfs2 manifest.

### 32.4. Safetensors adapter и CPU streaming runtime

**[CODE]** rfs2/safetensors_adapter.py реализует:
- потоковый импорт Safetensors tensors в .rfs2;
- extraction одного tensor в raw bytes с JSON descriptor sidecar;
- сравнение исходного Safetensors с .rfs2 через tensor names, dtype, shape и SHA-256.

rfs2/runtime.py содержит CPU reference для линейной операции по Family chunks. Weight rows потребляются по мере прихода: chunk, который заканчивается посередине строки, удерживает ограниченный carry buffer; завершённый row block переводится в FP32 и передаётся в torch.nn.functional.linear. Полная weight matrix не собирается в памяти целиком.

Это не значит, что весь inference memory constant: runtime держит input tensor, bias целиком, список output blocks до torch.cat() и временный weight block. Это узкий streaming linear primitive, а не полный Transformer Executor, не KV-cache runtime и не serving server. Stored dtype остаётся прежним; FP32 — compute choice.

### 32.5. W15/W16 — resident model update path

**[CODE + DOC]** В baseline уже присутствуют W15 и W16 modules:
- W15 — развитие от low-level CPU/GPU operations к модельному execution path и GPT-NeoX/Pythia integration experiments;
- W16.0 — recursive codec и low-rank probe;
- W16.2 — загрузка model parameters из recursive family graph и streamed linear integration;
- W16.5 — adaptive batched delta application, decode workers и parameter-level validation atomicity;
- W16.6 — pinned host/device transfer;
- W16.7 — tiled GPU XOR application и adaptive decode worker scheduler;
- W16.8 — GPU-resident provenance/rollback path;
- W16.9 — chunk-level GPU SHA-256 trust/integrity path с sidecar metadata.

Архив и форматы для W16.5–W16.9 не меняются в каждом overlay; это runtime execution path поверх RFSRF1. W16.5 сначала готовит и проверяет отдельный tensor target до parameter.copy_(), W16.7 ускоряет XOR для resident CUDA parameters в ограниченных tiles, W16.8 сокращает host transfer в GPU-resident path, W16.9 проверяет независимые chunks на GPU и связывает их с ожидаемыми graph/source hashes.

**Граница:** параметр-level validation/rollback не равнозначен атомарной публикации целой версии модели для параллельных запросов. W16.2 legacy path поочерёдно изменяет параметры одного model object; immutable Serving Generation, request leases, multi-process convergence и durable commit — отдельные задачи. Детали доказательств и failed/passed stage boundaries приведены в §31; не повышать status до production только из-за наличия модулей W16.5–W16.9.

### 32.6. F2 Fractal Pattern Discovery в исходном main

**[CODE + DOC]** К baseline main относится rfs2/fractal_discovery.py — read-only analyzer для поиска потенциально повторяющихся/похожих блоков checkpoint weights. Публичный lazy API экспортирован из rfs2/__init__.py; CLI умеет открывать checkpoint/группы blocks, проверять источники и выдавать machine-readable discovery report.

F2:
- сравнивает точные совпадения по digest и затем bytes;
- строит дешёвые sampled/signature/LSH candidates для approximate shortlist;
- рассматривает ограниченные reversible source transforms;
- считает estimated storage cost, reference/residual overhead и отчётные метрики;
- имеет лимиты input bytes, block count, candidate count и pair evaluations; если поиск урезан бюджетом, report должен показывать search_truncated;
- использует provenance/checkpoint identity и region identity, чтобы не путать источники;
- интегрирует существующий W16 low-rank probe как отдельную диагностическую возможность.

**Главное ограничение:** F2 в baseline — анализатор, а не RFSRF2 writer. Он не пишет новый archive, не изменяет tensor, не запускает native operator и не доказывает runtime speedup. Approximate/controlled-loss candidates остаются analysis-only и без явного error budget не должны автоматически становиться encoder-eligible. Специфический roadmap на самой вершине помечает F2 как static prototype: реальные discovery reports и acceptance ещё не выполнены.

Не переносить в исходный baseline возможности F3 DOMAIN_REF/residual writer и F4 RFSRF3_APPROX_BLOCK/CPU operators: эти этапы находятся в более поздней отдельной feature-линии (§28).

### 32.7. HEL DG 0.4: что обещает guide и чего нет в main tree

**[DOC / NOT VERIFIED]** Собственный последний commit e82e996d добавил docs/architecture/HEL_DG_04_TRAINING_GUIDE_RU.md. Это инструкция по установке, возобновлению, мониторингу и восстановлению Windows DG 0.4 Adaptive Resource Executor, а не исполняемый DG04 trainer.

Guide описывает задуманное поведение:
- resource planner смотрит logical CPU/current load, доступную RAM, system commit и свободную CUDA VRAM;
- планирует до 75% текущего доступного resource budget на порцию документов;
- default worker mode — auto, число процессов ограничивается CPU/RAM;
- большие feature_weights не копируются в каждую worker DB, а разделяются как read-only на время порции;
- worker shards строятся параллельно, но canonical graph изменяется одним serial SQLite reducer;
- CUDA используется для sparse relation gradient chunks; tokenization, contexts и SQLite graph mutation остаются CPU;
- после порции сохраняется latest.rfs2, sidecar family/resource metadata и training log;
- recovery предписывает сохранить подтверждённый DG03 checkpoint с document cursor 8/57 и не продолжать из незавершённых DG02 shards.

Guide также различает Windows Job Object hard caps и soft admission-only режим; отсутствие Job Object enforcement нельзя считать установленным hard memory cap.

**Критический clean-checkout gap:** команды guide скачивают runtime-файлы из отдельной ветки feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28, включая HEL_DG_01…HEL_DG_04 scripts, config и rfs2/family_graph.py. Эти DG04 source files не входят в дерево main e82e996d. Поэтому из одного baseline checkout нельзя выполнить описанный DG04 pipeline без внешней загрузки указанной feature-ветки. Не путать наличие инструкции с наличием кода.

Документ прямо отмечает: программные тесты и обучение на целевой Windows-машине не запускались; совместимость Job Object, CUDA и долгосрочного reducer поведения требовала пользовательского запуска.

### 32.8. Что в baseline уже подтверждено и что оставалось открытым

**Подтверждено исходниками:**
- .rfs2 v2.0 container primitives, RAW/DEFLATE, chunk/tensor hashes и CRC;
- Safetensors streaming import/extract/compare;
- pairwise RFS2 Family Base + exact XOR Delta;
- отдельный RFSRF1 split/leaf/xor/ref graph и region Reader;
- W15/W16 CPU/GPU runtime modules до W16.9;
- read-only F2 discovery source, CLI and bounded search controls;
- HEL INT4/SM75 experiment materials and saved local A/B reports.

**Оставалось открытым или не подтверждено для этого baseline:**
- единый root tests/ suite отсутствует; тесты распределены по experimental workstreams;
- нет pyproject.toml/единого build manifest; нет standalone hel/ или core/mistral/ production package в tree;
- нет гарантии clean-checkout воспроизводимости HEL 3B application path;
- RFS2Reader использует общий seekable file handle/cursor и не объявляет compound seek/read/cache path thread-safe;
- RFSRecursiveFamilyReader также использует shared file handle/cache; отдельный concurrency acceptance на этом baseline не приведён;
- общий Serving Generation catalog/atomic model pointer, request-scoped Executor leases и multi-process recovery не приняты;
- F2 discovery не имеет воспроизводимых real-checkpoint acceptance reports;
- F3/F4 native compute, GPU domain-ref operations, token/context/KV-cache domains остаются roadmap, а не реализованным baseline;
- branch-specific security workflow для main завершился FAIL на 11 findings категории windows-user-path, найденных в DG04 guide. Значения путей в журнал не переносить; сам тип находок показывает, что guide был опубликован с локальными Windows path metadata и нуждался в sanitization.

### 32.9. Проверки и evidence на этой точке

**[NOT VERIFIED / CI]**
- Для commit e82e996d GitHub Actions API вернул один run Security scan (run ID 52264746268), завершившийся **FAIL**.
- В логе scanner сообщил 11 findings, все относящиеся к категории windows-user-path в docs/architecture/HEL_DG_04_TRAINING_GUIDE_RU.md. Конкретные значения не копируются в журнал.
- Этот workflow — security/privacy scan, а не Python unit tests, RFS2 round-trip suite или CUDA build.
- В корне нет выделенного test suite для всего RFS2; позднее отдельная ветка добавила focused core tests/workflow (§30).
- В DG04 guide tests/training on target Windows explicitly not run.
- Unified static source audit прямо указывает, что в пределах того аудита не запускались Python imports/tests, MSVC/NVCC compilation, CUDA tests или benchmarks. Это ограничение конкретного source-audit evidence, не утверждение, что никакие более ранние W15/W16 user runs вообще никогда не выполнялись.

### 32.10. Роль baseline в общей эволюции

Этот main snapshot — исходная интеграционная точка журнала, а не самая новая HEL модель. Последующие feature refs разошлись по разным направлениям: Dynamic Growth/DG05, HEL Fractal byte model, Fractal Instruct, RFS2-native HEL store, Elastic Fractal, Fractal F2–F4, INT4 CUDA и core validation CI.

При сравнении веток важно сохранять именно эту последовательность:
- сначала baseline RFS2 Archive / Family / RFSRF / W15–W16;
- затем F2 read-only discovery в mainline;
- затем отдельные Fractal F3/F4 и HEL model/graph branches;
- затем native HEL memory migration и новые serving/runtime experiments.

Состояния F3/F4 или HEL Fractal Instruct из поздних веток не являются свойствами main e82e996d. Аналогично, 20.64× INT4 user-run benchmark или W16.10-D/E prototypes не превращают baseline в production serving platform.

### 32.11. Проверенные источники

- [Исходный main baseline commit](https://github.com/YearOR365/RFS2_Prototype/commit/e82e996d08eee5ec06599114f98a0b285d45b56d0d8309b4a28ee347285ef5d6)
- [README RFS2](https://github.com/YearOR365/RFS2_Prototype/blob/main/README_RU.md)
- [Project Architecture](https://github.com/YearOR365/RFS2_Prototype/blob/main/docs/architecture/PROJECT_ARCHITECTURE_RU.md)
- [RFS2 Architecture Memory](https://github.com/YearOR365/RFS2_Prototype/blob/main/docs/architecture/RFS2_ARCHITECTURE_MEMORY_RU.md)
- [RFS2 unified static source audit](https://github.com/YearOR365/RFS2_Prototype/blob/main/docs/reports/RFS2_UNIFIED_STATIC_SOURCE_AUDIT_RU.md)
- [RFS2 development plan](https://github.com/YearOR365/RFS2_Prototype/blob/main/docs/roadmap/RFS2_DEVELOPMENT_PLAN_RU.md)
- [RFS2 master roadmap](https://github.com/YearOR365/RFS2_Prototype/blob/main/docs/roadmap/RFS2_MASTER_ROADMAP_RU.md)
- [Fractal weights/compute roadmap and F2 status](https://github.com/YearOR365/RFS2_Prototype/blob/main/docs/roadmap/RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md)
- [HEL DG 0.4 Windows training guide](https://github.com/YearOR365/RFS2_Prototype/blob/main/docs/architecture/HEL_DG_04_TRAINING_GUIDE_RU.md)
- [RFS2 binary format](https://github.com/YearOR365/RFS2_Prototype/blob/main/rfs2/format.py)
- [RFS2 Writer](https://github.com/YearOR365/RFS2_Prototype/blob/main/rfs2/writer.py)
- [RFS2 Reader](https://github.com/YearOR365/RFS2_Prototype/blob/main/rfs2/reader.py)
- [RFS2 Family XOR](https://github.com/YearOR365/RFS2_Prototype/blob/main/rfs2/family.py)
- [RFSRF1 Recursive Family Writer/Reader](https://github.com/YearOR365/RFS2_Prototype/blob/main/rfs2/recursive_family.py)
- [Safetensors adapter](https://github.com/YearOR365/RFS2_Prototype/blob/main/rfs2/safetensors_adapter.py)
- [CPU streaming runtime](https://github.com/YearOR365/RFS2_Prototype/blob/main/rfs2/runtime.py)
- [F2 read-only discovery module](https://github.com/YearOR365/RFS2_Prototype/blob/main/rfs2/fractal_discovery.py)
- [W16.5–W16.9 runtime source](https://github.com/YearOR365/RFS2_Prototype/tree/main/rfs2)


## 33. Сквозная сверка архитектур HEL: утраченные функции, линии замещения и порядок восстановления целостности

**Дата анализа:** 2026-12-31.  
**Основание:** сопоставлены 31 уникальное состояние refs, описанные в разделах 2–32, branch ancestry/compare links, исходные архитектурные документы Fractal 0.1 и Dynamic Growth F0, а также документы Instruct, FPM, AFCG, Learning Memory Evolution, RFS2-native graph и W16.10.  
**Тип записи:** аналитический синтез. В этом разделе исходники моделей не менялись; выводы не означают, что ветви объединены или приняты в main.

### 33.1. Итоговый диагноз

В репозитории развивались не одна последовательная реализация HEL, а несколько параллельных архитектурных линий с разными целями и несовпадающими контрактами. Их нельзя свести к одной цепочке «следующая версия заменяет предыдущую».

В исходных материалах следует различать два ориентира:

1. **HEL Fractal Learning Engine 0.1** — первый исполняемый прототип рекурсивной byte-модели. Один общий FractalComposer повторно используется в битовом дереве и дереве контекста; scale residual и node-local residual позволяют локально адаптировать разные масштабы и узлы. Обучение использует multi-scale next-byte loss. Это проверяемая гипотеза о рекурсивном вычислительном ядре, а не готовый общий помощник.
2. **HEL Dynamic Growth F0** — более широкий целевой контракт HEL: изменяемый граф представлений и знаний без обязательной фиксированной ширины/глубины; Episode, Concept, контекст, отношения, evidence/provenance, reuse, split/merge, lifecycle/forgetting, неопределённость и контролируемые мутации. Сам документ прямо обозначен как архитектурный контракт, а не код готовой системы.

Fractal 0.1 проверяет конкретный оператор. F0 задаёт системную архитектуру. Поздние ветви развивали генеративную языковую модель, графовую память и RFS2 storage преимущественно раздельно. Поэтому главный разрыв проекта — не отсутствие ещё одной оптимизации, а отсутствие завершённого контракта между когнитивным ядром, генератором, памятью и долговременным хранилищем.

**Текущее положение main:** на проверенной вершине main `0558aab16c1b` присутствуют RFS2 core/runtime и документация/артефакты аудита, но в дереве main нет активных исходников изученных HEL-моделей `hel/fractal_instruct.py`, `hel/elastic_fractal.py`, `hel/rfs2_graph.py` и исходного `experiments/HEL_FRACTAL_01_MODEL.py`. Feature-ветви фиксируют исследовательские состояния; их наличие в GitHub не означает, что эти реализации интегрированы или доступны из main.

### 33.2. Функции, которые были удалены или ослаблены в конкретных преемниках

| Функция/механизм | Что было в ранней линии | Что произошло позднее | Статус вывода |
|---|---|---|---|
| Узловая специализация рекурсивного оператора | Fractal 0.1 имела отдельные node-local residuals наряду с общим оператором и scale residuals | Финальная Fractal 0.2 сосредоточилась на общих source matrices и relation kernels, оставив небольшие level biases; прежние node-local residuals отсутствуют | Реально удалённый механизм в этой модели-линии; влияние на качество не измерено сравнительным экспериментом |
| Адресная адаптация контекста в Fractal 0.2 | Первая 200M-итерация имела low-rank факторы по 257 source addresses и low-rank operator corrections для уровней/отношений | Refactor удалил `leaf_domain_left`, `bit_shared_right`, `level_left`, `level_right` и position coupling; параметры стали глобально разделяемыми | Подтверждённое архитектурное упрощение/утрата адресной специализации, не доказанная регрессия качества |
| Multi-scale continuation objective | Fractal 0.1/0.2 обучали предсказание следующего byte на нескольких рекурсивных масштабах | Instruct сместила основную цель на masked assistant-answer bytes и EOS, используя prompt как conditioning context | Не случайная потеря, а сознательная смена обучаемого навыка; старый multi-scale objective не был сохранён как основной критерий Instruct |
| Чистая рекурсивная генерация без attention | В Fractal 0.1/0.2 рекурсивная композиция была центральным вычислением; Transformer-style attention отсутствовал | Instruct добавила causal multi-head attention, QKV, LayerNorm, FFN, embeddings и LM head вокруг FractalMerge | Fractal стала подсистемой контекстного представления внутри Transformer-подобного LM, а не единственным принципом генерации |
| Динамическая топология знания | F0 предусматривает reuse, split/merge, новизну, candidate mutation и lifecycle | DG_01 реализовал более узкое создание senses и повторяющихся ordered composites; полноценные Episode/Concept, MDL novelty, broad semantic mutation и rollback journal отсутствуют | Большая часть исходной функции осталась контрактом, а не runtime |
| Богатый контекст | F0 включает task/focus/entities/discourse/time/history/constraints/evidence | DG_01 реально использует document/paragraph/sentence и локальные dyadic lexical features | Контекст существенно уже целевого; не эквивалентен полноценному дискурсивному/событийному контексту |
| Межъязыковые Concepts | F0 допускает связывание разных языковых форм с одним понятием на основании ролей и evidence | DG_01 создаёт sense для конкретной surface form; надёжное cross-lingual concept induction не подтверждено | Незавершённая функция, а не удалённая реализованная функция |
| Доказательное reasoning/critic/uncertainty | F0 предусматривает supporting/contradicting evidence, калибровку неопределённости, independent checks и critic | Реализованные линии в основном обеспечивают retrieval, lexical relation scoring, validation gates и общий candidate scaffold | Целевая когнитивная способность не подтверждена; retrieval/validation не равны reasoning/critic |
| Контекст памяти в генераторе | Идея — устойчивый граф знаний и адресуемые эпизоды, которые генератор использует структурно | Instruct/Learning Memory Evolution передают отобранные предложения во внешний текстовый блок prompt | Функция частично вынесена во внешний retrieval; семантический граф не встроен в нейронные веса и не исполняется как reasoning engine |

**Ключевое уточнение:** формулировка «функция потеряна» в таблице означает, что она отсутствует в конкретном позднем преемнике или не реализована в итоговом runtime. Это не утверждение, что исходный код удалён из всех feature-веток. Также нельзя приписывать этим изменениям ухудшение качества без контролируемого A/B.

### 33.3. Что именно увело развитие от F0

1. **Фиксированная цель 200M.** Fractal 0.2 привязала архитектуру к ширине 4080 и примерно 200M параметрам. F0, наоборот, говорит, что число параметров — производная величина от реально используемых уникальных payloads, а не входной design target. В F0 отдельно запрещено назначать 200M или другую фиксированную величину целевым размером сети.
2. **Рост neural backbone вместо открытого роста доменов.** Instruct поддерживает append-only width/rank/depth growth и candidate gates. Это контролируемое расширение нейросети, но не динамическое рождение/разделение/объединение смысловых доменов по MDL/evidence.
3. **Смещение роли Fractal.** В Instruct FractalMerge формирует summary events для causal attention. Attention/FFN остаются основными neural modules; чистая рекурсивная модель перестаёт быть полной архитектурой генератора.
4. **Смена обучающей цели.** Assistant-target training полезен для инструкционного ответа, но заменяет исходный byte continuation/multi-scale learning как доминирующий training contract.
5. **Память стала внешним retrieval.** Dynamic graph подаёт предложения и evidence в prompt; модель не оперирует всем семантическим графом как встроенной структурой понятий/отношений.
6. **Разделение контуров без доказанной интеграции.** RFS2-native graph, Fractal Executor, memory retrieval и generation связываются в application code, но не образуют одну завершённую и принятую систему. Для ряда ветвей обучение, миграция, inference, benchmark или HEL-specific CI не выполнялись.

### 33.4. Карта замещения: что является преемником, а что — отдельной линией

| Линии/версии | Реальная связь | Что считать преемником |
|---|---|---|
| Fractal 0.1 → Fractal 0.2 shared-kernel 200M | Общая рекурсивная byte-мотивация, другая параметризация и contract; 0.2 не является обычным resume checkpoint 0.1 | Отдельная модельная итерация, не доказанная универсальная замена |
| Multi-Field 200M | Альтернативный вариант с множеством полей/адресных residuals | Не считать принятым преемником: линия остановлена до полноценного обучения/acceptance |
| DG_01 → DG_02 → DG_03 → DG_04 | Последовательная линия развития графовой памяти/обучения: worker isolation, reducer, очереди, checkpoints, resource planning | Да, это одна линия Dynamic Growth execution, но не нейросеть Fractal |
| DG_05 | Добавление read-only graph-link/text continuation и retrieval | Не заменяет полноценную causal LM и не доказывает свободную генерацию |
| DG_04 SQLite → RFS2-native graph | План и код перехода от SQLite canonical graph к typed RFS2 revisions | Целевая замена storage backend; полная физическая миграция и end-to-end acceptance не подтверждены |
| Fractal 0.2 / Elastic Fractal | Разные генеративные byte-архитектуры; Elastic имеет отдельные experts, embedding table и deterministic language routing | Альтернативная модельная гипотеза; не считать Elastic версией 0.2 |
| Elastic Fractal → Fractal Instruct | Instruct branch ответвилась от Elastic tip в Git, но добавила отдельную causal instruction LM и другой model/checkpoint contract | Git-родство не означает сохранения Elastic model architecture; это отдельный генеративный runtime |
| Instruct v1 → full-data-fast → adaptive-batch → aggressive-batch | Общая модельная линия; эволюция coverage, resume, validation и batch calibration | Последовательные варианты одного Instruct training lineage |
| FPM / Tile Fusion / Selected Event Projection | Меняется представление префикса, event layout и вычислительный путь; tensor shapes в FPM не менялись | Оптимизации той же Instruct, не новая модель и не возвращение к Fractal 0.1 |
| AFCG / Learning Memory Evolution | Планирование capacity/corpus и внешняя долговременная память вокруг Instruct | Надстройки/подсистемы; neural model architecture в основном не заменяют |
| F2 / F3 / F4 | Discovery, lossless reference/transform и controlled-loss compute prototypes для хранения/весов | Отдельная RFS2 weight/compute линия; это не семантическая память HEL и не готовый Fractal executor |

### 33.5. Восстановление целостности: рекомендуемый технический порядок

Порядок сформирован по зависимостям и риску, а не по простоте реализации. Это рекомендации к будущему плану работ, не выполненные изменения.

**P0 — зафиксировать архитектурный целевой контракт.**
- Утвердить границы HEL Cognitive Core, Fractal/Language Executor, Semantic Memory, RFS2 storage/runtime и Critic/Evaluator.
- Явно решить, является ли целевой генератор чисто рекурсивным, Instruct/attention или набором сменных executors; не называть одну модель преемником другой без сравнительной приёмки.
- Зафиксировать, какие F0-инварианты обязательны: переменная структура, отсутствие заданного target parameter count, evidence/provenance, разделение storage/compute/cognition.

**P1 — вернуть минимальное семантическое ядро F0.**
- Ввести полноценные Episode и Concept с source identity, byte spans, provenance, validity и временными атрибутами.
- Реализовать межъязыковые Concept links, ролевые/событийные связи, task/focus/discourse context.
- Реализовать proposal → independent evidence → accept/reject → versioned commit для reuse/split/merge/new domain.
- Добавить uncertainty/abstention, contradiction tracking и независимый critic/evaluator.
- Сохранить уникальные исходные evidence; forgetting/GC проводить только через lifecycle/reachability, не как эвристическое удаление знаний.

**P2 — зафиксировать генератор и провести честное сравнение модельных линий.**
- Сопоставить Fractal 0.1, Fractal 0.2, Elastic и Instruct на одинаковых хешированных корпусах, фиксированных split и едином hardware profile.
- Отдельно измерять RU/EN/ZH; byte loss, instruction-answer quality, semantic relation tasks, ambiguity, transfer, provenance-grounded QA, uncertainty и regression.
- Сравнить ablation локальных residuals и address factors на идентичных данных/шаге/бюджете, чтобы проверить цену их удаления.
- Добавить независимый final test, не использовать sampled validation как доказательство качества.
- До выбора архитектуры не оптимизировать под условный размер параметров или отдельный benchmark.

**P3 — закрыть RFS2-native migration и долговременную память.**
- На реальном SQLite snapshot выполнить read-only parity audit до/после миграции: domain IDs, relations, evidence, contexts, source hashes, byte offsets и sparse weights.
- Подтвердить queue/cursor resume, dataset transitions и graph retrieval.
- Реализовать streaming compaction/retention и измерить read amplification/RAM на длинных lineage.
- Устранить повторное чтение JSONL очереди с начала для каждого batch; сохранить устойчивый byte offset/cursor и доказать корректность resume.
- Не удалять legacy SQLite/архивы до подтверждённой parity и восстановления из RFS2.

**P4 — обеспечить атомарную публикацию и concurrency correctness.**
- Интегрировать ServingGenerationRuntime с фактическим production Executor и private Target model.
- Проверить конкурентных readers, Reader seek/read/cache safety, cancellation, rollback, idempotent retirement и cleanup retry.
- Доказывать snapshot visibility: старый запрос видит Base, новый — Target; частичное обновление модели недопустимо.
- Прогнать fault matrix в реальном W16.5–W16.9 path, а не только на изолированных coordinator prototypes.

**P5 — закрыть core correctness/security/CI.**
- Согласовать Writer chunk-size policy с Reader limits или требовать явный matching reader budget; покрыть round-trip на boundary values.
- Расширить path filters GitHub Actions для writer/reader/format/codecs и HEL/RFS2 integration surfaces.
- Устранить чувствительные локальные metadata/path findings в tracked files и report artifacts; повторить сканирование всех refs.
- Сделать source pins неизменяемыми на уровне конкретного commit SHA и обеспечить, чтобы CI действительно запускал tests, а не завершался до checkout/test.
- Сформировать единый минимальный тестовый набор: format integrity, lineage, migration parity, model checkpoint/resume, generation, memory, publication/concurrency.

**P6 — только после этого: сжатые веса, F4/F5, GPU и perf.**
- Сначала завершить F3/F4 round-trip/quality contracts и реальные тесты; не считать approximate tensor error гарантом network output quality.
- Не смешивать F2 discovery shortlist с encoder, DOMAIN_REF со смысловой идентичностью или компактное хранение с ускорением FLOPs.
- F5 GPU kernels и F7 global planner остаются будущими стадиями; INT4 CUDA runtime является отдельным экспериментом и не подтверждает ускорение/приёмку HEL Fractal.
- Оптимизировать уже выбранный и проверенный executor, а не использовать GPU/perf эксперименты как замену незавершённому когнитивному ядру.

### 33.6. Целевая карта ролей для дальнейшего проектирования

Предлагаемое разделение ответственности (не описание уже завершённой интеграции):

- **HEL Cognitive Core:** цель запроса, контекст, понятия, отношения, provenance, evidence, противоречия и неопределённость.
- **Fractal/Language Executor:** сменный вычислительный и генеративный backend; рекурсивная композиция должна быть самостоятельной проверяемой гипотезой, а Instruct/attention — отдельной альтернативой.
- **Semantic Memory:** долгоживущий граф Episode/Concept/relations/evidence, retrieval и versioned mutation lifecycle. Retrieval не должен подменять reasoning.
- **Critic/Evaluator:** независимая проверка ответа, candidate и изменения графа; safety/quality/regression/resource gates.
- **RFS2:** immutable payloads, revisions, tensor lineage, provenance, integrity, recovery и bounded lazy access; RFS2 не должен сам становиться семантическим интерпретатором.
- **Serving Runtime:** private candidate construction, atomic generation publication, request leases и deferred retirement.

### 33.7. Практические оговорки и открытые риски

- Этот синтез построен по изученным branch-tip состояниям и зафиксированному на 2026-12-31 составу refs. Позднее изменившиеся refs требуют нового аудита.
- Наличие кода не равно успешному runtime. Для Fractal 0.2, Elastic и Dynamic RFS2-native ряда обязательные целевые training/migration/generation/benchmark проверки не подтверждены.
- Full-data validation Instruct — сильнее sampled monitor, но не независимый третий final test set; целевые Windows/GPU training acceptance не доказаны.
- FPM/Selected Event Projection меняют вычислительный путь, но не возвращают удалённые node-local/address residuals и не превращают attention в семантическую память.
- W16.10 содержит реальные частичные fault probes и полезные serving prototypes, но не закрывает атомарность конкурентного inference и полную production integration.
- В RFS2 Core известен Writer/Reader chunk limit mismatch; CI path coverage неполная; security scan общего W16.10 state завершился с findings локальной metadata.
- Следовательно, нельзя объявлять весь проект прошедшим интеграционные тесты или любую из модельных линий безусловно принятой.

### 33.8. Основные документы для продолжения работы

- [HEL Fractal Learning Engine 0.1](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-training-prototype-2026-12-27/docs/architecture/HEL_FRACTAL_LEARNING_ENGINE_RU.md)
- [HEL Dynamic Growth F0 — архитектурный контракт](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-dynamic-growth-design-2026-12-27/docs/architecture/HEL_FRACTAL_DYNAMIC_GROWTH_RU.md)
- [HEL Fractal 0.2 shared-kernel model](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-rfs2-native-200m-2026-12-27/experiments/HEL_FRACTAL_02_200M_MODEL.py)
- [HEL Fractal Instruct model](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-instruct-rfs2-2026-12-28/hel/fractal_instruct.py)
- [HEL Dynamic RFS2-native graph](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-dynamic-rfs2-native-integration-2026-12-28/hel/rfs2_graph.py)
- [HEL Elastic Fractal model](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-elastic-fractal-rfs2-native-2026-12-28/hel/elastic_fractal.py)
- [HEL Learning Memory Evolution](https://github.com/YearOR365/RFS2_Prototype/blob/feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30/docs/architecture/HEL_FRACTAL_LEARNING_MEMORY_EVOLUTION_RFS2_RU.md)
- [F2–F4 Fractal weights/compute roadmap](https://github.com/YearOR365/RFS2_Prototype/blob/feature/fractal-pattern-discovery/docs/roadmap/RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md)
- [W16.10 Runtime Hardening report](https://github.com/YearOR365/RFS2_Prototype/blob/3e06a5b9fb03425c0d6ea65733a406a62ff6d6a626521cad6b49189cca9d1552/docs/reports/w16_10/W16_10_RUNTIME_HARDENING_RU.md)

**Рабочая опора для следующих проходов:** считать §33 сводным архитектурным ориентиром; при изменении кода проверять его выводы против конкретной ветки/commit, помечать решения как сохранённые, заменённые или не реализованные и не смешивать экспериментальную линию с принятой реализацией.


## 34. HEL Fractal Text 0.1 — перенос исходного фрактального ядра в канонический main

**Дата:** 2026-12-31.  
**Базовый main commit:** `0df346c3734871d9f8cd2d518ce3909a11df271574167e1f275d34fb7e7a21fc`.  
**Источник архитектуры:** feature commit `bc811c7204563936c0adabe86401a25e4cb34cf91c67dfa665f59c55b428fe37`, описанный в §2.  
**Статус:** первый исполняемый Fractal byte-model baseline интегрируется в main; язык/качество, длительное обучение и пользовательский GPU пока не приняты.

### 34.1. Прямая преемственность

Вместо создания очередной feature-ветки исходная Fractal Learning Engine 0.1 переносится в канонический main как пакет `hel/`. Кодовая линия берётся непосредственно из проверенной версии §2, сохраняя её историю и формулировку архитектуры. Исторические ветки не объявляются слитыми целиком; в main переносится указанный минимальный модельный/runtime subset.

### 34.2. Сохранённые механизмы

- Каждый UTF-8 byte раскладывается на восемь упорядоченных binary leaves.
- Один общий FractalComposer повторно используется на каждом bit/context tree scale.
- Left/right/cross дочерние сигналы различаются; cyclic channel shifts 1/3/5 и tanh остаются частью оператора.
- Scale residuals и node-local residuals присутствуют в bit-tree и context-tree.
- 256 byte prototypes строятся тем же рекурсивным кодером; отдельной обучаемой byte embedding table и dense trainable linear LM head нет.
- Categorical cross-entropy измеряется на рекурсивных spans 1,2,4,..., context_bytes.
- FractalGraphFlow использует прямое обновление градиента и отдельные правила для shared/scale/node residuals; Adam/AdamW и их moment buffers отсутствуют.
- Генерация autoregressive: модель предсказывает следующий raw byte; checkpoint — RFS2 2.0.

### 34.3. Фактические ограничения первой mainline реализации

Это честная исходная версия 0.1, а не уже завершённая динамическая система:
- context_bytes должен быть степенью двух, не меньше 8;
- width ограничен исходной конфигурацией 16–512;
- число scale и node residuals следует конфигурации и заранее построенному tree;
- нет автоматического добавления/слияния полей, candidate quarantine или topology rewrite.
Эти пределы являются пробелом реализации, а не окончательным архитектурным целевым контрактом. Следующий этап должен снимать их через доказуемый context curriculum и безопасный рост topology, сохраняя общий оператор.

### 34.4. Состав mainline пакета

- `hel/fractal_text.py` — перенесённый HELFractalConfig / HELFractalModel / FractalComposer / RFS2 model loader.
- `hel/__init__.py` — package entrypoint.
- `experiments/HEL_FRACTAL_01_MODEL.py` — backward-compatible import shim для исходных trainer/generator entrypoints.
- `experiments/HEL_FRACTAL_01_BUILD_DATA.py` — document-level RU/EN/ZH UTF-8 byte corpus builder с SHA-256 metadata.
- `experiments/HEL_FRACTAL_01_TRAIN.py` — FractalGraphFlow trainer и RFS2 latest/best checkpoints с RNG + dataset provenance.
- `experiments/HEL_FRACTAL_01_GENERATE.py` — raw-byte text generation.
- `experiments/HEL_FRACTAL_01_GTX1650.json` — исходная конфигурация обучения.
- `experiments/tests/test_hel_fractal_text.py` — new CPU tests для forward, multi-scale loss/gradients и RFS2 checkpoint roundtrip.
- `.github/workflows/hel-fractal-text.yml` — targeted CPU workflow; проверка фактического run ещё требуется.

### 34.5. Evidence и нерешённые вопросы

Исходный feature source документирует 23,425 параметров для width=128/context=128 и отмечает, что обучение на пользовательской GTX1650 и тесты при добавлении прототипа ранее не выполнялись. Этот факт сохранён: конфигурация GTX1650 не является benchmark или доказанным optimum. После переноса обязательны:
1. получить реальный GitHub Actions run и разбирать каждую ошибку;
2. долгий train на разрешённом корпусе, с отдельными RU/EN/ZH validation и untouched test;
3. измерить loss per scale, generation quality, throughput, wall-clock, RAM/VRAM, сохранение/resume;
4. сравнить node/scale residual ablations и одинаковый data split с альтернативными model lineages.

### 34.6. Следующее развитие по §33

1. Снять ограничение фиксированного power-of-two context; ввести streaming/prefix state с context curriculum.
2. Перевести scale/node residuals в адресуемую динамическую topology, где новые параметры появляются только для реально принятых структур.
3. Реализовать field growth как изолированный candidate: freeze backbone → candidate-only train → independent full validation/test → accept или quarantine/rollback.
4. После текстового baseline восстановить F0 semantic core: Episode/Concept, relationships, provenance/evidence, contradictions, uncertainty, reuse/split/merge/forgetting и independent Critic.
5. Только затем расширять executor на audio perception/speech synthesis, image understanding/generation и temporal video; каждому modality нужны собственные quality, correctness и latency gates.

**Рабочее правило:** §33 — архитектурный compass, §34 — точная текущая mainline implementation state. Не называй незакрытые динамику, semantic memory, multimodality, real-time или GPU training реализованными.



## 35. HEL Fractal Text 0.2 — потоковый контекст и расширяемая топология в main

**Дата:** 2026-12-31.  
**Базовый main commit:** cfa04753d7bf37850b09b2f3071c5443a0ce7567bbad9d3710be0df539c238a6.  
**Статус:** продолжение §34 в той же канонической линии; реализовано расширение контекста и каналов, но ещё не принято по quality benchmark.

### 35.1. Сохранение исходной модели

- Сохранён HELFractalModel из §34: бинарные byte leaves, общий FractalComposer, scale residuals, byte/context node residuals, recursive byte prototypes, multi-scale categorical byte objective.
- Не добавлялись Transformer, attention, QKV, BPE, embedding table или dense LM head.
- Сохранён RFS2 checkpoint loader и прежние имена обучаемых параметров. Для конфигураций §34 с power-of-two context/width прежние tensor shapes и compute graph manifest остаются прежними; обратную совместимость старых checkpoint необходимо дополнительно проверить реальным roundtrip из существующего архива.

### 35.2. Убраны прежние искусственные ограничения

- context_bytes теперь принимает любую положительную длину; многомасштабная цель использует полные spans 1, 2, 4, …, а неполные пары дерева заполняются нулевым правым ребёнком.
- Для неполных длин добавлена root-loss по полному context window, чтобы обучать реальное состояние после последнего байта, а не только ближайший меньший power-of-two prefix.
- Context capacity растёт геометрически до следующей степени двух только когда реально поступает более длинный контекст. Это allocation strategy, а не архитектурный max length.
- Число уровней вычисляется из фактической ёмкости; width больше не имеет верхнего предела (сохранён нижний порог 8 для разных channel rolls).
- grow_width(new_width) расширяет channel space, копирует все существующие значения в старые каналы, инициализирует новые каналы и residuals. Это структурная операция, не гарантирующая улучшения; выполнять её можно только на отдельном candidate.

### 35.3. Потоковое дерево для генерации

- HELFractalStreamState реализует binary-carry context tree: новый байт кодируется один раз; полные соседние поддеревья объединяются сразу; живые partial subtrees занимают O(log n) состояний.
- Для получения root незавершённый правый путь дополняется нулевыми дочерними узлами с тем же shared composer и соответствующими node residuals.
- next_byte_logits_from_state использует persistent state. Generator больше не обрезает prompt до последних context_bytes; каждое новое значение добавляется в состояние инкрементально.
- Контекстная node-residual ёмкость всё ещё растёт вместе с числом адресуемых узлов. Поэтому O(log n) относится к live stream state, а не к полному размеру обучаемых residuals или checkpoint.

### 35.4. Проверки и CI

- Добавлены тесты для ragged context длины 9, потокового/batch equivalence после роста за исходную ёмкость и расширения width до 520 каналов.
- SHA-256 CI checkout уже переведён предыдущим commit на загрузку main source snapshot через authenticated GitHub API; не переписывать этот механизм обратно на actions/checkout с SHA-1 init.
- На момент этого изменения Actions CPU workflow запущен для предыдущего исправления, но этот commit должен запустить новый run. Только completed successful run подтверждает тесты.

### 35.5. Что всё ещё не сделано

1. Нет candidate-growth controller: baseline freeze, candidate-only training, independent RU/EN/ZH validation, untouched test, resource budget и accept/quarantine/rollback.
2. Рост width не автоматизирован по novelty/capacity signals и не доказал прирост качества; новые каналы требуют отдельного обучения.
3. Context node residuals выделяются по адресам дерева и могут расти линейно с числом context nodes; нужен эксперимент со sparse/typed field residuals и оценкой read/write cost.
4. Не доказаны длительное обучение, качество генерации, GPU/GTX1650 throughput, память, resume на растущей топологии или превосходство над другими линиями.
5. Нет F0 semantic Episode/Concept graph, provenance-aware reasoning, Critic, contradiction/uncertainty loop, audio/speech/image/video pathways и real-time multimodal runtime.

**Следующий рабочий этап:** candidate-growth controller поверх этой модели; никогда не переписывать baseline weights на месте. Сначала измерить baseline, затем обучить изолированного кандидата с изменённой топологией и опубликовать его только после независимого accept gate.



## 35.6. Исправление первой CI-ошибки stream-state

Первый run для §35 (Actions run 53026827452) завершил compileall успешно; 6 тестов прошли, 1 потоковый тест упал до проверки численного equivalence из-за неверного keyword argument в трёх вызовах _compose_context_pair (передавалось level вместо scale). Исправлены все три вызова. Это API wiring defect в новом stream-state, не отказ алгоритма; повторный run обязателен.



## 35.7. Trainability after inference-time topology growth

Generation uses `torch.inference_mode()`; context capacity can grow during prompt ingestion or during byte-by-byte decoding. PyTorch tensors allocated while inference mode is active are inference tensors and are not suitable as newly trainable parameters in later fine-tuning. `_ensure_context_capacity` now temporarily disables inference mode only during topology allocation, then returns to the caller's mode. A regression test grows a short-context model to 37 bytes under inference mode, checks that all parameters remain normal tensors, then backpropagates through a longer-context loss and verifies gradients on dynamically added context residuals.

The added test is deliberately separate from the generation equivalence test. It checks a lifecycle property: inference must not silently poison future learning. The current successful run 53027061869 tested the earlier candidate controller/trainer additions and the existing 7 tests; this new regression requires its own Actions run.



## 36. HEL Fractal Text 0.3 — документно-изолированная эволюция кандидатов

**База main:** eb39bb4c58e5f0f0add2971a2d8f65b5c32fd06f587482a6825df759a6bf5ac8.  
**Статус:** добавлен механизм обучения структурного кандидата и независимого multilingual acceptance; длительная эволюция и реальные benchmark ещё не выполнены.

### 36.1. Корпус с тремя независимыми split

- Dataset builder выпускает `HEL-FRACTAL-BYTE-DATA-v2`: train, validation и untouched test для каждого языка RU/EN/ZH.
- Split выполняется по документам. Документы с идентичным SHA-256 содержимого группируются и остаются в одном split, чтобы не допустить прямого duplicate leakage.
- Trainer принимает как старый v1, так и новый v2 формат. Evolution runner требует v2 и не принимает обычный train/validation-only corpus.
- При меньшем чем три количестве уникальных документов на язык builder отказывается собирать корпус вместо ложного заявления о независимом test.

### 36.2. Candidate-only learning

- Новый `experiments/HEL_FRACTAL_01_EVOLVE.py` загружает RFS2 baseline и вычисляет SHA-256 checkpoint + digest всех параметров.
- Baseline копируется; `grow_width` вызывается на candidate. Только candidate получает градиенты и FractalGraphFlow updates.
- Есть оценка памяти parameter + gradient state и лимит, заданный пользователем; CUDA peak allocation записывается отдельно.
- Для baseline/candidate создаются одинаковые фиксированные validation windows для RU/EN/ZH. Validation gate требует среднего улучшения и соблюдения per-language regression bounds.
- При провале validation test не открывается. При успехе validation atomically резервируется одна проверка test на сочетание baseline checkpoint SHA и dataset manifest SHA. Повторное открытие того же test для другого кандидата запрещено.
- На untouched test baseline и candidate получают те же окна; test gate запрещает per-language и mean регрессию выше установленного допуска.
- Кандидат всегда сохраняется отдельно: `accepted.rfs2` или `quarantine.rfs2`; baseline не перезаписывается. В RFS2 manifest добавляется evolution metadata, отдельно пишется полный `evolution.json`. Автоматическое serving/pointer promotion не выполняется.

### 36.3. Семантика принятия и пределы

- Acceptance означает улучшение byte-level continuation loss по заданному протоколу. Это ещё не доказательство лучшей языковой генерации, semantics, reasoning или transfer.
- Ширина пока растёт по явной команде пользователя (target width), а не автоматически по novelty/capacity signals.
- Candidate controller пока меняет channel width; semantic fields, split/merge concepts, sparse residual allocation и critic ещё не реализованы.
- Повторяемые эволюционные попытки должны использовать новый корпус с новым untouched test; иначе acceptance loop начинает косвенно подгоняться к контрольной выборке.
- Никакой model checkpoint не становится production/serving generation автоматически.

**Проверки:** добавлены тесты three-way document split, duplicate-safe provenance и multilingual gate. Обязателен полноценный CPU workflow, включая train→RFS2 checkpoint→resume integration, candidate gate tests и compileall.



## 36.1. Интеграционный тест candidate-only / quarantine

Добавлен end-to-end CPU regression: после настоящего build-data → train → RFS2 checkpoint → resume сценария загружается baseline, выполняется одна итерация обучения кандидата с width=17, ставится заведомо строгий validation gate и проверяется quarantine. Тест проверяет, что исходный checkpoint остался побайтно неизменным, candidate RFS2 читается обратно, evolution metadata содержит исходный baseline SHA, а untouched test не резервируется и не читается при провале validation. Отдельный тест подтверждает, что claim одного baseline/test pairing нельзя открыть дважды.



## 36.2. Интеграционный тест: исправление fixture threshold

Первый run для полного candidate runner завершил compileall и 10 из 11 тестов успешно. Сам evolve runner отказал до запуска candidate потому, что интеграционный fixture передал `--min-validation-improvement=0.99`, превышающее штатный верхний лимит 0.5. Это намеренный input validation runner, а не модельная ошибка. Fixture скорректирован на максимально строгий допустимый порог 0.5; после этого тест должен проходить полный candidate train/quarantine/RFS2 сценарий.


## 37. HEL Fractal Text 0.3 — усиление защиты untouched-test и end-to-end acceptance

Дата: 2026-12-31.  
База main: 0af31c2cfb43369906bac9c5fed63c96b9f4ad59b5b2915759df4e862f01f2b3.  
Тип изменения: correctness/security tightening текущего §36; новую модель и ветку не создаёт.  
Статус: добавлены код и end-to-end regression; конкретный Actions run этого commit требуется проверить.

### 37.1. Одноразовый test — на весь dataset, а не на пару checkpoint/dataset

В §36 claim filename был связан одновременно с SHA baseline и SHA dataset. Это оставляло лазейку: принятый candidate мог стать новым baseline, получить новый checkpoint SHA и открыть тот же untouched test повторно. Повторные поколения постепенно использовали бы test как tuning signal.

Исправлено:
- claim file теперь адресуется только SHA-256 dataset manifest;
- policy — ровно одно test-opening для всего manifest вне зависимости от baseline checkpoint и candidate width;
- после любого открытия test тот же dataset manifest нельзя использовать для дальнейшего evolution, включая новый baseline;
- если validation не прошла, test не загружается и claim не создаётся;
- для следующего evolution требуется новый документно-раздельный набор и новый manifest SHA.
Claim создаётся через exclusive file creation open("x"), поэтому два конкурирующих процесса не могут одновременно зарезервировать один manifest. Файл claim должен сохраняться вместе с dataset; его удаление вручную обходит одноразовую политику.

### 37.2. Проверка symlink до canonicalization

Evolution runner раньше проверял is_symlink() уже после Path.resolve(), когда ссылка могла быть превращена в путь целевого файла. Проверка перенесена до resolve для baseline checkpoint, dataset directory и candidate output directory.

### 37.3. Интеграционный тест evolution runner

Расширен tiny-corpus train/checkpoint/resume test:
1. Кандидат, проваливший validation, сохраняется в quarantine; test claim отсутствует.
2. Успешный validation candidate оценивается на untouched test и принимается только при отсутствии mean/per-language регрессии.
3. Проверяется сохранность исходного baseline checkpoint по SHA-256 и неизменность baseline parameter digest.
4. Проверяется RFS2 metadata accepted candidate и единый claim-файл dataset_manifest_sha256.json.
5. Попытка открыть тот же manifest с другим baseline SHA отвергается.

Числа validation/test в CPU integration test подменяются deterministic fake evaluator только для проверки orchestration, переходов и изоляции. Это не benchmark языкового качества. Настоящие loss значения на реальном корпусе и пользовательском GPU остаются отдельным исследованием.

### 37.4. CI provenance

HEL Fractal workflow загружает source archive по GITHUB_SHA, а не по mutable main. Каждый run тем самым привязан к commit, который его инициировал. Успех подтверждается только по завершённому workflow этого конкретного SHA.

### 37.5. Оставшиеся ограничения

- Width proposal всё ещё задаётся явно аргументом --width; автоматического novelty/capacity trigger нет.
- Candidate evolution меняет только width, а не рождает/делит/сливает semantic fields.
- Acceptance — только byte-continuation objective gate; он не доказывает text quality, reasoning, semantic grounding или transfer.
- Нет F0 Episode/Concept memory, provenance-aware reasoning, Critic/uncertainty/contradiction loop, audio/speech/image/video или real-time multimodal runtime.
- Нет автоматического serving promotion; accepted checkpoint предназначен для ручного review и отдельного управляемого ввода.

Следующий приоритет: после прохождения этого end-to-end теста провести контролируемое реальное RU/EN/ZH candidate-evolution на пользовательском корпусе; сохранить baseline/candidate logits/loss, sample generations, throughput, RAM/VRAM, wall time и resource budget. Затем строить adaptive proposal controller над уже проверяемым gate, не открывая один и тот же holdout повторно.



## 37.6. Quarantine after holdout consumption and stream hot-path cost

- Evolution runner теперь перехватывает duplicate dataset-level test claim: если новый кандидат прошёл validation, но test manifest уже использован, сохраняет его как quarantine с `test_opened=false`, не читая test и не завершая процесс без артефакта.
- Candidate output запрещён внутри immutable dataset directory; baseline/data/output symlink checks выполняются до canonical path resolution.
- Добавлен интеграционный тест второго поколения: оно проходит validation, но получает quarantine из-за уже использованного dataset holdout; baseline RFS2 остаётся побайтно неизменным.
- `_ensure_context_capacity` проверяет required length прежде чем переключать `inference_mode(False)`; обычный append уже выделенного контекста не входит в дополнительный context manager на каждом байте.


## 38. HEL Fractal Text 0.3 — test claim привязан к исходным документам, а не к split manifest

**Дата:** 2026-12-31.  
**База main:** 468fb7fc2cd1a54019edaaf51102de855c73ee8ec73a93b32018e787e45e25a2.  
**Тип изменения:** дополнительное ужесточение holdout lifecycle после §37; архитектуру модели не меняет.  
**Статус:** код и regression добавлены; Actions данного commit должны завершиться успешно.

### 38.1. Причина

Одного dataset manifest SHA недостаточно: при повторной сборке того же набора документов с другим seed или другими val/test fractions metadata SHA меняется, хотя исходные документы те же. Это позволило бы многократно переоткрывать прежний holdout после новой случайной разбивки.

### 38.2. Новая идентичность корпуса

Добавлен dataset_corpus_fingerprint(metadata):
- обходит source_files каждого train/validation/test split;
- собирает уникальные пары (language, source_sha256);
- не включает split label, seed, output path или checkpoint SHA;
- сортирует inventory и вычисляет SHA-256 canonical representation.

Test claim теперь адресуется этому fingerprint. Параметры baseline SHA и manifest SHA сохраняются в самом claim как provenance, но не участвуют в имени файла. Поэтому тот же language-tagged source corpus нельзя повторно открыть после смены random seed, распределения split, candidate width или baseline model generation.

### 38.3. Проверка повторной разбивки

Расширен CPU e2e: после успешного candidate gate train и test source inventories меняются местами в копии metadata. Dataset manifest при этом другой, но corpus fingerprint остаётся прежним; новая попытка claim с другим baseline SHA и другим manifest SHA обязана быть отклонена.

### 38.4. Ограничения

- Claim registry хранится внутри каталога dataset. Удаление registry или перенос корпуса без него обходит локальную одноразовую политику; для долгосрочного/командного применения нужен внешний append-only registry.
- Fingerprint использует SHA исходных файлов, поэтому правки содержимого создают новое corpus identity; проект не пытается автоматически семантически распознавать переписанные дубликаты.
- Сам claim блокирует повторное открытие, но не заменяет независимую проверку реального качества модели.



## 39. HEL Fractal Text 0.3 — автоматическое предложение роста каналов

**База main:** 789476cb94b53b78c0cb582715fa23d29b932369dd2a06be33722be50bd6d89e.  
**Тип изменения:** продолжение §36–§38 в том же canonical mainline; отдельной модели или ветки не создаёт.  
**Статус:** proposal policy и regression tests добавлены; ожидают проверки Actions на этом commit.

### 39.1. Автоматический proposal

- `--width` у evolution runner теперь необязателен. Без него определяется `target_width = max(current_width + 1, ceil(current_width × growth_factor))`.
- Default `growth_factor=1.25`; доступная настройка `--growth-factor` лежит в диапазоне 1.01–4.0.
- Явный `--width` остаётся override для абляций и сравнительных прогонов.
- Предложение фиксируется в RFS2 evolution metadata и `evolution.json`: mode, factor, target width.
- Это одна геометрическая эвристика для старта адаптации, не обученная policy и не утверждение, что всякое расширение полезно.

### 39.2. Ограничения

- Истинный потолок задаётся physical RAM/VRAM, параметрами/градиентным состоянием и явным resource budget; глобального архитектурного max width нет.
- Любой proposal остаётся candidate-only. Baseline не изменяется.
- Validation и document-corpus fingerprint one-time test claim продолжают действовать; неуспешный/повторный кандидат сохраняется в quarantine.
- Дальнейший шаг — заменить или дополнить геометрическую эвристику наблюдаемыми сигналами saturation residual gradients, channel utilization и validation plateau; измерить их на одинаковом корпусе и hardware.



### 39.3. Результат первого CI и корректировка fixture

Первый run для commit `6406f9c` подтвердил автоматическую арифметику: при принятом baseline width=17 candidate получил width=22 и сохранил `growth_proposal.mode=automatic_geometric`. Тест упал позже, потому что deterministic mock evaluator во втором цикле по-прежнему считал baseline только модель ширины 16; promoted baseline ширины 17 ошибочно получал candidate metrics, и validation останавливал сценарий до holdout-claim ветки. Исправлен mock: ширины 16 и 17 служат baseline в своих циклах, более широкие кандидаты получают улучшенные тестовые метрики. Это исправление тестовой фикстуры, не алгоритма предложения ширины. Следующий CPU run должен проверить, что width 17 → 22 проходит validation, но затем уходит в quarantine без повторного открытия уже использованного source-corpus holdout.



### 39.4. Исправление deterministic evaluator fixture

Второй run на commit `7f910ff` показал, что mock evaluator нельзя привязывать к числу каналов: candidate width 17 первого поколения становится baseline width 17 следующего поколения. Попытка исправить это через множества ширин сделала candidate 17 ошибочно baseline и в первом поколении, что искусственно остановило тест до принятия кандидата. Fixture теперь моделирует последовательность вызовов acceptance pipeline: baseline-validation → candidate-validation → baseline-test → candidate-test, затем baseline-validation → candidate-validation второго поколения. Поэтому первый candidate может быть принят, а второй (width 17 → 22) проходит validation, но корректно quarantines на одноразовом corpus holdout без чтения test.



## 40. HEL Fractal Text 0.3 — memory budget preflight before candidate allocation

**Дата:** 2026-12-31.  
**База main:** 7d8ba76c17204a3871228a7577161bead67824b16a1e711e6d38e472d44250c6.  
**Тип изменения:** correctness/resource-safety fix в текущем evolution runner; новую модель или архитектурную ветку не создаёт.  
**Статус:** добавлены estimator, preflight reorder и regression tests; Actions для нового commit должны завершиться успешно.

### 40.1. Найденный риск

Evolution runner раньше выполнял copy.deepcopy(baseline), grow_width(target_width) и candidate.to(device), а только потом оценивал max_model_state_mib. Для слишком большого width процесс мог выделить чрезмерную память или завершиться OOM до собственного resource gate.

### 40.2. Точная оценка до allocation

В HELFractalModel.parameter_count_for_width(new_width) добавлен аналитический подсчёт параметров:
- width-independent scalar parameters учитываются отдельно;
- все остальные trainable tensors обязаны иметь последний dimension равный текущему width;
- число элементов на один канал суммируется и умножается на proposed width;
- при появлении параметра с другой формой helper завершает расчёт ошибкой, а не даёт заниженную оценку.

В evolution runner порядок теперь следующий:
1. рассчитать target parameter count без копирования модели;
2. оценить baseline + candidate + candidate gradient state в FP32;
3. сравнить с --max-model-state-mib;
4. только после успешного preflight выполнить deepcopy, grow_width и device placement;
5. сравнить фактический parameter count с прогнозом и отказать при несовпадении.

Эта оценка ограничивает parameter/gradient state, а не всю VRAM: activation peak, allocator fragmentation и runtime buffers остаются отдельными измерениями; при CUDA их peak memory также записывается после фактического прогона.

### 40.3. Regression

- Проверить точное совпадение прогнозного и фактического parameter count на width 17, 24 и 520.
- В end-to-end runner test задать почти нулевой state budget и заменить copy.deepcopy на failing sentinel. Ожидается MemoryError до попытки allocation.
- Остальные evolution gates, one-time source-corpus holdout и baseline immutability сохраняются.

**Не объявлять resource safety абсолютной:** preflight закрывает позднюю проверку model/gradient state, но не гарантирует, что заданная нагрузка помещается в доступную память с учётом activation peak и runtime.



## 40.4. Исправление fixture в memory-preflight test

CPU run для commit `4446894` прошёл compileall и 12 тестов; единственный fail — `UnboundLocalError` в новом интеграционном тесте resource preflight: локальный `import pytest` находился после первого использования `pytest.raises` внутри той же функции. Импорт перенесён на module level, локальные импорты удалены. Расчёт параметров и fail-before-deepcopy в traceback не были причиной отказа; повторный CPU workflow обязателен для подтверждения.



## 41. Диагностически управляемый рост фрактальной ширины

**База main:** a8ccc0762bae07074bdcbe6edfa975814e2005fb87e27c603adc589a30c96ddc.  
**Тип изменения:** расширение §39; новый branch или альтернативная модель не создаётся.  
**Статус:** добавлена измерительная политика; CPU CI и настоящие GPU/corpus measurements обязательны до использования в длительной эволюции.

### 41.1. Источники signals

- На фиксированных deterministic train-only windows для каждого RU/EN/ZH ставится временный forward hook на общий `FractalComposer`.
- Считаются RMS активности на канал, доля каналов выше относительного порога 2%, RMS градиента composer outputs и доля saturating `tanh` значений с абсолютным значением не ниже 0.95.
- Перед сбором и после него параметры не обновляются; backward запускается только для измерения channel gradients. Hook снимается в `finally`, градиенты очищаются, исходный train/eval mode восстанавливается.
- Validation и test не участвуют в выборе размера; они остаются только acceptance gates.

### 41.2. Proposal policy

Pressure = `0.40 × channel_utilization + 0.40 × active_gradient_fraction + 0.20 × saturation_fraction`.

- pressure ≥0.80 → factor 1.50
- pressure ≥0.50 → factor 1.25
- pressure ≤0.25 → factor 1.05
- прочие значения → factor 1.10

При отсутствии `--width` и `--growth-factor` runner собирает diagnostics и выбирает коэффициент автоматически. `--growth-factor` override только коэффициента; `--width` полностью задаёт explicit target. Исходные signals и proposal сохраняются в RFS2 и JSON report.

### 41.3. Ограничения

- Это прозрачная эвристика на channel signals, не learned controller и не доказательство, что рост повысит качество.
- Исторический validation plateau пока не входит в score: training checkpoint сохраняет best validation scalar, но не полноценную временную траекторию. Следующий шаг — сохранять ограниченную per-language validation history и использовать plateau только как сигнал к предложению mutation, а не как замену независимому gate.
- Реальные threshold/factors предстоит оценить на полноценном документном RU/EN/ZH корпусе и целевом GPU. CPU tests проверяют корректность сбора и детерминированность policy, не её эффективность.



### 41.4. Manual factor override branch

CPU run `53029868285` for the diagnostic controller completed successfully on commit `5b7d6ae`. A follow-up static review found one uncovered branch: automatic width plus explicit `--growth-factor` did not initialize the optional `channel_diagnostics` value before serializing the proposal. This did not affect the fully automatic diagnostics branch or explicit `--width`, but would raise an unbound-local error for the documented override.

The runner now initializes diagnostics to `None` before selecting the branch. A third-generation integration test uses a promoted 17-wide baseline plus `--growth-factor 1.25`, expects target width 22 and `mode=automatic_geometric_override`, then verifies the candidate is quarantined because the source-corpus holdout is already consumed. The test also checks that diagnostics are explicitly null and no test bytes are reopened. The updated CPU run is required before this branch is marked verified.



## 42. Bounded validation history и plateau-aware growth proposal

**База main:** 95ca2a1eb94e2f76f2aa32a574989d4ca4392ff8f0cd8c56f6cfd017d6406aca.  
**Тип изменения:** продолжение §41 внутри того же Fractal Text runtime; модель, objective и независимые acceptance gates не заменяются.  
**Статус:** история добавлена в training checkpoint/resume и кандидатный checkpoint; CPU CI обязателен.

### 42.1. История validation

- RFS2 `training_state.validation_history` содержит последние максимум 32 records с `step`, RU, EN, ZH и mean loss.
- `normalize_validation_history` проверяет типы, конечность, non-negative loss и строго возрастающие steps. Старые checkpoint без поля сохраняются совместимыми и начинают с пустого списка.
- Trainer добавляет record на каждом validation interval; обе ветки save_checkpoint (best/latest) сохраняют историю.
- Resume восстанавливает историю, затем добавляет новые records без сброса.
- Evolution runner наследует историю baseline и дописывает собственный candidate validation record. Holdout/test результаты в эту историю не помещаются.

### 42.2. Plateau summary

- Используются последние максимум 8 записей; сравниваются средние RU/EN/ZH losses первой и второй половины.
- Для каждого языка относительное улучшение = (early loss − late loss) / early loss.
- При ухудшении любого языка более чем на 1% статус `regressing`, plateau score = 0.
- Иначе per-language stagnation score линейно переходит от 1 при нулевом улучшении к 0 при улучшении не менее 1%; итог — среднее трёх языков.
- Меньше четырёх records означает `insufficient_history` и null score; каналная policy продолжает работать без plateau.

### 42.3. Связь с ростом

При доступном score комбинированное pressure = 75% channel activity/gradient/saturation + 25% plateau score. Без score используется исходное channel-only pressure. Validation history лишь формирует proposal; candidate по-прежнему должен пройти прежний multilingual validation gate и one-time document-corpus test claim. Test loss ни в историю, ни в proposal не попадает.

**Проверки:** bounded-history validation, reject NaN/non-monotonic records, flat/improving/regressing plateau cases, adaptive factor mixing, real trainer train→checkpoint→resume with four history points, accepted candidate checkpoint history propagation, repeated holdout quarantine. CPU workflow `53030449688` on commit `69fc4869` completed successfully: `compileall` passed and pytest reported **17 passed in 1.68s**.



### 42.4. Результат CPU acceptance

- Commit: `69fc4869e4a852aa7e0ca66fc62cb4f208c088626264b36fd2f5be89cdfac172`.
- Actions run: `53030449688` — completed/success.
- `python -m compileall -q hel experiments` — success.
- `python -m pytest -q experiments/tests/test_hel_fractal_text.py` — **17 passed in 1.68s**.
- В интеграционном сценарии trainer собрал четыре history point (step 1–4), resume продолжил список, accepted candidate сохранил пятый record на step 5; следующий evolution round увидел пяти-точечную историю и записал plateau summary.
- Plateau cases (flat/improving/per-language regression), bounded history, NaN and non-monotonic rejection, train-only channel diagnostics, automatic and manual growth-factor paths, candidate acceptance/quarantine, memory preflight and one-time holdout were covered by the same CPU suite.
- Security scan run `53030449716` на момент обновления ledger ещё находится в progress; его не записываем как success.

**Статус §42:** CPU-verified. Осталось проверить security workflow и провести реальный RU/EN/ZH corpus + target-GPU experiment; эвристика пока не доказала качество роста на большом корпусе.



## 43. HEL Semantic Memory v1 — первый versioned cognition-layer contract

**База main:** faa07c619aae74f03a9eeb763dc498c9f94dfc59ac4e944a528778ece26b931d.  
**Тип изменения:** новая каноническая mainline-подсистема; не импорт DG_01 trainer и не заменяет Fractal Text Executor.  
**Статус:** реализован и подлежит CPU acceptance: typed immutable graph, structural/provenance validation и обычный RFS2 U8 snapshot. Semantic inference/learning ещё не реализованы.

### 43.1. Почему отдельный слой

- На main в каталоге `hel/` до этого был только Fractal Text executor; DG_04 training guide направлял пользователя на исходники другой feature-ветки и прямо отмечал отсутствие программных тестов и target-Windows/GPU training acceptance.
- DG_01 SQLite graph и typed RFS2-native graph в branch lineage — отдельные, более крупные прототипы с собственным schema/migration contract. Они не копируются в main как непрозрачный trainer.
- F0 различает HEL Semantic Graph, RFS2 Data Graph и Family Compute Graph. Поэтому новая реализация хранит логическую семантику HEL отдельно и не меняет старые SPLIT/LEAF/XOR/REF contracts.

### 43.2. Код

- `hel/semantic_memory.py`: Evidence, SurfaceForm, Concept, Episode, EpisodeRole, Relation, SemanticGraph, MutationCandidate, MutationApproval, MutationRecord.
- Evidence привязано к source_id, exact source SHA-256, byte_count и byte offsets. `verify_evidence_source` даёт exact byte range только после совпадения hash и длины.
- Один Concept может иметь SurfaceForms нескольких языков только через явные evidence links; одинаковые формы могут принадлежать разным Concepts.
- Relation имеет typed predicate, confidence и polarity `supports/contradicts`; противоречащие наблюдения могут храниться параллельно.
- Episode хранит task/focus/participant roles/discourse/constraints и ссылки на предыдущие episodes.
- `commit_candidate` применяет immutable append-only mutation только если base revision актуальна, refs не dangling, IDs уникальны и передана явная approval attestation с hashes validation report/dataset. Commit создаёт contiguous revision и MutationRecord.
- `hel/semantic_rfs2.py` сохраняет canonical graph JSON как один U8 tensor в обычном RFS2 2.0 контейнере и проверяет container integrity, tensor SHA, schema version и graph identity на чтении. Семантическую интерпретацию выполняет HEL, не RFS2 Reader.

### 43.3. Ограничения

- Это **не** native columnar `HEL-DYNAMIC-GRAPH-RFS2` schema из отдельной feature-ветки и не migration DG_04 SQLite. Переход на typed table payload возможен только отдельной versioned интеграцией и parity tests.
- Approval — caller-provided record; v1 не исполняет и не реализует Critic. Одной записи approval недостаточно, чтобы утверждать фактическую независимость reviewer без внешней governance системы.
- Пока отсутствуют MDL, automatic domain birth/reuse, split/merge, retrieval/context resolver, ambiguity, calibrated uncertainty, reasoning, lifecycle/GC, rollback/quarantine, semantic training objective.
- Новая подсистема не подключена к Fractal Text decoder/trainer как cognitive runtime. Нельзя называть её assistant memory или language understanding.
- В CI теперь запускается весь `experiments/tests`, а не только Fractal Text test file; это делает семантические tests частью проверяемого mainline.

### 43.4. Проверки, которые должен закрыть первый CPU workflow

1. Evidence byte-span/hash exact check и failure при mismatch.
2. RU/EN SurfaceForms, вручную связанные одним Concept, без автоматического equivalence.
3. Episode task/focus/roles/history, Relation supports/contradicts и dangling-reference rejection.
4. Stale revision и explicit rejected approval не должны менять graph.
5. Canonical serialization/schema version and full RFS2 U8 roundtrip.
6. Compileall плюс весь `experiments/tests`.

**Следующий порядок:** после CPU acceptance добавить независимые task fixtures для reuse/ambiguity/contradictions; затем proposal/quarantine/rollback; лишь потом split/merge/MDL и retrieval. RFS2 typed columnar backend и parity с DG_04 остаются отдельным будущим migration этапом.



### 43.5. Исправление первого semantic CPU run

CPU run для commit `e1e33eae` прошёл `compileall`, но один из 23 тестов упал из-за test fixture: для RU Evidence ожидался SHA-256 mismatch, а fixture `b"cat"` имел другую byte length, поэтому проверка корректно завершилась раньше на source byte-count mismatch. Fixture заменён на payload той же длины с неверным содержимым, чтобы проверить именно SHA-256 branch. Остальные 22 теста прошли; повторный workflow обязателен.



### 43.6. Исправление fixture с подтверждённой проверкой длины

В новом regression fixture неверный source payload теперь имеет ту же длину, что и исходный UTF-8 evidence, но другие байты. Поэтому `verify_evidence_source` проходит byte-count guard и тестирует собственно SHA-256 mismatch; отдельная проверка длины остаётся в контракте. Первый run на `e1e33eae` имел 22 PASS и 1 test-fixture failure, не затрагивающий реализацию RFS2 или graph validation. Повторный run требуется.



## 44. Security remediation — абсолютные локальные пути в active branch heads

**Дата:** 2026-12-31.  
**Security scan:** run `53030449716` для mainline commit `69fc4869` — `main` PASS, но scan завершился failure из-за 34 `windows-user-path` findings в исторических active feature refs. Новый scan после Semantic Memory также подтвердил тот же класс findings в branch heads.  
**Статус:** текущие 25 затронутых branch heads очищены; новый scan обязателен.

### 44.1. Причина

Находки были не placeholder-ами, а абсолютным путём к локальному workspace в PowerShell snippets в 11 руководствах: DG_01–DG_04, Fractal Learning Engine, DG RFS2-native integration, Fractal 02 200M, Fractal Instruct, DG_05 generator, Fractal evaluation protocol и RFS2-native 200M. Scanner корректно обнаруживал этот путь; suppress rule или исключение Markdown не добавлялись.

### 44.2. Исправление

- Затронуты 25 активных branch refs, перечисленные в run log: hotpath-cache-fix; dynamic-rfs2-native-integration; elastic-fractal-rfs2-native; fractal-200m; adaptive-capacity-evolution; dynamic-growth 02/03/04/design; evaluation; graph-generator; instruct adaptive/aggressive/full-data-fast/base; learning-memory-evolution; prefix-memory-evolution; selected-event-projection; tile-fusion; train-step-profiler; fractal-training-prototype; RFS2 native memory-learning; RFS2 native store-core; core-validation; fractal RFS2-native 200M.
- Во всех найденных примерах абсолютный user-profile path заменён на `$env:RFS2_REPO` с проверкой на пустое значение и понятным сообщением, как задать переменную.
- Изменено около 310 строк с path assignments/Set-Location в этих ветках. Изменения не затрагивали model code, checkpoints, weights или branch experiments.
- Security scanner и правило `windows-user-path` оставлены без ослабления.
- Новая проверка обязательна: сканер должен просмотреть все текущие heads и tags повторно.

### 44.3. Ограничение истории

Это remediation текущих branch heads. Старые commits/parents в Git history не переписывались; абсолютный путь может остаться в ранее опубликованных commit objects, а также в forks/clones/архивах. Полное историческое удаление потребует отдельной согласованной операции по переписыванию всей Git history и refs; она не выполнялась в рамках этого шага. Считать старые значения потенциально доступными до такой операции.

### 44.4. CI trigger correction

CPU workflow уже запускал `python -m pytest -q experiments/tests`, но path filters слушали только `experiments/tests/test_hel_fractal_text.py`. Поэтому изменения/исправления `test_hel_semantic_memory.py` могли не запускать CPU workflow. Оба push и pull_request filters переведены на `experiments/tests/**`, чтобы весь test suite действительно проверялся при изменении любого теста.



### 43.7. Ambiguity and contradiction preservation

Added a semantic fixture with two distinct English Concepts sharing the surface form `bank` but backed by different Evidence, plus supporting and contradicting Relations for the same concept pair/predicate. The graph preserves both lexical candidates and both relation polarities in a new revision; it does not auto-merge the Concepts or resolve the contradiction. The test is included in `experiments/tests` and should run through the broadened CPU path filter. This confirms faithful storage only, not ambiguity resolution or reasoning.



### 43.8. Semantic Memory CPU acceptance

- Commit с ambiguity/contradiction regression: `472ee35345d0aafda435b1a85847007c6f5b1eba63fd6818987019a3d1d607de`.
- CPU Actions run: `53033224271` — completed/success.
- `python -m compileall -q hel experiments` — success.
- `python -m pytest -q experiments/tests` — **24 passed in 1.58s**.
- В число тестов входят шесть semantic graph/RFS2 базовых fixtures и новый тест сохранения двух отдельных `bank/en` Concepts и одновременных `supports/contradicts` Relations.
- Это подтверждает schema, provenance references, immutable candidate commit, ambiguity/contradiction retention и opaque RFS2 U8 roundtrip на CPU. Semantic resolver, reasoning, MDL, split/merge и автоматическая память всё ещё не реализованы.



### 44.5. Branch-head cleanup выполнен

Все 25 refs, отмеченные security scan как содержащие `windows-user-path`, получили отдельные fast-forward commits, меняющие только документационные строки с локальным workspace на `$env:RFS2_REPO` и явную проверку переменной. Число изменённых path-bearing строк по batch results — около 310. Source code, weights, checkpoints, training results и branch ancestry не менялись. Повторный scan по полному набору refs является окончательной проверкой; до его завершения §44 remediation не считать security-accepted.



## 45. Read-only contextual SurfaceForm lookup

**База main:** 0d7012a545f5721fdac78b706ded2e95cc523396087097514d5ef24d756ee0e3.  
**Тип изменения:** read-only API поверх Semantic Memory v1; graph schema и RFS2 payload format не меняются.  
**Статус:** добавлен exact lookup с сохранением всех неоднозначных кандидатов; нужен CPU CI.

### 45.1. API

- `lookup_surface_candidates(graph, form, language, context_episode_id=None)` выполняет NFC + casefold exact match по SurfaceForms.
- Каждый результат сохраняет Concept ID, kind, lifecycle, matching SurfaceForms и связанные Evidence IDs.
- Статусы: `not_found`, `unique`, `ambiguous`.
- При переданном Episode его explicit `focus_concept_ids` и `participant_roles` попадают в отдельный `contextual_concept_ids` / `context_status`.
- Контекстный hint никогда не удаляет других кандидатов и не превращает список в единственный ответ. Он только показывает, какие варианты явно упомянуты в Episode.
- Не используется semantic similarity, learned ranking, relation traversal, confidence calibration или external model.

### 45.2. Проверки

- `BANK` и `bank` дают одинаковое NFC/casefold lexical lookup.
- Один и тот же `bank/en` возвращает два разные Concept IDs и оба Evidence refs.
- Episode focus может подсветить один candidate, но полный список остаётся ambiguous.
- Неизвестный Episode отклоняется; отсутствующая форма возвращает `not_found`.

**Ограничение:** это candidate retrieval только по явной форме. Следующий шаг — relation/context-aware evidence inspection и отдельный ambiguity/abstention evaluator; не выбирать единственный Concept автоматически.



### 45.1.1. Исправление import в lookup regression tests

Первый CPU run для commit `012c4ce5` прошёл compileall и остальные 24 теста; два новых lookup tests упали с `NameError`, потому что функция была реализована в `hel.semantic_memory` и экспортирована через `hel`, но не импортирована в namespace самого test module. Добавлен прямой импорт `lookup_surface_candidates` в список тестовых импортов. Это test wiring defect; реализация lookup не менялась. Полный CPU suite должен повторно пройти.



### 45.2. CPU acceptance для contextual lookup

- CPU workflow run `53034033086` на source commit `83ba0f1918acc72a81c733c4e2a126fc2d6c464dd840dd92b04d04dc0d9cb328` completed/success.
- `python -m compileall -q hel experiments` — success.
- `python -m pytest -q experiments/tests` — **26 passed in 1.64s**.
- Проверены: exact NFC/casefold matching, all-candidate preservation, Episode focus hint without filtering, unknown Episode rejection и not-found response.
- Предыдущий lookup run `53033708072` имел 24 pass и 2 fail только из-за пропущенного test import; import исправлен в commit `83ba0f19`, повторный полный suite прошёл.
- Статус §45: CPU-verified как read-only lexical candidate API. Semantic disambiguation, learned ranker, uncertainty calibration и reasoning отсутствуют.



## 46. HEL Semantic Memory — evidence inspection и conservative abstention

**Дата:** 2026-12-31.  
**База main:** `7f61948db84381f3a9cdd42f3b578225c8fdc67f734f3acc2c17307d3cd5832a`.  
**Code/test commit:** `69c72f729b084e343e222c6d26eee60acf4b9ad3ab5200710833c7b9e1813b03` (PR #4, branch `hel/semantic-evidence-abstention`).  
**CPU Actions run:** `53035224757` — completed/success.  
**Статус:** CPU-verified в PR-ветке; main не менялась. Схема SemanticGraph и RFS2 payload не менялись.

### 46.1. Evidence inspection

- Добавлен `inspect_surface_candidates(graph, lookup, source_bytes_by_id=None)`.
- Перед инспекцией API пересчитывает lexical lookup по текущему graph и отвергает подменённый/устаревший candidate list.
- Если caller передал исходные байты, для каждого Evidence проверяются полный `source_byte_count` и SHA-256 исходного документа; только после обеих проверок возвращается точный byte span.
- Если исходные bytes не переданы, Evidence остаётся со статусом `source_unavailable`; excerpt не создаётся и не выдаётся за проверенный.
- В candidate view попадают его собственные matching SurfaceForm evidence refs. В context view — Evidence указанного Episode.
- Relations ограничены непосредственными рёбрами, которые одновременно привязаны к этому Episode и непосредственно касаются проверяемого candidate. Обход графа, транзитивный вывод и candidate filtering не выполняются.

### 46.2. Conservative ambiguity gate

- Добавлен `evaluate_surface_ambiguity(inspection)`.
- Ноль lexical candidates → `abstain`.
- Несколько candidates → `abstain`; одиночная explicit context hint не превращает неоднозначный список в resolved Concept.
- Любое непроверенное Evidence → `abstain`.
- Наличие `supports` и `contradicts` для одного subject/predicate/object среди direct context relations → `abstain`; IDs обоих конфликтующих relations возвращаются отдельно.
- Единственный lexical candidate с полностью проверенными Evidence и без конфликта получает только `review_required`, но `selected_concept_id` всегда равен null. Для semantic truth требуется внешний evaluator/reviewer.
- API не использует learned ranking, similarity, confidence aggregation или автоматический Concept selection.

### 46.3. Regression и CI

Проверены:
1. exact byte spans после проверки SHA-256 и source length;
2. отказ при tampered source bytes с тем же размером;
3. включение только direct relation текущего Episode и сохранение остальных lexical candidates;
4. abstention при single context hint, нескольких candidates и недостающих source bytes;
5. review_required для одного полностью проверенного lexical candidate без автоматического выбора;
6. abstention при одновременных supports/contradicts на одном relation triple.

CPU workflow PR #4:
- source snapshot download — success;
- dependency installation — success;
- `python -m compileall -q hel experiments` — success;
- `python -m pytest -q experiments/tests` — success;
- workflow run `53035224757` — completed/success.

### 46.4. Ограничения и следующий шаг

Это source-backed inspection + conservative policy, а не semantic resolver и не независимый Critic. Relation relevance пока ограничена явной привязкой к одному Episode и непосредственными рёбрами. Не реализованы learned candidate ranking, calibrated uncertainty, cross-episode evidence aggregation, automatic disambiguation и semantic reasoning. Следующий этап — отдельные cross-context fixtures и независимая оценка precision/abstention на новых document corpora; ни один из этих шагов не должен удалять исходные кандидаты или ослаблять provenance.



## 47. HEL Semantic Memory — explicit cross-Episode inspection and independent abstention evaluation

**Дата:** 2026-12-31.
**База main:** merge PR #4, SHA 51b08495a85b714975043110d73776d3ef59b00358df514e7b0d6a9a62e615f1.
**Реализация cross-context/evaluator:** 1c8b59df206cbf0109cae940864eafe66e11f0109dbe8604e136cdc4c66beaa6.
**Input hardening:** 80af7ed8d824674b840f7484d97fe123ad372e4a3043dc6d9ca60530c3506d37.
**CPU Actions:** run 53037789481 — completed/success; compileall passed and the full experiments/tests suite reported **34 passed in 1.62s**.
**Тип изменения:** продолжение только канонической HEL Semantic Memory v1 в main; модель HEL Fractal Text, trainable parameters, objective и RFS2 payload schema не меняются.
**Статус:** explicit cross-Episode inspection и read-only evaluator реализованы и CPU-verified на synthetic fixtures. Реальная оценка на новом human-labelled independent corpus ещё не выполнялась.

### 47.1. Cross-Episode inspection — только по явному выбору вызывающей стороны

inspect_surface_candidates(graph, lookup, source_bytes_by_id=None, related_context_episode_ids=()) сохраняет исходный contract §46 и добавляет несколько явно выбранных Episodes:

- lookup.context_episode_id остаётся основным Episode; дополнительные ID передаются отдельно в related_context_episode_ids.
- Каждый ID проверяется на существование и дублирование. Неизвестный или повторный ID вызывает ошибку.
- previous_episode_ids не обходятся автоматически; graph traversal, поиск соседних Episodes и транзитивные выводы отсутствуют.
- Для каждого явно выбранного Episode возвращаются его Episode record и Evidence inspection. Если primary Episode не задан, переданные Episodes остаются в related_contexts, а context остаётся None.
- Для candidate включаются только прямые Relations, чей episode_id находится среди выбранных Episodes и где candidate Concept является subject или object.
- Точный исходный byte range по-прежнему возвращается только после проверки полного source byte_count и SHA-256. Отсутствующий source остаётся source_unavailable; подменённый source вызывает ошибку.
- Ни один candidate не удаляется и не выбирается автоматически.

evaluate_surface_ambiguity рассматривает direct relations из всех явно выбранных Episodes. supports и contradicts для одного и того же (subject, predicate, object) приводят к abstain даже если наблюдения находятся в разных Episodes. Это conservative conflict policy, а не определение того, какое наблюдение истинно.

### 47.2. Read-only independent-corpus evaluator

Добавлены hel/semantic_evaluation.py и CLI experiments/HEL_SEMANTIC_MEMORY_EVALUATE.py. Они оценивают существующую deterministic policy; не обучают resolver, не меняют SemanticGraph и не создают новую RFS2 revision.

Входной corpus manifest имеет format HEL-SEMANTIC-EVAL-CORPUS, schema version 1 и должен явно объявлять:

- corpus_id, split = independent_test, annotator_id и annotation_policy;
- mapping sources от source ID к относительным POSIX file paths. URL, абсолютные пути, traversal и symlink entries запрещены;
- JSONL cases содержат case_id, form, language, gold candidate_ids, gold decision (abstain или review_required), а также optional primary/related Episode IDs.

Полные source files читаются с aggregate budget по умолчанию 128 MiB. Source evidence сверяется с provenance, уже записанным в graph. Недоступный source может быть представлен отсутствием его source ID в manifest mapping и тогда должен приводить к abstention; файл, который присутствует, но имеет неправильную длину или SHA, не считается обычным abstention — evaluation завершается ошибкой целостности.

JSON report сохраняет SHA-256 manifest, cases и graph archive; graph ID/revision; candidate-set exact accuracy; candidate micro precision/recall/F1; decision accuracy; abstention TP/FP/FN/TN, precision/recall/F1 и abstention rate; per-case reason codes, missing evidence IDs и conflicting relation IDs. Отчёт не включает сами исходные excerpts.

Запуск:

    python experiments/HEL_SEMANTIC_MEMORY_EVALUATE.py --graph semantic-memory-snapshot.rfs2 --manifest independent-corpus/manifest.json --cases independent-corpus/cases.jsonl --output reports/semantic-evaluation.json

CLI принимает только independent_test split и отказывается перезаписывать входные файлы или graph archive. Это не доказывает независимость тестового набора автоматически: manifest label и annotation policy предоставляются владельцем корпуса, а сравнение source hashes с training/validation corpora должно быть выполнено отдельно и задокументировано.

### 47.3. Regression и CPU acceptance

Новые synthetic regressions проверяют:

1. Противоречащие прямые Relations из двух явно выбранных Episodes приводят к abstention.
2. Если выбран только primary Episode, relation из другого Episode не участвует в решении.
3. Episode, который достижим только через previous_episode_ids, не включается автоматически.
4. Unknown/duplicate context Episode IDs отклоняются.
5. Gold labels и source mappings проходят строгую проверку типов; scalar вместо списка Concept IDs отклоняется.
6. Read-only evaluator правильно считает бинарные abstention metrics, candidate set metrics и сохраняет provenance hashes.
7. Loader требует independent_test, проверяет safe relative source paths и ограничивает совокупный объём source bytes.

На commit 80af7ed8 CPU Actions run 53037789481 прошёл: python -m compileall -q hel experiments и python -m pytest -q experiments/tests — **34 passed in 1.62s**. Это подтверждает код, fixtures и evaluator orchestration на CPU, но не реальное качество semantic gate на внешнем корпусе.

### 47.4. Ограничения и следующий реальный эксперимент

- Ни один внешний/new RU/EN/ZH corpus в этой работе не предоставлялся и не оценивался. Не существует реальных precision/recall чисел, которые можно было бы заявить.
- Synthetic fixtures проверяют scoping, provenance, противоречия и расчёт метрик; они не доказывают semantic competence.
- independent_test в manifest — объявление. До эксперимента нужно сопоставить source inventory/hashes с training/validation corpora и зафиксировать disjointness.
- review_required означает передачу единственного verified lexical candidate внешнему reviewer, а не resolved truth.
- Нет learned ranking, calibrated uncertainty, independent Critic, automatic disambiguation, semantic reasoning, mutation/quarantine lifecycle или split/merge.
- Fractal Text model, её обучение/веса и RFS2 graph payload schema не затронуты.

**Следующий необходимый шаг:** провести evaluation на новом независимо размеченном документном корпусе; опубликовать manifest/cases hashes, annotation policy, per-language and ambiguity-class breakdown, abstention precision/recall/F1 и false-negative cases. Только после анализа реальных ошибок решать, нужна ли дальнейшая relation/context policy. До такого эксперимента не объявлять Semantic Memory resolver-ом и не начинать parallel model branch.


## 48. HEL Fractal Text — read-only multi-scale checkpoint diagnostics

**Дата:** 2027-01-01.  
**База main:** `8e4197f20ddc108fa9ad0dbd0424af8df3b27b1b905ca20195eb937c7ca5b34b`.  
**Тип изменения:** read-only diagnostic tooling для существующей Fractal Text 0.3 mainline; neural architecture, training objective, checkpoint tensor schema и candidate-growth policy не меняются.  
**Статус:** source and regression tests added; CPU workflow for the resulting commit is the acceptance gate. Real checkpoint diagnostic is still a user-run experiment.

### 48.1. Причина

User-run generation on the RU-only checkpoint produced invalid UTF-8 and repeated byte `0xD0`. A separate validation audit sampled 512 fixed 128-byte contexts and showed that the model predicted only `0xD0` for all 512 next-byte targets; the top-1 accuracy equalled the most-frequent-target baseline (0.30664). A further train/validation scale audit showed single-byte collapse on spans 16/64/128 on both splits, with very limited prediction diversity already visible on shorter scales.

These observations justify a diagnosis of the saved checkpoint. They do not, on their own, identify whether the dominant cause is recursive representation collapse, the readout/prototypes, optimization, or their interaction. No architectural cause is declared proven by these metrics.

### 48.2. Read-only diagnostic CLI

Added `experiments/HEL_FRACTAL_01_DIAGNOSE.py`. The command:
- loads an existing HEL Fractal RFS2 checkpoint without creating an optimizer or writing model weights;
- verifies the checkpoint's dataset-manifest SHA and the selected train/validation stream SHA against checkpoint provenance;
- reads only `train` or `validation`; `test` is rejected before checkpoint or dataset I/O and is never opened;
- samples deterministic unique fixed-length windows, reporting seed, sample counts and source hashes without embedding local filesystem paths in the report;
- reconstructs the canonical multi-scale objective and reports per-span cross-entropy, per-scale byte perplexity, top-1 accuracy, frequency baseline, predictive entropy, top-1 probability, prediction diversity and target/prediction histograms;
- collects per-`FractalComposer` level preactivation/output RMS, output standard deviation, `tanh` saturation/slope fractions and channel utilization;
- measures per-scale gradient norms for shared operator, scale residuals, byte/context node residuals, atoms and readout parameters, without applying an update;
- reports root-representation pairwise dispersion, the 256 byte-prototype pairwise similarity summary, residual parameter RMS ratios and effective logit scale;
- optionally performs inference-only residual ablations (`scale`, `bit-node`, `context-node`, all). It restores the original state and verifies the exact parameter digest before/after.

A JSON report records checkpoint/dataset/split hashes, configuration, selected split, diagnostics and the explicit marker `holdout_accessed=false`. The script is diagnostic, not a new evaluator of semantic ability or free-generation quality.

### 48.3. Regression coverage

Added `experiments/tests/test_hel_fractal_diagnostics.py`:
1. Reconstructed diagnostic loss matches the canonical model `training_loss` for power-of-two and ragged context lengths.
2. Per-scale gradients and composer-level hooks are exercised on a small CPU model.
3. Inference-only ablations restore the exact original parameter digest.
4. Model train/eval mode is restored and the diagnostic does not mutate parameters.
5. Fixed-window sampling is reproducible and samples without replacement.
6. A request to diagnose `test` is rejected before file I/O.

The suite is intended to complement the canonical Fractal Text tests and does not change `HELFractalModel`, `FractalComposer`, `FractalGraphFlow`, training loss or RFS2 checkpoint format.

### 48.4. Interpretation limits and next experiment

- High `tanh` saturation or high root cosine similarity is a diagnostic signal, not proof by itself that information is irrecoverably lost.
- Inference ablation measures the immediate effect of zeroing residuals in one existing checkpoint. It does not predict the result of training a new model without those residuals.
- Gradient norms are local, sample-dependent measurements; they are not a ranking of architectural value.
- Per-span metrics are deliberately kept separate. The arithmetic mean of multi-scale losses must not be presented as conventional next-byte perplexity.
- The diagnostic must not use the test split, and it must not be used to tune a candidate against an already-consumed holdout.
- No changes to the recursive operator, normalization, loss weighting, or architecture are proposed by this tooling commit. Those require a separate candidate-only experiment with unchanged baseline, exact provenance, validation and one-time untouched-test policy from §§36–42.

**Next step:** run this diagnostic against the user's `best.rfs2` and matching dataset on the target environment, retain the JSON report, and decide the next isolated candidate only from the measured activation/gradient/ablation evidence. Do not edit the existing checkpoint in place.

### 48.5. CPU regression acceptance and fixture correction

- Первоначальный code commit: `f6a5a0201f247ed644ec97d05466caa0c118745ffaebcee20c7c08326bea7edf`.
- Первоначальный CPU Actions run `53047563904`: `compileall` passed; suite reported **39 passed, 1 failed**. Единственный отказ был в новой test fixture: окно длиной 9 bytes задавало context length 8, тогда как assertion ожидал ragged span 9. Это ошибка тестовых данных; код диагностики и canonical training loss не были источником этого отказа.
- Fixture исправлена на `context_bytes=9` и окно длиной 10 bytes. Исправляющий test commit: `b57740f42cd0826a95f436990de1dea5bb2bc9b77da332979670ec7f36ec7cbf`.
- CPU Actions run `53047693356` на исправленном commit: **completed/success**; `python -m compileall -q hel experiments` passed; `python -m pytest -q experiments/tests` — **40 passed in 1.36s**.
- Security scan run `53047693407` для исправленного commit был ещё `in_progress` на момент этой записи. Security acceptance не заявляется до его завершения.

Эти CPU tests проверяют программную корректность read-only tooling и восстановление параметров на synthetic small models. Они не запускают пользовательский `best.rfs2`, не выполняют GTX1650 diagnostics и не подтверждают улучшение языковой генерации.

## 49. Реальная диагностика RU-only Fractal Text checkpoint — train/validation collapse по длинным масштабам

**Дата:** 2027-01-01.  
**Checkpoint:** SHA-256 `e4fe8784474166e8f1c442a60a26a62ec132c252949e7d075e3e79266a204c46`, step 19,600, context=128, width=128, 23,425 trainable parameters.  
**Dataset:** manifest SHA-256 `2ab69b37095a487fb3b5a32572cdb2fbf0ed24a7ae1418a8c9d9827eb171a993`; separate RU train/validation stream hashes совпали с checkpoint provenance.  
**Источник:** пользовательские отчёты `HEL-FRACTAL-CHECKPOINT-DIAGNOSTIC-v1` для `train` и `validation`; по 256 deterministic windows на split, seed 20270101, CUDA FP32.  
**Тип записи:** фактические sampled diagnostics уже обученного checkpoint; новых весов/обучения не выполнялось.

### 49.1. Provenance и read-only guarantees

- Оба отчёта относятся к одному checkpoint SHA, step и parameter digest.
- `parameter_digest_before` и `parameter_digest_after` совпадают на каждом split; модельный state не менялся.
- Ablation restoration проверен отдельным digest до/после; `restoration_verified=true`.
- `holdout_accessed=false`; использованы только train и validation. Test split не открывался.
- Train/validation stream SHA разные, manifest SHA совпадает; это две разные части одного импортированного корпуса.
- Checkpoint сообщает best validation loss 2.60214579. Среднее восьми диагностических scale losses на 256 sampled validation windows — 2.61926; это близкая контрольная величина, но не полный повтор исходной validation процедуры.

### 49.2. Per-scale prediction results

| Scale | Train CE | Validation CE | Train top-1 | Validation top-1 | Unique predictions train/val |
|---|---:|---:|---:|---:|---:|
| span 1 | 2.3632 | 2.4048 | 22.31% | 22.23% | 15 / 19 |
| span 2 | 2.2649 | 2.3358 | 32.41% | 32.25% | 5 / 6 |
| span 4 | 2.4392 | 2.4768 | 33.97% | 33.35% | 3 / 5 |
| span 8 | 2.5459 | 2.6062 | 33.08% | 32.59% | 3 / 3 |
| span 16 | 2.7292 | 2.7904 | 30.22% | 29.39% | 1 / 1 |
| span 32 | 2.6852 | 2.7379 | 30.96% | 29.88% | 2 / 2 |
| span 64 | 2.8900 | 2.8745 | 29.49% | 31.25% | 1 / 1 |
| span 128 | 3.1062 | 2.7276 | 24.61% | 33.98% | 1 / 1 |

The constant most-frequent-target baseline is approximately 29–31% on the common scales. From span 16, the model's argmax collapses to one byte on both splits for spans 16, 64 and 128; span 32 has only two predicted bytes. At span 1 the model's top-1 accuracy is below the constant-frequency baseline; spans 2–8 exceed it only modestly.

The train and validation pattern is similar: this sample does not show a large train-only advantage. This points to a general representation/prediction limitation in this checkpoint rather than clear evidence of ordinary train/validation overfitting. These are sampled windows, not a complete corpus-wide statistical test.

### 49.3. Context representation and composer activation

- Mean pairwise cosine between 256 root context representations is **0.99923 train / 0.99912 validation**; minimum observed cosine is 0.99280 / 0.99215. Mean per-channel standard deviation across sampled roots is 0.00686 / 0.00740.
- The 256 recursively encoded byte prototypes have mean pairwise cosine **0.89993** and maximum 0.99850. Thus prototype similarity is also substantial, but root context states are much more tightly clustered in this sample.
- Preactivation mean increases from about **0.164 at operator level 0** to **1.275 at level 9**; preactivation RMS increases from 0.704 to 1.819.
- Output saturation fraction `abs(tanh(x)) >= 0.95` rises from 3.1% at level 0 to approximately **38–39% at levels 5–9**. The fraction with local tanh slope `1-y² <= 0.10` reaches about **42% at level 9**.
- Channel utilization as measured by the diagnostic threshold remains approximately 98.4–100% across levels. High utilization must not be interpreted as proof that more width is the correct repair: all channels can be active while distinct input contexts map to nearly collinear root states.

Together these measures are consistent with a growing positive preactivation/DC component through repeated composition, increasing tanh saturation and loss of context discrimination at upper levels. They are diagnostic correlations; this report did not isolate which operator term produces the drift or prove a unique causal mechanism.

### 49.4. Residual and gradient evidence

- Shared `base_rule` RMS is about 0.6859.
- Operator level-residual RMS relative to base-rule RMS falls from 8.6–10.8% at levels 0–2 to about 0.32% at level 9.
- Context-node residual RMS relative to base-rule RMS is only about 0.08–0.49% across its levels.
- Root-scale gradient norms are not zero: for `span_128`, total parameter-gradient L2 is 16.58 train / 9.65 validation, compared with 1.80 / 1.64 at `span_1`. The largest components are on shared/early operator levels and bit atoms; deeper context residuals receive smaller but non-zero gradients.
- Effective logit scale is 26.14, below the configured maximum 32; it is high, but the parameter is not at its clamp ceiling.

This weakens a simple "no gradient reaches the root" explanation. It remains possible that gradient allocation, repeated shared composition, bias drift, output geometry and scale-loss weighting interact.

### 49.5. Inference-only ablations

On both train and validation sampled windows:
- Zeroing all operator scale residuals causes a large CE increase across scales.
- Zeroing bit-node residuals also causes a large CE increase and substantial loss of useful prediction quality.
- Zeroing all residual groups is worse still.
- Zeroing only context-node residuals has mixed, relatively small effects: some shorter-scale metrics improve slightly, while other scales regress; selected long-scale validation CE values improve, but deep-span ablation counts are only 64/32 targets for spans 64/128.

Therefore scale residuals and bit-node residuals are materially useful in this checkpoint and must not be removed based on the observed collapse. The context-node ablation is inconclusive: four batches were used per variant, and the long-span sample counts are too small to accept or reject that parameter group. Ablation is an inference-time zeroing probe, not a trained candidate comparison.

### 49.6. Working diagnosis and next controlled step

**Working diagnosis:** the current checkpoint has severe upper-tree context representation collapse. The strongest direct evidence is the near-collinearity of root states and one-byte argmax behavior at spans 16/64/128 on both train and validation. Rising preactivation mean/RMS and substantial `tanh` low-slope fraction are consistent with a depth-accumulated positive offset/saturation mechanism. Prototype geometry may contribute, but the report does not separate it from context-state collapse.

**Do not do next:**
- do not increase width automatically based only on near-100% channel utilization;
- do not remove shared scale residuals or bit-node residuals;
- do not edit the existing `best.rfs2`;
- do not use test metrics or reopen the holdout while iterating.

**Next experiment:** before choosing an architecture mutation, extend diagnostics to attribute each composer's preactivation to left, right, cross, channel-bias and node-residual contributions, including signed mean/RMS and per-level gradient ratios. Then train a single isolated candidate against the unchanged baseline, keeping the exact dataset provenance and one-time test claim policy from §§36–42. Candidate validation must compare per-scale CE, root-state dispersion, saturation and generation quality, not only the scalar mean loss. Any accepted candidate remains a research checkpoint; no automatic serving promotion.

No Fractal Text model code or checkpoint weights were changed by this analysis.

## 50. Attribution диагностика FractalComposer — разложение preactivation по источникам

**Дата:** 2027-01-01.  
**База кода:** `9f979d1baef28bc9b42b1a0bd4d1ec1c256ae6f6160744648514c15c86d5dc5e`.  
**CPU Actions:** run `53097745936` — completed/success; compileall passed; `experiments/tests` — **40 passed in 3.27s**.  
**Тип изменения:** расширение read-only диагностического отчёта §48; модель и checkpoint не меняются.

### 50.1. Разложение каждого оператора

На каждом вызове FractalComposer диагностический hook теперь отдельно агрегирует signed mean, RMS и mean absolute contribution для девяти слагаемых:
- shared `base_rule`: left, right, cross и channel bias;
- соответствующие level residual terms: left, right, cross и channel bias;
- node-local residual.

Сумма signed means проверяется против reconstructed preactivation mean в пределах `1e-5`. Поэтому можно установить, где именно возникает положительный сдвиг по мере роста глубины, а не только фиксировать общий mean/RMS перед `tanh`.

### 50.2. Компонентные градиенты

Per-scale gradient report дополнен:
- четырьмя L2 norms строк `composer.base_rule[0..3]`;
- матрицей L2 norms `composer.level_residual[level, component]`.

Это позволяет сопоставить вклад параметра в forward preactivation с градиентным сигналом по каждой компоненте и масштабу.

### 50.3. Проверки и ограничения

- CPU regression проверяет полный набор девяти term keys на каждом operator level.
- Проверяется, что signed means всех contributions суммируются в общий preactivation mean.
- Проверяется размерность component-gradient массивов и сохранение прежних per-scale losses, root diagnostics, digest immutability и ablation restoration.
- Полный CPU suite на commit `9f979d1` прошёл: **40 passed**; это synthetic/model-code correctness, не новое измерение пользовательского checkpoint.
- Новый пользовательский train/validation отчёт нужен, чтобы получить фактический decomposition для checkpoint из §49. Не делать причинный вывод о роли bias/cross/node residual только по прежним общим RMS/saturation метрикам.

**Следующий шаг:** повторить read-only диагностику на том же checkpoint и тех же train/validation streams, сохранив прежние SHA provenance. Использовать 512 sampled windows, 2 gradient-probe batches и без повторного ablation; предыдущая ablation уже показала важность scale/bit residuals, но остаётся маловыборочной для context-node group. Test split по-прежнему не открывать.


## 51. HEL Fractal Text — изолированный candidate с channel-centering shared-сигнала

**Дата:** 2027-01-01.  
**База реализации:** `0a30d0c158146b342e61b77120e0a25679b0dcebbfe0e4bc4f6067969a9e50ee`.  
**Тип изменения:** конфигурируемый архитектурный candidate; существующая baseline-конфигурация и старые checkpoints по умолчанию сохраняют прежний forward path.  
**Статус:** реализация и regression coverage добавлены; CPU workflow для code commit `66bc9fa9f313348634fc355fb74b5844a7f4f772be827f6d35a43a1e0f7e8c15` — completed/success (44 tests passed). Empirical validation на пользовательском checkpoint ещё не выполнялась.

### 51.1. Мотивация и точная область изменения

§50 описывает измерительный механизм, но не содержит нового пользовательского decomposition-отчёта для checkpoint из §49. Поэтому утверждать, что основной рост положительного preactivation mean уже отнесён именно к shared left/right/cross (а не к level terms или node residual), нельзя. Это было бы преждевременным причинным выводом.

Кандидат `center_shared_signal_v1` — проверяемая гипотеза, мотивированная общим положительным drift и root collapse из §49: убрать channel-mean только из суммы трёх content-dependent shared terms и проверить, восстановится ли различимость контекстов. Выбор этих terms не считается подтверждённым attribution result до фактического отчёта §50.

Для входов $L$ и $R$, после существующих channel rolls, вычисляется:

$$
S=b_0 \odot L+b_1 \odot R+b_2 \odot(L \odot R)
$$

$$
S_c=S-\operatorname{mean}_{channels}(S)
$$

Затем к $S_c$ добавляются без центрирования:
- три соответствующих content-dependent компонента `level_residual[level]`;
- shared и level channel biases;
- `node_residual`.

После этого без изменений применяется `tanh`. Centering выполняется отдельно для каждого node vector по последнему/channel dimension; оно не является BatchNorm, LayerNorm с обучаемыми параметрами или нормализацией по batch/sequence.

### 51.2. Backward compatibility и graph provenance

- `HELFractalConfig.center_shared_signal` добавлен как boolean с default `false`.
- При `false` сохраняется исходная arithmetic path: `base_rule + level_residual`, затем прежние left/right/cross/bias terms. Это намеренно оставляет старые model manifests совместимыми; старые checkpoints без нового config field загружаются с default `false`.
- При `true` конфигурация и каждый `operator.level.*` graph node явно описывают axis, scope и placement centering. Loader сверяет graph manifest с executable model schema, поэтому checkpoint с включённым режимом не может быть принят за baseline graph.
- Обучаемые параметры, их shapes/count, multi-scale objective, FractalGraphFlow и RFS2 tensor schema не меняются. Никакие residual groups не удаляются.

### 51.3. Создание candidate без изменения baseline

Добавлен `experiments/HEL_FRACTAL_01_CREATE_CANDIDATE.py`. Он:
1. загружает baseline checkpoint и проверяет, что centering ещё выключен;
2. создаёт модель с теми же context/width и `center_shared_signal=true`;
3. копирует все tensors и сверяет exact parameter digest и parameter count;
4. записывает отдельный initialization checkpoint, сохраняя dataset manifest/split hashes, optimizer settings и исходные CPU/CUDA RNG tensors;
5. сбрасывает только candidate step, bytes-seen и validation history: прежние validation measurements не являются оценкой нового forward operator;
6. сохраняет baseline SHA/step/loss и marker `training_started=false` в candidate metadata;
7. создаёт отдельный JSON training config с output directory, отличным от baseline.

Initializer не принимает dataset path, не читает train/validation/test data и не открывает test. Во время последующего candidate training `HEL_FRACTAL_01_TRAIN.py` сохраняет candidate metadata и отмечает фактическое число candidate steps. Baseline checkpoint не перезаписывается.

### 51.4. Candidate training protocol

Создание initialization checkpoint:

```powershell
python -m experiments.HEL_FRACTAL_01_CREATE_CANDIDATE `
  --baseline-checkpoint <baseline-best.rfs2> `
  --output <candidate-root>\initialization.rfs2 `
  --device cuda
```

Обучение отдельного candidate с автоматически созданным config:

```powershell
python -m experiments.HEL_FRACTAL_01_TRAIN `
  --config <candidate-root>\initialization.config.json `
  --data-dir <same-dataset-directory> `
  --resume <candidate-root>\initialization.rfs2
```

Candidate использует настройки optimizer и corpus из baseline, но начинает собственный step schedule с нуля и пишет checkpoints в отдельный output directory, заданный initializer config. Trainer теперь нормализует output directory и сохраняет фактический resolved path в `training_config.output_dir`, в том числе при CLI override; это проверяется отдельным end-to-end test.

Важно: прямой запуск `HEL_FRACTAL_01_TRAIN.py` — это candidate training, а не полный acceptance pipeline §36. Его best checkpoint выбирается по обычным sampled validation batches, а не по paired fixed-window gate. После обучения обязательны отдельные paired baseline/candidate measurements на одних и тех же детерминированных train/validation windows: per-scale CE, root cosine/dispersion, activation attribution/saturation и prediction diversity; generation probes также оцениваются отдельно. До такого сравнения нельзя считать candidate принятым или заменившим baseline. Не использовать test для выбора шага, гиперпараметров или варианта.

`EVOLVE.py` реализует фиксированные paired validation/test gates, но его текущая mutation — width growth; он не переключает `center_shared_signal` относительно baseline. Поэтому его нельзя выдавать за уже готовый gate для этой архитектурной мутации. Test gate остаётся отдельной одноразовой процедурой §§36–42, однако RU test, полученный импортёром из исходного train split, не следует называть внешним независимым корпусом: до открытия нужна отдельная проверка, что его документы не использовались прежними моделями.

### 51.5. Regression coverage и ограничения

Добавлены проверки:
- точного channel mean removal только из суммы трёх shared base-rule content terms;
- сохранения level residuals, channel biases и node residual вне centering;
- градиентов по shared и level parameters;
- побитового сохранения baseline arithmetic path при default `false`;
- graph-manifest differentiation и сохранения режима при width/context growth;
- candidate initialization с exact parameter copy, неизменным baseline file, перенесённой provenance/RNG и отдельным config;
- первого candidate training/save с сохранением candidate metadata.

**Не утверждается:** что centering улучшает validation loss или генерацию; что положительный drift устранён на реальном checkpoint; что candidate принят. Это минимальная экспериментальная гипотеза. Возможен и регресс, если общая компонента несёт полезную информацию. До фактического train/validation сравнения baseline остаётся канонической рабочей точкой.



### 51.6. CPU acceptance

- Первый запуск после implementation commit `0a757d85367668925f4d3dd5b034616202d50cb43136acfe2961c8c42e1eed94`: Actions run `53100842804` — `compileall` passed, tests `1 failed, 43 passed`; единственный отказ — пропущенный import `pathlib.Path` в новом candidate-initializer test, не runtime model code.
- Исправление test import и формул ledger: commit `66bc9fa9f313348634fc355fb74b5844a7f4f772be827f6d35a43a1e0f7e8c15`.
- CPU Actions run `53100930358` на исправленном code commit: **completed/success**; `python -m compileall -q hel experiments` passed; `python -m pytest -q experiments/tests` — **44 passed in 1.30s**.
- Commits `49212e7279692f5279598d76d3349b6dbfe288ba83720d0cc1b2cf4ee512cd01` и `d400566275c7f3b792ce1f1c3e994182b90278837060976ffb3ad2cfe6fe5ab0` были docs-only. Позднее code commits `a145b2722608d31db8168471a57c174235ac61afa8ab9ff08f0c087afc86cb23`, `014fe3d792e81f600ec9eeb7fa91dfabc469c215bfa05da5421eab416c949e26` и `ea789b925895bb9fa23adb7544477d5c1a226ef95c9b1f17c013940b642ee135` расширили candidate-aware diagnostics, path safety и training metadata; их свежие проверки приведены в §51.8.
- Security scan run `53100930347` для code commit `66bc9fa` завершился **success**; run `53101112690` для более раннего docs-only main также **completed/success**. Они не заменяют scan актуального code commit, см. §51.8.

CPU acceptance проверяет synthetic fixtures, exact copy/immutability, graph manifest, legacy arithmetic and one-step candidate resume/save. Он не означает, что GPU candidate обучен или что его train/validation качество лучше baseline.


### 51.7. Результат аудита протокола и исправления диагностического hook

При повторном чтении ledger и исходников после реализации найдены два расхождения, которые фиксируются явно:

1. До получения нового user-run JSON по §50 нельзя говорить, что именно shared left/right/cross создают основной depth drift. Формулировка §51.1 скорректирована: centering — гипотеза из общих симптомов §49, не вывод из term attribution. Если candidate уже обучается, этот run остаётся exploratory candidate, а не причинным подтверждением.
2. Первоначальный `_composer_forward_hook` в `HEL_FRACTAL_01_DIAGNOSE.py` реконструировал baseline preactivation и не учитывал `center_shared_signal=true`. На centered candidate он мог показывать неверные `preactivation_mean/RMS` и неполное term attribution, хотя CE, output saturation и root-state metrics оставались вычислены по реальному forward output. Hook теперь добавляет явный десятый term `shared_signal_centering_correction`; сумма десяти contributions реконструирует именно centered operator preactivation. Новая regression проверяет mean/RMS против фактической формулы кандидата.
3. Candidate initializer теперь отказывается от symlink components для baseline/output/config paths и записывает фактически выбранный device в generated training config. Это согласует новый helper с path-safety принципами §37.2 и убирает двусмысленность между device initializer и subsequent trainer.
4. Предыдущий PowerShell пример передавал CLI `--output-dir`, отличный от generated config. Раньше это создавало расхождение в metadata; trainer теперь записывает фактический resolved output path. Новая regression выполняет candidate resume с CLI override и сверяет путь в RFS2 metadata с физическим расположением checkpoints. Старые checkpoints, созданные до этого fix с несовпадающим override, автоматически не переписываются.

**Статус acceptance:** code-level candidate plumbing — CPU tested; actual candidate training/paired validation на пользовательском checkpoint — не подтверждены этим ledger. После обучения baseline и trained candidate нужно измерить одними seed/sample/batch settings на train и validation. Тестовый split не использовать для подбора. Текущий RU test derivation из source train не является доказательством независимости от всех прежних моделей.


### 51.8. Последующие code fixes и актуальная CPU acceptance

- Commit `a145b2722608d31db8168471a57c174235ac61afa8ab9ff08f0c087afc86cb23`: candidate-aware composer attribution (добавлен `shared_signal_centering_correction`), initializer symlink guards и сохранение фактически выбранного device. CPU Actions run `53102524079` — **completed/success**, `compileall` passed, **46 passed in 1.95s**. В одном regression test был Python warning при преобразовании tensor-with-grad в scalar; численный тест прошёл.
- Commit `014fe3d792e81f600ec9eeb7fa91dfabc469c215bfa05da5421eab416c949e26`: test-only detach для устранения warning. CPU Actions run `53102644144` — **completed/success**, `compileall` passed, **46 passed in 3.16s**, без warning из regression.
- Текущий code commit `ea789b925895bb9fa23adb7544477d5c1a226ef95c9b1f17c013940b642ee135`: trainer теперь записывает resolved output directory в checkpoint metadata даже при CLI override; integration test сверяет metadata с фактическим расположением candidate checkpoint. CPU Actions run `53102777450` — **completed/success**, `compileall` passed, **46 passed in 2.28s**.
- Security scan run `53102777386` для текущего code commit оставался `in_progress` при последней проверке; security acceptance этого commit пока не заявляется.

CPU acceptance подтверждает диагностическую арифметику, path safety, checkpoint metadata consistency и synthetic candidate resume/save. Он всё ещё не является обучением candidate на реальном RU checkpoint и не заменяет paired validation или независимую оценку качества.
## 52. Обучение centered shared-signal candidate и полученные RFS2 checkpoints

**Дата записи:** 2027-01-01. Дата/время самого training run не записаны в metadata обоих checkpoint.  
**База кода на момент записи:** main 0e810cd9698eea303ff70d8c73faefb40e01e59a513178c4ea364fa9417c7380; последний code commit candidate/trainer ea789b925895bb9fa23adb7544477d5c1a226ef95c9b1f17c013940b642ee135.  
**Тип записи:** фактические user-provided trained checkpoint artifacts, проверка структуры и целостности RFS2, фиксация результата candidate training. Это не paired acceptance и не promotion baseline.

### 52.1. Что было добавлено и пересобрано после диагностики §49

После read-only диагностики из §49 реализован отдельный вариант center_shared_signal_v1 из §51 и последовательно исправлен экспериментальный tooling:

1. Candidate-модель создаётся отдельным checkpoint из неизменённого baseline: center_shared_signal=true, context_bytes=128, width=128. Начальные trainable tensors копируются точно; число параметров и tensor shapes не меняются. Centering применяется только к сумме трёх shared content-dependent terms (left/right/cross) по оси channels на каждом узле, до level residual bias и node residual. Остальные residual и bias terms сохранены.
2. HEL_FRACTAL_01_DIAGNOSE.py стал учитывать centered forward path: в attribution добавлен десятый term shared_signal_centering_correction. Regression проверяет реконструкцию фактического preactivation mean/RMS centered operator, а не baseline-формулы.
3. Candidate initializer получил проверки symlink-компонентов для baseline/output/config paths и запись выбранного device в generated config.
4. Trainer исправлен так, чтобы resolved фактический output directory сохранялся в checkpoint training metadata, включая случай CLI --output-dir override. Добавлена интеграционная проверка соответствия metadata и фактического output path.
5. Исправлен test-only scalar-conversion warning в диагностической regression. Эти изменения описаны в §51.7–§51.8; архитектурная гипотеза не была превращена в утверждение о доказанном причинном механизме.

### 52.2. Code-level verification после исправлений

- Commit a145b2722608d31db8168471a57c174235ac61afa8ab9ff08f0c087afc86cb23: CPU Actions run 53102524079 — success; compileall passed; **46 passed**.
- Commit 014fe3d792e81f600ec9eeb7fa91dfabc469c215bfa05da5421eab416c949e26: CPU Actions run 53102644144 — success; compileall passed; **46 passed**.
- Code commit ea789b925895bb9fa23adb7544477d5c1a226ef95c9b1f17c013940b642ee135: CPU Actions run 53102777450 — completed/success; compileall passed; **46 passed in 2.28s**.
- Security scan для code commit ea789b9, run 53102777386, после проверки §51.8 завершился **completed/success**. Security scan для последующего docs-only main commit 0e810cd, run 53102930247, также **completed/success**.

Эти Actions runs подтверждают CPU-side code/test correctness. Они не выполняли user checkpoint training и не являются доказательством качества модели.

### 52.3. Provenance обученных checkpoint

Оба предоставленных файла прочитаны как RFS2 2.0. Для каждого успешно проверены header CRC32, container body SHA-256, footer marker, все chunk SHA-256/CRC32, размеры и SHA-256 восстановленных tensors. В каждом архиве — **19 chunks, 19 tensors**, все trainable tensors имеют ожидаемый F32 dtype/shape; суммарно **23,425 параметров**.

Оба checkpoint содержат:
- model_format=HEL-FRACTAL-MODEL, model_version=0.2.0;
- center_shared_signal=true, context_bytes=128, width=128;
- candidate variant center_shared_signal_v1;
- baseline checkpoint SHA-256 e4fe8784474166e8f1c442a60a26a62ec132c252949e7d075e3e79266a204c46;
- baseline initialization parameter digest 417ff5ce2aa5dc9b28d22496b05e35c9475f8b65f5430e149b1150dacffc1d16, одинаковый в полях baseline_parameter_digest и initialized_parameter_digest, что подтверждает точную исходную копию параметров;
- dataset manifest SHA-256 2ab69b37095a487fb3b5a32572cdb2fbf0ed24a7ae1418a8c9d9827eb171a993;
- RU train stream SHA-256 d8b477dc4e611e84c08ca5842415706567a52579db91b03d8998a50ac3edba1d;
- RU validation stream SHA-256 7d29d4222c51846f4639760a1a69941d4226c6b8c23fcfb8a87f68bdf3563acf;
- test_split_accessed=false в candidate metadata.

Dataset provenance совпадает с исходным baseline provenance. Архивы не содержат диагностического JSON отчёта, а только model tensors, metadata и training validation history. Флаги test_split_accessed=false — записанные checkpoint metadata; test split этим анализом не открывался.

### 52.4. Training configuration, сохранённая в checkpoint

- Candidate был инициализирован от baseline step **19,600**, но candidate training counter сброшен и обучение candidate началось с нулевого шага.
- Optimizer: FractalGraphFlow; precision: FP32.
- Training config: **20,000 steps**, batch size **32**, learning rate **0.02**, seed **42**, evaluation interval **200 steps**, **8 evaluation batches**.
- Optimizer config: base_rule_lr_scale=0.5, residual_lr_scale=0.5, residual_l2=0.0005, scale_coupling=0.002, max_grad_norm=1.5.
- Config сохраняет device=auto, а не фактическую выбранную runtime-платформу. Поэтому только по этим двум архивам нельзя независимо подтвердить, что обучение выполнялось именно на CUDA/GTX 1650; точная runtime device provenance отсутствует.

### 52.5. Полученные веса и validation history

| Артефакт | Checkpoint step | Candidate steps completed | best validation loss в metadata | Последняя записанная validation оценка | Bytes seen |
|---|---:|---:|---:|---:|---:|
| best(1).rfs2 | 18,800 | 18,800 | **1.9631989151** | 1.9631989151 на step 18,800 | 77,004,800 |
| latest.rfs2 | 20,000 | 20,000 | **1.9631989151** (исторический best) | **1.9967258424** на step 20,000 | 81,920,000 |

- best(1).rfs2 — лучший сохранённый checkpoint по встроенной training validation history; его лучший результат достигнут на step **18,800**.
- latest.rfs2 — финальный checkpoint на step **20,000**. Поле best_validation_loss в нём остаётся историческим минимумом 1.9631989151, а не loss последнего шага; последняя validation запись равна 1.9967258424.
- Baseline metadata сообщала best validation loss **2.6021457911**. Новый candidate best ниже на **0.6389468759** (примерно **24.55%** относительно baseline scalar). Это полезный положительный сигнал, но сравнение не является formal paired gate: обычная training validation history не заменяет оценку baseline и candidate на одном и том же заранее зафиксированном наборе окон.
- Весовые состояния действительно изменились после инициализации и различаются между best/latest. Parameter digest, вычисленный тем же алгоритмом model_parameter_digest из experiment code:
  - initialization/baseline parameter digest: 417ff5ce2aa5dc9b28d22496b05e35c9475f8b65f5430e149b1150dacffc1d16;
  - best step 18,800: 837c36582cd926929edc4df9088b4d9ec60780cebffacd67db2bc9772f86560b;
  - latest step 20,000: ca1af5ab960f99789b20de86257e6e54e7838455987c96535574fe6168df14be.
- SHA-256 файлов:
  - best(1).rfs2: 20e506db4fc96128afd992b615224a2910b880b7e154466a80302b44446061c2 (114,376 bytes);
  - latest.rfs2: 4c2b0a1e27916c125f90374ecff9d5611cec8e31dc3de0eeed3b6a78a78e7443 (114,387 bytes).

Файлы предоставлены как пользовательские артефакты и в этот commit репозитория не добавлялись; ledger фиксирует их имена, SHA-256 и checkpoint metadata для воспроизводимой идентификации.

### 52.6. Интерпретация и следующий acceptance gate

**Вывод по обучению:** candidate center_shared_signal_v1 успешно прошёл 20,000 записанных training steps. Встроенный scalar validation best улучшился относительно baseline metadata; best checkpoint находится на step 18,800, а final/latest на step 20,000 показывает более высокую последнюю validation loss. Это указывает, что best checkpoint следует проверять в первую очередь; latest сохраняется как отдельная финальная точка и не подменяет best.

**Не утверждается:** что centering устранил root representation collapse; что улучшились per-span CE, root-state dispersion, activation saturation или byte prediction diversity; что улучшилась свободная генерация; что candidate прошёл §36 acceptance или может заменить baseline. Для этих выводов в предоставленном наборе нет новых read-only diagnostic JSON и generation probes.

**Следующий шаг без обращения к test:** запустить исправленный HEL_FRACTAL_01_DIAGNOSE.py на неизменённом baseline и на обоих candidate artifacts (best и latest) с одним manifest и одинаковыми train/validation окнами, например samples=512, batch-size=8, seed=20270101, gradient-probes=2, без ablation. Сопоставить per-scale CE/top-1 и frequency baseline, prediction diversity/histograms, root pairwise cosine/dispersion, composer preactivation terms (включая десятый centering correction), tanh saturation и gradients. Затем отдельно провести generation probes. Не открывать test для candidate tuning; текущий RU test split derived from source train и независимость его от прежних моделей не доказана. До завершения paired validation и качественной generation review baseline остаётся canonical checkpoint, а trained candidate — exploratory.
## 53. Парная read-only диагностика baseline и centered candidate на фиксированных RU train/validation окнах

**Дата:** 2027-01-01.  
**Цель:** проверить, изменились ли multi-scale byte prediction и root-context geometry после center_shared_signal_v1, используя одни и те же детерминированные окна для baseline и обоих candidate checkpoints.  
**Тип записи:** пользовательские checkpoint artifacts + read-only paired evaluation. Test split не открывался.

### 53.1. Checkpoint provenance и соответствие baseline

Для сравнения использованы четыре checkpoint:

| Роль | Файл | SHA-256 | Step | Config |
|---|---|---|---:|---|
| Baseline best | best(2).rfs2 | e4fe8784474166e8f1c442a60a26a62ec132c252949e7d075e3e79266a204c46 | 19,600 | centering=false |
| Baseline latest | latest(3).rfs2 | 16225904b26995a98b77fc73d0a235cda948d0f5bc522cb1b5a2fc77e0e43d96 | 20,000 | centering=false |
| Candidate best | best(1).rfs2 | 20e506db4fc96128afd992b615224a2910b880b7e154466a80302b44446061c2 | 18,800 | centering=true |
| Candidate latest | latest.rfs2 | 4c2b0a1e27916c125f90374ecff9d5611cec8e31dc3de0eeed3b6a78a78e7443 | 20,000 | centering=true |

Все четыре модели имеют context=128, width=128 и **23,425 параметров**. Candidate metadata содержит:
- baseline checkpoint SHA e4fe8784474166e8f1c442a60a26a62ec132c252949e7d075e3e79266a204c46;
- baseline step 19,600 и baseline validation best 2.6021457911;
- variant=center_shared_signal_v1, training_started=true, candidate_steps_completed 18,800 / 20,000;
- baseline и initialized parameter digest 417ff5ce2aa5dc9b28d22496b05e35c9475f8b65f5430e149b1150dacffc1d16, то есть candidate был инициализирован точной копией baseline trainable state.

Baseline-best SHA точно совпадает с baseline reference внутри candidate metadata. Parameter digests после обучения различны: baseline 417ff5..., candidate best 837c36582cd926929edc4df9088b4d9ec60780cebffacd67db2bc9772f86560b, candidate latest ca1af5ab960f99789b20de86257e6e54e7838455987c96535574fe6168df14be. Следовательно, сравнение относится к ожидаемой линии происхождения, а не к произвольным checkpoint с похожими именами.

### 53.2. Dataset provenance и запрет test

Загруженный metadata.json имеет SHA-256 2ab69b37095a487fb3b5a32572cdb2fbf0ed24a7ae1418a8c9d9827eb171a993, совпадающий с provenance всех checkpoint. Проверены размеры и SHA самих train/validation потоков:

| Split | File | Bytes | SHA-256 |
|---|---|---:|---|
| train | train_ru.u8 | 107,809,222 | d8b477dc4e611e84c08ca5842415706567a52579db91b03d8998a50ac3edba1d |
| validation | val_ru.u8 | 12,445,359 | 7d29d4222c51846f4639760a1a69941d4226c6b8c23fcfb8a87f68bdf3563acf |

Оба потока точно совпали с byte count и SHA из metadata и checkpoint provenance. Файл test_ru.u8 был приложен к сообщению, но **не открывался и не читался**. Metadata описывает test как 5% выборку, детерминированно выделенную из source train exact-content groups; поэтому сам по себе этот split не доказывает независимость от ранее обучавшихся моделей.

### 53.3. Фиксированный протокол

- Для каждого split выбрано по **512 уникальных окон** длиной 129 bytes (128-byte context + target), без replacement.
- Sampling: random.Random(20270101).sample(...); train и validation sampled отдельно. Один и тот же массив окон внутри split использован для всех четырёх checkpoints.
- Batch size 8; все 512 окон участвуют в CE, top-1, prediction histogram, root-state и composer activation aggregates.
- Gradient probes: один и тот же первый batch из 8 окон для каждой модели и каждого split; никаких optimizer steps.
- Precision FP32, execution device CPU, PyTorch 2.10.0+cpu. В этой execution environment CUDA недоступна.
- Ablation не запускался. Никаких файлов или содержимого test split не читали.

**Implementation note:** paired execution использует forward/training-loss equations текущего hel/fractal_text.py и соответствующие формулы diagnostics, включая десятый shared_signal_centering_correction term. Локально был воспроизведён тот же model/diagnostic path для CPU execution; штатный CLI файл из репозитория не запускался как отдельный subprocess. Следовательно, это воспроизводимый paired CPU calculation, но не пользовательский GTX1650 run.

### 53.4. Multi-scale cross-entropy

Среднее восьми per-scale CE на фиксированных 512 окнах:

| Split | Baseline best | Baseline latest | Candidate best | Candidate latest |
|---|---:|---:|---:|---:|
| train | 2.62683 | 2.60612 | 2.00169 | 1.99603 |
| validation | 2.61896 | 2.59869 | 1.99640 | 1.99078 |

Относительно baseline-best fixed-window validation macro CE candidate best ниже на **23.77%**, candidate latest — на **23.99%**. Даже baseline latest (step 20,000 без centering) остаётся существенно хуже candidate latest: снижение macro CE candidate относительно baseline latest — **23.39%** на validation. Это помогает отделить эффект candidate от простого продолжения исходного baseline ещё на 400 steps.

Validation CE отдельно по каждому span:

| Span | Baseline best | Baseline latest | Candidate best | Candidate latest |
|---:|---:|---:|---:|---:|
| 1 | 2.3965 | 2.3784 | 2.0032 | 1.9961 |
| 2 | 2.3116 | 2.2669 | 1.9847 | 1.9829 |
| 4 | 2.4581 | 2.4361 | 1.9532 | 1.9506 |
| 8 | 2.5837 | 2.5660 | 1.9639 | 1.9625 |
| 16 | 2.7682 | 2.7460 | 1.9989 | 1.9954 |
| 32 | 2.7147 | 2.6888 | 1.9719 | 1.9670 |
| 64 | 2.8867 | 2.8792 | 2.0266 | 2.0187 |
| 128 | 2.8323 | 2.8281 | 2.0688 | 2.0529 |

На этих fixed windows candidate CE ниже baseline на **каждом из восьми spans**. На span 128 validation top-1 baseline равен frequency baseline (**32.62%**) и предсказывает один уникальный byte. Candidate best достигает **39.06%** при пяти уникальных predicted bytes; candidate latest — **38.87%**, также пять уникальных bytes. На train pattern аналогичен: baseline span 128 top-1=29.49%, frequency baseline=29.49%, один predicted byte; candidate top-1=38.87% при шести unique (best) и 38.87% при семи unique (latest).

Это уже не просто улучшение scalar best-validation metadata: оно воспроизводится на заранее зафиксированных одинаковых контекстах и видно по каждому recursive scale.

### 53.5. Root-context representation geometry

| Split / model | Mean pairwise cosine | Minimum cosine | Mean pairwise L2 | Mean channel std |
|---|---:|---:|---:|---:|
| train — baseline best | 0.999202 | — | 0.36499 | 0.006845 |
| validation — baseline best | 0.999077 | 0.986629 | 0.38615 | 0.007577 |
| validation — baseline latest | 0.999026 | 0.984910 | 0.39685 | 0.008062 |
| train — candidate best | 0.971559 | — | 2.19125 | 0.053787 |
| validation — candidate best | 0.972452 | 0.898068 | 2.15603 | 0.053286 |
| validation — candidate latest | 0.972378 | 0.898567 | 2.15723 | 0.053147 |

Centering materially increases root-state dispersion: validation mean pairwise cosine falls from approximately 0.9991 to 0.9724; mean channel standard deviation rises from approximately 0.0076 to 0.0533. This is strong evidence that the baseline's nearly collinear root representations are less collapsed in the candidate. However, cosine around 0.972 is still high; this must not be described as fully decorrelated or information-complete representations.

### 53.6. Composer preactivation, centering contribution and saturation

The centered diagnostic hook includes the exact tenth term shared_signal_centering_correction, and signed contribution means sum back to measured preactivation mean within the configured 1e-5 tolerance.

Validation examples:

| Model | Level | Preactivation mean | Preactivation RMS | tanh saturation abs(output)>=0.95 | Low-slope fraction |
|---|---:|---:|---:|---:|---:|
| Baseline best | 0 | 0.1640 | 0.7038 | 3.13% | 3.13% |
| Baseline best | 5 | 1.0370 | 1.7310 | 37.93% | 38.28% |
| Baseline best | 9 | 1.2750 | 1.8190 | 38.88% | 42.11% |
| Candidate best | 0 | 0.0942 | 0.8157 | 4.11% | 4.20% |
| Candidate best | 5 | 0.0815 | 1.6862 | 45.10% | 45.64% |
| Candidate best | 9 | 0.0694 | 1.6707 | 37.40% | 39.23% |
| Candidate latest | 0 | 0.0949 | 0.8187 | 4.12% | 4.28% |
| Candidate latest | 5 | 0.0822 | 1.6892 | 45.25% | 45.76% |
| Candidate latest | 9 | 0.0699 | 1.6717 | 37.78% | 39.80% |

At level 9 the centering correction contributes signed mean about **-0.2724** for candidate best and **-0.2763** for candidate latest, balancing positive shared left/right/cross terms; baseline level-9 preactivation mean is about **1.275**. Thus centering suppresses the depth-accumulated positive DC component in the measured preactivation.

**Important counter-signal:** tanh saturation is not reduced at every level. At level 5 candidate saturation is about **45.1–45.3%**, higher than baseline's **37.9%**. At level 9 candidate saturation is modestly lower than baseline, but still about **37–38%**. Therefore the experiment supports reduced DC drift and improved root-state dispersion; it does not demonstrate removal of saturation across the whole recursive tree.

### 53.7. Gradient probes

One identical 8-window minibatch per split/model was used for each per-scale gradient probe. Span-128 total parameter-gradient L2 values:

| Model | Train | Validation |
|---|---:|---:|
| Baseline best | 16.575 | 9.653 |
| Baseline latest | 17.131 | 9.750 |
| Candidate best | 11.207 | 10.076 |
| Candidate latest | 9.352 | 9.196 |

Gradients remain non-zero. These are local minibatch measurements, not confidence intervals and not evidence that any parameter group is more valuable. Do not rank architecture components by these values alone.

### 53.8. Greedy and sampled generation probes

Four fixed prompts were taken from the validation windows; each model generated 96 bytes per prompt. No test context was used.

**Greedy decoding:**
- Baseline best: 0/4 outputs valid UTF-8; each output had one unique byte (0xD0 repeated 96 times).
- Candidate best and latest: 3/4 outputs valid UTF-8; average **2.25 unique bytes** per output. Three prompts produce a repeated Cyrillic character «о»; the fourth output remains malformed and repetitive.

**Sampling at temperature 1.0**, same prompts and seed:
- Baseline best: 0/4 valid UTF-8; mean 24 unique bytes and 47.25 replacement characters per output.
- Candidate best: 0/4 valid UTF-8; mean 26.25 unique bytes and 33.25 replacement characters.
- Candidate latest: 0/4 valid UTF-8; mean 27 unique bytes and 30.25 replacement characters.

Candidate generation is less degenerate than baseline under these probes, but still not acceptable as free-form language generation: greedy continuations repeat characters and stochastic continuations produce malformed UTF-8. These probes are small, deterministic qualitative tests, not a semantic benchmark.

### 53.9. Decision and research status

**Positive result:** center_shared_signal_v1 shows consistent held-sample gains across all eight byte scales, improved top-1 relative to the frequency baseline, more diverse long-span predictions, markedly greater root-context dispersion and substantially lower deep-level preactivation mean. The improvement remains when comparing to baseline latest, not only baseline best.

**Remaining failure:** free generation is still highly repetitive; stochastic generation is not reliably valid UTF-8. Mid-level tanh saturation is higher than baseline. Root cosine remains high even after the improvement. The current report does not prove semantic competence or broad-corpus generalization.

**Status:** this is a strong positive paired-validation result for the architecture hypothesis, but it does **not** close the full acceptance requirements of §§36–42 and does not promote the candidate to canonical baseline. Keep baseline as canonical until generation quality is materially improved and the project-specific acceptance policy is satisfied. Do not open the uploaded test stream for tuning; the metadata also states that its 5% test was selected from source train, so independence from previous training remains unproven.

**Machine-readable report:** user-session artifact HEL_FRACTAL_PAIRED_DIAGNOSTIC_20270101.json; SHA-256 3938a05c835c2809455dd95dfe28999d673252d12335ceaf2b4be721d551f779. The report records all four checkpoints, fixed-window metrics, activation attribution, gradient probes and generation summaries. It is not stored as a binary file in the repository.


## 54. Strict UTF-8 constrained decoding для HEL Fractal Text generation

**Дата:** 2027-01-01.  
**Code commit:** `e8f2ed68cc1e1ffa34190a7b3f7bfb2b0fafaef025e4c4af0a432f563b8142cf`.  
**Тип изменения:** inference-only decoding constraint; модель, параметры, training objective, checkpoint format и train/evolution pipeline не меняются.  
**Основание:** generation probes §53.8 показали malformed UTF-8 в sampled output и высокую долю replacement characters. Текущий byte model предсказывает произвольный byte из 256 значений; старый generator не ограничивал допустимые UTF-8 последовательности и декодировал результат с `errors="replace"`.

### 54.1. Реализованный механизм

В `experiments/HEL_FRACTAL_01_GENERATE.py` добавлен небольшой DFA `UTF8DecoderState`:

- В начале code point допустимы ASCII и корректные leading-byte диапазоны: `C2–DF`, `E0–EF`, `F0–F4`. Изолированные continuation bytes, `C0/C1` и значения выше `F4` запрещены.
- Ограничены специальные первые continuation ranges: после `E0` — `A0–BF`; после `ED` — `80–9F` (исключение surrogate code points); после `F0` — `90–BF` (исключение overlong encodings); после `F4` — `80–8F` (предел U+10FFFF). Обычные последующие continuation bytes лежат в `80–BF`.
- DFA отслеживает оставшиеся continuation bytes. Leading byte разрешается только тогда, когда полный code point помещается в остаток `--max-new-bytes`; generation не заканчивается внутри UTF-8 code point.
- `constrain_next_byte_logits` маскирует недопустимые byte logits значением `-inf` **до** greedy или temperature/top-k sampling. Выбор производится из оставшегося допустимого множества.
- Strict UTF-8 decoding включён по умолчанию. Флаг `--raw-bytes` сохраняет прежний unconstrained режим для диагностических raw-byte экспериментов; в нём остаётся replacement decoding.

Проверка валидности относится к генерируемому суффиксу; prompt поступает как Python `str` и перед началом генерации кодируется в корректный UTF-8.

### 54.2. Regression и CPU acceptance

Добавлен `experiments/tests/test_hel_fractal_utf8_generation.py`. Тесты покрывают:

1. byte-budget boundaries: при одном доступном байте возможен только ASCII; 2/3/4-byte leading sequences разрешаются только если могут завершиться;
2. точные continuation ranges для 2-, 3- и 4-byte UTF-8 sequences;
3. отклонение isolated continuation, `C0/C1`, `F5–FF`;
4. отклонение overlong sequences, UTF-16 surrogate range и code points выше U+10FFFF;
5. полные Unicode boundary examples, включая U+10FFFF;
6. фактическое logit masking до sampling.

**CPU workflow:** Actions run `53113979026` для code commit завершился **completed/success**. `python -m compileall -q hel experiments` прошёл; полный `python -m pytest -q experiments/tests` — **69 passed in 2.36s**.

**Security scan:** run `53113978991` для code commit находился в progress на момент этой записи; security acceptance этого commit пока не заявляется.

### 54.3. Границы результата

- Strict decoder гарантирует синтаксически валидный UTF-8 output при штатном завершении и сохранении целого prompt. Это не улучшение learned byte probabilities и не evidence о грамматике, семантике или языковой компетентности.
- Ограничение может изменить sampling distribution, поскольку недопустимые byte choices удаляются и оставшиеся вероятности перенормируются. Для сырого распределения checkpoint следует явно использовать `--raw-bytes`.
- Новые checkpoint не обучались; inference probes на реальных baseline/candidate artifacts в strict mode в рамках этого commit не выполнялись.
- Ни train, ни validation, ни test streams этим commit не открывались; test split не использовался.
- Пользовательский Windows/GTX 1650 runtime не запускался. Acceptance относится только к CPU CI и synthetic decoder regressions.

**Статус:** strict UTF-8 decoding utility CPU-verified. §53 findings о repetitive generation, semantic quality, root-state geometry и tanh saturation остаются открытыми. Этот inference fix не закрывает acceptance §§36–42 и не меняет решение сохранять baseline как canonical checkpoint.

**Следующий контролируемый шаг:** повторить generation probes на тех же заранее зафиксированных validation prompts для baseline-best, candidate-best и candidate-latest, отдельно strict и raw-byte режимы; сравнить число уникальных UTF-8 code points/bytes, длины повторяющихся серий и долю replacement characters. Это диагностический validation-only эксперимент, а не повод открывать test или менять candidate acceptance policy.

## 55. HEL Fractal Text — воспроизводимый RSD starter, 20k steps и проверка resume на локальной машине

**Дата:** 2027-01-02.  
**Code snapshot:** `f4cc3daae1e9a7c62e7393e73fed052351c5472224682e47e92222e893cbfe10`.  
**CPU Actions:** run [53311588186](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53311588186) — completed/success, все 18 steps.  
**Тип записи:** обученный RFS2 checkpoint канонической HEL Fractal Text 0.3; continuation/resume, read-only validation diagnostics, strict UTF-8 probe и portable starter.  
**Статус:** готов к дальнейшему обучению; качество свободной генерации остаётся ниже acceptance уровня языковой модели/ассистента.

### 55.1. Архитектурный контракт сохранён

Используется канонический `HELFractalModel` из `hel/fractal_text.py`, без отдельной GRU/Transformer линии:
- `context_bytes=128`, `width=128`, `center_shared_signal=true`;
- 23,425 trainable parameters;
- рекурсивный byte encoder из восьми ordered binary leaves;
- общий ordered `FractalComposer`, прежние scale residuals и bit/context node-local residuals;
- multi-scale byte-continuation objective по spans 1,2,4,8,16,32,64,128;
- `FractalGraphFlow`, FP32; Adam/AdamW, BPE, attention и dense LM head не добавлялись;
- checkpoint — обычный RFS2 2.0 с model/data provenance, training state и RNG.

### 55.2. Данные и provenance

Источник: `nevmenandr/RSD`, immutable commit `506c235531eaf8dc74303e36bed0f9448a509088`. Фиксированный whole-work RU corpus:
- train: 8 works, 4,229,996 bytes, SHA-256 `dac110126dcaf56fc820919da1b1a36400f013218f296e1fca7c9d87c3f65db5`;
- validation: 3 works, 1,063,569 bytes, SHA-256 `0e3fa3436d6e261ae68fb625e57fdc30afa8e3a0128da4fcf35423fc6aab9ff9`;
- manifest SHA-256 `186de6fb788a1fff8c746b25b43f8d55e3cd7da2f613f996547232cdf52c65da`.

Исторический RSD test, уже использованный в прежних exploratory runs, в starter dataset не включён. На этом этапе нет независимого test результата и не заявляется untouched-test acceptance. Для следующего candidate gate подготовлен отдельный whole-work holdout extension из трёх новых произведений; его lifecycle описывается отдельно после завершения evolution run.

### 55.3. Обучение и learning-rate schedule

- Seed `20270102`, batch=16, base LR=0.02, FractalGraphFlow, FP32.
- Один и тот же model state обучался до step 6,000, сохранялся в RFS2, затем продолжался из этого RFS2 до **step 20,000**.
- `schedule_total_steps=40000` зафиксирован в checkpoint config: LR horizon не пересчитывается от локального `--steps` каждого сегмента.
- `best.rfs2`: step 18,000; SHA-256 `53f0cd203d22562c6cf0ac5aa0a34eb4b3139d38766de792b367895ddbc5b82a`, 112,947 bytes.
- `latest.rfs2`: step 20,000; SHA-256 `075ab536e1d69e85579010c5345466210a483c3e0d389d805ff8f1f480312b1d`, 113,030 bytes.
- Отдельный smoke-checkpoint после продолжения с step 6,000 до 6,001 прошёл RFS2 verification; SHA-256 `eaeafc617949c61c51f508ae49daf51f75f6349c2bc613bceb5f04a9f6ec03f7`.
- После скачивания release package локальный resume из `latest.rfs2` до **step 20,001** успешно завершился на CPU; checkpoint повторно прошёл `RFS2Reader.verify_all()`, сохранил 23,425 parameters, CPU RNG и schedule horizon 40,000.

### 55.4. Fixed-window validation diagnostics

Read-only diagnostic использовал 512 unique validation windows, seed=20270102, batch=8; test stream не был создан и не читался.

| Scale | Latest CE (nats) | Top-1 | Frequency baseline | Unique argmax bytes |
|---:|---:|---:|---:|---:|
| 1 | 2.1426 | 36.12% | 30.65% | 15 |
| 2 | 2.0249 | 39.26% | 30.73% | 9 |
| 4 | 2.0095 | 36.39% | 30.36% | 9 |
| 8 | 2.0971 | 37.43% | 30.32% | 7 |
| 16 | 2.0931 | 38.40% | 30.05% | 6 |
| 32 | 2.3151 | 31.15% | 28.66% | 5 |
| 64 | 2.2638 | 32.71% | 30.08% | 4 |
| 128 | 2.4362 | 32.03% | 29.30% | 4 |

Arithmetic mean of the eight scale losses (macro multi-scale CE; **not** conventional next-byte CE) is **2.17276 nats** for latest and **2.21266** for best. A separate read-only sample of 512 validation windows, seed=20270103, produced latest macro CE **2.16420**; per-scale top-1 remained above the corresponding frequency baseline on all eight spans. These are two sampled validation probes, not an independent test or semantic benchmark.

Root representation for latest: mean pairwise cosine **0.98232**, mean pairwise L2 **1.77108**, mean channel std **0.04233**. This is materially more dispersed than the collapsed checkpoint in §49 (cosine approximately 0.9991), but it is still highly correlated; the report must not call root states fully decorrelated.

### 55.5. Remaining collapse and generation quality

Centering suppresses the depth-accumulated positive preactivation mean: level-9 mean is approximately **0.0233**, compared with approximately 1.275 in the earlier uncentered diagnostic (§49). However level-9 preactivation RMS remains **1.6069**, tanh saturation `abs(output)>=0.95` is **26.60%**, and low-slope fraction is approximately 27%. Thus the positive DC drift is reduced, but amplitude/saturation and root-state correlation remain open.

Strict UTF-8 generation and sampling both produce valid UTF-8 by decoder constraint. Free output is still repetitive and linguistically poor (frequent loops through a few Cyrillic bytes/characters). The model is therefore a **trainable Fractal research starter**, not a fluent language model, assistant, semantic reasoner or accepted canonical replacement.

### 55.6. Release artifacts and continuation

The portable archive `hel_fractal_rsd_starter_20000steps_final.zip` contains:
- `best.rfs2`, `latest.rfs2`, pinned train/validation byte streams and metadata;
- HEL model, trainer, generator, diagnostics and RFS2 runtime;
- candidate-only evolution, dataset builder, Windows launcher, README, reports and SHA256SUMS.

Windows continuation example from the included README/config:
```powershell
py -m experiments.HEL_FRACTAL_01_TRAIN --config config.json --data-dir dataset --resume checkpoints/latest.rfs2 --steps 40000 --output-dir continued_run/checkpoints
```
The fixed LR horizon is 40,000; the run writes to a new output directory. CUDA/GTX 1650 execution was not available in the build environment and remains a target-machine check.

**Decision:** accept this artifact as the current reproducible HEL Fractal training starter, not as the final language-quality baseline. Keep the existing canonical policy and use the fresh whole-work holdout plus candidate-only `HEL_FRACTAL_01_EVOLVE.py` for the next width/topology experiment. Do not tune against the previously consumed RSD test or change the baseline checkpoint in place.


## 56. HEL Fractal Text — контролируемый рост ширины 128→160 и one-time whole-work gate

**Дата:** 2027-01-02.  
**Code snapshot:** `7d68198eb6367eec3bdab0dbf0258a14273c8d965ef68e8092179d718e342291`.  
**Evolution Actions:** [run 53318983650](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53318983650) — completed/success, все train/evaluation/release steps прошли.  
**PR:** [#13 — Continue canonical HEL Fractal Text with reproducible RSD starter and guarded width evolution](https://github.com/YearOR365/RFS2_Prototype/pull/13).  
**Тип изменения:** candidate-only capacity growth внутри канонического HEL Fractal Text; baseline не изменялся.

### 56.1. Архитектурный контракт

Candidate вырос из исходного checkpoint width128, step20,000 до width160, step26,000:
- `context_bytes=128`, `width=160`, `center_shared_signal=true`;
- 29,281 trainable parameters вместо 23,425 у baseline;
- сохраняются восемь ordered binary byte leaves, общий recursive `FractalComposer`, scale residuals, bit/context node residuals и multi-scale continuation;
- optimizer остаётся `FractalGraphFlow`; Transformer, attention, BPE, GRU, dense LM head и AdamW не добавлялись;
- 6,000 candidate-only steps, seed `20270103`, batch16, LR `0.002`, FP32;
- global `schedule_total_steps=40000`, continuation LR `0.00166`;
- checkpoint остаётся обычным RFS2 с training/evolution lineage и CPU RNG.

Width128 baseline был загружен из RFS2, перепривязан к расширенному manifest и проверен bit-exact: parameter digest до и после rebind совпал. Исходный checkpoint SHA-256: `075ab536e1d69e85579010c5345466210a483c3e0d389d805ff8f1f480312b1d`.

### 56.2. Candidate evolution: отрицательный и положительный прогоны

Первый эксперимент width128→160 (2,000 шагов, LR0.005) не прошёл validation gate: macro multi-scale CE кандидата `2.1001621` против `2.0968069` baseline на одинаковых фиксированных окнах. Test не открывался; checkpoint остался в quarantine.

Увеличение candidate-only обучения до 6,000 шагов с меньшим LR0.002 дало другой результат. В run 53318983650 paired validation gate прошёл:
- baseline macro multi-scale CE: `2.1242104657`;
- width160 candidate: `2.1192297824`;
- относительное улучшение: приблизительно **0.2345%** при обязательном минимуме 0.2%;
- maximum allowed per-language regression: 1%; для RU regression не зарегистрирован.

Значения являются средними `training_loss` по фиксированным validation batches (32 batches × 16 windows; seed `20270103 + 50000`). Это macro multi-scale objective по восьми spans, **не conventional next-byte cross entropy**.

### 56.3. Независимый one-time whole-work test

Для нового candidate gate создан fresh test extension из трёх полных RSD произведений:
- `bestuzhev_mulla.txt`;
- `lermontov_vadim.txt`;
- `pushkin_dubrovsky.txt`.

Исходные train и validation streams остались byte-identical к §55. Rebind проверял test stream только на целостность; test не использовался при обучении или validation. После прохождения validation EVOLVE открыл holdout ровно один раз и зафиксировал claim по fingerprint полного source corpus:
`6c5e9e75890ef985725e400966e14c04fb2d1fdd42e519b529fb8fef7628d1ca`.

Test gate:
- baseline macro multi-scale CE: `2.0575736724`;
- candidate macro multi-scale CE: `2.0610908680`;
- candidate хуже примерно на **0.171%**, что остаётся внутри заранее принятого допустимого предела 1%;
- test decision: **passed**.

Таким образом candidate прошёл установленную policy: минимум 0.2% улучшения на paired validation и не более 1% регрессии на независимом one-time test. Test не подтверждает улучшение на самом test; он лишь не обнаружил регрессию выше допустимого лимита. Его байты не включены в release.

Claim registry сохранён в репозитории и в portable archive:
`.hel_fractal_test_claims/6c5e9e75890ef985725e400966e14c04fb2d1fdd42e519b529fb8fef7628d1ca.json`.
Этот source corpus запрещено использовать для новых candidate test comparisons, независимо от split seed или baseline checkpoint.

### 56.4. Candidate checkpoint и integrity

- Accepted candidate: `candidate_width160_step26000.rfs2`, SHA-256 `86894800aee7fc00ac8e23271ac2598174d62c83d53c6fe10aeece0e3fa3e45c`, 137,362 bytes.
- Baseline rollback: `baseline_width128_step20000.rfs2`, SHA-256 `075ab536e1d69e85579010c5345466210a483c3e0d389d805ff8f1f480312b1d`, 113,030 bytes.
- `RFS2Reader.verify_all()` прошёл для обоих checkpoint.
- CI resume smoke из candidate до global step **26,001** прошёл; local CPU resume smoke из portable package до step26,001 также прошёл.
- После resume сохранены width160, 29,281 parameters, evolution/candidate metadata, `state.rng.cpu` и global LR horizon 40,000.
- Все 53 файла portable package прошли SHA-256 verification; `dataset/test_ru.u8` намеренно отсутствует, claim registry присутствует.

### 56.5. Generation и границы acceptance

Strict UTF-8 generation probe остаётся неудовлетворительным: candidate продолжает повторять несколько кириллических символов/байтов (`Ѐ`, `о` и подобные серии). Strict decoder обеспечивает корректность кодировки, но не грамматику, семантику или разнообразие языка.

**Решение:** width160 candidate **принят по формальным validation + one-time test gates для manual promotion**, но это не означает, что он стал fluent language model, assistant или завершённым HEL Cognitive Core. Сохранить width128 baseline как отдельную rollback-точку; не менять canonical pointer автоматически. Следующая работа должна измерять diversity/long-span root discrimination и улучшать free generation, не переоткрывая использованный test corpus. CUDA/GTX 1650 runtime в этой сессии не тестировался.

### 56.6. Release и continuation

Portable archive: `hel_fractal_rsd_evolved_width160_step26000.zip`. Он включает:
- accepted width160 RFS2 checkpoint и unchanged width128 baseline checkpoint;
- model/trainer/generator/diagnostics/evolution tools;
- train/validation bytes и expanded metadata, но не test bytes;
- immutable one-time test claim registry;
- `evolution.json`, paired validation/test gate results, rebind report, diagnostics и generation probe;
- `config_candidate_continue.json` и SHA256SUMS.

Windows continuation из global step26,000 до40,000:

```powershell
py -m experiments.HEL_FRACTAL_01_TRAIN --config config_candidate_continue.json --data-dir dataset --resume checkpoints/candidate_width160_step26000.rfs2 --steps 40000 --output-dir continued_candidate/checkpoints
```

**Статус:** это текущий accepted-by-gates HEL Fractal Text research checkpoint для следующего этапа развития. Он технически продолжим и проверен на CPU; качество свободной генерации остаётся ниже уровня языковой модели/ассистента. Не заявлять полную исходную HEL Cognitive Core цель достигнутой.


### 56.7. Standalone Windows package и local resume verification

Дополнительно сформирован пользовательский архив HEL_Fractal_RSD_Width160_Step26000_Starter.zip (portable folder содержит 71 file entry). SHA-256 архива: 1d870045f11246140d03395d381c4a81a3df998d122325ad85355702f230382e.

В standalone package добавлены:
- CONTINUE_HEL_FRACTAL_WIDTH160_WINDOWS.bat — продолжение candidate от global step26,000 до40,000;
- VERIFY_HEL_FRACTAL_ENV_WINDOWS.bat — проверка PyTorch/CUDA/GPU;
- reports/local_resume_smoke_26001.json — результат локальной проверки checkpoint.

На локальном CPU (PyTorch 2.10.0+cpu) повторно выполнены RFS2 integrity checks обоих checkpoint и фактический resume candidate до step26,001. После resume: width160, 29,281 parameters, schedule_total_steps=40000, state.rng.cpu, evolution и candidate metadata сохранены. Test bytes отсутствуют; одноразовый claim registry включён. CUDA не тестировалась.
