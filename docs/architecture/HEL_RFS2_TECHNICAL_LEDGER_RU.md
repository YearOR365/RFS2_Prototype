# HEL / RFS2 — технический журнал архитектуры и эволюции

**Назначение документа:** единый проверяемый конспект технологий, механизмов и истории версий HEL и RFS2. Документ пополняется по веткам: ветка считается изученной только после проверки её дерева, истории коммитов и существенных исходников; результат записывается сюда до перехода к следующей ветке.

**Дата начала аудита:** 2026-12-31  
**Основная ветка документа:** `main`  
**Статус:** работа начата; изучена 1 ветка из списка уникальных ветвей; остальные помечены как не изученные.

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
| `analysis/local-rfs2-ai-snapshot-2026-12-26` | `a9b3656016` | Не изучена |
| `feature/fractal-pattern-discovery` | `c20b9a1531` | Не изучена |
| `feature/hel-dg04-hotpath-cache-fix-2026-12-28` | `3b29b42629` | Не изучена |
| `feature/hel-dynamic-rfs2-native-integration-2026-12-28` | `50d29f1205` | Не изучена |
| `feature/hel-elastic-fractal-rfs2-native-2026-12-28` | `7a6e09fbb1` | Не изучена |
| `feature/hel-fractal-200m-2026-12-27` | `99cb2a88d1` | Не изучена |
| `feature/hel-fractal-adaptive-capacity-evolution-rfs2-2026-12-29` | `65dc0b7e39` | Не изучена |
| `feature/hel-fractal-dynamic-growth-02-multiprocess-2026-12-27` | `248c022a08` | Не изучена |
| `feature/hel-fractal-dynamic-growth-03-incremental-reducer-2026-12-28` | `86d79b1a5e` | Не изучена |
| `feature/hel-fractal-dynamic-growth-04-resource-aware-2026-12-28` | `f59207e014` | Не изучена |
| `feature/hel-fractal-dynamic-growth-design-2026-12-27` | `2e3b694187` | Не изучена |
| `feature/hel-fractal-evaluation-2026-12-27` | `68175f159c` | Не изучена |
| `feature/hel-fractal-generator-01-graph-decoder-2026-12-28` | `49d9ccfdde` | Не изучена |
| `feature/hel-fractal-instruct-adaptive-batch-rfs2-2026-12-29` | `16bc025666` | Не изучена |
| `feature/hel-fractal-instruct-aggressive-batch-rfs2-2026-12-29` | `2305fb5eb8` | Не изучена |
| `feature/hel-fractal-instruct-full-data-fast-rfs2-2026-12-29` | `2daaf739e9` | Не изучена |
| `feature/hel-fractal-instruct-rfs2-2026-12-28` | `b693529165` | Не изучена |
| `feature/hel-fractal-learning-memory-evolution-rfs2-2026-12-30` | `36fba59e9c` | Не изучена |
| `feature/hel-fractal-prefix-memory-evolution-rfs2-2026-12-29` | `403c81a3bb` | Не изучена |
| `feature/hel-fractal-rfs2-native-200m-2026-12-27` | `e7baf00a88` | Не изучена |
| `feature/hel-fractal-selected-event-projection-rfs2-2026-12-29` | `18668b1d3b` | Не изучена |
| `feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29` | `8b2e64d139` | Не изучена |
| `feature/hel-fractal-train-step-profiler-rfs2-2026-12-29` | `6ae65ba3ec` | Не изучена |
| `feature/hel-fractal-training-prototype-2026-12-27` | `bc811c7204` | **Изучена — раздел 2** |
| `feature/hel-rfs2-native-memory-learning-2026-12-28` | `55ef0e613c` | Не изучена |
| `feature/hel-rfs2-native-store-core-2026-12-28` | `338bfe0284` | Не изучена |
| `feature/rfs2-family-compute-graph-2026-12-26` | `e1271f203b` | Не изучена |
| `hel/int4-cuda-runtime-integration` | `df7822c4a5` | Не изучена |
| `main` | `e82e996d08` | База для этого документа; не является самой новой HEL-веткой |
| `rfs2-core-validation-2026-12-29` | `224266a14b` | Не изучена |

### 1.2. Имена веток с одной и той же вершиной

Следующие 13 refs все указывают на один commit `3e06a5b9...`: `hel/int4-cuda-sm75-prototype`, `rfs2/master-roadmap`, `rfs2/unified-project`, `rfs2/w16-10-d-fault-hardening`, `rfs2/w16-10-e1-rfs2-production-bridge`, `rfs2/w16-10-e2-gpu-accelerated-bridge`, `rfs2/w16-10-e2-verified-baseline`, `rfs2/w16-10-e3-gpu-sha256`, `rfs2/w16-10-e3-source-intake`, `rfs2/w16-10-e-torch-executor-integration`, `rfs2/w16-10-f-serving-hardening`, `rfs2/w16-10-runtime-hardening`, `tmp/archive-content-inspection-20261218`. Они будут проверяться как общая вершина плюс исторические отличия, если такие имеются, а не как 13 независимых версий.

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
