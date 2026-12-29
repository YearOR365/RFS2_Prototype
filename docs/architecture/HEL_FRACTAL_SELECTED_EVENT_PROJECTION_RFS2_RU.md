# HEL — выборочная проекция событий фрактальной памяти (RFS2)

**Ветка:** `feature/hel-fractal-selected-event-projection-rfs2-2026-12-29`  
**Основа:** `feature/hel-fractal-train-step-profiler-rfs2-2026-12-29`  
**Назначение:** убрать повторную материализацию и обработку фрактальных событий, которые не попадают ни в один FPM memory view, не меняя рекурсивную память HEL и математическую функцию блока.

## 1. Контекст системы

RFS2 — Recursive Fractal Storage 2, архитектура рекурсивного фрактального хранения данных. Это не название расширения файла и не внешняя база для checkpoint. В используемом HEL-контракте RFS2 отвечает за типизированные архивы, bounded Writer, проверяемое чтение, FamilyGraph, immutable revisions, происхождение данных и восстановление логических тензоров.

HEL — самостоятельная генеративная система с рекурсивной памятью, адаптивным вычислением и управляемой эволюцией. Её долговременные веса, датасет, состояние AdamW, RNG, training cursor и история validation/growth остаются в RFS2. Данная оптимизация затрагивает только временный execution path FPM внутри neural runtime. Она не добавляет базу данных, sidecar state, новый тип checkpoint или новый RFS2 codec.

Внутри HEL сохранены:
- полная бинарная рекурсивная пирамида контекста;
- существующий обучаемый `FractalMerge` на каждом уровне и во всех блоках;
- байтовый словарь из 259 значений;
- канонический dyadic prefix cover и raw local tail;
- индивидуальный причинный key view каждого query tile;
- Fractal Tile Fusion и ограниченный кэш геометрии;
- validation-gated append-only рост модели.

В блоке остаётся causal SDPA как один из операторов собственной рекурсивной архитектуры. Эта оптимизация не подменяет HEL типовой sliding-window схемой и не является попыткой объявить модель «обычным Transformer».

## 2. Что показал CUDA trace

В исследованной конфигурации с 384 байтами контекста, local window 64 и query tile 128 полный набор построенных событий содержал 574 позиции:
- 384 сырых байтовых событий;
- 190 рекурсивных summary events.

Но в трёх FPM tile layouts использовались только 3 уникальных summary nodes. Вместе с 384 raw events рабочему attention path требовалось 387 событий, а не все 574.

Прежний код после построения полной пирамиды:
1. собирал все 574 события в единый тензор;
2. переставлял их в time order;
3. добавлял positional/level encoding каждому событию;
4. выполнял LayerNorm по всем событиям;
5. повторно выбирал raw Q positions, selected K/V positions и raw residual positions.

Большая часть summary activations не участвовала ни в одном tile key view. Trace также показал лишние gather/scatter и zeroing, связанные с повторным извлечением token-позиций.

Числа 574 и 387 относятся именно к этой геометрии (384 / 64 / 128), а не являются константами алгоритма для любой длины и policy.

## 3. Новая организация FPM execution

Новая последовательность выбранных событий имеет явный порядок:

`[raw token 0 ... raw token N-1] + [unique selected recursive summary nodes]`

Raw tokens занимают первые `N` позиций. Summary nodes добавляются после них в детерминированном порядке по времени завершения subtree и уровню.

### Что остаётся неизменным

Сначала, как и прежде, строится полный набор `values_by_level`: каждый рекурсивный merge выполняется тем же `FractalMerge`, с теми же входами, параметрами и порядком. Мы не удаляем уровни, не заменяем merge pooling, не сокращаем rank и не пересчитываем summary другим оператором.

Не меняются:
- веса, trainable parameters, имена и формы тензоров;
- tokenizer, loss, targets и разметка assistant bytes;
- FPM cutoff, prefix cover, local raw range и causal masks;
- порядок query tiles и их независимые attention-вызовы;
- generation prefix frontier, incremental merge и KV cache;
- модельная конфигурация и RFS2 FamilyGraph/revision schema.

### Что именно оптимизировано

После вычисления полной рекурсивной пирамиды runtime выбирает из неё только те summary values, на которые ссылаются префиксные покрытия tile layouts. Затем:
1. raw tokens и выбранные summaries собираются в tokens-first layout;
2. positional/level encoding применяется только к этому выбранному набору;
3. LayerNorm выполняется только по выбранным событиям;
4. Q projection читает прямой срез первых `N` позиций;
5. K/V projection выполняется по всему выбранному набору;
6. каждый tile получает свои прежние summary-prefix keys и raw causal range;
7. объединённый attention output передаётся в существующий Fractal Tile Fusion tail, где residual/FFN остаются теми же.

Так устраняются полный time-sort activation gather и два лишних raw-token gathers из горячего FPM пути. Геометрические индексы по-прежнему строятся в кэше и отображают исходные event positions на новые tokens-first KV positions.

Это оптимизация обработки уже созданной рекурсивной памяти, а не удаление самой памяти.

## 4. Эталон и проверки эквивалентности

В smoke suite сохранён независимый reference path: он строит полный time-sorted event tensor, применяет прежнюю позиционную обработку и выбирает raw Q / selected K,V прежними индексами. Этот путь используется только в проверке и не становится runtime default.

Сравниваются:
- logits всей модели;
- loss;
- градиенты каждого named parameter;
- градиент входных hidden activations;
- геометрия с короткой последовательностью и несколькими tile boundaries;
- производственная геометрия 384 / 64 / 128.

Отдельно остаются проверки:
- конечных forward/backward значений и градиентов;
- причинности при изменении будущих байтов;
- совпадения full forward с generation prefill;
- совпадения incremental advance с полным forward через несколько границ tile;
- bounded prefix cache и её byte budget.

В parity-тестах dropout выключен, чтобы сравнить именно математический execution path без влияния различной группировки RNG-вызовов. Это соответствует ранее принятому тестовому контракту Fractal Tile Fusion.

## 5. Ожидаемый эффект и ограничения

Ожидание основано на CUDA trace: уменьшение событий для positional encoding и LayerNorm, устранение нескольких gather/scatter путей и сокращение числа обрабатываемых activation positions в FPM runtime.

Оценка порядка 10–12 ms на шаг была только гипотезой по трассе. Это **не** измеренный результат данной ветки. Полная рекурсивная пирамида `FractalMerge` по-прежнему вычисляется, поэтому эта работа не сокращает всю стоимость рекурсивных merge GEMM. Она убирает избыточную обработку summary activations после построения пирамиды.

Необходимо сравнить:
- одинаковую immutable RFS2 model revision;
- одинаковую dataset revision;
- device, batch size, sequence length и AMP/FP32 режим;
- profiler settings и число warmup / measured steps.

CPU CI проверяет корректность и паритет. Он не подтверждает CUDA timing на GTX 1650. До локального CUDA smoke и A/B эту ветку следует считать исследовательским кандидатом, а не новым производственным baseline.

## 6. Целевая A/B процедура

Профилировщик read-only: он восстанавливает точные model/dataset/optimizer state из RFS2, выполняет временные in-memory train steps и не создаёт RFS2 revision. Запускать его на целевой GPU нужно только после остановки других HEL GPU-процессов.

На исходной profiler branch и на этой ветке выполнить одинаковую команду с одной и той же immutable revision. Пример для ранее профилированного checkpoint:

```powershell
& .\.venv-hel311\Scripts\python.exe -u -m experiments.HEL_FRACTAL_TRAIN_STEP_PROFILE_RFS2 --revision model-v000022-step-000044000 --device cuda --batch-size 24 --steps 20 --warmup-steps 5 --optimizer-implementation foreach
if ($LASTEXITCODE -ne 0) { throw 'HEL train-step profile failed.' }
```

Если пользовательская линия уже продвинулась, следует выбрать другую существующую immutable revision, доступную на обеих ветках, и передать её точное имя в обоих запусках. Нельзя сравнивать разные checkpoints или разные dataset revisions.

После read-only A/B выполнить CUDA smoke на целевой машине. Для продолжения обычного обучения переключаться на эту ветку следует только после завершения текущего обучения и после анализа parity/throughput. Качество модели по byte loss не объявляется улучшенным этим execution refactor; held-out validation и generation gates остаются прежними.

## 7. Что эта работа сознательно не делает

- Не вводит content-adaptive Fractal Router: текущая FPM policy остаётся геометрической.
- Не меняет FractalMerge, memory topology, tokenization или growth policy.
- Не внедряет custom CUDA kernels, torch.compile, padded/batched SDPA или native compressed-weight compute.
- Не меняет RFS2 format, writer, reader, FamilyGraph, checkpoint cadence или dataset/model family split.
- Не записывает geometry cache или временные activations в постоянное хранилище.

Следующие оптимизации следует изучать отдельно, начиная с повторного профиля нового execution path, чтобы не складывать сразу несколько гипотез в одну неотлаженную модификацию.
