# HEL Cognitive Core — этапы развития starter 0.1

## Этап 0 — каркас control plane
- Определены рабочее состояние задачи и типизированный граф.
- Определён журнал событий и validated state updates.
- Определены контракты reasoner/critic/controller/executor.
- Добавлены базовый structural critic и rule-based controller.
- В starter есть набор unit tests, но в этой работе они не запускались.
- Долговременное хранение и crash-safe transactions ещё не решены.

## Этап 1 — подключить HEL без изменения весов
- Изучить существующую точку входа chat и model wrapper.
- Добавить адаптер для передачи input/context в базовую модель и получения структурированных предложений состояния.
- Начать с scripted или prompt-conditioned baseline; не называть его метакогницией без оценивания.
- Измерить latency, RAM/VRAM, token overhead и error rates.

## Этап 2 — рекурсивный reasoning module
- Определить, являются ли R1/R2 общими transformer blocks, adapters или recurrent adapter над существующей hidden dimension.
- Зафиксировать tensor shapes, normalization, positional/iteration signal и обновление recurrent state.
- Обучать на задачах, где дополнительный проход объективно улучшает ответ.
- Добавить adaptive halting и жёсткий compute budget.

## Этап 3 — graph-aware hypothesis reasoning
- Реализовать генерацию гипотез и предсказаний, выбор тестов.
- Добавить provenance источников и учёт независимости доказательств.
- Оценивать на контрпримерах, неоднозначных запросах и конкурирующих объяснениях.

## Этап 4 — RFS2
- Изучить реальные API RFS2 и семантику файлов/версий.
- Реализовать WeightFamilyStore adapter.
- Хранить общие блоки один раз, когда архитектура действительно разделяет параметры.
- Версионировать candidate и сохранять lineage.

## Этап 5 — контролируемое continual learning
- Собирать ошибки и успешные коррекции в candidate training data.
- Использовать teacher или независимый verifier там, где это необходимо.
- Проводить RU, EN, ZH, reasoning и regression evaluations.
- Публиковать только прошедшие проверки версии; не выполнять live self-overwrite.

## Этап 6 — мультимодальность
- Добавить audio и vision encoder/decoder через адаптеры к общей репрезентации.
- Повторно использовать контракты task state, graph и controller там, где это подходит модальности.
