# HEL Fractal 0.2 — mixed teacher forcing и generated-suffix roll-in

**Статус:** исследовательский training candidate; не включён в штатный trainer по умолчанию и не является promotion модели.

## Причина эксперимента

HEL Fractal 0.2 обучается на многошкальном teacher-forced objective: контексты в loss берутся из реального byte stream. Диагностика §§53–54 технического ledger показала сильное paired-validation улучшение center_shared_signal_v1, но слабую свободную генерацию: greedy continuation повторяется, stochastic raw-byte continuation содержит много replacement characters. Строгий UTF-8 decoder гарантирует синтаксис выходного потока, но не меняет выученные вероятности.

Гипотеза этой ветки: одной из причин является distribution shift между реальными контекстами, на которых считается основной loss, и контекстами, содержащими байты, выбранные самой моделью при autoregressive generation.

## Что именно добавлено

Новый opt-in режим реализуется в experiments/HEL_FRACTAL_01_ON_POLICY.py:

1. Основной multi-scale model.training_loss(real_windows) остаётся якорным objective.
2. Для дополнительной ветви берётся реальный префикс длиной context_bytes - rollin_steps.
3. Остаток контекста заполняется байтами, сэмплированными текущей моделью (temperature/top-k). Roll-in не создаёт псевдо-targets.
4. Модель получает loss только на реальном следующем байте из исходного окна, но после сгенерированного суффикса.
5. Общая цель: teacher_forcing_loss + on_policy_weight * on_policy_next_byte_loss.
6. Длина roll-in плавно растёт от 1 до заданного максимума. По умолчанию — до 16 байт; исходный teacher-forcing путь не меняется.
7. Validation выбирает одинаковые уникальные окна по фиксированному seed и отдельно сообщает teacher-forcing CE, on-policy CE и их composite. Test split не загружается и не читается.

В on-policy loss построение recursive context tree дифференцируемое и повторяет inference equations next_byte_logits. Это важно: штатный inference method имеет no_grad, поэтому просто вызвать его для обучающего loss было бы ошибкой — градиент не дошёл бы до HEL parameters.

## Запуск

Команда запускает 1,000 дополнительных шагов от изолированного centered candidate и пишет оба checkpoint в новую директорию:

~~~powershell
python -m experiments.HEL_FRACTAL_01_ON_POLICY --resume "PATH\TO\centered-candidate.rfs2" --output-dir "experiments\hel_fractal_01\on_policy_run" --steps 1000
~~~

Основные параметры:
- max-rollin-steps 16
- rollin-warmup-steps 800
- on-policy-weight 0.25
- temperature 1.0
- top-k 32
- learning-rate 0.002
- validation-rollin-steps 8
- validation-samples 512
- validation-seed 20270102

Скрипт требует center_shared_signal_v1 с checkpoint provenance, сверяет dataset manifest SHA, использует только train и validation, сохраняет checkpoint штатным RFS2Writer через существующий save_checkpoint, восстанавливает RNG из parent checkpoint и отказывается перезаписывать его директорию.

## Критерии проверки

Не считать снижение training loss достаточным. Сравнить baseline/current candidate/new candidate на одном зафиксированном наборе validation windows:
- multi-scale teacher-forcing CE;
- on-policy CE при rollout 8 и 16 байт;
- greedy generation: unique bytes/code points и max repeated-run;
- sampled generation: valid UTF-8 доля, replacement count, byte/code-point diversity;
- одинаковые prompt set, seed, temperature/top-k и byte budget.

Кандидат не продвигать, если on-policy CE падает ценой сильного роста teacher-forcing CE, если генерация остаётся циклической или если результат зависит от одного seed. Нужны несколько seed/repeat и ручная проверка нескольких continuation до заключения о качестве языка. Test split не использовать для выбора гиперпараметров.

## Ограничения

Этот подход — проверяемая гипотеза, а не гарантированное исправление exposure bias. Generated suffix может быть ошибочным/неестественным; raw-byte roll-in намеренно соответствует текущему сырому распределению модели. Teacher-forcing anchor сохраняет привязку к реальному корпусу, но не гарантирует грамматичность. Улучшение нужно подтвердить реальным запуском на закреплённых user-provided data/checkpoint artifacts и generation evaluation.
