# HEL Fractal 0.2 — multi-work corpus, fixed-context inference и continuation

**Статус:** исследовательский кандидат. Не считается готовым к продвижению до проверки генерации и независимого test split.

## Что было не так в предыдущем эксперименте

Предыдущий small-corpus run обучался на окнах строго из 128 байт. При этом использовавшийся для generation probe скрипт начинал с короткого 24–32-байтового промпта и после каждого предсказания добавлял новый байт в историю. Получается, что первые autoregressive предсказания вычислялись при длинах контекста 24, 25, ... 127 — режимах, которых не было в обучающем objective. После достижения 128 байт старая реализация продолжала наращивать дерево, а не сдвигала окно.

Позже регрессионный тест выявил и вторую, уже доказанную ошибку: инкрементальная сборка root в FractalStreamState расходилась с batch-инференсом на ragged-длинах (первое расхождение — 7 байт). Причина — частичное правое поддерево дополнялось нулями до присоединения уже накопленного левого carry. Старый generator использовал stream-state path; значит, на промежуточных длинах он мог получать не тот root, который задаёт batch-путь. Исправлен порядок композиции; regression suite сравнивает batch и stream logits на характерных не-кратных степенях двойки. Это конкретная ошибка реализации, способная объяснить часть или всю прежнюю деградацию генерации; количественный вклад ещё проверяется generation probes на старом checkpoint.

Отдельно остаётся вопрос распределения контекста: старый probe начинал с 24–32 байт и наращивал историю вместо скользящего окна 128 байт. Новый fixed-window generator устраняет это несовпадение. Эти две причины надо различать: одна — ошибка root composition, другая — различие длины контекста.

Новый benchmark:
- загружает старый checkpoint и сравнивает старый growing-context путь с точным rolling-window путём;
- сравнивает batch и incremental stream inference logits на одном и том же 128-byte контексте;
- измеряет CE, top-1, entropy, argmax frequency и геометрию 256 byte prototypes;
- сохраняет все generated samples и метрики, а не только loss.

Файл experiments/HEL_FRACTAL_02_GENERATE.py реализует строго фиксированное окно: при каждом предсказании модель видит ровно context_bytes байт, новый байт добавляется справа, самый старый удаляется слева. Короткий промпт намеренно отвергается — скрипт не маскирует нехватку обученного контекста padding'ом или динамическим ростом дерева.

## Датасет и split

Источник — Russian Stylometric Dataset, commit 506c235531eaf8dc74303e36bed0f9448a509088, исходные тексты зафиксированы Git blob SHA-1 и byte count. RSD README содержит сведения о статусе текстов: https://github.com/nevmenandr/RSD#readme.

Используются 13 русских текстовых файлов:
- train — 8 самостоятельных текстов / частей произведений, около 4.2 MB;
- validation — 3 других текста, около 1.06 MB;
- test — 2 текста из корпуса XVIII века, около 0.43 MB.

Файлы целиком распределяются по split; один файл не разрезается между train/validation/test. Validation содержит произведения, не встречавшиеся в train; авторы частично могут пересекаться. Test split не используется для подбора вариантов: он читается только после выбора кандидата по validation. Это значительно сильнее прежнего непрерывного хвоста одного произведения, но всё ещё небольшой исторический корпус; это не подтверждает качество на современном русском.

Подробные byte counts, SHA-256 по split и source blob hashes автоматически записываются в dataset/metadata.json. Скрипт проверяет SHA исходных файлов перед обучением и SHA готовых потоков перед чтением.

## Варианты эксперимента

Workflow обучает три кандидата с фиксированным seed:
1. tf128 — baseline multi-scale teacher forcing, контекст 128.
2. mixed128 — тот же контекст/инициализация, teacher forcing + generated-suffix roll-in до 16 байт.
3. tf256 — teacher forcing, контекст 256, независимая инициализация.

Все используют FP32 и FractalGraphFlow; Adam/AdamW не используются. По умолчанию: batch 8, 4,000 шагов, LR 0.004. Все варианты оцениваются на тех же фиксированных validation windows. Winner выбирается только по validation; дополнительно публикуются greedy/sample/raw generation diagnostics. Встроенный health filter не позволяет считать CE-only победу генерационно здоровой.

После выбора candidate измеряется независимый test split. Test metrics не участвуют в выборе winner.

## GitHub Actions

Workflow: .github/workflows/hel-fractal-large-corpus.yml.

Он:
- скачивает immutable source snapshot, чтобы запуск не зависел от подвижного branch ref;
- запускает compileall и полный pytest suite;
- выполняет диагностику старого checkpoint (если GitHub Actions artifact ещё доступен);
- скачивает и проверяет RSD data, обучает варианты, делает generation probes;
- записывает отчёты, датасет и RFS2 checkpoints в Actions artifact.

Артефакт запуска сохраняет:
dataset/, source/, candidates/<variant>/checkpoints/, candidates/<variant>/report.json, selected/model.rfs2, legacy_checkpoint_diagnostics.json и итоговый report.json.

## Использование выбранного checkpoint

Пример PowerShell (подставить скачанную локальную папку artifact):

~~~powershell
python -m experiments.HEL_FRACTAL_02_GENERATE --checkpoint "experiments\hel_large_corpus_run\selected\model.rfs2" --prompt-file "prompt.txt" --device cuda --max-new-bytes 256 --temperature 0.8 --top-k 24
~~~

Prompt должен быть валидным UTF-8 и содержать не менее 128 или 256 байт — в зависимости от выбранного checkpoint. При использовании --prompt-file весь файл проверяется как UTF-8, для контекста берутся последние N байт. Генератор по умолчанию ограничивает вывод валидным UTF-8, но это ограничение кодировки, а не гарантия грамматичности.

## Продолжение обучения на своём устройстве

experiments/HEL_FRACTAL_02_CONTINUE_TRAIN.py:
- загружает RFS2 через штатный loader;
- сверяет hash всего dataset manifest и hashes train/validation split с provenance внутри checkpoint;
- не продолжает обучение на случайно изменённом корпусе;
- использует выбранный checkpoint как стартовое состояние;
- продолжает FractalGraphFlow обновления и on-policy roll-in;
- пишет best/latest через официальный RFS2Writer, сохраняет RNG streams и проверяет оба архива через RFS2Reader.

Пример:

~~~powershell
python -m experiments.HEL_FRACTAL_02_CONTINUE_TRAIN --checkpoint "experiments\hel_large_corpus_run\selected\model.rfs2" --data-dir "experiments\hel_large_corpus_run\dataset" --output-dir "experiments\hel_large_corpus_run\continued" --steps 5000 --batch-size 8 --learning-rate 0.001 --device cuda
~~~

Для CUDA установите сборку PyTorch, соответствующую драйверу и CUDA runtime вашего компьютера (официальный selector: https://pytorch.org/get-started/locally/). На CPU можно указать --device cpu.

Важно: continuation script в этой версии намеренно требует тот же dataset manifest. Для обучения на пользовательском корпусе сначала нужно подготовить и отдельно проверить его byte streams/manifest, а не отключать provenance-проверку.

## Критерий готовности

Модель не считается готовой только из-за снижения validation CE или валидного UTF-8. Необходимы:
- finite parameters, finite logits/loss и точный RFS2 round-trip;
- зелёные compileall и unit tests;
- отсутствие greedy single-symbol collapse на нескольких prompts;
- sampled raw UTF-8 validity и byte/codepoint diversity без искусственного DFA;
- приемлемые результаты на независимом held-out test split;
- generation samples, которые можно вручную прочитать и оценить.

Если generation health filter не проходит, workflow всё равно сохранит и отчётно пометит лучшего по CE кандидата, но это будет **не promotion**, а диагностика для следующей итерации.
