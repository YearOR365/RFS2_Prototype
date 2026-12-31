# HEL Fractal Text Core — каноническая линия 0.3

**Статус:** перенесённый в main первый исполняемый text-only baseline; исследовательская модель, не production-система.
**Архитектурная опора:** технический журнал HEL/RFS2 §33 и оригинальный исходный код HEL Fractal Learning Engine 0.1 (§2).

## Что исполняется

Модель принимает UTF-8 bytes, не BPE tokens. Каждый байт раскладывается на восемь упорядоченных двоичных листьев. Один обучаемый `FractalComposer` сворачивает пары листьев в byte-node, а затем те же правила используются для построения дерева контекста.

Фрактальный оператор объединяет:
- упорядоченные левые и правые состояния;
- покомпонентное произведение дочерних состояний;
- фиксированные циклические сдвиги каналов left=1, right=3, cross=5;
- общий базовый оператор, residual конкретного масштаба и node-local residual;
- нелинейность `tanh`.

Byte candidates строятся повторным применением того же рекурсивного кодировщика к 256 значениям байта. Отдельной обучаемой таблицы 256 embeddings и dense linear LM head нет. Выход — similarity между состоянием контекста и рекурсивными byte prototypes.

## Обучение и checkpoint

Цель — multi-scale categorical byte continuation на spans 1, 2, 4, …, context length. Потери усредняются по масштабу. Собственный `FractalGraphFlow` делает прямые gradient updates: без Adam/AdamW, momentum buffers и оценок дисперсии. Scale residuals дополнительно получают energy penalty и discrete scale-Laplacian coupling; node residuals — локальную L2 regularization. Gradient norm clipping применяется до обновления.

Checkpoint — RFS2 2.0 archive:
- каждый параметр записывается отдельным F32 tensor leaf;
- модельный metadata содержит конфигурацию и fractal graph manifest;
- train state включает step, best validation loss, bytes seen, optimizer config и SHA-256 dataset manifest/splits;
- CPU RNG и, при CUDA, CUDA RNG сохраняются для resume.

Dataset builder собирает документно-раздельные UTF-8 byte streams для RU/EN/ZH в .u8 файлы и metadata с SHA-256 provenance. Dataset streams — отдельные raw inputs; model checkpoint — RFS2 archive.

## Точка запуска

Из корня репозитория после установки Python 3.11, PyTorch и NumPy:

```bash
python -m experiments.HEL_FRACTAL_01_BUILD_DATA --raw-dir <raw-root> --out-dir <dataset-dir> --val-fraction 0.05
python -m experiments.HEL_FRACTAL_01_TRAIN --config experiments/HEL_FRACTAL_01_GTX1650.json --data-dir <dataset-dir> --steps 20000
python -m experiments.HEL_FRACTAL_01_GENERATE --checkpoint <checkpoint.rfs2> --prompt "Начало текста" --max-new-bytes 128
```

Конфигурация по умолчанию: context 128 bytes, width 128, batch 32, FP32, 20,000 training steps. Это исходный исследовательский профиль, не установленный оптимум.

## Динамический контекст и рост топологии — этап 0.2

Текущая mainline-версия снимает прежние искусственные пределы первой реализации:

- `context_bytes` может быть любой положительной длины; дерево корректно обрабатывает неполные пары через нулевой правый дочерний узел.
- `width` имеет нижний порог 8 для различимых циклических сдвигов, но не имеет заданного сверху лимита.
- При поступлении контекста длиннее текущей ёмкости модель геометрически расширяет дерево и адресуемые node residuals до следующей степени двух. Это размер шага выделения памяти, не максимальная длина контекста.
- `HELFractalStreamState` поддерживает потоковый binary-carry tree: каждый байт кодируется один раз, а состояние хранит O(log n) активных узлов. Генератор продолжает весь поток и не отбрасывает раннюю часть prompt.
- `grow_width(new_width)` сохраняет старые каналы и добавляет новые; вызывать его следует только на изолированном кандидате, затем обучать и сравнивать с неизменённой базовой моделью.

Для ragged context добавлена отдельная root-loss на полном фактическом контексте. Без неё обучение на длине, например, 9 байт не давало бы прямой цели для итогового root после девяти байт: последний power-of-two span обучает только префикс длины 8.

Рост ёмкости контекста сам по себе не доказывает улучшение качества. Новые node residuals и каналы требуют обучения; новый checkpoint должен пройти отдельные RU/EN/ZH validation и независимый untouched test. Операция изменения ширины меняет представление, поэтому нельзя выполнять её на обслуживаемой модели с активным stream state.

## Оставшиеся ограничения

Физические ограничения RAM/VRAM, времени и длины реально доступного корпуса, конечно, существуют; код не обещает бесконечные ресурсы. Ещё не реализованы независимый Critic/Evaluator с accept/quarantine/rollback, semantic Episode/Concept memory, полноценная система split/merge/reuse доменов, multimodal audio/speech/image/video и real-time serving. В текущем mainline нет подтверждённого полного обучения на пользовательской GPU или качественного benchmark.

**Следующий этап по §33:** изолированный candidate-growth controller с замороженным baseline, candidate-only training, отдельными language validation и untouched test, автоматическим accept/quarantine и полным provenance. Только принятые кандидаты могут стать новой опубликованной генерацией. После этого восстанавливать F0 semantic core и мультимодальные executor paths.

Снижение byte loss само по себе не доказывает понимание, reasoning или превосходство над Transformer baseline.


### Inference and later learning

Context growth may occur while decoding under `torch.inference_mode()`. The allocator temporarily disables inference mode while creating new trainable residual parameters, so later fine-tuning can still compute gradients through those parameters. A regression test covers growth during inference followed by a training backward pass. Inference-only stream vectors are runtime state, not persistent trainable weights.


## Самоэволюция через изолированные кандидаты — этап 0.3

Подготовка корпуса теперь создаёт три document-level набора: `train`, `validation` и `test`. Формат метаданных — `HEL-FRACTAL-BYTE-DATA-v2`; точные byte-identical документы группируются до split, чтобы одинаковый документ не оказался по обе стороны границы. Старые v1 наборы по-прежнему читаются обычным trainer, но evolution runner требует v2.

Запуск:
```bash
python -m experiments.HEL_FRACTAL_01_BUILD_DATA --raw-dir <raw-root> --out-dir <dataset-dir> --val-fraction 0.05 --test-fraction 0.05
python -m experiments.HEL_FRACTAL_01_TRAIN --config experiments/HEL_FRACTAL_01_GTX1650.json --data-dir <dataset-dir> --steps 20000
python -m experiments.HEL_FRACTAL_01_EVOLVE --baseline-checkpoint <best.rfs2> --data-dir <dataset-dir> --output-dir <candidate-run-dir> --steps 1000
# Optional: --width 160 (explicit) or omit it to use automatic +25% growth.
```

Evolution runner не меняет baseline. Он копирует модель, увеличивает width только в candidate и обучает только candidate через FractalGraphFlow. Сравнение baseline/candidate использует одни и те же заранее зафиксированные окна validation; для каждого языка RU/EN/ZH проверяется допустимый предел регрессии и требуемое улучшение среднего validation loss. При провале validation test не открывается. Только после прохождения validation одноразово резервируется untouched test для данной пары baseline checkpoint + dataset manifest; baseline и candidate оцениваются на тех же test windows. Повторно использовать тот же test для следующего кандидата запрещено — нужен новый document-level корпус.

Результат записывается как `accepted.rfs2` или `quarantine.rfs2` вместе с `evolution.json`; checkpoint содержит provenance и evolution decision. Даже accepted означает только прохождение заданного byte-loss gate, а не доказательство лучшего понимания или когнитивных способностей. Serving pointer и текущий baseline runner автоматически не переключаются: promotion остаётся отдельной контролируемой операцией.

Legacy datasets v1 остаются валидны для обычного обучения/resume. Candidate evolution для них запрещён, потому что в них нет отдельного untouched test.

Защита от повторного использования holdout: резерв теста создаётся по fingerprint всего набора исходных документов с привязкой к языку, а не по manifest, seed, split или checkpoint SHA. Перераспределение тех же документов между train/validation/test не создаёт новый corpus и не открывает test повторно. Для следующего эволюционного цикла нужны новые исходные документы. Если validation провалилась, test не читается и claim не создаётся.


Evolution runner also refuses to write candidate artifacts inside the dataset directory. Once a dataset manifest's test has been consumed by an earlier generation, later candidates may still train and pass validation, but they are quarantined without reopening test; a fresh document-level corpus is required.


### Автоматическое предложение ширины каналов

Если параметр `--width` не задан, evolution runner предлагает следующий размер как `max(current_width + 1, ceil(current_width × growth_factor))`; по умолчанию коэффициент равен 1.25. Его можно менять через `--growth-factor` (1.01–4.0). Явная `--width` отключает авто-предложение и остаётся удобной для сравнительных экспериментов. Предложение записывается в RFS2 evolution metadata и `evolution.json`. Оно не гарантирует прироста: кандидат всё равно должен пройти validation и один untouched test. Ограничение запуска задаётся оценкой памяти/градиентного состояния и ресурсами машины, а не заранее заданным глобальным числом каналов. Это пока геометрическая эвристика, не обученная novelty-policy.


### Диагностически управляемый рост каналов

Когда `--width` не задан и не передан ручной `--growth-factor`, контроллер собирает диагностические train-only пробы по каждому из RU/EN/ZH потоков. Forward hook на общем `FractalComposer` измеряет:
- `channel_utilization`: долю каналов с RMS activation выше 2% максимума;
- `active_gradient_fraction`: долю каналов с RMS градиента выходных состояний выше 2% максимума;
- `saturation_fraction`: долю выходных значений composer с `abs(value) >= 0.95`.

Из этих сигналов рассчитывается pressure = 0.40 × utilization + 0.40 × active-gradient + 0.20 × saturation. Коэффициент одного шага роста: 1.50 при pressure ≥0.80; 1.25 при ≥0.50; 1.05 при ≤0.25; иначе 1.10. Результат и исходные diagnostics попадают в evolution metadata. Это эвристика, которую предстоит оценить на реальном корпусе; она не обучает policy и не использует validation/test для выбора ширины.

`--growth-factor` позволяет вручную заменить рассчитанный коэффициент при автоматическом выборе ширины. `--width` остаётся полным explicit override.


The manual `--growth-factor` override path is covered separately from fully automatic channel diagnostics. It must serialize `channel_diagnostics: null`, use the requested factor, and retain the same one-time holdout gate.


### Validation history и плато обучения

RFS2 checkpoint теперь хранит последние 32 validation records: шаг и loss отдельно для RU/EN/ZH/mean. История проверяется на монотонность шагов и конечность значений, сохраняется в `best.rfs2` и `latest.rfs2`, а при resume восстанавливается и продолжает расти. Candidate checkpoint наследует историю baseline и добавляет только собственный RU/EN/ZH validation record; test scores никогда не попадают в историю.

При наличии не менее четырёх записей evolution runner сравнивает средний loss по языкам в ранней и поздней половине последних максимум восьми записей. Это даёт plateau score от 0 до 1. Если любой язык ухудшился более чем на 1%, статус становится `regressing` и plateau score принудительно равен нулю: нестабильность не должна сама по себе провоцировать расширение. При недостаточной истории score равен null, и контроллер использует только channel diagnostics. При достаточной истории pressure объединяет 75% channel pressure и 25% plateau score. Этот сигнал лишь меняет предложение ширины; независимый validation gate и one-time untouched test остаются обязательными.
