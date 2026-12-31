# HEL Fractal Text Core — каноническая линия 0.1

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

## Ограничения, которые нельзя скрывать

Это точная первая линия Fractal 0.1, а не уже завершённая динамическая система. Реализация сейчас требует power-of-two `context_bytes` (не меньше 8) и задаёт width в диапазоне 16–512. Число параметров фиксируется конфигурацией. Автоматический split/merge/rewrite полей и topology, непрерывный рост context без новой архитектурной настройки, независимый semantic memory, evidence/uncertainty, Critic, multimodal audio/speech/image/video, real-time serving и GPU acceptance ещё не реализованы.

**Следующий этап по §33:** снять архитектурные ограничения контекста и размера, ввести динамические fractal fields/node-addressed growth, кандидатную изоляцию и validation/quarantine gates; измерять cost каждого изменения. Не публиковать рост, который ухудшает независимую validation/test quality. Только после этого строить F0 semantic memory и мультимодальные executor paths.

Снижение byte loss само по себе не доказывает понимание, reasoning или превосходство над Transformer baseline.
