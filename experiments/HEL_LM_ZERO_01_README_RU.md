# HEL-LM-Zero 0.1 — исходный тренировочный пакет

Этот набор файлов перенесён из пользовательского архива в существующий каталог experiments без создания новых папок. Исходные модули сохранены отдельными файлами с префиксом HEL_LM_ZERO_01. Два импорта внутри trainer/generator направлены на файл модели с этим префиксом; содержательная логика модели и обучения сохранена.

## Что это

Собственная decoder-only языковая модель, инициализируемая случайными весами. Токенизатор Byte-Level BPE обучается на корпусе RU/EN/ZH. Это небольшой экспериментальный базовый LM, не когнитивное ядро и не полноценный ассистент.

Архитектура:
- 6 Transformer-блоков, 8 attention heads;
- d_model=256, FFN=1024, RoPE, RMSNorm, SwiGLU;
- словарь 16 000 токенов, max context 512;
- тренировочная длина 256, micro-batch 1, gradient accumulation 16;
- target machine: GTX 1650 4 GB; CUDA FP16 при наличии.

## Запуск продолжения существующего обучения

Оригинальный архив содержит готовые processed token streams, tokenizer и checkpoint на шаге 200. Эти бинарные артефакты намеренно не коммитятся в GitHub; см. импорт-манифест в docs/architecture.

После распаковки пользовательского архива запусти из корня репозитория (PowerShell), подставив путь к распакованному каталогу:
    
    python -m experiments.HEL_LM_ZERO_01_TRAIN --config experiments/HEL_LM_ZERO_01_GTX1650.json --data-dir "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\data\processed" --steps 5000 --resume "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\checkpoints\latest.pt" --output-dir "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\checkpoints"

Перед продолжением сохрани резервную копию best.pt и latest.pt. Значение --steps означает конечный номер шага, а не количество дополнительных шагов. Этот процесс не выполняется самим GitHub-коммитом.

Для генерации укажи checkpoint и tokenizer из распакованного архива:

    python -m experiments.HEL_LM_ZERO_01_GENERATE --checkpoint "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\checkpoints\latest.pt" --tokenizer "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\data\processed\tokenizer.json" --prompt "Привет" --max-new-tokens 100

## Воспроизведение корпуса

Скрипт скачивания использует wikimedia/wikipedia snapshot 20231101 и экспортирует ограниченную выборку RU/EN/ZH. Установить дополнительные зависимости можно в отдельное пользовательское окружение. Перед перераспространением данных проверь права на каждый источник и соблюдай указанные лицензии.

## Ограничения

Текущая отметка в checkpoint — 200 шагов, best validation loss 7.3946156502, tokens_seen 819200. Эти значения прочитаны из метаданных checkpoint, но повторный запуск и качество генерации в этой среде не проверялись. Веса и токенизированные бинарные данные остаются в исходном ZIP; GitHub содержит исходный код и текстовые метаданные.


## Подключение к HELRuntime

Native PyTorch backend и команды первичной привязки и восстановления после перезапуска описаны в docs/architecture/HEL_LM_ZERO_HEL_RUNTIME_BINDING_RU.md. GitHub commit не запускает обучение или GPU-задачу.
