# Кандидат оптимизации RFS2 mainline — 2027-01-02

## Статус

Это изолированная исследовательская ветка от main. Production `main` не изменён. Кандидат сохраняет формат архива RFS2 2.0: header, manifest, chunk payload, index и footer остаются прежними. Новые функции включаются только явными аргументами Writer/Reader.

## Что добавлено

- `parallel_workers` и `max_pending_chunks` у Writer/Reader. Значение по умолчанию — один worker, чтобы не менять существующее поведение и бюджет памяти.
- Writer выполняет независимую компрессию и SHA/CRC подготовки чанков в ограниченном пуле. Финальная запись и назначение offset/chunk ID происходят последовательно в исходном порядке.
- Ошибка во время tensor stream откатывает добавленные чанки и spool, ожидает уже запущенные чистые worker-задачи и позволяет продолжать работу.
- `codec="auto"`: DEFLATE level 6 используется только тогда, когда сжатие экономит не менее max(16 bytes, 1%); иначе сохраняются исходные байты в RAW. Это защита от раздувания и лишней декомпрессии, а не алгоритм более сильного сжатия, чем DEFLATE.
- Reader использует positional `os.pread` при наличии платформенной поддержки, иначе сериализованный seek/read fallback, и параллельно декодирует независимые чанки с выдачей в исходном порядке.
- Исправлен синтаксический дефект `source_checkpoint_start` в `rfs2/fractal_discovery.py` (закрывающая скобка списка была `)` вместо `]`).

## Использование

```python
with RFS2Writer(
    "model.rfs2",
    max_chunk_bytes=4 * 1024 * 1024,
    deflate_level=6,
    parallel_workers=4,
    max_pending_chunks=8,
) as writer:
    writer.add_tensor_stream(
        "layer.weight",
        raw_blocks,
        dtype="F32",
        shape=[rows, columns],
        codec="deflate",  # или "auto" для RAW fallback
    )
    writer.finalize()

with RFS2Reader(
    "model.rfs2",
    parallel_workers=4,
    max_pending_chunks=8,
) as reader:
    for block in reader.iter_tensor_chunks("layer.weight"):
        consume(block)
```

## Подтверждённое на текущем этапе

GitHub Actions на этой ветке успешно выполнил:
- `python -m compileall -q rfs2` для полного пакета;
- 4 регрессионных теста: точное совпадение serial/parallel archive bytes, точное восстановление данных, RAW/DEFLATE selection, rollback после невалидного tensor stream и валидация параметров.

## Что ещё не доказано

- Ускорение на больших реальных чекпойнтах; требуется сопоставимый benchmark против main и QOPT на тех же файлах и runner.
- Улучшение максимального compression ratio. `auto` не превосходит DEFLATE — он выбирает RAW, если DEFLATE почти не помогает.
- Выигрыш для HEL train/inference: текущий код меняет прежде всего I/O и checkpoint save/load, а не вычислительную стоимость модели.
- Оптимальность worker count, pending queue и chunk size для CPU, NVMe и HDD.
- Влияние потоков на пиковую память и cold-cache чтение на целевых машинах HEL.

## Рекомендация

Не менять defaults и не переносить код в main только по факту прохождения тестов. Сначала получить несколько повторов на одинаковых реальных весах. Отдельно сравнить serial/parallel при одинаковом codec/chunk size и отдельно RAW fallback. Paged index RFS2 2.1 из QOPT следует рассматривать как следующую изолированную опцию для больших индексов, а не смешивать с v2.0 без миграционной и compatibility-проверки.

TKR1 в этот кандидат не включён: он остаётся отдельным экспериментальным форматом и не заменяет RFS2.
