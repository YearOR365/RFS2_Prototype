# RFS2 — streaming read path и Family Lineage Compactor

**Рабочая ветка:** `fix/rfs2-reader-writer-hardening-2027-01-01` (PR #5)  
**Форматы:** существующие `.rfs2` v2.0 и `RFS2-FAMILY-XOR` v1  
**Новый формат:** не вводится.  
**Миграция старой модели:** не требуется для использования старого API; изменения затрагивают реализацию read/decode и новые opt-in инструменты.

## 1. Что уже существовало до этой итерации

Эта работа не дублирует уже реализованные механизмы:

- `RFS2Reader.iter_tensor_chunks()` и `RFS2Writer.add_tensor_stream()` уже обеспечивали chunk streaming.
- `RFSRecursiveFamilyReader` уже имел addressable region reads, decoded-leaf LRU и `iter_tensor_blocks()`.
- W16.5 уже группировал graph leaves и использовал ограниченную по количеству задач очередь `ThreadPoolExecutor`.
- W16.7 уже имел adaptive worker scheduler, pinned staging и GPU tile processing.
- HEL Elastic Fractal `compact_rfs2_history()` уже выполнял retention/pruning принадлежащих модели архивов: сохранял latest/best/recent и удалял безопасно идентифицированные старые artifacts. Это не объединение Base/Delta lineage.
- HEL Dynamic Growth lazy graph view хранил immutable revision segments, а его RAM-based `compact()` отказывался materialize lazy lineage. Generic streaming snapshot compaction для той модели остаётся отдельной интеграционной задачей.

Поэтому здесь улучшались блокировки и фактические границы буферов уже существующих Reader/Runtime, а новый compactor написан для существующей цепочки `RFS2-FAMILY-XOR`.

## 2. Read path и память

### 2.1. RFS2 Reader

Общий file cursor требует короткой критической секции для `seek/read`. Декодирование RAW/DEFLATE, SHA-256 и CRC32 после чтения immutable encoded bytes больше не удерживает эту блокировку. Несколько потоков могут одновременно выполнять CPU decode/integrity для разных chunks.

Полная body SHA-256 verification читает файл блоками и берёт file lock отдельно на каждый блок. Это позволяет random reads перемежаться с integrity scan, не повреждая положение общего курсора. Согласованность при одновременной внешней перезаписи архива не обещается: такая модификация должна выявляться проверкой digest.

### 2.2. Recursive Family Reader

Разделены три вида синхронизации:
- file seek/read;
- decoded-leaf cache / LRU;
- статистика Reader.

Region traversal больше не держит один глобальный lock. Payload bytes копируются из файла под file lock, decode/hash выполняются вне file/cache locks, а результат помещается в LRU под cache lock с повторной проверкой на конкурентную вставку.

LRU остался тем же механизмом и сохраняет прежнюю byte limit policy; второй cache или scheduler не вводится. При конкурентном cache miss один leaf может быть декодирован более одного раза, если два потока одновременно запросили его до вставки первого результата. Это корректно, но дублирует временную CPU работу; отдельная per-key single-flight оптимизация пока не добавлена.

### 2.3. Фактический block upper bound

Старый `iter_tensor_blocks(max_block_bytes=...)` разбивал multi-dimensional tensor по строкам. Для очень широкой строки один yield мог превышать объявленный лимит.

Теперь области строятся рекурсивно в C-order:
- contiguous suffix используется целиком, когда помещается в бюджет;
- если последняя строка слишком широка — делятся trailing dimensions;
- блоки выдаются в том же row-major порядке, что и исходный тензор;
- каждый emitted bytes block проверяется на `len(block) <= max_block_bytes`.

Параметр должен быть не меньше размера одного dtype element. Нулевые тензоры дают пустой поток; scalar tensor — один блок.

### 2.4. CPU streaming projection

CPU projection по-прежнему не собирает полную weight matrix. Дополнительно устранено накопление всех output slices в `output_parts` с последующим `torch.cat`, которое временно держало два полных output tensors. Итоговый output выделяется один раз, каждый вычисленный block записывается непосредственно в свой диапазон столбцов.

Это не снижает память входного batch, bias или самого обязательного output tensor.

### 2.5. W16.5 byte-weighted decode queue

Существующая W16.5 queue ограничивала число ожидающих decode jobs, но размер каждой задачи не учитывала. Теперь одновременно действуют:

1. максимальное число tasks (`--decode-workers`, 1–8);
2. byte budget для суммы `stored_size + raw_size` queued leaf jobs.

Параметр CLI:

```text
--decode-memory-budget-mib 64
```

По умолчанию бюджет равен 64 MiB. Leaf, который один превышает бюджет, выполняется отдельной задачей без соседних decode jobs; его превышение отражается в отчёте. Это осознанное поведение: формат допускает leaf больше общего concurrency budget, и отказ только из-за его размера не нужен.

XOR leaf применяется непосредственно в соответствующую непересекающуюся область staging-копии Base. Эта staging-копия затем становится Target buffer; отдельный full-size dense Delta tensor больше не создаётся. Полный Target SHA-256 по-прежнему проверяется до commit.

RAM preflight учитывает:
- одну host staging copy максимального model parameter (Base → Target);
- configured byte budget;
- largest single leaf `stored_size + raw_size`, если он больше configured budget;
- recursive graph LRU cache и существующий memory reserve.

Отчёт показывает:
- `decode_max_pending_tasks`;
- `decode_max_pending_encoded_bytes`;
- `decode_max_estimated_inflight_bytes`;
- `decode_pending_bytes_budget`;
- `decode_oversized_leaf_task_count`;
- `decode_memory_budget_bytes`.

**Граница гарантии:** byte budget ограничивает суммарную оценку параллельных encoded+decoded leaf jobs, а не весь RSS процесса. W16.5 по-прежнему выделяет per-parameter resident Base host copy и dense XOR buffer; сами weights/model, cache, Python overhead и framework workspaces считаются отдельно. Это не заявление о hard process-wide RAM cap.

## 3. Streaming Family Lineage Compactor

Новый публичный API:

```python
from rfs2 import compact_family_lineage

report = compact_family_lineage(
    [
        "artifacts/model-v1-to-v2.rfs2",
        "artifacts/model-v2-to-v3.rfs2",
        "artifacts/model-v3-to-v4.rfs2",
    ],
    "artifacts/model-v1-to-v4.compacted.rfs2",
    io_block_bytes=1024 * 1024,
    max_chunk_bytes=4 * 1024 * 1024,
)
```

Он принимает **упорядоченную последовательность** существующих pairwise `RFS2-FAMILY-XOR` archive files и создаёт одну пару:

```text
first Base  ->  last Target
```

### Preconditions

До output commit проверяются:

- каждый source archive проходит `verify_family_archive()`;
- `family_version == 1` и `delta_encoding == bytewise_xor`;
- parent/child version labels непрерывны;
- набор logical tensor names совпадает во всех revisions;
- dtype, shape и nbytes каждого tensor совпадают;
- SHA-256 previous Target совпадает с SHA-256 next Base для каждого tensor;
- architecture metadata не меняется.

Схемы с добавлением/удалением/изменением tensor, branching или merge здесь не поддерживаются и отвергаются. Для них требуется отдельный graph compaction contract.

### Data path

1. SHA-256 и file identity каждого source фиксируются до работы.
2. Каждый archive полностью проверяется до участия в compaction.
3. Первый Base и последний Target читаются через existing family chunk iterator.
4. Независимые source chunk boundaries выравниваются небольшим reblock iterator.
5. Base XOR Target строится блоками до `io_block_bytes`.
6. Base и Delta передаются в existing `RFS2Writer.add_tensor_stream()`; полные tensors в RAM не собираются.
7. Новый archive проходит полную `verify_family_archive()`.
8. Source archives повторно хешируются и сверяются с первоначальными SHA/stat identity.
9. Только после этого output публикуется через atomic `os.replace`.

Исходные архивы не изменяются и не удаляются. Их имя, размер, SHA-256 и полный version path записываются в `model.compaction`. Результат — тот же on-disk family schema v1; новый binary format или schema migration не требуется.

### CLI

На Windows и Linux из корня репозитория:

```powershell
python experiments/RFS2_COMPACT_FAMILY_LINEAGE.py --source ./artifacts/v1-v2.rfs2 --source ./artifacts/v2-v3.rfs2 --source ./artifacts/v3-v4.rfs2 --output ./artifacts/v1-v4.compacted.rfs2 --io-block-kib 1024 --chunk-mib 4
```

Порядок `--source` имеет значение и должен соответствовать version lineage. Скрипт печатает JSON report с source/output bytes, version path, tensor count, integrity status и elapsed time.

`--overwrite` разрешает заменить только output path. Output path, совпадающий с source archive, запрещён. Source symlinks запрещены. Без `--overwrite` output name атомарно резервируется hard link'ом в том же каталоге; если файловая система не поддерживает такую операцию, compactor завершается отказом, а не переходит к потенциально перезаписывающему fallback. Compactor не запускает retention/GC и не удаляет исходные archives.

### Memory and performance caveats

- XOR scratch ограничен `io_block_bytes`; Writer дополнительно буферизует свой configured chunk.
- Source family iterators декодируют существующие source chunks; memory usage поэтому зависит от размера уже существующих chunks. Используется обычный Reader limit (64 MiB), не произвольное чтение бесконечного payload.
- Перед output build проверяются все source archives, а после build повторно хешируются source files; это намеренно увеличивает I/O в пользу source consistency и recoverability.
- Output verify повторно читает/декодирует итоговый archive. Время проверки учитывается в общем elapsed time.
- Compaction может не дать экономии по bytes, особенно если Delta малосжимаем или metadata overhead велик. Отчёт сравнивает фактический output size с суммой размеров исходных archives; заранее обещанного compression ratio нет.
- Это compact только пары first Base / last Target. Промежуточные versions остаются в provenance списке, но их tensors не хранятся в compacted archive. Для доступа к ним исходные archives должны оставаться доступными.

## 4. Regression coverage

`experiments/tests/test_rfs2_streaming_compactor.py` добавляет проверки:

- трёхзвенная Base→Target lineage с разными chunk layouts;
- byte-exact Base/Target reconstruction и сохранность source archives;
- отказ при broken Base/Target SHA chain;
- запрет output/source alias;
- hard output block bound на широкой строке RFSRF;
- CPU streaming projection parity;
- byte-budget batching и oversized leaf serialization в W16.5;
- barrier tests, доказывающие параллельность chunk decode в RFS2 Reader и leaf decode в RFSRF Reader.

PASS статического/CPU CI не означает CUDA или Windows аппаратную приёмку. E1/E2 production bridge проверяется отдельным workflow. W16.5 GPU hardware benchmark и whole-process RSS/VRAM peak остаются отдельными измерительными задачами.

## 5. Не входит в эту итерацию

- HEL Dynamic Growth typed-column snapshot compactor: его lineage/data schema и integration gates отличаются от generic model family archive.
- автоматический GC/retention или удаление source revisions;
- N-version graph branching, multi-parent merge, changed tensor schema;
- новые codec types, format version bumps или mandatory model migration;
- второй prefetch/cache/worker scheduler;
- утверждение о hard upper bound на весь Python process RAM.


## 6. Адаптивный codec и строгий metadata parser

В `.rfs2` v2.0 добавлен opt-in режим `codec="auto"` на уровне `add_tensor()` / `add_tensor_stream()`:

- решение принимается отдельно для каждого физического chunk;
- DEFLATE выбирается, только если он экономит не менее `max(16 bytes, 1% размера raw chunk)`;
- иначе chunk записывается как RAW;
- фактический codec остаётся явно записан в chunk index, поэтому Reader не нуждается в эвристиках;
- явные `codec="raw"` и `codec="deflate"` и прежний default не меняются.

Порог является детерминированным policy данного Writer, а не утверждением о глобально оптимальном codec. Он предназначен убрать заведомо невыгодный DEFLATE для малосжимаемых блоков. Время CPU, ratio и latency для реальных весов по-прежнему нужно измерять отдельно.

Reader теперь строго разбирает manifest и chunk index: повторяющиеся JSON-ключи на любой глубине и невалидные для JSON константы `NaN`, `Infinity`, `-Infinity` отклоняются. Это устраняет зависимость от Python-поведения «последнее значение ключа побеждает» и не допускает не-JSON числовые значения в metadata.

## 7. Ограничения масштабирования формата v2.0 и совместимый путь вперёд

Payload streaming не означает, что metadata path имеет константную память:

- Writer держит descriptors tensors, chunk index и dedup map в памяти до `finalize()`;
- при финализации manifest и index сериализуются в полные JSON byte strings;
- Reader загружает весь manifest/index, создаёт словари tensors/chunks и дополнительный массив ranges для проверки физического покрытия;
- текущие лимиты manifest/index (по 64 MiB) ограничивают размер метаданных, но не устраняют O(tensors + chunks) RAM/time.

Это ограничение зафиксировано намеренно, а не скрыто под термином streaming. Удалять полный in-memory index или менять его layout внутри v2.0 нельзя: это изменит контракт архива и может сломать старые readers. Следующий шаг должен быть отдельной версией формата с явными capability/version fields, страничным индексом, проверкой диапазонов по страницам, lazy page cache и disk-backed Writer dedup/sort index. Reader v2.0 при этом остаётся поддерживаемым.

Параллельная работа RFSRF2 graph Reader/Writer, глобальный working-set reservation, out-of-core F2/F3 discovery, F7 graph planning и физический RFSRF3 controlled-loss archive не входят в PR #5 source tree. Их нельзя считать исправленными этими коммитами или проверенными текущим RFS2 CPU suite. Они требуют отдельной интеграции экспериментального RFSRF2 прототипа, отдельной спецификации памяти/численной точности и тестов на его собственном reader/writer.
