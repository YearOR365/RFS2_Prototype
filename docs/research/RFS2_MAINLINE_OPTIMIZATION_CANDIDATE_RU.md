# Кандидат оптимизации RFS2 mainline — 2027-01-02

## Статус

Изолированная ветка от исходного `main`; production `main` не изменён. Кандидат сохраняет on-disk формат **RFS2 2.0**. Header, manifest schema, chunk payload, index и footer не меняются. Переключение на параллельный режим выполняется явно, поэтому старые вызовы сохраняют прежнее поведение.

Draft PR: https://github.com/YearOR365/RFS2_Prototype/pull/6

## Что интегрировано

1. **Bounded parallel Writer.** Независимые чанки сжимаются и хэшируются в thread pool. Готовые чанки фиксируются в spool строго в исходном порядке; chunk IDs, offsets, deduplication и итоговые archive bytes остаются детерминированными. Ошибка потока откатывает изменения только текущего тензора.
2. **Bounded parallel Reader.** Независимые чанки читаются позиционно через `os.pread` и декодируются параллельно, но выдаются в прежнем порядке. На платформах без `pread` используется сериализованный seek/read fallback.
3. **Global decode admission.** Общий `BoundedSemaphore` ограничивает число queued/running decoder tasks для всего экземпляра Reader, включая несколько одновременных `read_tensor()`, а не только одну итерацию.
4. **Adaptive RAW fallback.** Дополнительный `codec="auto"` сохраняет DEFLATE, если тот экономит не менее max(16 bytes, 1%); иначе используется RAW. Стандартное значение codec не меняется. Это не новый компрессор и не способ превзойти DEFLATE на сжимаемых данных.
5. **Strict metadata JSON.** Reader отвергает duplicate object keys и non-standard `NaN/Infinity` constants в manifest/index.
6. **Writer/Reader chunk-limit symmetry.** Writer не позволяет создать chunk больше стандартного лимита Reader (64 MiB), чтобы не производить архивы, которые стандартный Reader не сможет открыть.
7. Исправлена независимая однобайтовая syntax typo в `rfs2/fractal_discovery.py`, мешавшая полному `compileall`.

## Параметры и обратная совместимость

- `parallel_workers=1` — default Writer и Reader; без явного opt-in сохраняется последовательный режим.
- `max_pending_chunks=None` — default ограничивает очередь двумя задачами на worker.
- `max_chunk_bytes=4 MiB` — текущий default; тестировались также 1 MiB.
- `deflate_level=6` — default; уровни 1/3/6/9 проверены на реальных весах BERT/GPT-2.
- `codec="deflate"` остаётся стандартом; `codec="auto"` доступен как opt-in.
- Формат остаётся v2.0. Никаких TKR1, QOPT v2.1 paged-index или DP/SA preprocessing не переносилось.

## Регрессия и compatibility

Последняя полная матрица CI: [Actions run 53264941555](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53264941555) — **успешно на Ubuntu Linux и Windows 10**, Python 3.11. На обеих ОС:
- полный `python -m compileall -q rfs2`;
- **44 passed** в pytest;
- тесты RAW/DEFLATE (уровни 0/1/3/6/9), точного encode/decode, ограничений декодера и повреждённых потоков;
- streamed I/O, dtype alignment, empty/scalar tensors, cross-tensor dedup;
- rollback после ошибки источника и продолжение записи валидных тензоров;
- повреждение payload/header/footer и проверка SHA-256/CRC32;
- параллельное чтение с `os.pread` на Linux и принудительный `seek/read` fallback на Windows;
- global Reader admission и двусторонняя совместимость old-main Writer/Reader ↔ candidate Writer/Reader.

В том же run выполнен отдельный benchmark codec + archive I/O: **30 режимов на каждой ОС**, все round-trip exact. JSON artifacts:
- [Linux](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53264941555#artifacts) — [artifact 18452392552](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53264941555).
- [Windows](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53264941555#artifacts) — [artifact 18451964156](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53264941555).

## Реальные веса: hardened candidate

Основной повторный аудит завершён успешно: [run 53260838696](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53260838696). Это **40 RFS2 round-trip прогонов**: 10 режимов × 2 модели × 2 повтора. Все восстановленные тензоры прошли проверку размера и SHA-256; compile/test этап перед ними тоже прошёл.

Официальные Safetensors files закреплены полными SHA-256:
- BERT Base Uncased: `68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3`, 206 tensors, 440,425,712 tensor bytes.
- GPT-2: `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`, 160 tensors, 548,090,880 tensor bytes.

Медианы двух повторов, chunk size 4 MiB, DEFLATE level 6:

| Модель | Режим | Archive bytes | Write s | Restore s |
|---|---|---:|---:|---:|
| BERT | main v2.0 serial | 407,974,994 | 16.197 | 2.248 |
| BERT | hardened candidate v2.0 parallel + auto | 407,974,992 | 10.608 | 1.371 |
| GPT-2 | main v2.0 serial | 462,795,132 | 18.093 | 2.677 |
| GPT-2 | hardened candidate v2.0 parallel + auto | 462,795,143 | 10.404 | 1.444 |

Относительно main:
- BERT: запись быстрее на **34.5%**, восстановление — на **39.0%**.
- GPT-2: запись быстрее на **42.5%**, восстановление — на **46.1%**.
- Размер archive отличается на **−2 bytes** для BERT и **+11 bytes** для GPT-2 — фактически одинаковый.

Разделение эффекта Writer и Reader:
- При serial Writer, но новом 4-worker Reader, BERT restore составил 1.371 s вместо 2.248 s main; GPT-2 — 1.430 s вместо 2.677 s.
- Переход от serial к parallel Writer при том же candidate Reader сократил save time примерно на 33.9% для BERT и 41.9% для GPT-2.
- Это подтверждает, что ускорение даёт параллельная подготовка и чтение независимых чанков, а не новый архивный layout.

### Сравнение с QOPT

При одинаковом v2.0, chunk size 4 MiB и четырёх worker candidate сопоставим с QOPT:
- BERT: candidate write/restore 10.608/1.371 s, QOPT v2.0 auto 10.451/1.394 s.
- GPT-2: candidate 10.404/1.444 s, QOPT v2.0 auto 10.238/1.433 s.
- Archive sizes различаются на считанные байты.

Выигрыш candidate не в том, что он быстрее QOPT; он в том, что в mainline можно перенести практически тот же throughput, не перетаскивая 187-коммитную divergent QOPT-ветку и не меняя формат на v2.1. Paged index v2.1 на этих моделях существенного выигрыша не показал.

### Chunk size 1 MiB

| Модель | Candidate 1 MiB write/restore | Archive bytes | Δ размера к main 4 MiB |
|---|---:|---:|---:|
| BERT | 7.863 / 0.902 s | 408,043,220 | +68,226 B (+0.0167%) |
| GPT-2 | 8.390 / 0.967 s | 462,870,025 | +74,893 B (+0.0162%) |

1 MiB — самый быстрый профиль в проверенном runner, но размер архива немного больше. Поэтому 4 MiB остаётся default; 1 MiB следует оставить opt-in для сценариев, где приоритет — save/load throughput.

### TKR контроль

В том же run TKR успешно обработал оба файла и восстановил байты точно, но не дал size/write advantage:
- BERT TKR archive около 408,075,336 B, примерно на 100 KB больше candidate 4 MiB; write 16.90 s.
- GPT-2 TKR archive около 463,009,435 B, примерно на 214 KB больше candidate; write 19.21 s.
- TKR `read_decode_restore_seconds` не сравнивается напрямую с RFS2: его таймер включает синтетические region queries, а не только полное восстановление.

Это подтверждает, что TKR1 не нужен для полного dense checkpoint load. Его область возможного применения — частичное чтение регионов матриц, если HEL действительно перейдёт к такому runtime.

## Раздельная проверка encode/decode и archive I/O

Benchmark [53264941555](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53264941555) отдельно измеряет чистый кодек и полный файловый путь. Для каждого runner использованы три синтетических блока по 8 MiB: шум (почти несжимаемые байты), повторяющийся шаблон и смешанный блок. На ОС получено по 30 строк результатов: 18 direct codec cases и 12 storage cases. Все восстановленные данные exact.

### Direct codec: 8 MiB, один проход

В таблице показаны DEFLATE level 1 и 6; также реально выполнены RAW и DEFLATE levels 0/1/3/6/9.

| Данные | Level | Stored/raw ratio | Linux encode/decode ms | Windows encode/decode ms |
|---|---:|---:|---:|---:|
| Noise | 1 | 1.0003 | 180.9 / 4.6 | 184.9 / 4.8 |
| Noise | 6 | 1.0003 | 183.5 / 4.0 | 192.8 / 4.9 |
| Repeated | 1 | 0.0058 | 8.3 / 4.9 | 12.9 / 6.7 |
| Repeated | 6 | 0.0024 | 35.3 / 6.5 | 27.2 / 7.9 |
| Mixed | 1 | 0.5031 | 91.5 / 4.2 | 97.0 / 5.9 |
| Mixed | 6 | 0.5015 | 114.4 / 5.4 | 106.3 / 6.4 |

Наблюдения:
- Для noise DEFLATE расширяет поток примерно на 0.03%; `codec="auto"` выбирает RAW и не тратит около 180–193 ms на заведомо бесполезное сжатие этого 8 MiB блока.
- Для очень повторяющихся данных level 6 уменьшает результат примерно с 0.58% до 0.24% от raw, но encode заметно медленнее level 1. На смешанных данных выигрыш размера level 6 к level 1 составляет лишь около 0.32% и не компенсирует универсально дополнительную работу.
- Это синтетический микробенч с одним проходом, а не прогноз для всех распределений весов. Реальный sweep BERT/GPT-2 ниже даёт более полезную картину для checkpoint workload.

### Полная запись и чтение RFS2, 1 vs 4 workers

Время записи включает chunk preparation, hashing, spool и завершение архива. Sequential read — отдельное последовательное чтение всего файла. Restore — полный `read_tensor()`, с проверкой SHA/CRC чанков; отдельно фиксируется повторный warm restore.

| ОС | Payload / codec | Archive MiB | Write 1 → 4 workers, ms | Sequential read 1 → 4, ms | First restore 1 → 4, ms |
|---|---|---:|---:|---:|---:|
| Linux | Noise / auto | 8.002 | 211.4 → 86.8 | 4.4 → 4.3 | 16.2 → 12.1 |
| Linux | Mixed / auto | 4.012 | 131.0 → 52.2 | 2.6 → 2.6 | 18.8 → 11.5 |
| Windows | Noise / auto | 8.002 | 261.2 → 127.6 | 3.1 → 3.1 | 15.9 → 10.3 |
| Windows | Mixed / auto | 4.012 | 159.1 → 89.4 | 1.8 → 1.8 | 19.1 → 11.4 |

Для этих одиночных синтетических проходов four-worker Writer сократил wall time примерно на 44–60% на показанных payloads. Это ориентир для проверки параллельного конвейера, не статистический benchmark: файловая система, scheduler, CPU и виртуализированное хранилище runner дают шум; для целевого сравнения нужны повторения и более крупные файлы.

### Что означает cold-cache здесь

- **Linux:** перед последовательным чтением и отдельно перед первым restore скрипт вызвал `sync` и системный `drop_caches`; команда завершилась успешно. Результаты помечены `kernel_cache_drop_requested`. Это существенно лучше прежнего warm-only замера, но не гарантирует очистку cache нижележащего storage/hypervisor слоя.
- **Windows:** benchmark прошёл, но cache eviction недоступен в этом harness. `first_restore` и sequential read — обычный Windows file-cache path; отчёт правильно помечает cold cache как `not_verified`. Не называем эти значения cold-disk latency.
- Оба runner — hosted Azure VMs, а не целевые физические NVMe/SSD HEL. Поэтому абсолютные read speeds нельзя переносить на рабочие машины.

## DEFLATE level sweep на реальных весах

Sweep [53260977995](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53260977995) завершён: 1 MiB chunks, 4 workers, два повтора на каждом уровне. В таблице — медианы.

| Модель | Level | Archive MiB | Write s | Restore s |
|---|---:|---:|---:|---:|
| BERT | 1 | 390.40 | 8.845 | 1.387 |
| BERT | 3 | 390.43 | 9.336 | 1.407 |
| BERT | 6 | 389.14 | 9.619 | 1.365 |
| BERT | 9 | 389.14 | 9.850 | 1.391 |
| GPT-2 | 1 | 442.63 | 9.914 | 1.429 |
| GPT-2 | 3 | 442.67 | 10.301 | 1.439 |
| GPT-2 | 6 | 441.43 | 10.360 | 1.432 |
| GPT-2 | 9 | 441.43 | 10.388 | 1.430 |

Level 9 не уменьшил архив по сравнению с level 6, но запись была такой же или чуть медленнее. Level 1 записывал быстрее примерно на 8.1% для BERT и 4.3% для GPT-2, ценой увеличения архива примерно на 0.32% и 0.27%. Level 3 не оказался лучше компромиссом. Поэтому **default level 6 сохраняем**; level 1 можно отдельно оценивать как профиль с приоритетом скорости записи и небольшим штрафом по размеру.

## Ограничения и следующий уровень проверки

- Исторические real-weight restore figures (BERT/GPT-2 выше) действительно warm page-cache: перед ними делался integrity scan всего архива. Их нельзя цитировать как cold-disk.
- Новый отдельный microbenchmark подтвердил Linux kernel page-cache drop request и измерил первый restore; Windows cold-cache остаётся не проверен.
- Synthetic microbench 8 MiB и hosted Azure runners — не замена многократному тесту на целевых NVMe/SSD, особенно при 400–550 MB checkpoint files.
- Проверяется storage pipeline (Safetensors → RFS2 → exact tensor restore), а не Torch model loading, HEL training-step throughput или generation latency.
- Никаких заявлений об ускорении HEL training/inference до интеграции в HEL loader/trainer и отдельных end-to-end save/load/resume измерений на целевых Windows/Linux машинах.

## Рекомендация

Переносить в main только проверенные механизмы в рамках RFS2 2.0. Сохранить defaults: 1 worker, DEFLATE level 6, 4 MiB chunks, `codec="deflate"`; оставить parallel workers, 1 MiB chunks и `codec="auto"` opt-in до целевого профилирования. До merge желательно провести многоразовый cold/warm I/O benchmark на реальном Windows NVMe и Linux SSD, затем end-to-end HEL checkpoint save/load/resume.
