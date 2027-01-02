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
- `deflate_level=6` — default; уровни 1/3/6/9 проверяются отдельным real-weight sweep.
- `codec="deflate"` остаётся стандартом; `codec="auto"` доступен как opt-in.
- Формат остаётся v2.0. Никаких TKR1, QOPT v2.1 paged-index или DP/SA preprocessing не переносилось.

## Регрессия и compatibility

Последний storage CI: Actions run [53261124125](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53261124125) — полный `python -m compileall -q rfs2`, **10 passed in 0.25s**. Включено:
- byte-identical archive для serial и parallel DEFLATE;
- точный read/restore, SHA и CRC;
- RAW/DEFLATE selection;
- rollback после невалидного tensor stream;
- global Reader admission при конкурентных tensor reads;
- duplicate-key/NaN/Infinity rejection;
- Writer chunk-size cap;
- двусторонняя совместимость old-main Writer/Reader ↔ candidate Writer/Reader.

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

## Ограничения методики

- Перед restore timer выполняется container integrity scan; restore происходит после чтения архива, поэтому это **warm page-cache** measurement, а не cold-disk/first-load benchmark.
- Два повтора дают первичное сравнение, не полное статистическое исследование.
- Проверяется storage pipeline (Safetensors → RFS2 → exact tensor restore), а не Torch model loading, training-step throughput или generation latency.
- Никаких заявлений о фактическом ускорении HEL training/inference до интеграции в HEL loader/trainer и их отдельных end-to-end измерений.

## DEFLATE level sweep

Отдельный прогон [53260977995](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53260977995) проверяет уровни 1/3/6/9 на тех же двух реальных весах и при параллельной записи. На момент этой записи он ещё выполняется; default level 6 не меняется до его завершения.

## Рекомендация

Если DEFLATE sweep не покажет убедительного компромисса, переносить в main только эти механизмы в рамках RFS2 2.0. Не менять defaults до профилирования на целевых машинах HEL. Следующим измерением после merge candidate должен стать end-to-end HEL checkpoint save/load/resume на целевой платформе с отдельными cold-cache и warm-cache показателями.
