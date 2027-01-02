# Кандидат оптимизации RFS2 mainline — 2027-01-02

## Статус

Изолированная ветка от исходного `main`; production `main` не изменён. Кандидат сохраняет on-disk формат **RFS2 2.0**. Header, manifest schema, chunk payload, index и footer не меняются. Переключение на параллельный режим выполняется явно, поэтому старые вызовы сохраняют прежнее поведение.

Draft PR: https://github.com/YearOR365/RFS2_Prototype/pull/6

## Что интегрировано

1. **Bounded parallel Writer.** Независимые чанки сжимаются и хэшируются в thread pool. Готовые чанки фиксируются в spool строго в исходном порядке; chunk IDs, offsets, deduplication и итоговые archive bytes остаются детерминированными. Ошибка потока откатывает изменения только текущего тензора.
2. **Bounded parallel Reader.** Независимые чанки читаются позиционно через `os.pread` и декодируются параллельно, но выдаются в прежнем порядке. На платформах без `pread` используется сериализованный seek/read fallback.
3. **Global decode admission.** Общий `BoundedSemaphore` ограничивает число queued/running decoder tasks для всего экземпляра Reader, включая несколько одновременных `read_tensor()`, а не только одну итерацию.
4. **Adaptive RAW fallback.** Дополнительный `codec="auto"` сохраняет DEFLATE, если тот экономит не менее max(16 bytes, 1%); иначе используется RAW. Стандартное значение codec не меняется. Это не новый компрессор и не способ превзойти DEFLATE на сжимаемых данных.
5. **Strict metadata JSON.** Reader отвергает duplicate object keys и не-standard `NaN/Infinity` constants в manifest/index.
6. **Writer/Reader chunk-limit symmetry.** Writer не позволяет создать chunk больше стандартного лимита Reader (64 MiB), чтобы не производить архивы, которые стандартный Reader не сможет открыть.
7. Исправлена независимая однобайтовая syntax typo в `rfs2/fractal_discovery.py`, мешавшая полному `compileall`.

## Параметры и обратная совместимость

- `parallel_workers=1` — default Writer и Reader; без явного opt-in сохраняется последовательный режим.
- `max_pending_chunks=None` — default ограничивает очередь двумя задачами на worker.
- `max_chunk_bytes=4 MiB` — текущий default; тестировались также 1 MiB.
- `deflate_level=6` — default; уровни 1/3/6/9 запускаются отдельным real-weight sweep.
- `codec="deflate"` остаётся стандартом; `codec="auto"` доступен как opt-in.
- Формат остаётся v2.0. Никаких TKR1, QOPT v2.1 paged-index или DP/SA preprocessing не переносилось.

## Регрессия и compatibility

Последний storage CI: Actions run [53261124125](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53261124125) — полный `python -m compileall -q rfs2`, **10 passed**. Включено:
- byte-identical archive для serial и parallel DEFLATE;
- точный read/restore, SHA и CRC;
- RAW/DEFLATE selection;
- rollback после невалидного tensor stream;
- global Reader admission при конкурентных tensor reads;
- duplicate-key/NaN/Infinity rejection;
- Writer chunk-size cap;
- двусторонняя совместимость old-main Writer/Reader ↔ candidate Writer/Reader.

## Реальные веса

Используются неизменённые официальные Safetensors files, pinned по полному SHA-256:
- BERT Base Uncased: `68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3`, 206 tensors.
- GPT-2: `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`, 160 tensors.

Предыдущая сопоставимая серия (run [53207120643](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53207120643), два повтора, 40 RFS2 round-trips) показала для первого mainline-parallel candidate:
- BERT 4 MiB: write 9.29 s против 14.25 s у main (примерно 35% меньше времени); restore 1.19 s против 2.05 s (примерно 42% меньше); archive 407,974,992 против 407,974,994 bytes.
- GPT-2 4 MiB: write 9.27 s против 16.09 s (примерно 42% меньше); restore 1.27 s против 2.36 s (примерно 46% меньше); archive 462,795,143 против 462,795,132 bytes.
- В 1 MiB candidate режиме BERT: write 7.30 s, restore 0.756 s; GPT-2: write 7.45 s, restore 0.814 s. Archive вырос примерно на 0.016% против 4 MiB, поэтому размер чанка остаётся настройкой, не изменённым default.

Это доказательство относится к предыдущей итерации параллельного кандидата; финальная hardened revision (strict JSON, global admission, chunk-limit symmetry) повторно измеряется:
- [RFS2/QOPT/TKR hardened candidate audit — run 53260838696](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53260838696).
- [DEFLATE level 1/3/6/9 sweep — run 53260977995](https://github.com/YearOR365/RFS2_Prototype/actions/runs/53260977995).

При публикации финальных отчётов median results hardened revision должны заменить/дополнить предварительные цифры выше.

### Ограничения методики

- Перед restore timer выполняется container integrity scan; restore происходит после чтения архива, поэтому это warm page-cache measurement, а не cold-disk/first-load benchmark.
- Два повтора дают первичное сравнение, не полное статистическое исследование.
- Проверяется storage pipeline (Safetensors → RFS2 → exact tensor restore), а не torch model loading, training step throughput или generation latency.
- Никаких заявлений о фактическом ускорении HEL training/inference до интеграции в HEL loader/trainer и их отдельных end-to-end измерений.

## Рекомендация

Если подтверждённые hardened benchmarks сохраняют выигрыш, переносить в main только эти механизмы в рамках RFS2 2.0. Не менять defaults до профилирования на целевых машинах HEL. Не переносить TKR1, QOPT v2.1 index или DP/SA как production dependencies. Следующим измерением после merge candidate должен стать end-to-end HEL checkpoint save/load/resume на целевой платформе, с отдельными cold-cache и warm-cache показателями.
