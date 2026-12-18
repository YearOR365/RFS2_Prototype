# W16.10-A — результаты screening decode workers

**Дата эксперимента:** 17 декабря 2026  
**Источник:** загруженный каталог `20261217_174116` (GitHub `main`), сводные JSON/CSV и per-run summary.  
**Статус:** все шесть screening-прогонов завершились успешно; повторная серия для подтверждения победителя ещё требуется.

## 1. Конфигурация

- Model: Pythia-1.4B, Base `step142000` → Target `step143000`.
- GPU: NVIDIA GeForce GTX 1650, compute capability 7.5.
- Python 3.11.9; PyTorch 2.5.1+cu121; CUDA Toolkit 12.1.
- MSVC Build Tools 2022 17.14.47, `CL=/Zc:preprocessor`.
- `MAX_JOBS=1`; `TORCH_CUDA_ARCH_LIST=7.5`.
- Graph archive: 4,184,279,149 bytes.
- GPU integrity backend: `custom_cuda_sha256_chunks`, chunk size 16 KiB.
- 180 unit/regression tests: PASS (3.276 s).

## 2. Итоги шести прогонов

Все шесть отчётов: `ok=true`, все 292 параметра прошли integrity, prefill/decode max absolute error = 0, generated token IDs match = true, Target tensor data D2H = 0 bytes.

| Прогон | Workers | Target switch, s | Delta decode wall, s | Payload read, s | Полный runtime, s |
|---|---:|---:|---:|---:|---:|
| auto_cold_primer | auto | 10.480 | 5.180 | 2.200 | 51.905 |
| auto_warm | auto | **10.450** | **5.488** | 2.279 | 52.432 |
| workers_1 | 1 | 22.358 | 16.206 | 2.221 | 65.541 |
| workers_2 | 2 | 14.343 | 8.972 | 2.246 | 58.329 |
| workers_4 | 4 | 10.694 | 5.710 | 2.282 | 54.315 |
| workers_8 | 8 | 10.771 | 5.775 | 2.315 | 54.286 |

`auto_warm` — лучший единичный screening результат по Target switch (10.450 s). `workers_4` практически рядом (10.694 s, разница около 2.3%). `workers_8` не быстрее `workers_4`. Один прогон на режим не даёт основания объявлять новый worker default.

## 3. Фактическая работа scheduler

| Режим | Гистограмма фактически использованных workers |
|---|---|
| auto cold | 1:218, 3:24, 4:48, 5:1, 6:1 |
| auto warm | 1:218, 3:24, 4:48, 5:2 |
| fixed 1 | 1:292 |
| fixed 2 | 1:218, 2:74 |
| fixed 4 | 1:218, 3:24, 4:50 |
| fixed 8 | 1:218, 3:24, 4:48, 8:2 |

Большинство операций в этом workload выполняется одним worker независимо от установленного верхнего лимита. Восемь workers использовались только для двух операций в фиксированном режиме 8. Это объясняет, почему 8 не дало преимущества над 4. Не следует путать decode worker count с количеством всех CPU threads процесса.

## 4. Integrity и transfer

- GPU SHA-256: 290 parameter tensors, 147,650 chunks по 16 KiB.
- CPU full-SHA fallback: 2 parameter tensors.
- Total: 292/292 parameter integrity verified.
- Target tensor data D2H: 0 bytes.
- Reported H2D during resident update: 2,417,205,248 bytes.
- Expected hash digests H2D: 4,724,800 bytes.
- Estimated hash-status D2H: 1,160 bytes (это служебный статус, не Target tensor readback).
- CPU XOR fallback: 412,090,368 bytes; около 0.15–0.16 s.
- Encoded Delta payload read: 1,752,466,697 bytes.
- Raw Delta decoded: 2,829,295,616 bytes.
- Peak CUDA allocated: 2,559,967,744 bytes (около 2.38 GiB).

Sidecar:
- cold primer: cache miss, preparation 6.494 s;
- subsequent runs: cache hit, preparation около 0.140–0.150 s.

## 5. Что говорят результаты

1. Decode worker count существенно влияет на Delta decode: fixed 1 → 16.206 s, fixed 2 → 8.972 s, fixed 4 → 5.710 s.
2. Fixed 8 не улучшил результат относительно fixed 4: 5.775 s против 5.710 s decode wall и 10.771 s против 10.694 s Target switch.
3. Auto warm показал лучший одиночный Target switch: 10.450 s; фиксированный 4 — 10.694 s. Разница мала и должна быть проверена повторными сериями.
4. Graph Base load остаётся крупной стоимостью: около 24.4–26.3 s в шести запусках, в то время как direct source load reference около 5.7–6.1 s. Это кандидат на отдельное phase timing в W16.10-B.
5. Payload read (около 2.20–2.32 s) — подфаза Delta decode wall, её нельзя прибавлять второй раз.
6. Все проверки parity и integrity прошли. Это подтверждает корректность именно этого screening workload, а не долгосрочную статистику или универсальную оптимальность worker policy.

## 6. Решение и следующие действия

- W16.10-A worker screening: **SCREENING COMPLETE / PASS**.
- Worker default: **не менять**; оставить auto до повторного подтверждения.
- Повторить `auto` и `workers_4` минимум по 3 раза с одинаковым warm-cache protocol.
- Сохранить сравнение target switch, decode wall, graph load, RAM/VRAM, integrity и parity.
- Затем перейти к W16.10-B: неперекрывающиеся phase timing для graph open/footer/index, Base decode/materialization, transfer, Delta I/O/decode, CPU fallback, GPU XOR/hash, commit и end-to-end switch.
- Не складывать nested timers; отдельно показывать wall-clock и CUDA event durations.

**Вывод:** auto и fixed 4 — два кандидата для повторной серии. Fixed 1 и 2 заметно медленнее; fixed 8 не показал дополнительной пользы. До повторов default не меняем.
