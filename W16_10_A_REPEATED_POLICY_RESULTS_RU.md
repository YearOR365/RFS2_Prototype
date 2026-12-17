# W16.10-A — повторные измерения worker policy

**Дата эксперимента:** 2026-12-17  
**Источник отчётов:** https://github.com/YearOR365/RFS2_Prototype/tree/main/repeat_20261217_181217  
**Сводный JSON:** https://github.com/YearOR365/RFS2_Prototype/blob/main/repeat_20261217_181217/w16_10_worker_policy_repeats.json  
**Сводный CSV:** https://github.com/YearOR365/RFS2_Prototype/blob/main/repeat_20261217_181217/w16_10_worker_policy_repeats.csv

## Протокол

Один прогревочный запуск auto (исключён из статистики), затем шесть измеряемых запусков в чередующемся порядке: три auto и три workers=4. Каждый запуск — отдельный процесс, одинаковые Recursive Family graph, Base/Target checkpoints, GPU tile/cache/reserve, integrity backend и inference parity prompt. Во всех измеряемых запусках sidecar был тёплым (sidecar_cache_hit=true).

## Результаты

| Метрика | auto (n=3) | workers=4 (n=3) |
|---|---:|---:|
| Target switch, медиана | **10.083339 s** | 10.298305 s |
| Target switch, минимум | 9.958357 s | 10.142131 s |
| Target switch, максимум | 10.925017 s | 10.752228 s |
| Delta decode wall, медиана | **5.362080 s** | 5.560229 s |
| Delta payload read, медиана | 2.183354 s | **1.765754 s** |
| Graph load, медиана | 25.664924 s | 25.701055 s |
| Full process elapsed, медиана | 53.235029 s | 53.424476 s |

Медиана Target switch у auto быстрее на **2.087%** относительно более медленного результата workers=4. Это небольшой разрыв; результаты считаются близкими, а не доказательством большого преимущества auto. Разброс переключения: 0.967 s у auto и 0.610 s у workers=4. Фиксированные четыре worker дали меньшую медиану payload read, но большую медиану общего Delta decode wall: payload read — вложенная часть decode wall, поэтому эти значения нельзя суммировать.

## Корректность и целостность

Все шесть измеряемых запусков и прогревочный запуск завершились с ok=true.

- подтверждена целостность всех 292 параметров;
- 290 параметров проверены GPU chunk SHA-256, 147,650 независимых чанков по 16 KiB;
- 2 параметра проверены CPU full-SHA fallback;
- target tensor data D2H = 0 bytes;
- prefill и decode max absolute error = 0.0;
- generated token IDs совпали с эталоном: [13, 285, 253, 751];
- Target Base dependency nodes read = 0;
- peak CUDA allocated = 2,559,967,744 bytes.

Никаких ошибок проверки в сводном файле: validation_problems=[].

## Решение

1. Для следующих W16.10-B измерений использовать auto как рабочую policy: она имеет лучшую медиану Target switch и Delta decode wall.
2. workers=4 не продвигается как default: измеримого выигрыша по end-to-end switch нет.
3. Глобальный default в Runtime не изменять в рамках W16.10-A; текущий результат — выбор конфигурации эксперимента, а не изменение публичного поведения Runtime.
4. W16.10-A repeated worker screening — **PASS / COMPLETE**.

## Следующий этап

Перейти к W16.10-B: добавить неперекрывающиеся wall-clock границы для Base graph load и отдельно измеряемые CPU/CUDA event durations. Не суммировать nested timers: payload read входит в Delta decode wall; GPU kernel event входит в соответствующую GPU pipeline; агрегированные per-tensor durations могут перекрываться между worker threads.

Приоритет W16.10-B — точно разложить ~25.7 s graph load через .rfsrf против ~5.7–5.8 s direct source load на независимые фазы без изменения формата архива/графа и без ослабления integrity.
