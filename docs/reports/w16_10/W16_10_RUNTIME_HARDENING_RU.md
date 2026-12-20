# W16.10 — Runtime Hardening: Baseline Audit and Worker Screening

**Дата:** 2026-12-17  
**Статус:** W16.10-A screening и повторные замеры завершены (PASS); рабочая policy для дальнейших измерений — auto. W16.10-B/C ещё не выполнены. Рабочая реализация Runtime не менялась.

## Цель W16.10

Преобразовать успешный W16.9 GPU-resident version switch из единичного демонстрационного прогона в повторяемый, наблюдаемый и безопасный runtime-процесс. Первое изменение поведения Runtime не делается: сначала собирается контролируемая база, затем выбирается одно узкое место.

## Аудированный W16.9 baseline

Источник: `runtime_reports/W16_9_FULL_GPU_RUNTIME.json` из `RFS_AUDIT_PACKAGE_20261217_074642.zip`. Это фактический отчёт GTX 1650, Pythia-1.4B, два checkpoint: `step142000` и `step143000`.

| Показатель | W16.9 |
|---|---:|
| Recursive Family Graph | 4,184,279,149 bytes |
| Source schema | 364 tensor entries; 292 parameters + 72 structural buffers |
| Graph Base load | 26.907 s |
| Direct source load reference | 6.020 s |
| Дополнительный GPU layer transfer после graph load | 0.526 s |
| Target version switch | 11.012 s |
| Delta encoded payload read | 1,752,466,697 bytes |
| Delta raw bytes decoded | 2,829,295,616 bytes |
| Decode wall | 5.859 s |
| Payload read sub-phase | 1.885 s |
| GPU XOR tensors | 290 |
| CPU fallback tensors | 2 |
| GPU XOR bytes | 2,417,197,056 bytes |
| CPU XOR fallback bytes | 412,090,368 bytes |
| GPU XOR pipeline wall | 0.633 s |
| GPU XOR kernel time | 0.122 s |
| H2D during target update | 2,417,197,056 bytes |
| Target data D2H | 0 bytes |
| GPU SHA-256 chunks | 147,650 chunks × 16 KiB |
| CPU full-SHA fallback | 2 tensors |
| All 292 parameter integrity checks | Passed |
| Base dependency nodes read during target switch | 0 |
| Prefill/decode logits parity and generated token IDs | Passed in 4-token prompt + 4-token decode check |

### Correct interpretation

1. **Version switch is correct, but not yet fast.** Base graph load is about 4.47× the separately reported direct source load (26.907 / 6.020); including the reported 0.526 s GPU layer transfer gives about 27.433 s for graph materialization + transfer. The exact apples-to-apples cold-load boundary still needs explicit timing.
2. **The largest visible part of the Target switch is Delta decode.** 5.859 s of 11.012 s is the reported decoder wall time. Encoded payload read is 1.885 s and is a sub-phase of decode wall, not an independent duration to add.
3. **GPU XOR is not the leading cost.** Its pipeline wall is 0.633 s and measured kernel time is 0.122 s. Kernel time is nested inside pipeline wall and must not be added to it.
4. **The report does not fully reconcile the 11.012 s wall clock into non-overlapping phases.** Timers are collected at different levels and some overlap across decoder workers, CPU fallback and asynchronous CUDA work. W16.10 will add clearly defined wall-clock phase boundaries before claiming a percentage breakdown.
5. **The W16.9 sidecar was cold in the recorded run.** `sidecar_prepare_seconds=6.220`, `sidecar_cache_hit=false`, resulting sidecar size 5,809,339 bytes. This work is separate from `target_load_seconds`; later runs should report cache-hit and cold-preparation costs separately.
6. **The adaptive scheduler configured a maximum of 8 workers, but the recorded histogram used 1/3/4/5 workers.** The report does not yet prove that auto is optimal. A fixed worker screening sweep is justified.
7. **Integrity semantics remain explicit.** 290 GPU-resident parameters are checked by independent 16-KiB SHA-256 chunks against digests sourced from the Target Safetensors checkpoint and bound to the authenticated graph manifest; 2 CPU fallback parameters use full CPU SHA-256. The target parameter bytes are not read back from GPU. This is not a canonical whole-tensor SHA-256 recomputed on GPU.
8. **The inference check is a smoke/parity test, not a long-context performance benchmark.** It uses four prompt token IDs and four new tokens.

## Directory layout used by the runner

The Python package and model project root are detected separately. Expected layout:

- `<project>\\RFS2_Prototype\\rfs2\\w16_9_gpu_integrity_runtime.py`
- `<project>\\models\\pythia-1.4b\\step142000\\model.safetensors`
- `<project>\\models\\pythia-1.4b\\step143000\\model.safetensors`
- `<project>\\outputs\\w16_1\\pythia14b_step142000_step143000_recursive_family.rfsrf`

The runner is stored under `RFS2_Prototype\\experiments\\w16_10_runtime_hardening`, runs package tests from the package root and writes benchmark output under the model project root. The BAT launcher must locate the package root rather than assuming it is launched from that directory.

## W16.10-A — Decode worker screening

Runner: `experiments/w16_10_runtime_hardening/w16_10_worker_sweep.py`

It performs six isolated W16.9 runs:
- `auto_cold_primer`: initial pass, warms the OS file cache and may create the W16.9 target hash sidecar;
- `auto_warm`: warm-cache auto baseline;
- fixed workers `1`, `2`, `4`, `8`.

All runs use the same:
- RFS graph and source checkpoints;
- GPU tile = 16 MiB;
- LRU cache = 512 MiB;
- RAM/GPU reserves = 768/384 MiB;
- target hash chunks = 16 KiB;
- prompt token IDs = `1,42,314,2718`;
- max new tokens = 4;
- integrity backend = `gpu_sha256` by default.

Each trial runs in a separate Python process and writes its own full report. The script runs compileall and the complete unittest suite once before measurements. The first run is treated as a cache primer; comparisons use `auto_warm` and fixed-worker runs. One trial per count is a screening experiment only; the best setting must be repeated before changing any default.

Outputs are written to a new timestamped directory:
`outputs/w16_10_runtime_hardening/<timestamp>/`

The runner does not edit the graph archive, checkpoint files, model/runtime source files, or CUDA sources.

### Acceptance criteria for W16.10-A

- all six runs return `ok=true`;
- all runs verify all 292 parameter tensors;
- prefill and decode logits remain within the existing W16.9 tolerances;
- generated token IDs match the direct Target source;
- target data D2H remains zero for `gpu_sha256`;
- all report files and the summary CSV/JSON are retained;
- no worker count is promoted to default from one screening run.

### Повторная проверка auto vs workers=4 — runner подготовлен

После исходного шестипозиционного screening создан отдельный runner:
`experiments/w16_10_runtime_hardening/w16_10_worker_policy_repeats.py`.

Протокол:
- один дополнительный `auto`-прогон только для прогрева файлового кэша и проверки sidecar; он не включается в статистику;
- затем три измеряемых `auto` и три `workers=4`, в чередующемся порядке;
- те же параметры модели, графа, GPU tile, cache/reserve, hash chunk, prompt и integrity backend, что в W16.10-A;
- каждый запуск — отдельный процесс с отдельным полным JSON-отчётом;
- сохраняются общие CSV/JSON, медианы, диапазоны времени переключения и проверки целостности/parity.

Критерии для каждого запуска: `ok=true`, целостность всех параметров, нулевой target-data D2H, совпадение generated token IDs, ошибки prefill/decode в пределах `atol`, 290 GPU SHA-256 параметров и 2 CPU full-SHA fallback параметра. Runner не меняет worker default и не модифицирует Runtime, архивы или исходные checkpoint. Пока замеры не выполнены на локальной машине, выбор политики не считается завершённым.

### W16.10-A repeated policy results — завершено

Отчёт: [W16_10_A_REPEATED_POLICY_RESULTS_RU.md](W16_10_A_REPEATED_POLICY_RESULTS_RU.md). Исходные локальные JSON/CSV отчёты загружены в каталог [repeat_20261217_181217](https://github.com/YearOR365/RFS2_Prototype/tree/main/repeat_20261217_181217) на main.

После одного исключённого из статистики warm-up выполнено три auto и три workers=4 запуска в чередующемся порядке; все measured trials имеют sidecar cache hit.

| Метрика | auto (n=3) | workers=4 (n=3) |
|---|---:|---:|
| Target switch median | **10.083339 s** | 10.298305 s |
| Target switch range | 9.958357–10.925017 s | 10.142131–10.752228 s |
| Delta decode wall median | **5.362080 s** | 5.560229 s |
| Payload read median (nested in decode) | 2.183354 s | **1.765754 s** |
| Graph load median | 25.664924 s | 25.701055 s |

Auto имеет на 2.087% лучшую медиану Target switch. Разница небольшая, поэтому фиксированный workers=4 не принимается. Для последующих W16.10-B измерений использовать auto; глобальный default Runtime не менять.

Корректность: 6/6 measured reports ok=true; все 292 параметра проверены; 290 GPU chunk-SHA параметров / 147,650 chunks и 2 CPU full-SHA fallback; target tensor data D2H = 0; prefill/decode max absolute error = 0.0; generated token IDs совпали; dependency nodes read = 0. Peak CUDA allocated = 2,559,967,744 bytes. validation_problems=[]

Вывод: **W16.10-A repeated screening PASS / COMPLETE.**
## W16.10-B — Phase timing and integrity-mode comparison

### W16.10-B source-report audit

### W16.10-B source-code audit — завершён

### W16.10-B profiling overlay и paired comparison — результаты получены

Созданы non-invasive opt-in overlay, phase runner и paired comparison runner. Overlay активируется только в диагностическом child process через `RFS_W16_10_B_TIMING=1`; исходники `rfs2/`, archive, checkpoints, CUDA kernels и глобальный worker default не менялись.

Measured set [integrity_comparison_20261217_210838](https://github.com/YearOR365/RFS2_Prototype/tree/main/integrity_comparison_20261217_210838): один warm-up на backend и три interleaved measured pairs GPU-SHA / strict-readback. Все шесть запусков прошли `ok=true`, timing validation, footer, 292/292 integrity и inference/token parity.

**Главные результаты:**
- Target switch median: 9.153 s GPU-SHA против 9.870 s strict readback (GPU-SHA быстрее на 7.27%);
- Target D2H: 0 против 2,417,205,248 bytes;
- GPU XOR pipeline wall: 0.646 s против 2.459 s;
- peak CUDA allocated: одинаково 2,559,967,744 bytes;
- parent subprocess wall: 111.91 s против 112.17 s (только 0.24% разницы).

GPU-SHA: 290 parameter tensors / 147,650 chunks плюс 2 CPU full-SHA fallback; strict-readback: direct full-tensor SHA для 292 parameter tensors. D2H в strict является ожидаемой частью контрольного контракта. Полная фазовая интерпретация, Base loader и footer timings: [W16_10_B_INTEGRITY_COMPARISON_RESULTS_RU.md](W16_10_B_INTEGRITY_COMPARISON_RESULTS_RU.md).

Base profile показал median main reader/footer open около 3.7 s и Base tensor loader около 25 s (ещё около 0.6 s для GPU layer transfer). Direct Safetensors Base load — около 5.7 s, но не выполняет тот же набор leaf/tensor/footer integrity операций в том же timed scope. Внутренние leaf timers nested/parallel и не складываются.

**Остался один memory telemetry gap:** первоначальная серия не сохранила process peak RAM; preflight estimate и 412,090,368-byte host staging peak не заменяют process high-water measurement. В новую overlay revision добавлен Windows GetProcessMemoryInfo PROCESS_MEMORY_COUNTERS_EX (PeakWorkingSetSize / PeakPagefileUsage). Нужен один paired measured run на backend с warm-up, чтобы закрыть этот dimension.

Файлы: [sitecustomize.py](../../../experiments/w16_10_runtime_hardening/sitecustomize.py), [phase timing runner](../../../experiments/w16_10_runtime_hardening/w16_10_b_phase_timing_runner.py), [paired comparison runner](../../../experiments/w16_10_runtime_hardening/w16_10_b_integrity_comparison_runner.py), [phase timing design](W16_10_B_PHASE_TIMING_DESIGN_RU.md), [результаты сравнения](W16_10_B_INTEGRITY_COMPARISON_RESULTS_RU.md).

**Статус:** integrity comparison and GPU/reader phase profile — PASS; final RAM comparison — PENDING. Runtime code не изменялся. Wrapper overhead делает performance данные диагностическими; подтверждающий perf benchmark без overlay нужен перед любыми изменениями production defaults.


Исходный Python snapshot `W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt` разобран. Найдено важное расхождение в понимании текущих времён: `graph_load.load_seconds` измеряет только Base tensor loop. До старта `all_started` уже выполняются reader construction, полный footer SHA-256 scan, manifest JSON parse и graph/DAG validation, source schema scans, graph/model schema validation и preflight. Поэтому report `elapsed_seconds` также не является полной длительностью запуска.

Footer reader pass хэширует весь архив до последних 32 bytes — около 4.184 GB на каждом полном `RFSRecursiveFamilyReader(..., verify_footer=True)` open. В W16.9 перед основным reader отдельный sidecar reader с `verify_footer=False` всё равно парсит и валидирует manifest/DAG; затем второй reader делает обязательную footer check. Manifest/DAG validation поэтому дублируется.

Внутри Base tensor loop выполняются recursive leaf reads, DEFLATE/inverse transforms (если storage=deflate), leaf SHA-256 + CRC32, full logical tensor SHA-256, NumPy materialization и CPU `parameter.copy_`. Сейчас это всё скрыто внутри одного `graph_load.load_seconds`.

Подробный анализ и exact source references: [W16_10_B_SOURCE_AUDIT_RU.md](W16_10_B_SOURCE_AUDIT_RU.md).

Вывод: следующая реализация W16.10-B должна сначала включить эти ранее неучтённые startup phases и subphase timers, а уже затем оптимизировать. Нельзя называть 25–27 s полной `.rfsrf` load latency и нельзя отключать footer verification.


Перед изменением кода проверены полные JSON auto_repeat_1 и workers4_repeat_1. Важная поправка к исходному плану: W16.9 уже публикует много Delta-phase timers. Нельзя повторно инструментировать их без необходимости.

Уже есть: Delta payload read/decode wall, Base copy/hash, CPU XOR, GPU XOR event + pipeline wall, per-tensor GPU device event и host-stage copy, target hash, per-tensor GPU chunk hash, commit, H2D/D2H bytes, host-stage peak и reader counters. Все эти поля остаются; их семантику надо описать, а не дублировать.

Недостающая детализация сосредоточена в Base graph path. Сейчас graph_load выдаёт один load_seconds плюс reader counters (3196 leaf decodes, 6118 node visits, ~2.829 GB decoded raw bytes); footer verification и manifest parse имеют счётчики вызова, но не отдельные длительности. GPU layer transfer записывается отдельно.

Есть важная асимметрия сравнения: graph_load после операции сообщает CPU-resident tensors, затем отдельно измеряется GPU layer transfer; source_reference_load уже включает 2,417,205,248 bytes copied to CUDA и source SHA checks. Поэтому старое сравнение 27 s vs 5.8 s не является строго одинаковой границей измерения. W16.10-B обязан сравнить одинаковое конечное device residency либо представить CPU/GPU варианты отдельно.

Подробный фазовый контракт: [W16_10_B_PHASE_TIMING_DESIGN_RU.md](W16_10_B_PHASE_TIMING_DESIGN_RU.md).


After W16.10-A, add measurement fields with distinct semantics:

- graph reader construction / archive footer validation;
- manifest parse and index initialization;
- Base parameter leaf decode / materialization;
- Base-to-GPU transfer;
- Delta payload I/O;
- Delta leaf transform/decompression and leaf SHA/CRC validation;
- CPU fallback preparation/XOR/verification/commit;
- pinned-host stage copy;
- H2D transfer wall and CUDA event duration;
- GPU XOR kernel event duration;
- W16.9 GPU chunk-SHA event duration (aggregated separately);
- target switch end-to-end wall time;
- sidecar cold build / warm validation time;
- full process elapsed time.

Do not sum nested or overlapping timers. Publish both end-to-end wall time and per-stage CPU/device durations.

Run the same Base→Target transition with:
- W16.9 `gpu_sha256`;
- W16.9 `strict_readback` control.

Compare integrity guarantees, D2H bytes, target switch wall time, peak RAM/VRAM and inference parity. No integrity mode may be silently weakened.

## W16.10-C — Skip redundant parameter initialization — EXPERIMENT COMPLETE

**Итог:** PASS для исследованной конфигурации Pythia-1.4B / GPT-NeoX. Эксперимент доказал, что стартовые записи инициализации в parameter storages можно пропустить, если следующим обязательным действием является загрузка и проверка всех параметров из доверенного Base checkpoint. Это ускоряет только construction phase; это не ускорение декодирования RFS-архива или Base graph load.

### Окружение и протокол

- Windows 10 Pro, AMD 6C/12T, 16 GB RAM, NVIDIA GTX 1650 4 GB (SM75).
- Python 3.11.9, PyTorch 2.5.1+cu121, CUDA 12.1, Transformers 4.46.3.
- Модель: Pythia-1.4B / GPTNeoXForCausalLM; 292 параметра, 73 model buffers.
- Recursive Family Base: step142000; Target: step143000; граф содержит 364 entries — 292 параметра и 72 архивных non-parameter tensors.
- Один стандартный builder reference, один candidate warm-up и три измеряемых candidate run. Все candidate run выполнялись с worker policy auto и GPU chunk SHA-256.
- Regression suite из 180 тестов прошёл в предшествующем диагностическом запуске. Итоговая измеряемая серия запускалась с --skip-tests; тесты не выдаются за повторно выполненные в этой серии.

### Результат construction phase

Контрольный стандартный builder: 55.122397 s (один reference capture).

| Прогон | Candidate build | Сэкономлено | Ускорение |
|---|---:|---:|---:|
| skip_init_1 | 1.027054 s | 54.095343 s | 53.67x |
| skip_init_2 | 0.924767 s | 54.197630 s | 59.61x |
| skip_init_3 | 0.953177 s | 54.169220 s | 57.83x |
| **Медиана candidate** | **0.953177 s** | **54.169220 s** | **57.83x** |

Относительная экономия по медиане candidate к одному стандартному builder reference — 98.2708%. Это сильный экспериментальный эффект, но baseline builder пока представлен одним замером; перед распространением на другие среды желательно повторить и standard baseline.

В candidate подавлено 584 вызова инициализаторов, относящихся к зарегистрированным Parameter storages; суммарный объём пропущенных записей по счётчикам overlay — 5,658,591,232 bytes. Обнаружено 292 уникальных parameter storages общей ёмкостью 2,829,295,616 bytes. Счётчики initializer bytes являются накопленными объёмами операций и могут считать повторные проходы по одним и тем же storage; их нельзя трактовать как уникальный объём памяти.

### Корректность и integrity

Все три измеряемых запуска завершились с ok=true и timing_validation=PASS:

- schema всех 292 параметров совпала со стандартным builder;
- все 292 параметра Base после загрузки сверены с authenticated graph hashes; проверено 2,829,295,616 parameter bytes;
- все 73 model buffers совпали со стандартным builder;
- все 72 архивных structural buffers проверены через Recursive Family Reader; отдельный root RoPE buffer модели проверен против 24 архивных layer copies;
- для 24 attention masks применена только проверенная нормализация model bool к graph uint8 при условии, что значения graph mask равны 0 или 1;
- для 24 RoPE frequencies применено приведение model float32 к graph float16 с точным сравнением в dtype архива;
- 24 masked_bias buffers прошли exact dtype/byte comparison без нормализации;
- Target integrity подтверждена для всех 292 параметров: 290 GPU chunk SHA-256 tensors / 147,650 chunks и 2 CPU full-SHA fallback tensors;
- Target tensor data D2H = 0 bytes; Target Base dependency nodes read = 0;
- prefill и decode max absolute error = 0.0; generated token IDs совпали: [13, 285, 253, 751].

Post-load hash/buffer verification — дополнительная диагностическая работа после построения и не входит в измеренный model_build wall. Полный process elapsed в трёх candidate runs составил 56.99–59.66 s. Следовательно 57.83x относится только к builder, не к end-to-end запуску.

### Артефакты

- [Полный summary JSON](https://github.com/YearOR365/RFS2_Prototype/blob/main/model_init_20261217_201423/w16_10_c_initialization_summary.json)
- [CSV измерений](https://github.com/YearOR365/RFS2_Prototype/blob/main/model_init_20261217_201423/w16_10_c_initialization_summary.csv)
- [Каталог raw reports](https://github.com/YearOR365/RFS2_Prototype/tree/main/model_init_20261217_201423)
- [Overlay](../../../experiments/w16_10_runtime_hardening/w16_10_c_overlay.py)
- [Runner](../../../experiments/w16_10_runtime_hardening/w16_10_c_initialization_runner.py)
- [Проект безопасного API](W16_10_C_PARAMETER_INIT_API_DESIGN_RU.md)

### Принятое решение

1. Эксперимент W16.10-C — COMPLETE / PASS для указанной модели и программно-аппаратной конфигурации.
2. Не включать monkeypatch initializer APIs в Runtime и не менять глобальный builder default.
3. Переносить эффект в production только через отдельный архитектурно-осведомлённый backend с deferred/meta parameters, eager buffers, сохранением tied-weight aliases, полной проверкой Base и атомарной публикацией готовой модели.
4. Поддержка других архитектур и версий PyTorch/Transformers требует отдельных capability checks и доказательных прогонов.
5. Оптимизация не меняет Archive/Family format, graph semantics, checkpoint bytes, integrity contract, CUDA kernels или HEL 3B.

## W16.10-D — Runtime fault hardening — PENDING

Предварительно запланировано после завершения W16.10-B phase timing / integrity-mode comparison. Проверить corrupted/missing Delta leaf, invalid Base trust token, archive/footer mismatch, target chunk-hash mismatch, CUDA error during tile application, rollback failure и interrupted process. Критерий: неуспешная Target version никогда не публикуется как active; последняя подтверждённая версия остаётся доступной, а состояние транзакции и причина отказа доступны для диагностики.

## Explicit non-goals

- No RFS archive format change.
- No recursive family graph format change.
- No weakening of footer, leaf, logical tensor or Target integrity.
- No HEL 3B integration in this stage.
- No change to Tile8 or Ministral runtime.
- No promotion of experimental initialization suppression to a global default.
- No new global worker default based on a single screening series.

## Next decision

W16.10-A initial and repeated worker screening are COMPLETE / PASS. W16.10-C deferred parameter initialization is COMPLETE / PASS for the tested Pythia-1.4B setup. W16.10-B phase instrumentation and GPU-SHA versus strict-readback comparison remain open and are the next Runtime measurement task; keep worker policy auto for experiments without changing the global default. The safe deferred-initialization API remains a design proposal until its architecture-specific backend and tests exist. After B, proceed to W16.10-D fault hardening.
