# W16.10-B — результаты сравнения GPU chunk-SHA256 и strict readback

**Дата:** 2026-12-17  
**Набор измерений:** https://github.com/YearOR365/RFS2_Prototype/tree/main/integrity_comparison_20261217_210838  
**Итоговый JSON:** https://github.com/YearOR365/RFS2_Prototype/blob/main/integrity_comparison_20261217_210838/w16_10_b_integrity_comparison.json  
**Итоговый CSV:** https://github.com/YearOR365/RFS2_Prototype/blob/main/integrity_comparison_20261217_210838/w16_10_b_integrity_comparison.csv

## 1. Протокол и корректность

Окружение соответствует W16.9/W16.10 Pythia-1.4B setup: Windows 10, Python 3.11.9, PyTorch 2.5.1+cu121, CUDA 12.1, GTX 1650 SM75. Использовались один и тот же .rfsrf, Base step142000, Target step143000, prompt, token count, GPU tile, RAM/VRAM reserves, LRU cache, hash chunk size и worker policy auto.

Выполнено:
- один warm-up gpu_sha256 для сборки/проверки sidecar;
- один warm-up strict_readback;
- три measured пары с чередованием порядка GPU→strict, strict→GPU, GPU→strict.

Все шесть measured runs завершились с ok=true; validation timing_validation=PASS во всех запусках. Все три GPU measured runs имели sidecar_cache_hit=true. В обоих режимах подтверждены две версии, footer SHA, prefill/decode max absolute error = 0.0 и token IDs [13, 285, 253, 751].

### Разные, но не ослабленные integrity contracts

**GPU chunk-SHA256:**
- 290 GPU-resident parameter tensors;
- 147,650 независимых chunks по 16 KiB;
- 2 CPU full-SHA fallback tensors;
- integrity coverage 292/292;
- Target parameter data D2H = 0 bytes;
- expected digest H2D = 4,724,800 bytes;
- scalar verification status D2H estimate = 1,160 bytes.

GPU path сравнивает chunk SHA-256, вычисленные на GPU, с expected digests, созданными из Target Safetensors и предварительно связанными с authenticated graph target hashes. Он не заявляет о повторном вычислении canonical whole-tensor SHA-256 на GPU.

**Strict readback:**
- прямой full-tensor SHA-256 через W16.7 control;
- все 292 параметра прошли per-tensor Target SHA verification;
- Target parameter data D2H = 2,417,205,248 bytes (2.25 GiB);
- H2D Base residency traffic = 2,417,205,248 bytes.

Ненулевой D2H в strict path ожидаем и является смыслом контрольного режима, а не ошибкой. Footer verification включена в обоих режимах.

## 2. Сравнение measured medians (n=3 на backend)

| Метрика | GPU chunk-SHA | Strict readback |
|---|---:|---:|
| Target switch wall | **9.152647 s** | 9.869689 s |
| Delta decode wall | 5.985479 s | 5.883407 s |
| GPU XOR kernel event | **0.159007 s** | 0.497883 s |
| GPU XOR pipeline wall | **0.646320 s** | 2.458805 s |
| Target hash phase | **0.187952 s** | 2.149944 s |
| Target parameter data D2H | **0 bytes** | 2,417,205,248 bytes |
| H2D | 2,417,205,248 bytes | 2,417,205,248 bytes |
| Peak CUDA allocated | 2,559,967,744 bytes | 2,559,967,744 bytes |
| Report elapsed_seconds | 51.904399 s | 52.430155 s |
| Parent subprocess wall | 111.908627 s | 112.174230 s |

GPU chunk-SHA снизил median Target switch на **0.717042 s / 7.27%** относительно strict readback. GPU XOR pipeline wall ниже на 73.71%, а измеряемая target hash phase — на 91.26%. Полный parent subprocess wall отличается лишь на 0.265603 s / 0.24%, а report elapsed_seconds — примерно на 1.00%.

Эти цифры описывают разные scopes: per-stage timers вложены и/или перекрываются; их нельзя складывать. Ускорение switch не следует экстраполировать на полный process startup.

## 3. Reader open, footer и Base graph profile

| Фаза / метрика | GPU chunk-SHA median | Strict readback median |
|---|---:|---:|
| Main reader constructor (footer + manifest) | 3.680314 s | 3.662994 s |
| Footer SHA-256 wall | 3.522387 s | 3.503164 s |
| Sidecar preparation (warm cache) | 0.151464 s | N/A |
| Sidecar reader manifest validation | 0.040248 s | N/A |
| Base graph tensor loader wall | 25.001703 s | 24.737670 s |
| Base graph load + GPU layer transfer | 25.601590 s | 25.274786 s |
| Direct Safetensors Base load | 5.696908 s | 5.652281 s |

Main reader проверил footer по 4,184,279,117 bytes в каждом из шести measured runs. GPU chunk-SHA path дополнительно открывал sidecar reader без повторного footer scan, чтобы прочитать/проверить manifest и chunk-hash index. Strict readback этот sidecar не использует.

Для полного пути Base graph reader-open + Base tensor load + GPU layer transfer дают ориентировочно 29.28 s для GPU-SHA и 28.94 s для strict-readback; у GPU-SHA дополнительно есть warm sidecar preparation около 0.15 s. Это сумма последовательных внешних фаз, а не сумма nested leaf timers.

Direct Safetensors load составляет около 5.65–5.70 s и заканчивается с параметрами на CUDA, как и graph path после отдельно измеренного layer transfer. Но сравнение не является сравнением только форматов хранения: Recursive Family path дополнительно выполняет recursive leaf decode, leaf SHA/CRC, full logical tensor SHA и authenticated graph/footer work. Эти операции не входят в тот же timed scope direct source loader. Поэтому нельзя приписывать разницу ~25.6 s против ~5.7 s только накладным расходам .rfsrf.

### Что внутри Base leaf pipeline

Для Base pass:
- 3,196 leaf payload reads;
- 2,428,358,574 encoded bytes requested;
- 2,829,271,040 decoded raw bytes по reader counters;
- Base graph tensor loader wall около 25.0 s.

Дополнительные таймеры по сумме отдельных вызовов:
- leaf read/decode inclusive: 14.588 s;
- encoded leaf decode + integrity inclusive: 13.891 s;
- inflate: 6.001 s;
- inverse transform: 5.356 s;
- leaf SHA-256: 1.345 s;
- leaf CRC32: 1.027 s;
- logical tensor SHA-256: 1.302 s;
- payload-read-plus-wrapper-overhead estimate: 0.694 s.

Эти subphase значения — накопленные durations обёрнутых вызовов, часть вызовов исполняется worker threads параллельно; вложенные счётчики пересекаются. Их нельзя складывать или трактовать как разбиение критического пути. Оценка payload read также включает wrapper/seek overhead и не является чистым измерением дискового I/O.

Наблюдение для следующей оптимизации: основная работа Base path сосредоточена в recursive leaf decode/transform/integrity, а не в одном только физическом чтении payload. Footer scan добавляет отдельные ~3.5 s на каждом открытии основного reader. Возможное reuse manifest/index между sidecar и runtime reader требует отдельного безопасного дизайна и не должно обходить обязательную footer verification.

## 4. Process startup и память

В measured runs standard HF builder занимал примерно 51.8–52.4 s. Именно поэтому parent subprocess wall около 112 s заметно больше старого report elapsed_seconds около 52 s: legacy elapsed scope начинается после ряда construction/open/preflight фаз.

**Host RAM peak в этой серии не записан.** Доступны только preflight estimates и отдельные размеры:
- available physical RAM at preflight: 8,729,362,432 bytes;
- estimated model/source working bytes: 3,030,623,024 bytes;
- adaptive host staging peak: 412,090,368 bytes.

Это не process peak Working Set. Peak CUDA allocation записан: 2,559,967,744 bytes в обоих режимах.

Для закрытия этого единственного telemetry gap подготовлен следующий overlay revision, который читает Windows GetProcessMemoryInfo(PROCESS_MEMORY_COUNTERS_EX) и сохраняет PeakWorkingSetSize / PeakPagefileUsage. Эти counters охватывают весь child-process lifetime, включая imports и model construction. Новый memory-only comparison ещё не запускался; до него RAM comparison остаётся неполным.

## 5. Вывод и решение

1. Integrity comparison GPU chunk-SHA vs strict readback — PASS по трём измеряемым парам.
2. GPU chunk-SHA сохраняет требуемую проверку 292/292, устраняет 2.25 GiB Target data D2H и быстрее по median Target switch примерно на 7.27%.
3. End-to-end process wall выигрывает лишь около 0.24%; это подтверждает, что основной выигрыш локализован в Target integrity/hash/readback path.
4. Peak CUDA allocation одинаков; по VRAM этот тест не показал различий.
5. Не менять Runtime defaults и не ослаблять integrity contract. Существующий GPU chunk-SHA backend остаётся экспериментально предпочтительным для tested setup; direct strict readback остаётся полезным control.
6. Base phase profile показывает, что дальнейшая работа по load latency должна фокусироваться на leaf transforms/decode and verified reader/index reuse, а не на снижении security checks.
7. W16.10-B будет полностью закрыт после небольшого memory telemetry follow-up. Затем следующий этап по плану — W16.10-D fault hardening.

**Ограничения:** только Pythia-1.4B / GPT-NeoX на данном Windows/CUDA setup; три измерения на backend; Python profiling overlay добавляет overhead. Перед любым решением об изменении production defaults performance должен быть подтверждён без overlay. Ни Runtime source, ни .rfsrf, ни checkpoints, ни CUDA kernels не изменялись.
