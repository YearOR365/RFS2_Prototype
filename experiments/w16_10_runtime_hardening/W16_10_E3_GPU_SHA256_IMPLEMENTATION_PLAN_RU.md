# W16.10-E3 — воспроизводимая GPU SHA-256 интеграция W16.9

**Статус:** пользовательский Windows/CUDA validation PASS (40/40, 0 skipped) на предыдущем 16-KiB default; GTX 1650 benchmark PASS (12/12, 0 skipped); выбран новый 4-KiB production default, ожидает повторного 40/40 после настройки.  
**Родительский проверенный baseline:** `ead2e3445d43fd3577d946353aab3aa90cbb2c8988301bb1e7bda160f9aa6561`.  
**Baseline branch:** `rfs2/w16-10-e2-verified-baseline`.  
**Рабочая ветка:** `rfs2/w16-10-e3-gpu-sha256`.

## 1. Зафиксированная исходная точка

Пользовательский локальный прогон 2026-12-18 подтвердил:

- W16.10-E: 12/12;
- W16.10-E1: 5/5;
- W16.10-E2: 5/5;
- всего 22/22, skipped = 0;
- E1 source pins 15/15, E2 W16.6–W16.9 pins 4/4;
- CUDA доступна, все CUDA-gated тесты выполнялись.

Это свидетельство локального прогона на пользовательской Windows-машине с PyTorch 2.5.1+cu121 и NVIDIA GeForce GTX 1650. Оно не означает, что W16.9 strict GPU SHA-256 уже успешно проверен: текущий E2 тест подтверждает детерминированный auto-fallback и strict fail-closed, а не успешное выполнение `w16_9_gpu_sha256`.

E2 не изменять в рамках E3. Не переносить изменения в `main`, D, E или E1.

## 2. Обязательный шаг ноль — закрытие исходной зависимости

Проверка дерева Git на E2 baseline показала, что в коммите присутствуют W16.5 и W16.6, но W16.7, W16.8, W16.9 и CUDA extension sources не являются tracked-файлами E2 branch. E2 one-click runner получает эти модули из локального проекта пользователя и копирует их после проверки SHA-256.

Для E3 это допустимо только как историческая характеристика E2, но не как конечная схема распространения.

До реализации backend необходимо добавить в E3 branch полный, проверяемый source bundle:

| Файл | Текущий ожидаемый SHA-256 |
|---|---|
| `rfs2/w16_6_pinned_transfer_runtime.py` | `e1e3c735ce57159d0aded8066a70d8e45300a577539c7c542c97dad6d91e9d44` |
| `rfs2/w16_7_gpu_delta_runtime.py` | `1b84a82aa6a4f745c53d1c24f66597e8f866179130f7d3e7c64ec99f4537c061` |
| `rfs2/w16_8_gpu_resident_runtime.py` | `1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea8` |
| `rfs2/w16_9_gpu_integrity_runtime.py` | `fbbfeaa30b11ce7f01f9deebb1259754c6567021ebf726f94c4b674fdc57db6b` |

Также необходимо версионировать и pin-ить точные байты:
- `rfs2/cuda/sha256_chunks.cpp`;
- `rfs2/cuda/sha256_chunks.cu`;
- extension loader/build configuration;
- тестовый вектор/manifest для SHA-256;
- Windows build instructions и минимальные версии CUDA Toolkit, NVCC, MSVC Build Tools и Windows SDK, подтверждённые фактической сборкой.

Не восстанавливать отсутствующие источники из старого RAR, W16.10-B snapshot или непроверенной копии. Источник истины — файлы, совпадающие с перечисленными pins и исходным trace `w16_10_executor_source_trace_20261218_084728.json` (SHA-256 самого trace: `7a34f672192d010b52876232bf5e0b654dbb228dcddd0949e13c01683b9efb73`).

E3 pin manifest должен фиксировать каждый C++/CUDA источник, loader, build metadata и module source. Не включать собранный бинарник как источник истины; бинарник должен воспроизводимо собираться либо кешироваться по полному ключу toolchain + GPU architecture + source hashes.

## 2.1 Source closure result — PASS

2026-12-18 пользовательский архив `RFS2_W16_10_E3_SOURCE_BUNDLE_20261218_174439_362.zip` получен, проверен и импортирован в E3.

- Архив SHA-256: `ea31b83d7199e3ec9f5495dfd2ae217dabef1b4e444c9378af59c9507b2318ec`.
- GitHub blob SHA исходного ZIP в `main`: `44b58fe11bfb7cf61362a0ad6548cd030f84f2f792a3919141087b97bd74307e`.
- Все 4 Python runtime SHA-256 совпали с ранее утверждёнными W16.6–W16.9 pins.
- Оба CUDA translation unit проверены и впервые получили закреплённые SHA-256.
- ZIP CRC, точный состав архива, безопасные пути и inventory прошли проверку.
- Все 4 Python runtime modules успешно прошли `py_compile`.

Точные pins CUDA:
- `rfs2/cuda/sha256_chunks.cpp`: `59670715337255a93dc7dfccdd1bb79741cd125a52004538ce1a599d9fe7e6ad`.
- `rfs2/cuda/sha256_chunks.cu`: `2566b4103b851b225b5d8a02154ab5267da0ac168562e16d1d40b4339a44a0d2`.

Source-intake GitHub Actions run: [50320148231](https://github.com/YearOR365/RFS2_Prototype/actions/runs/50320148231) — PASS.

Source import commit:
`838bce30a291ad040e074f3ac677315282a672b32d13f5ea4903cd80ff8339fa`.

E3 теперь содержит отслеживаемые W16.6–W16.9 модули, CUDA `.cpp/.cu`, source pin manifest, inventory, README и тест проверки source bundle. Это закрывает зависимость от локальной папки проекта для этих шести исходных файлов.

**Граница доказательства:** архив и исходники проверены, Python синтаксис подтверждён. Это не доказывает сборку CUDA extension, загрузку бинарника или успешное выполнение strict W16.9 на GPU.

## 2.2 E3 validation harness committed

В E3 добавлены:
- `test_w16_10_e3_cuda_sha256.py`: 8 CUDA unit tests; SHA-256('abc'), padding boundaries, several independent chunks, partial tail, multiple chunk sizes, and explicit rejection of empty/non-contiguous/non-uint8/invalid-chunk inputs.
- `test_w16_10_e3_w16_9_strict_integration.py`: real strict `w16_9_gpu_sha256` integration over a generated `.rfsrf` + Target Safetensors, requiring no fallback, full GPU parameter coverage, zero Target tensor D2H, byte-exact W16.5 oracle match, private Target publication and unchanged Base.
- `RUN_W16_10_E3_CUDA_VALIDATION.bat` + `RUN_W16_10_E3_CUDA_VALIDATION.ps1`: isolated one-click Windows runner. It downloads the E3 branch ZIP into a separate Desktop staging folder, uses the existing project venv when present, checks CUDA/NVCC/MSVC, runs E/E1/E2 + E3 source + CUDA unit + strict integration suites, and rejects skips.

Expected local acceptance count: 32 tests (E 12 + E1 5 + E2 5 + source 1 + CUDA unit 8 + strict integration 1), zero skipped.

GitHub Actions source-only CI passed on the branch:
- run [50320882929](https://github.com/YearOR365/RFS2_Prototype/actions/runs/50320882929) — compileall, source pin test, CUDA test syntax and source presence.
- run [50320148231](https://github.com/YearOR365/RFS2_Prototype/actions/runs/50320148231) — archive intake, six SHA-256 pins and Python module compilation.

Neither CI run has a CUDA device/toolchain. The Windows runner and the actual W16.9 GPU tests are still awaiting the user's local execution; no CUDA runtime PASS is claimed yet.

## 3. Целевой контракт W16.9

W16.9 — дополнительная проверка integrity после W16.8 provenance apply. Нельзя называть её каноническим whole-tensor GPU SHA-256, пока именно такой контракт не реализован и доказан.

### 3.1 Что должно хешироваться

- GPU-resident Candidate Target после XOR apply;
- те же логические байты и chunk boundaries, что и у ожидаемого sidecar;
- детерминированный contiguous byte view с явно закреплёнными dtype, shape, byte order и порядком обхода;
- последний неполный chunk должен обрабатываться без padding ambiguity.

CPU sidecar, построенный из целевого Safetensors, является ожидаемым набором chunk digests. Перед использованием sidecar должны быть подтверждены source archive, target source fingerprint, tensor schema, chunk size, chunk count, offsets/lengths и версия manifest format. Файл Target Safetensors и архив должны быть стабильны на интервале построения/проверки.

### 3.2 Разделить три разных результата

Отчёт обязан отдельно показывать:

1. **Target tensor D2H bytes** — должен быть ровно 0 для GPU chunk-hash path.
2. **Digest result D2H bytes** — разрешена передача на CPU только коротких digest values/статусов; считать отдельно, не смешивать с копированием весов.
3. **CPU oracle bytes H2D** — E2 byte-exact comparison с W16.5 остаётся независимой publication gate. Эти байты идут с CPU на Candidate GPU ограниченными чанками; это не Target D2H.

Не использовать одно поле `device_to_host_bytes` для нескольких классов трафика. Отчёт должен называть байты и источник/назначение явно.

### 3.3 Strict / auto поведение

- `w16_9_gpu_sha256`: только реальная загрузка и вызов CUDA extension; отсутствие NVCC/build tools, несовместимый бинарник, загрузочная ошибка, неверный digest или неполный tensor coverage — fail closed. Никакого скрытого W16.7 fallback.
- `w16_9_auto`: может выбрать W16.7 strict только с явным `backend_selected`, `fallback_reason` и метриками; это не считается успешным W16.9.
- Публикация Target разрешена только после полного покрытия всех применимых параметров и повторной проверки Candidate против W16.5 oracle внутри Generation CAS verifier.
- Ошибка в одном chunk запрещает публикацию всего Candidate. Base остаётся активным.

### 3.4 Не смешивать integrity semantics

GPU SHA-256 chunk digests доказывают совпадение проверяемых блоков с ожидаемыми sidecar digests. Это не автоматически эквивалентно каноническому SHA-256 всего tensor как единой byte stream. Если требуется whole-tensor SHA-256 на GPU, это отдельное расширение протокола с определённым streaming SHA-256 state между chunks и известными test vectors.

## 4. План работ

### E3.0 — Source closure / reproducible build
1. Получить из проверенной пользовательской source tree точные W16.7–W16.9 источники и CUDA .cpp/.cu.
2. Проверить SHA-256 до помещения в E3 и повторно после commit/download.
3. Сделать все обязательные runtime sources tracked в Git.
4. Зафиксировать Windows build prerequisites и extension ABI.
5. Создать чистый one-click build/test runner, который не копирует скрытые зависимости из пользовательского проекта.

**Gate:** чистая ZIP-распаковка E3 branch содержит все нужные source files; source pins проходят без внешней папки проекта.

### E3.1 — CUDA extension unit contract
1. Проверить известные SHA-256 test vectors для коротких строк, границ padding 55/56/63/64/65 байт, нескольких chunks и частичного последнего chunk. Текущий kernel намеренно отвергает пустой CUDA tensor; тест фиксирует это как fail-fast contract, а не как hash empty string.
2. Проверить byte order, offsets, length, chunk-tail и non-contiguous tensor handling.
3. Сравнить GPU digests с независимым CPU `hashlib.sha256`.
4. Проверить ошибочные аргументы, нулевую длину, длину меньше chunk, точную границу chunk и несколько chunks.
5. Проверить ошибки kernel launch/synchronization и не возвращать PASS при частичном исполнении.

**Gate:** все CUDA unit tests выполняют реальный kernel; нет mock успешного GPU path.

### E3.2 — W16.9 integration
1. Скомпилировать extension на Windows с документированным toolchain и GTX 1650 (compute capability 7.5).
2. Запустить `w16_9_gpu_sha256` на реальном .rfsrf + соответствующем Target Safetensors.
3. Проверить, что `backend_selected == w16_9_gpu_sha256`, GPU verified parameter/chunk counts полные, CPU fallback count = 0.
4. Доказать нулевой Target tensor D2H; отдельно измерить digest transfer.
5. Ввести fault injection: изменённый chunk, неправильный sidecar, missing extension, build failure, corrupt target source, archive/source mutation, cancellation перед publish.
6. Во всех ошибках убедиться, что Base остаётся активным, а приватный Candidate не опубликован и очищается/учитывается cleanup retry.

**Gate:** `w16_9_gpu_sha256` strict проходит без fallback и без skipped tests на пользовательском GPU. До этого момента E3 CUDA strict считается НЕПРОВЕРЕННЫМ.

### E3.3 — Performance / memory
Сравнить W16.7, W16.8, W16.9 на одинаковых archive/model/device:
- холодная сборка extension и тёплая загрузка;
- CPU sidecar build time;
- per-tensor and per-chunk hash time;
- total build/publish time;
- digest D2H bytes и Target tensor D2H bytes;
- peak allocated/reserved VRAM, host RAM;
- chunk size sweep;
- repeated-run determinism.

Не утверждать ускорение без измерений. Для 4 GB GTX 1650 тестировать небольшие и средние модели, не требовать размещения всей production-модели в VRAM.

## 5. Acceptance checklist

E3 считается завершённым только когда всё перечисленное подтверждено:

- [ ] E2 baseline exact parent SHA сохранён; его ветка не изменена.
- [ ] все W16.6–W16.9 источники и CUDA sources tracked и pinned.
- [ ] чистая машина/папка без исходного проекта может скачать, проверить, собрать и запустить E3.
- [ ] GPU extension действительно загружен и выполняется.
- [ ] SHA-256 vectors совпадают с CPU reference.
- [ ] strict W16.9 завершает real apply и выбирается как backend.
- [ ] все target chunks покрыты и совпали.
- [ ] Target tensor D2H = 0; digest D2H отчётен отдельно.
- [ ] corruption/missing toolchain/extension faults завершаются fail-closed.
- [ ] W16.5 oracle compare и Generation CAS verifier проходят.
- [ ] Base immutable; rejected Candidate не опубликован.
- [ ] полный локальный лог: E 12/12 + E1 5/5 + E2 5/5 + E3 suite, skipped = 0.
- [ ] Windows build/toolchain и performance reports приложены.

## 6. Явно вне scope E3

- Multi-process/multi-host serving publication — отдельная ветка F.
- Изменение W15.12 in-place transition.
- Изменение формата .rfsrf без отдельной миграционной спецификации.
- Замена W16.5 correctness oracle W16.9 GPU digest.
- Изменения `main`, D, E, E1 или E2 baseline.


## 2.3 Первый подтверждённый Windows/CUDA прогон

Пользовательский запуск от 2026-12-18 20:09 на Windows 10 Pro, Python 3.11.9, PyTorch 2.5.1+cu121, CUDA Toolkit/NVCC 12.1, Visual Studio 2022 Build Tools и GTX 1650 (SM 7.5) завершился:

- E = 12/12, E1 = 5/5, E2 = 5/5;
- source integrity = 1/1;
- CUDA SHA-256 vectors = 8/8;
- strict W16.9 .rfsrf integration = 1/1;
- всего 32/32, skipped = 0;
- RFS2_W16_10_E3_CUDA_RESULT=PASS.

Это подтверждает первую реальную сборку CUDA extension, SHA-256('abc') self-test, GPU padding/chunk tests и strict integration с target D2H = 0. Это не является performance benchmark и не закрывает failure/cancellation stress или длительные/крупные workload проверки.

Локальный лог: RFS2_W16_10_E3_CUDA_VALIDATION_20261218_200935_891.log.

## 2.4 Дополнительное hardening после первого CUDA PASS

В E3 добавлены изменения, которые требуют повторного пользовательского Windows/CUDA прогона:

1. CUDA chunk arithmetic теперь рассчитывает ceil(total_bytes/chunk_bytes) без overflow-prone сложения, ограничивает chunk длиной, представимой 64-битным SHA-256 length field, использует device-reported maxGridSize[0] и grid-stride kernel loop вместо потенциального narrowing в int.
2. W16.9 sidecar cache validation требует правильный chunk count для каждого tensor, канонический packed digest offset без дыр/перекрытий, точное соответствие digest_blob_bytes, tensor_count и total_chunk_count.
3. GPU verifier повторно проверяет chunk size, digest offset и полноту ожидаемого digest slice непосредственно перед сравнением.
4. Sidecar build отклоняется, если Target Safetensors или footer RFS graph изменились во время подготовки индекса; пустые tensor bytes для GPU chunk hashing отклоняются явно.
5. Добавлен test_w16_10_e3_runtime_guards.py (6 tests) и strict integration fault injection: отсутствие CUDA extension должно fail-closed, а заведомое несовпадение GPU chunk digest должно откатить XOR и сохранить Base active.
6. Добавлен benchmark_w16_10_e3_cuda_sha256.py: sweep размеров 1/8/32 MiB и chunks 1/4/16/64 KiB по умолчанию, CUDA event timings, независимый CPU hashlib oracle, throughput и VRAM allocated/reserved peak. Diagnostic digest D2H отражается отдельно от production Target D2H. Для запуска в один клик добавлен RUN_W16_10_E3_CUDA_BENCHMARK.bat: он активирует MSVC, скачивает E3 branch ZIP в отдельную Desktop staging-папку и сохраняет JSON отчёт на Desktop.

После этих добавлений Windows runner ожидает 40 тестов: E 12 + E1 5 + E2 5 + source 1 + runtime guards 6 + CUDA vectors 8 + strict/fault integration 3. Бенчмарк отдельный и не является gate для correctness. До нового локального запуска hardening changes считаются committed/static-checked только после успешного CI; не утверждать их аппаратную проверку заранее.

## 2.5 Результат performance / VRAM benchmark — PASS

Пользовательский benchmark от 2026-12-18 на NVIDIA GeForce GTX 1650 (SM 7.5), PyTorch 2.5.1+cu121 / CUDA 12.1 завершился: **12/12 cases passed, skipped=0, failed=0**.

Измеренные GPU kernel results (CUDA events; input уже находился в GPU memory):

| Input | Chunk | GPU ms/call | Throughput |
|---:|---:|---:|---:|
| 1 MiB | 1 KiB | 0.299 | 3.51 GB/s |
| 1 MiB | 4 KiB | 0.813 | 1.29 GB/s |
| 1 MiB | 16 KiB | 3.312 | 0.32 GB/s |
| 1 MiB | 64 KiB | 8.971 | 0.12 GB/s |
| 8 MiB | 1 KiB | 1.716 | 4.89 GB/s |
| 8 MiB | 4 KiB | 2.434 | 3.45 GB/s |
| 8 MiB | 16 KiB | 3.778 | 2.22 GB/s |
| 8 MiB | 64 KiB | 14.950 | 0.56 GB/s |
| 32 MiB | 1 KiB | 4.863 | 6.90 GB/s |
| 32 MiB | 4 KiB | 3.751 | **8.95 GB/s** |
| 32 MiB | 16 KiB | 5.283 | 6.35 GB/s |
| 32 MiB | 64 KiB | 10.513 | 3.19 GB/s |

### Production default decision

Выбран **4 KiB** как единый provisional production default для W16.9 на этой GPU:

- На 32-MiB payload это самый быстрый из измеренных вариантов: 8.95 GB/s, на ~41% выше 16 KiB.
- На 8-MiB payload 4 KiB даёт 3.45 GB/s против 2.22 GB/s у прежнего 16-KiB default.
- На 1-MiB payload оптимален 1 KiB, но 4 KiB всё равно быстрее прежнего 16 KiB и хранит/передаёт в четыре раза меньше digest bytes, чем 1 KiB.
- На 32 MiB digest H2D составляет 256 KiB при 4-KiB chunks против 1 MiB при 1-KiB chunks.
- 64 KiB проиграл на всех трёх размерах.
- 4 KiB — компромисс для крупных model tensors: лучшая скорость на 32 MiB, при этом меньше digest metadata и ниже peak allocation, чем у 1 KiB в 32-MiB case.

DEFAULT_CHUNK_BYTES и CLI --hash-chunk-kib default обновлены с 16 KiB до 4 KiB. Guard test закрепляет это значение. Исторический E2 source pin manifest не изменён; новый W16.9 SHA-256 записан отдельно в E3 source pin manifest. Sidecar manifest содержит chunk size, поэтому sidecar, созданный с прежним chunk size, не должен приниматься как cache hit и будет построен заново.

### Ограничения измерения

- GPU kernel time измеряется CUDA events вокруг extension call; input tensor уже загружен в GPU.
- Expected digest H2D показан отдельно; diagnostic digest D2H относится только к benchmark и не является production Target D2H.
- Production W16.9 Target tensor D2H остаётся 0.
- CPU reference — независимый hashlib.sha256 по тем же chunks.
- Extension load/build занял около 44.97 s; это отдельный startup/build cost, а не latency одного хеширования.
- Измерение: warmup=1, repeats=3, один tensor-like buffer на case. Это достаточно для выбора кандидата default, но не является end-to-end модельным benchmark или статистическим стресс-тестом.
- Новый 4-KiB default ещё должен пройти полный Windows CUDA correctness runner 40/40. Не считать настройку аппаратно подтверждённой до этого повтора.

JSON report пользователя: RFS2_W16_10_E3_CUDA_SHA256_BENCHMARK_*.json (12 rows, все PASS).


## E3 runtime follow-up — reuse the verified graph Reader

**Development change on the E3 branch:** the W16.10-E2/E3 production bridge already owns an RFSRecursiveFamilyReader opened with verify_footer=True. W16.9 sidecar preparation previously opened another Reader for the same archive with verify_footer=False, reparsing the manifest and validating the graph DAG before the production Reader repeated that work.

The sidecar builder now accepts the caller's Reader. The E2/E3 bridge passes its existing Reader, and W16.9 requires that a shared Reader has a verified footer and references the same archive path. The footer value used to bind the sidecar is read from that Reader's already-open file handle; the path's footer is compared again before a cached sidecar is accepted or a new sidecar is persisted. The file cursor is restored after reading the footer.

This removes the duplicate Reader construction/manifest/DAG validation in the bridge path. It does not disable or weaken whole-archive footer verification, change the .rfsrf format, alter chunk-hash semantics, or claim a measured speedup before the next full run.

**Next major validation gate:** run the complete E3 Windows/CUDA integration once, including strict W16.9 sidecar cache-miss and cache-hit paths, all parameter integrity checks, Target D2H accounting, private Target publication, unchanged Base, and exact W16.5 oracle parity. Do not spend separate user runs validating individual patches.
