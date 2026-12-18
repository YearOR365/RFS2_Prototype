# W16.10-D — D04/D05/D06 CUDA + host allocation fault probes

Статус: **D05/D06 USER RUN PASS — D04 BLOCKED / MSVC RETRY PREPARED**.

Ветка: `rfs2/w16-10-d-fault-hardening`.

## Подтверждённый предыдущий этап

По JSON report пользователя от 2026-12-18 04:52 UTC:
- D01 footer corruption — PASS;
- D02 leaf payload corruption после reseal footer — PASS;
- D03 leaf SHA descriptor corruption после reseal footer — PASS;
- D07 short read — PASS;
- D08 decoder worker exception + whole-model rollback — PASS.

Эта группа не повторяет D01/D02/D03/D07/D08. Она проверяет оставшиеся применимые CUDA/host allocation fault points.

## Fixture и source identity

Production `RFSRecursiveFamilyWriter` создаёт временный on-disk `.rfsrf` с двумя синтетическими uint8 tensors по 2 MiB. Production Reader открывает его с footer validation. Архив удаляется при выходе из временного каталога.

Перед тестами проверяются SHA-256 исходных модулей W16.5–W16.9 и двух test modules, включая локальный D-B01 patch. Для `rfs2/recursive_family.py` записывается фактический локальный SHA без выдуманного pinned значения. При любом несовпадении pinned source probe прекращает выполнение до fault tests.

## D04 — CUDA SHA backend failure

1. Загружается реальный W16.9 CUDA SHA extension.
2. Его встроенный known-answer test для SHA-256(`abc`) должен пройти.
3. Только после этого extension-call boundary заменяется детерминированным fault adapter, который выбрасывает exception при вызове `sha256_chunks` на CUDA resident tensor.
4. Перед hash fault реальный W16.8 tiled CUDA XOR должен перевести параметр в Target.
5. W16.9 fault handler должен повторно применить тот же XOR и восстановить Base.
6. Probe фиксирует SHA после обоих tiled XOR: ожидаемый Target, затем ожидаемый Base. Текущий trust token должен быть инвалидирован (fail closed), а Reader `verify_all()` — пройти.

**Граница доказательства:** компилированный CUDA extension действительно загружается и проходит KAT; сам отказ инъецируется на Python/extension dispatch boundary. Probe не вызывает намеренно illegal memory access или повреждение CUDA-контекста ради имитации native kernel crash.

## D05 — CUDA tile allocation OOM

Однократная инъекция `torch.cuda.OutOfMemoryError` производится на выделении CUDA tile через `torch.empty(..., device=cuda)`, после успешного выделения pinned host staging и CUDA stream.

Ожидаемое поведение W16.7:
- GPU tile не создаётся, GPU XOR dispatch отключён;
- ошибка allocation отражается в `gpu_xor_allocation_error`;
- обе CUDA-параметрические операции переходят на W16.6 host-staged fallback;
- обе Target SHA-256 совпадают с графом;
- production Reader `verify_all()` проходит.

Это детерминированная инъекция исключения allocation API, а не физическое исчерпание всей VRAM.

## D06 — host MemoryError после частичного GPU commit

Модель содержит:
- `first` на CUDA;
- `second` на CPU.

Сначала `first` проходит настоящий W16.7 GPU Target commit. Затем второй параметр попадает в W16.6 host path, где однократно инъецируется `MemoryError` при создании Delta staging array (`np.zeros`).

Ожидаемое поведение D-B01 model transaction wrapper:
- исходный MemoryError сохраняется;
- второй параметр классифицируется как остающийся Base;
- первый Target-параметр откатывается через W16.6 reverse path;
- rollback order: `second → first`;
- обе Base SHA-256 совпадают точно;
- оба Base trust token восстановлены;
- модель получает состояние `RESTORED_BASE`;
- Reader `verify_all()` проходит.

Инъекция однократная, поэтому восстановительный W16.6 путь не ломается тем же повторным fault.

## Критерии итогового статуса

Итоговый PASS разрешён только при трёх статусах:
- `PASS_D04_CUDA_SHA_BACKEND_FAULT_ROLLBACK`;
- `PASS_D05_CUDA_TILE_ALLOCATION_OOM_FALLBACK`;
- `PASS_D06_HOST_MEMORYERROR_MODEL_ROLLBACK`.

Если CUDA SHA backend не собирается/не загружается после KAT-предусловия, D04 получает BLOCKED, а общий результат — PARTIAL (exit code 2). Заблокированный тест нельзя записывать как PASS.

## Запуск

Выполнить `RUN_W16_10_D_D04_D05_D06_FAULT_PROBES.bat`.

JSON отчёт сохраняется в:
`experiments/w16_10_runtime_hardening/reports/`.

Набор не меняет production source, пользовательские checkpoints/archives или ветку `main`.

## Текущая граница

**HARNESS PREPARED / NOT EXECUTED HERE.** Требуется запуск в локальной Windows/CUDA среде пользователя. Ни один D04/D05/D06 статус заранее не считается PASS.

## User run result — 2026-12-18 06:02 UTC

JSON report timestamp: 2026-12-18T06:02:32.821765+00:00. Environment: Python 3.11.9, NumPy 1.26.4, PyTorch 2.5.1+cu121, CUDA 12.1, NVIDIA GeForce GTX 1650, SM75.

| Probe | User-reported result | Evidence |
|---|---|---|
| D04 CUDA SHA failure | **BLOCKED** | CUDA SHA extension did not build because `C++ host compiler was not found in PATH`. Native extension KAT and runtime fault were not reached. This is an environment/toolchain-discovery blocker, not a rollback failure. |
| D05 CUDA allocation OOM | **PASS** | One-shot CUDA tile `torch.empty` OOM was recorded; GPU XOR disabled; 0 GPU XOR tensors; 2 W16.6 CPU fallbacks; both Target SHA exact; Reader `verify_all()` passed. |
| D06 host MemoryError | **PASS** | First tensor committed on GPU; injected host `MemoryError` at `np.zeros(2097152)` for second tensor; rollback order `second → first`; both Base SHA exact; 2 trust tokens restored; model `RESTORED_BASE`; Reader `verify_all()` passed. |

The overall result remains `PARTIAL_D04_D05_D06` (exit code 2) because D04 is blocked and must not be counted as PASS.

### D04 retry — activate MSVC x64 environment

The prior project environment inventory records Visual Studio Build Tools 2022 17.14.47. The report says `cl.exe` was not visible in the Python process PATH. A dedicated launcher now locates the Visual Studio instance with the VC x86/x64 component, calls `Common7\Tools\VsDevCmd.bat -arch=x64 -host_arch=x64`, verifies `where cl.exe`, and reruns the same pinned D04–D06 probe.

Run: `RUN_W16_10_D04_RETRY_WITH_MSVC_ENV.bat`

The retry re-executes D05 and D06 as regression checks. It does not alter production source, user checkpoints/archives, or `main`. If the Visual Studio VC component is not installed, the launcher reports that explicitly instead of bypassing source checks.

Status: **D05/D06 USER RUN PASS; D04 BLOCKED / MSVC-ENV RETRY PREPARED; NOT YET RUN.**


## User retry result — 2026-12-18 07:23 UTC (D04-D06)

JSON report timestamp: `2026-12-18T07:23:00.793263+00:00`. All pinned W16.5–W16.9/test source identities matched. Environment: Python 3.11.9, NumPy 1.26.4, PyTorch 2.5.1+cu121, CUDA build 12.1, NVIDIA GeForce GTX 1650, SM75. Production source and user archives/checkpoints were not modified; archive was temporary only.

| Probe | User-reported result | Evidence and boundary |
|---|---|---|
| D04 CUDA SHA failure | **PASS** | Compiled CUDA SHA extension loaded and passed its KAT. A single injected exception occurred after self-test, at the `sha256_chunks` dispatch boundary. Tiled XOR reached expected Target hash, then recovery restored exact Base hash. `final_base_exact=true`; trust token was invalidated fail-closed (`no_trusted_source_hash`); Reader `verify_all()` passed. This tests dispatch-boundary failure after a real native extension self-test; it does not simulate an illegal native kernel access/context crash. |
| D05 CUDA allocation OOM | **PASS** | Deterministic `torch.empty` CUDA allocation failure disabled GPU XOR and routed both tensors through W16.6. Both Target SHA-256 values matched; Reader `verify_all()` passed. This is not physical exhaustion of all VRAM. |
| D06 host MemoryError | **PASS** | First tensor had a real CUDA Target commit before injected host `MemoryError` at W16.6 Delta `np.zeros(2097152)` staging for the second. Rollback order `second → first`; both Base SHA-256 exact; two trust tokens restored; model `RESTORED_BASE`; Reader `verify_all()` passed. |

Overall: **`PASS_D04_D05_D06` / exit code 0.** The earlier MSVC PATH and C1189 preprocessor build blockers are resolved for this run; the report proves the CUDA extension was built, loaded, and KAT-tested. D04 specifically verifies fail-closed trust invalidation after the injected SHA dispatch failure.

### W16.10-D status after this wave

D01/D02/D03/D07/D08 and D04/D05/D06 have user-run PASS evidence. D09–D12 and D14 remain NOT TESTED / NOT APPLICABLE until the missing cancellation, commit-boundary, concurrency, cleanup, and idempotence APIs/seams are implemented and separately tested. D13 and D-B-01 retain their previously documented evidence and scope limits. This does not constitute full W16.10-D acceptance.
