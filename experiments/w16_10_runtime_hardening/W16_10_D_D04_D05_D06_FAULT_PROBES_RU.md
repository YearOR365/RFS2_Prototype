# W16.10-D — D04/D05/D06 CUDA + host allocation fault probes

Статус: **HARNESS PREPARED — USER RUN REQUIRED**.

Ветка: \`rfs2/w16-10-d-fault-hardening\`.

## Подтверждённый предыдущий этап

По JSON report пользователя от 2026-12-18 04:52 UTC:
- D01 footer corruption — PASS;
- D02 leaf payload corruption после reseal footer — PASS;
- D03 leaf SHA descriptor corruption после reseal footer — PASS;
- D07 short read — PASS;
- D08 decoder worker exception + whole-model rollback — PASS.

Эта группа не повторяет D01/D02/D03/D07/D08. Она проверяет оставшиеся применимые CUDA/host allocation fault points.

## Fixture и source identity

Production \`RFSRecursiveFamilyWriter\` создаёт временный on-disk \`.rfsrf\` с двумя синтетическими uint8 tensors по 2 MiB. Production Reader открывает его с footer validation. Архив удаляется при выходе из временного каталога.

Перед тестами проверяются SHA-256 исходных модулей W16.5–W16.9 и двух test modules, включая локальный D-B01 patch. Для \`rfs2/recursive_family.py\` записывается фактический локальный SHA без выдуманного pinned значения. При любом несовпадении pinned source probe прекращает выполнение до fault tests.

## D04 — CUDA SHA backend failure

1. Загружается реальный W16.9 CUDA SHA extension.
2. Его встроенный known-answer test для SHA-256(\`abc\`) должен пройти.
3. Только после этого extension-call boundary заменяется детерминированным fault adapter, который выбрасывает exception при вызове \`sha256_chunks\` на CUDA resident tensor.
4. Перед hash fault реальный W16.8 tiled CUDA XOR должен перевести параметр в Target.
5. W16.9 fault handler должен повторно применить тот же XOR и восстановить Base.
6. Probe фиксирует SHA после обоих tiled XOR: ожидаемый Target, затем ожидаемый Base. Текущий trust token должен быть инвалидирован (fail closed), а Reader \`verify_all()\` — пройти.

**Граница доказательства:** компилированный CUDA extension действительно загружается и проходит KAT; сам отказ инъецируется на Python/extension dispatch boundary. Probe не вызывает намеренно illegal memory access или повреждение CUDA-контекста ради имитации native kernel crash.

## D05 — CUDA tile allocation OOM

Однократная инъекция \`torch.cuda.OutOfMemoryError\` производится на выделении CUDA tile через \`torch.empty(..., device=cuda)\`, после успешного выделения pinned host staging и CUDA stream.

Ожидаемое поведение W16.7:
- GPU tile не создаётся, GPU XOR dispatch отключён;
- ошибка allocation отражается в \`gpu_xor_allocation_error\`;
- обе CUDA-параметрические операции переходят на W16.6 host-staged fallback;
- обе Target SHA-256 совпадают с графом;
- production Reader \`verify_all()\` проходит.

Это детерминированная инъекция исключения allocation API, а не физическое исчерпание всей VRAM.

## D06 — host MemoryError после частичного GPU commit

Модель содержит:
- \`first\` на CUDA;
- \`second\` на CPU.

Сначала \`first\` проходит настоящий W16.7 GPU Target commit. Затем второй параметр попадает в W16.6 host path, где однократно инъецируется \`MemoryError\` при создании Delta staging array (\`np.zeros\`).

Ожидаемое поведение D-B01 model transaction wrapper:
- исходный MemoryError сохраняется;
- второй параметр классифицируется как остающийся Base;
- первый Target-параметр откатывается через W16.6 reverse path;
- rollback order: \`second → first\`;
- обе Base SHA-256 совпадают точно;
- оба Base trust token восстановлены;
- модель получает состояние \`RESTORED_BASE\`;
- Reader \`verify_all()\` проходит.

Инъекция однократная, поэтому восстановительный W16.6 путь не ломается тем же повторным fault.

## Критерии итогового статуса

Итоговый PASS разрешён только при трёх статусах:
- \`PASS_D04_CUDA_SHA_BACKEND_FAULT_ROLLBACK\`;
- \`PASS_D05_CUDA_TILE_ALLOCATION_OOM_FALLBACK\`;
- \`PASS_D06_HOST_MEMORYERROR_MODEL_ROLLBACK\`.

Если CUDA SHA backend не собирается/не загружается после KAT-предусловия, D04 получает BLOCKED, а общий результат — PARTIAL (exit code 2). Заблокированный тест нельзя записывать как PASS.

## Запуск

Выполнить \`RUN_W16_10_D_D04_D05_D06_FAULT_PROBES.bat\`.

JSON отчёт сохраняется в:
\`experiments/w16_10_runtime_hardening/reports/\`.

Набор не меняет production source, пользовательские checkpoints/archives или ветку \`main\`.

## Текущая граница

**HARNESS PREPARED / NOT EXECUTED HERE.** Требуется запуск в локальной Windows/CUDA среде пользователя. Ни один D04/D05/D06 статус заранее не считается PASS.
