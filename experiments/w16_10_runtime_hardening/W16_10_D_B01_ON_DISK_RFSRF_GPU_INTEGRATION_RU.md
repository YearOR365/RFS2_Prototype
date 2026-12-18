# W16.10-D-B01 — on-disk RFSRF GPU integration

Статус: **HARNESS PREPARED — USER RUN REQUIRED**.

## Цель

Перевести доказательство D-B-01 с synthetic in-memory Reader/graph на настоящий on-disk архив, созданный и прочитанный штатными классами RFS2:

RFSRecursiveFamilyWriter → .rfsrf → RFSRecursiveFamilyReader → W16.5 leaf decoder → W16.7 tiled CUDA XOR → injected fault → W16.6 reverse recovery.

Это не benchmark и не изменение production Runtime.

## Что создаёт тест

В отдельном временном каталоге формируется небольшой двухверсионный .rfsrf:

- версии base и target;
- параметры first и second;
- два массива по 2 MiB (uint8) на каждую сторону;
- Base payload — детерминированные псевдослучайные данные;
- Delta payload — периодический, сильно сжимаемый шаблон;
- Target = Base XOR Delta;
- leaf size 1 MiB, чтобы получить рекурсивный SPLIT и по два XOR leaf на параметр.

Probe проверяет, что штатный Writer действительно выбрал минимум четыре XOR leaf и не заменил тестовый переход FULL-leaf представлением. В противном случае тест прекращается, а не выдаёт ложный PASS.

## Что выполняется

1. Создание архива: штатный RFSRecursiveFamilyWriter.add_tensor_pair() и finalize(). Сохраняются archive SHA-256, размер и build stats.
2. Открытие: штатный RFSRecursiveFamilyReader(verify_footer=True) читает реальный файл, валидирует footer, JSON manifest, version graph и node DAG.
3. Target apply: W16.7 получает реальный Reader. Кэш отключён, чтобы Delta leaves декодировались с диска; проверяется ненулевой объём прочитанных encoded payload bytes. Оба CUDA-параметра должны пройти tiled XOR без CPU fallback.
4. Fault rollback: после успешного GPU Target commit второго параметра вводится исключение. Транзакционный wrapper должен восстановить оба параметра через W16.6 reverse host-staged path.
5. Archive verification: штатный reader.verify_all() проверяет payload и tensor SHA-256 обеих версий.
6. Архив находится в TemporaryDirectory и удаляется после завершения теста. Пользовательские архивы и checkpoints не открываются и не меняются.

## Критерии PASS

- Точные pinned SHA для W16.5–W16.9, W16.7 tests и D-B-01 tests.
- Writer создал две версии и не менее 4 Target XOR leaves; Target FULL leaves в fixture отсутствуют.
- Reader открыл on-disk .rfsrf, _footer_verified == True, manifest/graph принят.
- W16.7 сообщает 2 GPU XOR tensors, не менее 4 CUDA tiles, CPU fallback 0.
- Фактическое чтение encoded Delta payload с диска подтверждено ненулевыми byte/decode counters.
- Target SHA-256 обоих GPU-параметров совпал с expected; Target tokens валидны.
- Injected fault после второго Target commit реально сработал.
- W16.6 восстановил параметры в порядке second → first.
- Оба Base SHA-256 совпали; оба Base trust tokens восстановлены; состояние RESTORED_BASE.
- reader.verify_all() подтвердил обе версии и integrity архива.

## Ограничения

- Tensor payloads синтетические, но контейнер, Writer, Reader, footer, manifest, offsets, leaf decoder, CUDA XOR и reverse recovery — реальные.
- W16.9 custom CUDA chunk-hash overlay отдельно не запускается: Target SHA проверяется W16.7 strict readback path.
- Concurrent inference visibility, concurrent updater requests, cancellation и serving-level atomic publication не проверяются.
- Это не закрывает всю D01–D14 matrix и не означает full W16.10-D acceptance.

## Запуск

Выполнить RUN_W16_10_D_B01_ON_DISK_RFSRF_GPU_INTEGRATION.bat из этой папки. Используется W16 Python environment. JSON report сохраняется в experiments/w16_10_runtime_hardening/reports/.

Подготовленные файлы:
- w16_10_db01_on_disk_rfsrf_gpu_probe.py
- RUN_W16_10_D_B01_ON_DISK_RFSRF_GPU_INTEGRATION.bat

## Пользовательский результат — PASS

Отчёт UTC 2026-12-18T04:42:15.626671+00:00: `PASS_ON_DISK_RFSRF_GPU_TRANSACTION_INTEGRATION`, exit code 0.

- Real temporary `.rfsrf`: SHA-256 `488ae92eeb50c9a50b84b05cf8b0c4cac4dfb467d9a0b4b804b41fce0d95b150`, 4,238,171 bytes.
- Production Writer: 2 tensors, 4 Target XOR leaves, 0 Target FULL leaves.
- Production Reader: footer + manifest verified; 2 versions, 16 graph nodes; cache limit 0.
- Disk Delta decode: 39,065 encoded bytes, 4 leaves before verify_all.
- GPU Target apply: 2 tensors, 4 kernels, 4 MiB XOR, 1 MiB tile, CPU fallback 0; both Target hashes match.
- Fault rollback: fault after second Target commit; W16.6 order second → first; both Base SHA exact; 2 Base tokens restored; state RESTORED_BASE.
- `reader.verify_all()`: PASS for Base and Target, 2 tensors / 4 MiB logical bytes per version; footer verified; total 20 leaf decodes; cache hits 0.

Scope: actual temporary archive/Writer/Reader/footer/manifest/payload read/decode and actual CUDA apply/rollback. Tensor payloads are synthetic. No user archive/checkpoint or production source modified. W16.9 chunk-hash overlay and concurrent inference visibility were not tested.
## Пользовательский результат — PASS

Отчёт UTC 2026-12-18T04:42:15.626671+00:00: `PASS_ON_DISK_RFSRF_GPU_TRANSACTION_INTEGRATION`, exit code 0.

- Real temporary `.rfsrf`: SHA-256 `488ae92eeb50c9a50b84b05cf8b0c4cac4dfb467d9a0b4b804b41fce0d95b150`, 4,238,171 bytes.
- Production Writer: 2 tensors, 4 Target XOR leaves, 0 Target FULL leaves.
- Production Reader: footer + manifest verified; 2 versions, 16 graph nodes; cache limit 0.
- Disk Delta decode: 39,065 encoded bytes, 4 leaves before verify_all.
- GPU Target apply: 2 tensors, 4 kernels, 4 MiB XOR, 1 MiB tile, CPU fallback 0; both Target hashes match.
- Fault rollback: fault after second Target commit; W16.6 order second → first; both Base SHA exact; 2 Base tokens restored; state RESTORED_BASE.
- `reader.verify_all()`: PASS for Base and Target, 2 tensors / 4 MiB logical bytes per version; footer verified; total 20 leaf decodes; cache hits 0.

Scope: actual temporary archive/Writer/Reader/footer/manifest/payload read/decode and actual CUDA apply/rollback. Tensor payloads are synthetic. No user archive/checkpoint or production source modified. W16.9 chunk-hash overlay and concurrent inference visibility were not tested.