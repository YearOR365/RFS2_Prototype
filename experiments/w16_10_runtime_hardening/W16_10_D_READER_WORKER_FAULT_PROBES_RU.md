# W16.10-D — D01/D02/D03/D07/D08 Reader + worker fault probes

Статус: **HARNESS PREPARED — USER RUN REQUIRED**.

## Scope

Этот набор запускается после успешного D-B-01 on-disk RFSRF/GPU integration. Он закрывает пять применимых fault points на временных тестовых архивах:

- D01 — повреждение footer;
- D02 — повреждение encoded leaf payload при пересчитанном footer;
- D03 — неверный leaf raw SHA-256 descriptor при пересчитанном footer;
- D07 — искусственный short read из файлового handle Reader;
- D08 — exception из decoder worker во время GPU Base→Target switch.

Это не вся матрица D01–D14. D04–D06 требуют отдельной проверки CUDA hash/allocation и host allocation; D09–D12/D14 зависят от отсутствующих cancellation/commit/lock/cleanup seams.

## Fixture

Штатный RFSRecursiveFamilyWriter создаёт временный on-disk .rfsrf с версиями base/target и двумя uint8 tensors по 2 MiB. Base — детерминированные псевдослучайные bytes; Delta — periodic compressible pattern. Writer обязан выдать не менее четырёх Target XOR leaves и ноль FULL leaves.

Все повреждения D01–D03 выполняются только над отдельными копиями этого временного архива. Исходный fixture после каждого теста сверяется по file SHA-256. Ни пользовательские checkpoints/archives, ни production source не меняются.

## D01 — footer corruption

Копия архива получает один изменённый footer byte без пересчёта digest. Production Reader с verify_footer=True обязан отклонить файл на open; источник остаётся неизменным.

## D02 — payload corruption

В копии изменяется байт внутри encoded Delta leaf, затем footer пересчитывается. Production Reader должен открыть footer/manifest, но leaf decoder обязан отклонить повреждённые данные по decode/raw SHA/CRC validation.

## D03 — descriptor corruption

В копии меняется один символ leaf raw_sha256, не меняя длину JSON manifest; footer пересчитывается. Reader должен принять структуру manifest, но leaf decode должен отвергнуть несовпадающий raw SHA descriptor.

## D07 — short read

Production Reader открывает исходный временный файл и проходит footer validation. Затем файловый handle заменяется узким proxy, который однократно возвращает на байт меньше запрошенного размера. _decode_leaf должен поднять ошибку truncated payload; после abort Reader должен быть закрыт.

## D08 — decoder-worker fault during GPU switch

На реальном CUDA устройстве модель из двух параметров начинает Base→Target через patched W16.7. Первый параметр должен успешно пройти tiled CUDA XOR. Decoder worker второго параметра получает injected exception на Delta leaf до изменения его resident bytes.

Транзакционный wrapper должен:
- классифицировать второй параметр как уже Base;
- откатить первый Target-параметр через настоящий W16.6 reverse path;
- подтвердить оба Base SHA-256;
- восстановить оба Base trust tokens;
- выставить RESTORED_BASE и пометить исходное exception;
- дождаться завершения worker tasks (active worker counter = 0).

После fault production Reader.verify_all() повторно проверяет обе версии исходного временного архива.

## Source identity

Проба требует точных pinned SHA для W16.5–W16.9 и обоих test modules, включая локально patched W16.7. Standalone recursive_family.py не является отдельным tracked source в доступном Git tree/source snapshot; поэтому его локальный SHA-256 записывается в отчёт как observed identity без придуманного pinned значения. Runtime API проверяется фактическим импортом и поведением Writer/Reader.

## Критерии PASS

- D01: corrupted footer отклонён при Reader open.
- D02: footer после mutation пересчитан и accepted; повреждённый payload leaf отклонён при decode.
- D03: footer после manifest mutation пересчитан; manifest открывается; неверный leaf SHA descriptor отклонён при decode.
- D07: short-read fault наблюдался, decode aborted, Reader closed.
- D08: injected worker exception propagated; до fault успел закоммититься только первый GPU tensor; rollback order — second → first; оба Base SHA exact; два trust tokens restored; workers drained; model RESTORED_BASE.
- Исходный временный archive SHA не изменился; пользовательские файлы не затронуты.

## Запуск

Выполнить RUN_W16_10_D_READER_WORKER_FAULT_PROBES.bat из этой папки. JSON report будет сохранён в experiments/w16_10_runtime_hardening/reports/.

Подготовленные файлы:
- w16_10_d_reader_worker_faults_probe.py
- RUN_W16_10_D_READER_WORKER_FAULT_PROBES.bat
