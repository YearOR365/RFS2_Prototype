# W16.10-D — Source Audit (RU)

**Статус:** D-A AUDIT COMPLETE / D-B CPU GAPS REPRODUCED / CRITICAL GAPS FOUND  
**Ветка:** `rfs2/w16-10-d-fault-hardening`  
**Область:** аудит пути W16.5 → W16.7 → W16.8 → W16.9, Reader и существующих fault-oriented тестов. Это не production certification и не доказательство атомарности.

## 1. Источник и границы аудита

Основной читаемый источник кода: `W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt` из `main`, blob SHA-256:

`bad1cbd2052562e02d348735852afa4f066f35234bfb9dd92198030f2f47ae8b`

В snapshot находятся 56 исходных файлов, включая все основные модули W16.2–W16.9 и тесты. Каталог RAR `RFS2_Prototype.rar` на `main` отдельно прочитан: 248 записей, включая `rfs2/recursive_family.py`, `w16_2_recursive_runtime.py`, `w16_7_gpu_delta_runtime.py`, `w16_8_gpu_resident_runtime.py`, `w16_9_gpu_integrity_runtime.py`, W16.10 overlays и тесты.

**Ограничение:** исходные листинги ниже сверены по текстовому snapshot от 2026-12-17 18:35:02; бинарные payload-блоки RAR не были декодированы побайтно и идентичность каждого файла snapshot ↔ RAR не подтверждена. Перед привязкой fault hooks к точным строкам требуется контрольная сверка с исходниками из RAR/актуального рабочего дерева. Архив пользователя не изменялся.

## 2. Критическое уточнение модели Runtime

В проверенном коде нет общего объекта Runtime с публичными `active_version`, модельным snapshot pointer, transaction ID или единой точкой публикации Target. `w16_5_adaptive_delta_runtime.run()` создаёт локальный `model`, загружает Base, применяет Target и запускает сравнение. Это синхронный диагностический runner, а не полноценный multi-reader serving runtime.

Поэтому формулировка «Base остаётся active для всех читателей до atomic commit» пока не соответствует существующему API: такого active-state API в проверенных файлах нет. Корректные текущие утверждения:

- модель живёт внутри вызова runner; при исключении до возврата Target-модель наружу не публикуется как результат;
- параметры внутри локальной модели могут быть частично переведены на Target до исключения;
- общий rollback уже успешно обработанных параметров не выполняется;
- повторное использование такой локальной модели после исключения не доказано безопасным.

Требование единого active snapshot остаётся архитектурной целью будущего Runtime API, но его нельзя объявлять проверенным тестами текущего runner.

## 3. Фактическая схема изменения параметров

### 3.1 W16.5 — host-staged per-tensor commit

Файл: `rfs2/w16_5_adaptive_delta_runtime.py`.

Функция `_apply_recursive_delta_to_parameter` сначала копирует один параметр в host buffer, проверяет Base SHA-256, декодирует XOR/FULL/REF листья, собирает Target, проверяет Target SHA-256 и затем делает один `parameter.copy_`. Это корректная транзакционная граница **одного тензора**.

Функция `_apply_recursive_version_to_model` последовательно обходит `model.named_parameters()` и вызывает этот helper для каждого параметра. Она не сохраняет snapshot всех предыдущих параметров и не имеет внешнего rollback при исключении на следующем тензоре. Поле отчёта называется `transactional_per_tensor_commit`, а не whole-model transaction.

### 3.2 W16.7 — адаптивный путь с in-place GPU XOR

Файл: `rfs2/w16_7_gpu_delta_runtime.py`.

`_adaptive_apply_version_to_model` также последовательно обходит параметры. Для CUDA-параметра с чистым XOR и доверенным Base вызывается GPU helper; остальные случаи идут через W16.6 host fallback.

GPU helper изменяет resident parameter in-place. Пер-тензорная транзакция восстанавливает текущий параметр при ошибке во время XOR/проверки, но внешний цикл не возвращает параметры, обработанные раньше. Следовательно, исключение на N-м параметре может оставить первые N−1 параметров на Target, а остальные — на Base.

### 3.3 W16.8 — bounded XOR ring и rollback текущего тензора

Файл: `rfs2/w16_8_gpu_resident_runtime.py`.

`_apply_tiled_xor_ring` обновляет resident bytes через tiled in-place XOR. При ошибке helper синхронизирует поток и повторным XOR восстанавливает уже применённый prefix текущего тензора. Если rollback завершается ошибкой, вызывающий код удаляет trust token этого тензора и поднимает исключение.

После успешного XOR `_apply_gpu_delta_provenance` сразу записывает Target trust token в `_TRUSTED_RESIDENT[tensor_name]`. Это per-tensor completion, не общий commit всей модели. Более ранние параметры не откатываются при отказе последующего параметра.

### 3.4 W16.9 — chunk SHA и дополнительная fault boundary

Файл: `rfs2/w16_9_gpu_integrity_runtime.py`.

Обёртка `tiled_with_hash` вызывает XOR ring, проверяет SHA-256 каждого выходного chunk и при исключении/несовпадении повторно применяет XOR для rollback текущего тензора.

Отдельно обнаружена узкая граница в `apply_with_tensor_context`: сначала вызывается W16.8 `old_apply`, который после успешного результата уже записывает Target trust token; только затем wrapper проверяет наличие успешной записи в `_HASH_METRICS`. Если fault внедрён между возвратом `old_apply` и успешным завершением этой проверки, wrapper поднимает исключение, но сам не откатывает текущий тензор и не удаляет его Target trust token. Это обязательная точка D13 для проверки и последующего исправления.

## 4. Global state и конкурентные вызовы

В проверенном коде есть изменяемое module-global состояние:

- W16.7: `_TRUSTED_RESIDENT`, `_SCHEDULER`, `_RUNTIME_CONFIG`;
- W16.8: временная подмена `w167._apply_gpu_delta_to_parameter`;
- W16.9: `_ACTIVE_TENSOR_NAME`, `_SIDECAR`, `_HASH_METRICS`, `_EXTENSION`, а также временная подмена функций W16.8.

W16.7/W16.8/W16.9 восстанавливают подменённые функции в `finally`, но в проверенном пути нет runtime-wide lock, сериализующего полный вызов. Параллельные вызовы runner могут пересекаться при reset trust map, установке/снятии monkeypatch и изменении active tensor context. D11 — реальный риск для параллельных вызовов; до появления lock/CAS или явного запрета параллельных запросов этот режим должен считаться неподдерживаемым.

У `RFSRecursiveFamilyReader` тоже нет lock вокруг `_file.seek/read`, OrderedDict LRU и статистики. Важно не преувеличивать: стандартный `_decode_group_kind` читает encoded bytes в вызывающем потоке последовательно, а ThreadPoolExecutor получает уже прочитанные immutable bytes только для decode. Поэтому обычные decoder workers внутри одного switch сами по себе не создают параллельный seek. Риск возникает при одновременном использовании одного Reader из нескольких независимых потоков/запросов или смешивании разных reader consumers.

## 5. Reader integrity и точная подготовка corruption tests

Файл: `rfs2/recursive_family.py`.

Конструктор Reader при `verify_footer=True` проверяет footer SHA-256 **до** чтения/валидации JSON manifest. Затем проверяет размер payload, descriptors, version graph, tensor roots и node DAG. При ошибках на этих этапах reader закрывает file handle. `close()` также закрывает открытый handle.

Leaf decode проверяет размер, raw SHA-256 и CRC32. Однако простой byte-flip внутри payload при неизменном footer будет остановлен раньше — общей footer-проверкой. Чтобы D02 действительно дошёл до проверки leaf SHA/CRC, тестовая копия должна получить изменённый payload и заново рассчитанный корректный footer, не меняя leaf descriptor. Для D03 нужно изменить descriptor/manifest в копии и также пересчитать footer, иначе тест проверит только D01.

Работать только с временными копиями. Оригинальный `.rfsrf` остаётся read-only.

## 6. Worker и cleanup

- W16.5 helper завершает собственный ThreadPoolExecutor в `finally` через `shutdown(wait=True, cancel_futures=True)`.
- W16.7 shared executor находится в context manager; при исключении контекст ждёт завершения запущенных задач. Это не даёт основания заявлять про утечку worker threads, но отмена всей очереди не оформлена как отдельный transaction cancellation API.
- В W16.5 outer cleanup переносит CUDA layers/buffers обратно на CPU внутри широкого `try/except: pass`. Ошибка cleanup не попадает в отдельный warning/state отчёта; если ранний шаг cleanup падает, последующие `synchronize/empty_cache` в этом блоке могут быть пропущены. Reader закрывается внешним `finally`.
- В проверенном Runtime нет явного `cancel_event`, транзакционного shutdown или commit lock. Поэтому D09/D10 пока могут тестировать только инъецированное исключение в выбранной фазе, но не полноценную семантику user cancellation.

## 7. Существующее покрытие тестами

| Область | Что уже проверяется | Чего не доказывает |
|---|---|---|
| W16.7 XOR | точный hash; ручной повтор XOR | rollback нескольких уже обработанных параметров |
| W16.8 ring | size mismatch; rollback prefix текущего тензора при CPU error | rollback всей модели |
| W16.9 integrity | sidecar footer/hash; совпадение/несовпадение chunk hashes | исключение между W16.8 success и post-apply metrics check |
| Recursive Family | footer и leaf integrity на копиях/без footer scan | безопасный параллельный доступ к одному Reader |
| W16.2 runner | graph load, version load и output parity | отказ посреди per-tensor switch |

В этих тестах нет детерминированного покрытия OOM во всех фазах, worker exception внутри multi-tensor switch, cancellation boundary, concurrent runner invocation или duplicate whole-model commit.

## 8. Матрица D01–D14 после аудита

| ID | Текущая применимость | Приоритет/реальная цель |
|---|---|---|
| D01 footer corruption | Применимо сейчас | Убедиться, что Reader отвергает копию до decode; Base исходного процесса не затронута |
| D02 leaf corruption | Применимо сейчас | Пересчитать footer на изменённой копии, чтобы проверять leaf SHA/CRC, а не только footer |
| D03 manifest descriptor | Применимо сейчас | Изменить descriptor и пересчитать footer, чтобы дойти до manifest/node/leaf validation |
| D04 CUDA SHA failure | Применимо при GPU backend | Проверить rollback текущего тензора и очистку его trust token |
| D05 CUDA OOM | Применимо с разбивкой по фазам | Различить разрешённый fallback при начальном allocation и ошибку во время XOR/hash |
| D06 host MemoryError | Применимо | Инъекция до commit параметра; уже committed предыдущие параметры должны быть учтены |
| D07 short read/OSError | Применимо | Ожидаемый abort и закрытие Reader после завершения вызова |
| D08 worker exception | Применимо | Сохранить первичное исключение, дождаться worker shutdown; отдельно проверить partial-model state |
| D09 cancellation pre-commit | API отсутствует | Пока только фазовый abort fault, не user-cancellation acceptance |
| D10 commit boundary | Общего commit boundary нет | NOT APPLICABLE до появления transaction seam; сначала определить семантику модели |
| D11 concurrent switches | Небезопасный режим по global state | Детерминированно выявить гонки patch/global context; затем ввести lock или явно reject concurrent calls |
| D12 cleanup after commit | Отдельного model commit нет | Текущий swallowed cleanup error должен стать наблюдаемым; post-commit semantics отложить до transaction API |
| D13 after XOR before integrity | Критическая проверка | Инъекция после W16.8 apply success, до завершения W16.9 wrapper; сейчас возможны Target bytes + Target token при exception |
| D14 duplicate commit | Общего commit counter/API нет | NOT APPLICABLE до введения transaction seam; на per-tensor уровне проверить повторное применение и token consistency |

## 9. Решение для W16.10-D

**D-A выполнен на доступном текстовом source baseline; найдены блокирующие gaps. D-B нельзя выдавать за проверку atomic whole-model transaction, потому что такого commit seam в текущем runner нет.**

Рекомендуемый порядок:

1. Создать opt-in diagnostic harness, который сначала детерминированно воспроизводит multi-tensor partial update на synthetic model и W16.7 orchestration без запуска большой модели.
2. Добавить отдельный D13 тест на post-apply/pre-metrics fault, чтобы зафиксировать судьбу параметра и trust token.
3. Добавить Reader concurrency reproducer для двух независимых consumers одного экземпляра Reader с barrier-controlled I/O; не смешивать его с обычным decode-worker path.
4. Выполнить D01–D08 в изолированных копиях/synthetic fixtures; CUDA fault cases — отдельными subprocess на пользовательской GTX 1650.
5. Только после доказательства текущих failure modes проектировать minimal transaction seam или явно ограничить Runtime одним serialized request и discard-on-failure. D09–D10 и D12–D14 помечать NOT TESTED/NOT APPLICABLE, пока соответствующий API не существует.

**Статус W16.10-D остаётся DESIGN / IMPLEMENTATION REQUIRED.** Этот аудит не меняет runtime source, глобальные defaults, формат `.rfsrf`, ветку `main` и не означает, что fault matrix была выполнена.


## 10. D-B CPU characterization harness added

Добавлены opt-in файлы:

- `experiments/w16_10_runtime_hardening/w16_10_d_cpu_probes.py`
- `experiments/w16_10_runtime_hardening/RUN_W16_10_D_CPU_PROBES.bat`

Harness содержит две CPU-only synthetic probes:
1. Вызов реального W16.7 orchestration loop с двумя параметрами и контролируемой ошибкой во втором per-tensor apply. W16.6 helper подменён stub-границей, чтобы тест не требовал архива и больших tensor payloads.
2. Вызов реального W16.9 wrapper seam с контролируемой ошибкой при metrics lookup после имитации успешного нижнего W16.8 apply и установки Target trust token.

Отчёт сохраняет SHA-256 четырёх используемых исходных модулей, параметры synthetic model, fault/exception и фактическое состояние после ошибки. Статус результата `REPRODUCED_KNOWN_GAPS_NOT_PASS` означает воспроизведение двух известных пробелов, **не** успешное прохождение D-matrix.

BAT использует W16 Python 3.11 venv и локальный `RFS2_SOURCE_ROOT`; пути соответствуют текущей рабочей машине и могут быть исправлены в BAT при иной структуре каталогов. Запуск не читает/изменяет `.rfsrf`, не создаёт CUDA allocations и не меняет runtime source.

**Фактический запуск пока не выполнен.** Код добавлен в GitHub ветку; до пользовательского локального запуска D-B остаётся IMPLEMENTED / NOT EXECUTED. Синтаксис и runtime-совместимость на пользовательском Python 3.11 ещё не подтверждены исполнением.


## 11. D-B CPU characterization — пользовательский запуск

На Windows-машине пользователя harness был скачан с commit-pinned URL и прошёл проверку SHA-256. Фактическая среда: Python 3.11.9, PyTorch 2.5.1+cu121. Итоговый JSON сообщил `REPRODUCED_KNOWN_GAPS_NOT_PASS`, exit code 0, `fault_matrix_pass=false`.

**D-B-01:** реальный W16.7 orchestration loop вызвал обработчики `first` и `second`. Контролируемая ошибка во втором обработчике оставила первый параметр равным `[11.0, 12.0]`, второй — Base `[3.0, 4.0]`. Это подтверждает отсутствие whole-model rollback между per-tensor commits.

**D-B-02 / D13:** после инъекции сбоя на post-apply metrics lookup байты тестового параметра остались Target `[42, 42, 42, 42, 42, 42, 42, 42]`, а Target trust token остался зарегистрирован. W16.9 wrapper seam был реальным; нижний успешный W16.8 apply и установка token были смоделированы stub-функцией, поэтому результат является детерминированной boundary characterization, а не GPU integration proof.

Обе пробы CPU-only. Поле `cuda_available=true` означает только доступность CUDA в Python environment и не доказывает, что probes исполнялись на GPU. Пользовательский архив не открывался/не изменялся; Runtime source не изменялся.

**Обновлённая оценка:** D-A завершён для доступного source baseline; D-B CPU characterization выполнена, две известных gap boundaries воспроизведены. Полная D01–D14 fault matrix не запускалась и не прошла acceptance. D-C/D-D остаются открытыми; не объявлять model-level atomicity, cancellation, concurrency safety, cleanup semantics или duplicate-commit safety доказанными.

## 12. D-C source identity gate

The D-B report recorded exact local module SHA-256 values:
- W16.7: `c9a2ff06045490a58ae1b01769f9cc05920153d0c2c275e21df6c0f97da086ea`
- W16.8: `1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea`
- W16.9: `4e5d065c1f4f6df22fdcda591cad326b67ac9aabd375a917373fe00d90738e39`

These local source identities do not match the files in the archived text snapshot, including after LF/CRLF normalization. The runtime source paths are not separately tracked in the currently inspected GitHub trees. Consequently, the snapshot-level implementation detail is insufficient for a safe production patch against the user's actual working tree.

No D13 runtime patch has been applied. The next safe step is to review an explicit bundle of the exact local W16.7/W16.8/W16.9 modules and related tests. Do not patch by line number or blindly replace the function using the historical snapshot.
## 13. Exact local bundle reviewed and D13 patch prepared

The user-provided `w16_10_d13_source_bundle.zip` was fetched from the repository and parsed. Its `source_manifest.json` confirms the exact local W16.7, W16.8, W16.9 and W16.9 test SHA-256 values recorded by the previous CPU probe report. The D13 source identity mismatch against the historical B snapshot is therefore resolved for the current local source tree.

A guarded patcher and Windows runner were added to this branch:
- `experiments/w16_10_runtime_hardening/w16_10_d13_apply_patch.py`
- `experiments/w16_10_runtime_hardening/RUN_W16_10_D13_PATCH_AND_TEST.bat`

The proposed W16.9 wrapper retains the exact arguments for a successfully applied and chunk-hash-verified XOR. If any subsequent wrapper bookkeeping raises, it re-applies the same XOR using the original W16.8 tiled function, reads back and hashes Base, then restores the Base trust token with refreshed PyTorch version metadata. A rollback or Base verification failure removes the trust token. Three CPU regression tests cover successful rollback, the normal Target path, and rollback failure/token invalidation.

The patcher verifies exact SHA-256 identities for W16.7, W16.8, W16.9 and the W16.9 test file before writing. It creates pristine `.w16_10_d13.bak` backups and uses temporary files plus atomic replacement. The BAT uses a commit-pinned download, verifies the patcher's raw SHA-256, applies it locally, then runs the W16.9 unittest module.

**No local patch has yet been applied or executed.** This assistant can prepare the patch and test harness in the D branch but cannot modify the user's Windows source tree. D13 remains PREPARED / NOT RUN until the BAT result is returned. D-B-01 whole-model partial update is not addressed by this per-tensor patch.

## 14. D13 patch application и фактический результат регрессионного прогона

Этот раздел supersedes прежние формулировки выше о том, что D13 patch ещё PREPARED / NOT APPLIED.

Пользовательский BAT скачал commit-pinned patcher и подтвердил SHA-256:
`6be9316c55aea481c2803a3cfb80e9cf57040cce801a639da2583a2c70bd2287`.
Guarded patcher завершился сообщением `W16.10-D13 patch applied.` и создал резервные копии:
- `rfs2/w16_9_gpu_integrity_runtime.py.w16_10_d13.bak`
- `tests/test_rfs2_w16_9_gpu_integrity.py.w16_10_d13.bak`

Зафиксированные post-patch SHA-256:
- W16.9 runtime: `fbbfeaa30b11ce7f01f9deebb1259754c6567021ebf726f94c4b674fdc57db6b`.
- W16.9 tests: `7fae19aa289452d116715468727fac98d3dc329f02d0a5ae074572bcb6e52ded`.

Затем пользователь запустил:
`python -m unittest discover -s tests -p "test_rfs2_w16_9_gpu_integrity.py" -v`
(через настроенный W16 Python environment). Вывод: **Ran 14 tests in 0.032s — OK; exit code 0**.

Пройденные новые D13 cases:
1. `test_post_apply_exception_rolls_back_and_restores_base_trust` — post-apply exception откатывает resident bytes к Base и восстанавливает Base trust.
2. `test_rollback_failure_invalidates_resident_trust` — при неудачном rollback resident trust инвалидируется.
3. `test_successful_apply_keeps_target_and_clears_transient_metrics` — успешный путь сохраняет Target и очищает временные metrics.

Также прошли все 11 ранее существовавших W16.9 integrity tests.

**Актуальная оценка:** D13 — **PATCHED LOCALLY; CPU REGRESSION SUITE PASSED (14/14)**. Это подтверждает поведение wrapper boundary в синтетических CPU tests, а не работу на реальном CUDA device: новые tests используют fake tiled/hash seams и не исполняют GPU kernel. Отдельный GPU integration run ещё нужен, прежде чем объявлять GPU-path fault recovery проверенным.

D-B-01 всё ещё подтверждает отсутствие whole-model rollback при ошибке на более позднем параметре; D13 patch этот gap не затрагивает. D01–D14 matrix целиком не пройдена; неприменимые пункты и отсутствующие API/seams не переводить в PASS. Архивы и checkpoints этим patch/test запуском не проверялись и не изменялись по представленному логу.


## 15. D13 targeted GPU integration — пользовательский результат

На локальной Windows-машине пользователя запущена commit-pinned GPU integration seam probe. Source SHA-256 gate подтвердил exact local identities W16.7 c9a2ff06…, W16.8 1864d1b7… и patched W16.9 fbbfeaa3…, совпадающие с полными значениями, записанными в W16_10_D_FAULT_HARDENING_DESIGN_RU.md.

Устройство и toolchain: NVIDIA GeForce GTX 1650 / SM75, PyTorch 2.5.1+cu121, CUDA 12.1, nvcc и MSVC обнаружены. W16.9 CUDA SHA-256 extension загрузился и прошёл известный SHA-256 known-answer self-test.

Все три проверки завершились PASS:
- W16.8 tiled CUDA XOR round-trip на 196,731 byte, 7 tiles в каждом направлении; Target и Base совпали с CPU byte oracle.
- Успешный W16.9/D13 Target path: GPU chunk SHA-256 13 чанков, Target bytes/token сохранены, transient metrics очищены.
- Post-apply fault rollback: fault после Target verification/token; обратный XOR выполнен реальным W16.8 CUDA path; Base SHA восстановлен реальным W16.7 tiled GPU-to-pinned-host path; Base token прошёл _trusted_base_matches; transient state очищен.

Final status: PASS_GPU_D13_INTEGRATION_SEAM, exit code 0. Тестовые Target/Base SHA-256 и полный JSON result приведены в разделе 17 design doc.

Ограничение: Reader metadata/footer и Delta decoder были synthetic boundaries. Настоящий .rfsrf не открывался; full graph-reader-decode-runtime end-to-end не проверялся. Production source и archive не менялись.

**D13 status:** guarded patch applied locally; 14/14 W16.9 CPU tests passed; targeted D13 GPU rollback seam passed на GTX 1650 SM75. Не распространять этот результат на всю D01–D14 matrix. Отдельный D-B-01 whole-model partial-update gap остаётся; model-level transaction, cancellation, concurrency и прочие несуществующие seams остаются открытыми/непроверенными.


## 16. D-B-01 model rollback — exact-source design

W16.7 `_adaptive_apply_version_to_model` последовательно проходит параметры и вызывает per-tensor helper. При exception на более позднем tensor ранее завершённые commits остаются. W16.6 `_apply_recursive_delta_to_parameter` даёт verified per-tensor pipeline: Base SHA → host/pinned reconstruction → Target SHA → commit copy. Она не образует model-wide transaction.

Проверен возможный rollback без полного snapshot модели: вызывать W16.6 для конкретного уже committed parameter в обратном направлении (`base_version=target_version`, `target_version=base_version`). При обратимом graph W16.5 collector представляет исходные Base leafs как replacement payloads, проверяет resident Target SHA и Base SHA до commit. Это позволяет восстановить только изменённые параметры в reverse commit order, не удерживая полную копию модели в VRAM.

Но reverse graph traversal **не универсально симметричен**. Например, прямой Base SPLIT → Target XOR-root допустим, тогда как обратный target SPLIT не paired с Base XOR и collector откажет. Поэтому обязательны reverse-plan preflight всех параметров до первого forward commit. Если preflight не проходит, транзакция не должна начинать mutation.

Предложенная семантика:
- ordered logical journal для committed + in-flight tensor;
- при fault SHA-классификация resident bytes как Base / Target / unknown;
- Target восстанавливается реальным W16.6 reverse apply;
- Base пропускается;
- unknown hash или любая rollback ошибка → удалить все resident trust tokens и пометить model `POISONED`;
- после полного rollback проверить Base hashes и восстановить сохранённые Base tokens с актуальными pointer/version/device;
- только после этого сообщать `transaction_aborted_rolled_back`.

Данная схема не создаёт полную модель-копию и не меняет steady-state VRAM footprint. Она добавляет archive decode/transfer стоимость только при аварийном rollback. Это failure atomicity на границе функции для одного синхронного updater, но не atomic visibility для параллельных inference readers; serving publication/lock остаётся отдельной задачей.

Feasibility probe подготовлена:
- `experiments/w16_10_runtime_hardening/w16_10_db01_reverse_rollback_probe.py`
- `experiments/w16_10_runtime_hardening/RUN_W16_10_D_B01_REVERSE_ROLLBACK_PROBE.bat`

Probe будет использовать точные локальные SHA W16.5–W16.9, реальные W16.7/W16.6 функции и synthetic CPU graph/reader. Она проверит fault до/после второго parameter commit, reverse order, unsupported topology preflight и fail-closed trust invalidation при rollback failure.

**Статус:** design completed; probe PREPARED / NOT RUN; production code unchanged. D-B-01 remains OPEN until probe evidence, followed by guarded W16.7 patch and regression review.


## 17. D-B-01 feasibility result и W16.7 guarded patch prepared

Пользовательская CPU synthetic feasibility probe завершилась `PASS_REVERSE_ROLLBACK_FEASIBILITY`. Exact SHA identity gate прошёл для W16.5–W16.9. Проверены:
- reverse-incompatible topology отклоняется до mutation;
- fault перед вторым parameter commit → первый параметр восстанавливается в Base;
- fault после второго commit → параметры восстанавливаются в обратном порядке second → first;
- недоступный Base leaf при rollback → model POISONED и все trust tokens invalidated.

На основе результата подготовлен W16.7 guarded patcher:
`experiments/w16_10_runtime_hardening/w16_10_db01_apply_patch.py`
и runner:
`experiments/w16_10_runtime_hardening/RUN_W16_10_D_B01_MODEL_TRANSACTION_PATCH_AND_TEST.bat`.

Patcher требует exact original W16.7 SHA и supporting SHA для W16.5/W16.6/W16.8/W16.9 и существующего W16.7 test module. До записи он компилирует in-memory patch + новые тесты, сохраняет pristine W16.7 backup, затем добавляет reverse preflight, attempted-parameter journal, reverse W16.6 apply, post-rollback Base SHA verification и fail-closed POISONED state.

Новый test module создаёт patcher: `tests/test_rfs2_w16_10_model_transaction.py`. Он проверяет fault before/after second commit, reverse restore order, reverse topology preflight и rollback failure/token clearing. BAT затем запускает прежние W16.7 regression tests и четыре новых D-B-01 tests.

**После пользовательского локального прогона:** W16.7 guarded patch APPLIED; patcher source identity gate passed; `10/10` существующих W16.7 tests PASS; `4/4` новых model-transaction tests PASS. Локальный patched W16.7 SHA-256 подтверждён пользователем: `1b84a82aa6a4f745c53d1c24f66597e8f866179130f7d3e7c64ec99f4537c061`. Pristine backup сохранён рядом с модулем.

GPU integration test выполнен пользователем и завершился `PASS_GPU_D_B01_TRANSACTION_INTEGRATION` на GTX 1650 SM75 (Python 3.11.9, PyTorch 2.5.1+cu121). Проверено: два GPU-параметра по 2 MiB прошли настоящий W16.7 tiled XOR (4 CUDA kernels, 4 MiB обработано, CPU fallback 0); Target SHA-256 совпали; после injected fault после второго Target commit W16.6 восстановил параметры в порядке `second → first`; оба Base SHA-256 совпали и оба trust tokens восстановлены; состояние `RESTORED_BASE`. Source identity gate прошёл для W16.5–W16.9 и обоих test modules.

Итого: patch и CPU regression suite приняты по локальному пользовательскому результату; GPU integration ожидает пользовательский report. Source patch остаётся локальным изменением пользователя; GitHub branch содержит тестовый harness/docs, но не изменённый production W16.7. `main` не менялась. Не утверждать full D01-D14 acceptance. Доказательство GPU всё ещё использует synthetic in-memory Reader/graph; настоящий `.rfsrf` Reader→Decoder→Runtime путь не проверен. W16.9 CUDA chunk-hash overlay и concurrent inference visibility отдельно не проверялись. Ограничения failure rollback на границе синхронного apply сохраняются: concurrent inference isolation, updater concurrency и serving-level publication не реализованы.

### GPU integration harness — первая попытка и correction

Первая попытка пользовательского запуска `w16_10_db01_gpu_integration_probe.py` завершилась на построении synthetic fixture: `UnboundLocalError: cannot access local variable 'offset' where it is not associated with a value`. До создания тестовых GPU-параметров и до вызова W16.7 tiled CUDA XOR выполнение не дошло. Результат классифицируется как HARNESS_SETUP_ERROR, не Runtime defect и не integration PASS.

Исправление: добавлен `nonlocal offset` в `GpuModel.__init__`; BAT обновлён на новый commit-pinned probe. После исправления повторный запуск завершился `PASS_GPU_D_B01_TRANSACTION_INTEGRATION` (см. следующий раздел). Исходники Runtime на локальной машине не изменялись этим исправлением.

Исходный W16.6 reverse helper проверен по коду: для CUDA parameter без pinned buffer используется pageable D2H staging, Base SHA verification, host-side Delta/replacement assembly + Target SHA verification, затем H2D `copy_` и CUDA synchronize. Именно этот путь будет задействован в failure rollback probe.


### Пользовательский GPU результат после исправления harness

Второй запуск от 2026-12-18 04:30:03 UTC: `PASS_GPU_D_B01_TRANSACTION_INTEGRATION`, exit code 0, GTX 1650 SM75, PyTorch 2.5.1+cu121.

Target path: 2 CUDA параметра, 4 CUDA XOR kernels, 1 MiB tile, 4 MiB GPU XOR, CPU fallback 0. Оба Target SHA-256 совпали с ожидаемыми значениями, обе Target trust tokens валидны.

Rollback path: injected fault после второго подтверждённого GPU Target commit; W16.6 reverse apply восстановил параметры в порядке second → first. Оба наблюдаемых Base SHA-256 совпали с ожидаемыми; exact Base bytes = true; trust tokens restored = 2; model state = RESTORED_BASE; исключение помечено RESTORED_BASE.

Scope остаётся ограниченным: synthetic in-memory Recursive Family Reader/graph, real .rfsrf не открывался, W16.9 CUDA chunk-hash overlay не запускался, concurrent inference visibility не тестировалась. Archive/checkpoint/production source не изменялись.

D-B-01 synthetic CPU + real GPU transaction evidence пройдены. Следующий integration boundary — полноценный on-disk .rfsrf Reader/decoder/apply/rollback test. Нельзя объявлять full W16.10-D acceptance или atomic visibility.

### Подготовлен on-disk RFSRF GPU integration для D-B-01

Следующий harness добавлен в ветку rfs2/w16-10-d-fault-hardening:
- experiments/w16_10_runtime_hardening/w16_10_db01_on_disk_rfsrf_gpu_probe.py
- experiments/w16_10_runtime_hardening/RUN_W16_10_D_B01_ON_DISK_RFSRF_GPU_INTEGRATION.bat
- experiments/w16_10_runtime_hardening/W16_10_D_B01_ON_DISK_RFSRF_GPU_INTEGRATION_RU.md

В отличие от предыдущей GPU-пробы, этот сценарий создаёт реальный временный .rfsrf штатным Writer, открывает его штатным Reader с footer/manifest validation, использует cache_bytes=0 для доказуемого чтения encoded leaves с диска, затем вызывает W16.7 CUDA XOR, fault after second Target commit, W16.6 reverse recovery и reader.verify_all().

Synthetic payloads выбраны как random Base + periodic compressible Delta; Writer обязан выбрать >=4 XOR leaves и 0 FULL leaves. Иначе harness fail-closed и не засчитывает интеграцию. Временный archive находится в TemporaryDirectory; пользовательские archives/checkpoints не открываются и не меняются.

Статус: PREPARED / USER RUN REQUIRED. Следующий шаг — запуск BAT и проверка JSON report. Только PASS позволит добавить доказательство on-disk Reader/Decoder/Runtime path. Даже такой PASS не закрывает concurrency, cancellation, W16.9 chunk overlay или полную D01–D14 matrix.

### Пользовательский on-disk RFSRF GPU integration — PASS

Отчёт от 2026-12-18T04:42:15.626671+00:00 завершился `PASS_ON_DISK_RFSRF_GPU_TRANSACTION_INTEGRATION`, exit code 0.

Штатный RFSRecursiveFamilyWriter создал временный файл `.rfsrf` (SHA-256 `488ae92eeb50c9a50b84b05cf8b0c4cac4dfb467d9a0b4b804b41fce0d95b150`, 4,238,171 bytes). Он содержит 2 тестовых тензора, 2 версии, 4 Target XOR leaves, 0 Target FULL leaves.

Штатный RFSRecursiveFamilyReader открыл файл с footer verification; manifest/graph валидированы. Reader cache отключён (`cache_limit_bytes=0`). На Target path фактически прочитано 39,065 encoded Delta bytes и декодировано 4 leaf с диска. W16.7 выполнил 2 GPU XOR tensors, 4 CUDA kernels, 4 MiB XOR, CPU fallback 0; Target SHA-256 совпали.

После injected fault за вторым Target commit W16.6 восстановил параметры в порядке second → first. Оба Base SHA-256 совпали, exact Base bytes подтверждены, оба trust tokens восстановлены, модель `RESTORED_BASE`. Во время fault apply декодировано 8 on-disk leaves. `reader.verify_all()` завершился PASS для Base и Target (по 2 tensors/4 MiB logical bytes); footer verified, cache hits 0.

Итог: synthetic CPU tests 4/4 + W16.7 regressions 10/10 + real CUDA in-memory transaction PASS + on-disk `.rfsrf` Reader/leaf decoder/GPU apply/rollback/verify_all PASS. Tensor contents синтетические, но archive Writer/Reader/footer/manifest/file payload/leaf decode — production code path.

Не покрыты: W16.9 CUDA chunk-hash overlay; D01–D14 fault matrix полностью; concurrent inference visibility; concurrent updater serialization; cancellation; serving-level atomic publication. D-B-01 on-disk integration evidence получено, но W16.10-D в целом остаётся INCOMPLETE.
### Пользовательский on-disk RFSRF GPU integration — PASS

Отчёт от 2026-12-18T04:42:15.626671+00:00 завершился `PASS_ON_DISK_RFSRF_GPU_TRANSACTION_INTEGRATION`, exit code 0.

Штатный RFSRecursiveFamilyWriter создал временный файл `.rfsrf` (SHA-256 `488ae92eeb50c9a50b84b05cf8b0c4cac4dfb467d9a0b4b804b41fce0d95b150`, 4,238,171 bytes). Он содержит 2 тестовых тензора, 2 версии, 4 Target XOR leaves, 0 Target FULL leaves.

Штатный RFSRecursiveFamilyReader открыл файл с footer verification; manifest/graph валидированы. Reader cache отключён (`cache_limit_bytes=0`). На Target path фактически прочитано 39,065 encoded Delta bytes и декодировано 4 leaf с диска. W16.7 выполнил 2 GPU XOR tensors, 4 CUDA kernels, 4 MiB XOR, CPU fallback 0; Target SHA-256 совпали.

После injected fault за вторым Target commit W16.6 восстановил параметры в порядке second → first. Оба Base SHA-256 совпали, exact Base bytes подтверждены, оба trust tokens восстановлены, модель `RESTORED_BASE`. Во время fault apply декодировано 8 on-disk leaves. `reader.verify_all()` завершился PASS для Base и Target (по 2 tensors/4 MiB logical bytes); footer verified, cache hits 0.

Итог: synthetic CPU tests 4/4 + W16.7 regressions 10/10 + real CUDA in-memory transaction PASS + on-disk `.rfsrf` Reader/leaf decoder/GPU apply/rollback/verify_all PASS. Tensor contents синтетические, но archive Writer/Reader/footer/manifest/file payload/leaf decode — production code path.

Не покрыты: W16.9 CUDA chunk-hash overlay; D01–D14 fault matrix полностью; concurrent inference visibility; concurrent updater serialization; cancellation; serving-level atomic publication. D-B-01 on-disk integration evidence получено, но W16.10-D в целом остаётся INCOMPLETE.
### D-C fault probe wave — prepared D01/D02/D03/D07/D08

Подготовлены отдельный Python probe и BAT runner:
- `experiments/w16_10_runtime_hardening/w16_10_d_reader_worker_faults_probe.py`
- `experiments/w16_10_runtime_hardening/RUN_W16_10_D_READER_WORKER_FAULT_PROBES.bat`
- `experiments/w16_10_runtime_hardening/W16_10_D_READER_WORKER_FAULT_PROBES_RU.md`

Probe использует production Writer для временного .rfsrf. D01 повреждает footer; D02 меняет payload byte и пересчитывает footer, чтобы дойти до leaf integrity; D03 меняет leaf raw SHA descriptor и пересчитывает footer; D07 инъецирует short read в Reader file handle и проверяет close; D08 инъецирует exception из реального W16.5 decoder worker при W16.7 GPU switch после Target commit первого параметра. Transaction wrapper должен откатить first через W16.6, оставить second Base, дождаться worker shutdown и подтвердить оба Base SHA/trust tokens.

Все corruption tests работают только на отдельных временных копиях. D08 использует реальный on-disk archive/Reader с cache=0 и реальную CUDA память. Исходный fixture SHA сверяется после тестов. Production source, пользовательские архивы и checkpoints не изменяются.

Source identity pin фиксирует точные W16.5–W16.9 и test files; standalone recursive_family.py не является отдельным tracked file в доступном repository snapshot, поэтому его локальный hash будет записан в JSON как observed identity, а не выдуман как expected hash.

Статус: D01/D02/D03/D07/D08/D05/D06 USER RUN PASS (2026-12-18); D04 BLOCKED из-за неактивированного MSVC PATH, retry подготовлен; D09–D12/D14 не закрыты.

## User run result — 2026-12-18 04:52 UTC

**USER RUN COMPLETE — D01/D02/D03/D07/D08: PASS.** JSON report timestamp: `2026-12-18T04:52:15.185650+00:00`.

Environment: Python 3.11.9, NumPy 1.26.4, PyTorch 2.5.1+cu121, CUDA 12.1, NVIDIA GeForce GTX 1650, SM75, 4,294,505,544 bytes VRAM.

Temporary production-Writer archive: 4,238,155 bytes; SHA-256 `ba778bbfd39c4da515497f6ef904d740b443622c5d37d760cf252136f7d84fc2`; 4 Target XOR leaves, zero Target FULL leaves. User archives/checkpoints and production source were not modified.

| Probe | User-reported result | Evidence |
|---|---|---|
| D01 footer corruption | PASS | Reader rejected open with `ValueError: Recursive Family footer SHA-256 mismatch`; source archive unchanged. |
| D02 leaf payload corruption | PASS | Footer was resealed; Reader opened; corrupted encoded leaf was rejected during decompress. |
| D03 leaf SHA descriptor | PASS | Footer was resealed; manifest opened; leaf decode rejected wrong descriptor with `Leaf SHA-256 mismatch`. |
| D07 short read | PASS | Injected short read was detected as truncated payload; Reader was closed after abort. |
| D08 worker exception | PASS | First GPU parameter had committed; worker exception propagated; rollback order `second → first`; both Base tensors exact; two trust tokens restored; model `RESTORED_BASE`; workers drained (`active=0`, `started=finished=5); Reader `verify_all()` passed. |

Pinned W16.5–W16.9 and test-source hashes matched. Observed local `rfs2/recursive_family.py` SHA-256: `6d60488d75ad2e535a98f5f26cf54c66a1390c49a2eb039a610a925069e3a500`.

This closes only D01/D02/D03/D07/D08. D04/D05/D06 are the next prepared wave; D09–D12/D14 remain blocked on missing APIs/seams and must not be marked PASS.

## User run result — 2026-12-18 06:02 UTC (D04-D06 wave)

JSON report timestamp: `2026-12-18T06:02:32.821765+00:00`. Pinned source identities all matched. Environment remained Python 3.11.9 / PyTorch 2.5.1+cu121 / CUDA 12.1 / GTX 1650 SM75.

- **D05 PASS:** one-shot CUDA tile allocation OOM was caught and reported; GPU XOR disabled; both tensors took W16.6 fallback; both Target SHA-256 matched; Reader `verify_all()` passed. This demonstrates the designed initial tile-allocation fallback, not physical exhaustion of all VRAM.
- **D06 PASS:** first tensor committed on CUDA; injected host `MemoryError` during second tensor's W16.6 Delta staging; transaction rollback order `second → first`; both Base SHA-256 exact; two Base trust tokens restored; model state `RESTORED_BASE`; Reader `verify_all()` passed.
- **D04 BLOCKED:** `_cuda_toolchain_status()` reported `C++ host compiler was not found in PATH`. Native CUDA SHA extension build/self-test and injected SHA-failure rollback were not reached. This is an environment discovery/build prerequisite, not a demonstrated D04 runtime failure.

Overall: `PARTIAL_D04_D05_D06` / exit code 2. D05 and D06 are closed PASS; D04 remains BLOCKED and cannot be counted as PASS.

A dedicated retry launcher `RUN_W16_10_D04_RETRY_WITH_MSVC_ENV.bat` was added. It locates Visual Studio Build Tools with the VC x86/x64 component, activates `VsDevCmd.bat -arch=x64 -host_arch=x64`, verifies `cl.exe`, then reruns the same pinned D04-D06 probe. D05/D06 rerun as regression checks. This retry is PREPARED / NOT RUN.

## User retry result — 2026-12-18 07:23 UTC (D04-D06)

**USER RUN COMPLETE — D04/D05/D06: PASS.** JSON timestamp: `2026-12-18T07:23:00.793263+00:00`. Pinned source identities matched; production source and user archives/checkpoints unchanged. Environment: Python 3.11.9, NumPy 1.26.4, PyTorch 2.5.1+cu121, CUDA build 12.1, GTX 1650 SM75.

- **D04:** compiled CUDA SHA backend loaded and passed native-extension KAT. One injected fault at `sha256_chunks` dispatch boundary after self-test. Hash evidence: expected Target then exact Base; `final_base_exact=true`. Trust token invalidated fail-closed (`no_trusted_source_hash`); Reader `verify_all()` passed. This does not test illegal native kernel access or context corruption.
- **D05:** deterministic `torch.empty` CUDA tile allocation OOM; GPU XOR disabled; two tensors used W16.6 fallback; both Target SHA values exact; Reader verified all. Does not model physical VRAM exhaustion.
- **D06:** real first-parameter CUDA Target commit followed by injected host `MemoryError` at W16.6 Delta staging; reverse rollback `second → first`; both Base SHA exact; 2 trust tokens restored; `RESTORED_BASE`; Reader verified all.

Overall `PASS_D04_D05_D06`, exit code 0. This supersedes the earlier report in which D04 was BLOCKED by compiler discovery. The successful run demonstrates that the compiled CUDA extension was available and KAT-tested.

The currently demonstrated user-run cases are D01/D02/D03/D04/D05/D06/D07/D08. W16.10-D as a whole remains INCOMPLETE: D09–D12/D14 have missing APIs/seams; D13 and D-B-01 have limited, separately scoped evidence. Do not represent those remaining cases as PASS.


## D09/D10 coordinator prototype — source/implementation boundary

The W16.10-D experiment branch does not contain the \`rfs2/\` runtime source directory; the W16.5–W16.9 source identities exist in user-run reports but the corresponding files are not available as tracked source on this branch for a safe integration patch. Therefore the first D09/D10 implementation increment is deliberately isolated under \`experiments/w16_10_runtime_hardening/\`.

The prototype introduces a process-local transaction state, cancel checkpoints, in-flight work leases, abort/drain before staging cleanup, one shared lock for cancel/commit arbitration, and a single generation pointer replacement. Host tests passed 6/6 on Python 3.13.5. Coverage includes cleanup-failure fail-closed behavior and a barrier-driven contention test.

This is not a production integration: payload immutability is a caller contract; executor lease/refcount, inference snapshot consistency, storage retirement, process-persistent journal, and Reader concurrency are absent. The user's Windows/Python 3.11.9 run is still required. D09/D10 production acceptance remains OPEN; D11/D12/D14 remain NOT IMPLEMENTED / NOT TESTED. No W16.5–W16.9 source, user archive, checkpoint, or \`main\` was changed.


## D09/D10 Windows result and D11 prototype delta — 2026-12-18

The user ran the isolated D09/D10 coordinator on the target Windows/Python 3.11.9 setup: PASS_D09_D10_COORDINATOR_PROTOTYPE, 6/6, zero failures/errors, exit code 0. Evidence covers cancel checkpoints, drain-before-staging-cleanup, cleanup failure fail-closed, cancel/commit winners, and barrier contention. This is prototype validation, not production serving-runtime acceptance.

An isolated D11 increment adds expected-generation CAS and generation leases with retired-generation tracking. Four new tests and a commit-pinned BAT runner are prepared; D11 has not yet been run by the user. It does not deep-freeze payloads, integrate the real executor, or protect concurrent Reader file cursor/LRU operations. D09/D10 production integration and D11 acceptance remain open. No W16.5–W16.9 source module was modified.


## D09/D10/D11 user Windows prototype result — 2026-12-18

User JSON timestamp: 2026-12-18T07:44:26.280963+00:00: \`PASS_D09_D10_D11_COORDINATOR_PROTOTYPE\`, 11 tests, zero failures/errors, exit code 0. All D09 cancellation/drain/cleanup, D10 arbitration and D11 CAS/generation lease tests passed. In particular, the two-switch same-generation test produced exactly one commit; leased readers retained the prior generation; repeated concurrent close decremented the lease count once.

This is isolated stdlib prototype evidence, not production W16.5–W16.9 integration. Published payload immutability remains caller-enforced; Executor snapshot use and concurrent Reader seek/read/cache safety remain untested. No production modules were modified. D12 cleanup manager and D14 idempotent commit remain open.


## D12/D14 prototype source audit update — 2026-12-18

An isolated extension CoordinatorD12D14 has been added; it inherits the D09/D10/D11 standard-library prototype without modifying W16.5–W16.9. Commit publication and retirement ownership registration occur under one lock; external cleanup callback runs outside that lock. Old-generation cleanup is gated on lease count, retains failure state for explicit retry, and never rolls back active Target after commit. D14 stores and replays a process-local CommitOutcome and rejects transaction-ID reuse when Base/Target/request fingerprint differs.

A combined 19-method probe and BAT runner are prepared. Explicit caller-supplied transaction IDs require a non-empty request/content fingerprint; the fingerprint binds Base generation, Target version and payload identity. D12/D14 remain USER RUN REQUIRED / NOT ACCEPTED. This code is not serving-runtime integration, the transaction journal is not durable across restart, and concurrent Reader file cursor/cache safety is still not tested.


## User Windows run result — D09/D10/D11/D12/D14: PASS

User JSON timestamp: 2026-12-18T07:53:49.072075+00:00. Result: `PASS_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE`; 19 tests, 0 failures, 0 errors, exit code 0.

- **D09:** abort drains active worker leases before staging release; cancel checkpoints preserve Base; cleanup failure fails closed and retains staging reference.
- **D10:** cancel/commit arbitration passes cancel-wins, commit-wins and barrier-driven contention.
- **D11:** one of two same-Base switch requests wins CAS; generation lease pins old version through publication; reader lease remains on one generation; stale request can rebase; concurrent lease close is idempotent.
- **D12:** post-commit cleanup failure leaves Target active and records retryable cleanup state; cleanup waits for old-generation lease release; explicit retry succeeds without a second commit.
- **D14:** duplicate commit returns one stored result (including concurrent duplicate callers); commit count stays one; transaction-ID reuse with missing fingerprint, changed fingerprint, changed Target or changed Base is rejected.

The report explicitly scopes this to an isolated standard-library CPU prototype: no production source changes, no W16.5–W16.9 integration, no CUDA/archive/inference path, no serving atomicity claim, no concurrent Reader file-cursor/cache test, and no durable exactly-once across process restart. Published payloads remain caller-required to be immutable.

**Prototype matrix status:** D09/D10/D11/D12/D14 are now USER-WINDOWS-PASS at prototype level. Production acceptance remains open pending a reviewed Executor adapter that pins one immutable generation lease for the entire inference request, plus actual runtime/Reader concurrency and GPU/on-disk parity tests.


## User Windows run result — D09/D10/D11/D12/D14: PASS

User report timestamp: 2026-12-18T07:53:49.072075+00:00. Overall status: \`PASS_D09_D10_D11_D12_D14_COORDINATOR_PROTOTYPE\`; **19 tests, zero failures, zero errors, exit code 0** on the target Windows/Python 3.11.9 environment.

- **D09:** abort drains active worker leases before staging release; cancellation checkpoints preserve Base; cleanup failure fails closed and retains staging reference.
- **D10:** cancel/commit arbitration passes cancel-wins, commit-wins and barrier contention.
- **D11:** exactly one of two same-Base switch requests commits; old generation stays pinned while leased; a reader lease observes one stable generation across publication; stale request can rebase; concurrent lease close is idempotent.
- **D12:** post-commit cleanup failure keeps Target active and records retryable cleanup state; cleanup waits for old-generation lease release; retry succeeds without a second commit.
- **D14:** duplicate commit (including concurrent callers) returns the one stored outcome; commit count remains one; explicit transaction IDs require a fingerprint; reuse with a changed fingerprint, Target or Base is rejected.

Scope is explicitly standard-library CPU prototype only. Production source was not modified; W16.5–W16.9 are not integrated; no CUDA/archive/real inference path or serving-level atomicity was tested; concurrent Reader file-cursor/cache access was not tested; idempotency is process-local and not durable across restart. Published generation payloads remain caller-required to be immutable.

**Status:** D09/D10/D11/D12/D14 are USER-WINDOWS-PASS at isolated prototype level. Production acceptance remains OPEN pending an Executor integration that pins one immutable generation for the full inference request, plus real Runtime/Reader concurrency, GPU/on-disk and inference-parity validation.


## Request-scoped Executor GenerationLease adapter — prototype prepared (2026-12-18)

After D09/D10/D11/D12/D14 passed 19/19 on the user's Windows/Python 3.11.9 environment, an isolated Executor adapter prototype was added:
- \`w16_10_executor_generation_adapter.py\`
- \`test_w16_10_executor_generation_adapter.py\`
- \`RUN_W16_10_D_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE.bat\`
- \`W16_10_D_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE_RU.md\`

The adapter acquires exactly one GenerationLease for a request. It holds that lease until a synchronous callback completes, until a Future resolves, or until a streaming iterator is exhausted/closed/raises. It rejects native awaitables rather than allowing the lease to be released before async completion. Eight adapter tests are added to the 19 existing transaction prototype tests; expected total 27.

**USER RUN REQUIRED / NOT ACCEPTED.** The adapter tests use synthetic Python payloads/callbacks, not the real PyTorch Executor. The prototype does not enforce payload immutability or establish Reader file cursor/cache concurrency.

### Source audit finding relevant to production integration

The historical W16.10-B source snapshot (main branch, \`W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt\`) includes W16.2 \`_load_model_from_recursive_graph()\`. That function iterates named parameters and calls \`parameter.copy_()\` into one existing model object. This sequential in-place update path cannot provide atomic inference visibility to concurrent readers. A production adapter must publish a separately built and verified per-generation Executor/model instance, or use immutable/COW parameter storage. Wrapping the same mutable model in a GenerationLease is not sufficient.

No production source, checkpoint, archive, or main branch was changed.


## Executor GenerationLease adapter — user Windows PASS and next source inventory gate

Пользовательский отчёт от `2026-12-18T08:02:06.866976+00:00` завершился `PASS_EXECUTOR_GENERATION_LEASE_ADAPTER_PROTOTYPE`: **27 тестов, 0 failures, 0 errors, exit code 0**. Все 19 D09/D10/D11/D12/D14 coordinator tests и 8 Executor adapter tests прошли.

Восемь adapter cases подтвердили: synchronous request удерживает один generation через concurrent publication; следующий request видит Target; stream удерживает lease до exhaustion/close; Future удерживает lease до completion; sync/iterator exceptions освобождают lease; неподдерживаемый awaitable отклоняется без утечки lease.

Границы отчёта сохранены: stdlib-only isolated experiment; production runtime не изменён; W16.5–W16.9 не интегрированы; real torch Executor не тестировался; serving inference atomicity не заявляется; payload immutability остаётся caller contract; concurrent Reader file cursor/cache не проверялись; durable exactly-once across restart отсутствует.

### Актуальный blocker: найти реальный локальный Executor

Проверен доступный snapshot `W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt` на `main`, blob SHA-256 `bad1cbd2052562e02d348735852afa4f066f35234bfb9dd92198030f2f47ae8b`. В нём W16.2 `_load_model_from_recursive_graph()` последовательно вызывает `parameter.copy_()` для одного model object; W16.2 runner создаёт один model instance и использует его для Base load, диагностики и Target transition. W15.12 также содержит per-parameter in-place `copy_` reference loader. Lease вокруг того же mutable module не может исключить mixed-version observation.

AST inventory 56 Python file blocks доступного snapshot не обнаружил явного общего serving Executor class/function или top-level `generate/predict/infer/serve/handle_request` entrypoint. Это ограничено snapshot и не доказывает отсутствия Executor в актуальном локальном source tree.

Подготовлен read-only local inventory:
- `experiments/w16_10_runtime_hardening/w16_10_executor_source_inventory.py`
- `experiments/w16_10_runtime_hardening/RUN_W16_10_D_EXECUTOR_SOURCE_INVENTORY.bat`
- `experiments/w16_10_runtime_hardening/W16_10_D_EXECUTOR_SOURCE_INVENTORY_RU.md`

Следующий шаг — запуск BAT на актуальном локальном проекте и проверка pinned W16.5–W16.9 hashes, candidate Executor/inference entrypoints, model mutation sites и Reader I/O. До этого production patch не писать. Отдельная Target model/executor instance в private staging остаётся обязательной гипотезой публикации; её нужно привязать к фактическому Executor entrypoint и затем проверить real PyTorch/CUDA forward, KV-cache consistency, parity и concurrent request retention.


## Addendum — Executor Source Trace preparation (2026-12-18)

Пользователь загрузил локальный read-only inventory:
\`w16_10_executor_source_inventory_20261218_081319.json\`.

Фактические SHA W16.5–W16.9 совпали с закреплёнными значениями. Первоначальный флаг \`all_pinned_w16_5_to_w16_9_sources_match=false\` вызван неверными именами W16.5/W16.6 в pin table; в source inventory runner пути исправлены на \`w16_5_adaptive_delta_runtime.py\` и \`w16_6_pinned_transfer_runtime.py\`.

Трассировка доступного source snapshot подтверждает:
- W16.2 загружает Base и Target в один model object: \`_load_model_from_recursive_graph()\` последовательно вызывает \`parameter.copy_()\`; вызовы Base load / inference / Target load / inference расположены в \`run()\`.
- W15.12 строит одну модель, применяет Target XOR к существующему объекту и запускает Target inference на том же объекте.
- W15.12 DynamicCache создаётся внутри одного \`_gpu_prefill_and_greedy_decode()\` и повторно используется в decode шагах этого прогона. Это не доказательство request-scoped serving cache lifecycle.
- W16.5 \`_decode_group_kind()\` выполняет file \`seek/read\` вызывающим потоком до \`executor.submit()\`; worker pool декодирует уже прочитанные bytes. Нельзя называть этот конкретный worker pool причиной конкурентного перемещения file cursor.
- Независимые concurrent операции на одном Reader всё ещё не доказаны безопасными: Reader владеет общим file object, mutable cache/stats; class-local lock around compound seek/read не обнаружен в inspected snapshot.

Добавлены:
- \`experiments/w16_10_runtime_hardening/w16_10_executor_source_trace.py\`
- \`experiments/w16_10_runtime_hardening/RUN_W16_10_D_EXECUTOR_SOURCE_TRACE.bat\`
- \`experiments/w16_10_runtime_hardening/W16_10_D_EXECUTOR_SOURCE_TRACE_RU.md\`

Trace runner проверяет текущие локальные файлы, включая D-B-01 W16.7 и W16.9, используя фактические имена и expected hashes. Source snapshot на \`main\` датирован 2026-12-17 и не заменяет проверку текущего локального patched W16.7.

**Статус:** trace runner добавлен в working branch; запуск на локальном проекте и JSON report ещё требуются. Production integration остаётся NOT ACCEPTED. \`main\` не менялся.
