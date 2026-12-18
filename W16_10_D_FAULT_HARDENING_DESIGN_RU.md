# W16.10-D — Fault Hardening Design (RU)

**Статус:** D-A SOURCE AUDIT COMPLETE / D-B CPU CHARACTERIZATION EXECUTED / IMPLEMENTATION REQUIRED  
**Ветка:** rfs2/w16-10-d-fault-hardening  
**База:** W16.10-B measured integrity comparison + W16.10-C deferred initialization experiment  
**Область:** экспериментальная проверка отказов переключения Recursive Family Runtime. Не production certification.

## 1. Цель

Доказать, что сбой на любой стадии подготовки Target не публикует частично обновлённую версию и не повреждает уже активную Base. До успешного атомарного commit активная версия остаётся Base. После commit активной становится полностью проверенная Target.

W16.10-D не меняет формат .rfsrf, сериализацию графа, алгоритм XOR, CUDA kernels, глобальную политику workers или default integrity backend.

## 2. Инварианты безопасности

1. **Active-version invariant:** до commit active_version == Base; после commit active_version == Target.
2. **No partial publication:** Target не виден читателям как активный, пока все параметры/буферы, зависимости и integrity проверки не завершены.
3. **Base preservation:** любой отказ до commit оставляет Base читаемой и её проверенные тензоры неизменными.
4. **Integrity mandatory:** footer, leaf/tensor checksums и выбранный backend проверки Target остаются включёнными. Ошибка проверки — hard failure, не warning.
5. **Resource failure is failure:** OOM, allocation failure, CUDA error, I/O error, cancellation и worker exception не переводятся в успешный статус.
6. **Commit boundary is explicit:** единственная точка публикации Target — короткая атомарная операция после полной подготовки.
7. **Rollback is bounded:** до commit освобождаются только временные Target allocations/resources; общие Base allocations не освобождаются.
8. **No false rollback claim:** после commit ошибка последующей необязательной очистки не должна объявлять Target неактивной, если commit уже состоялся. Результат отражает committed state и cleanup warning отдельно.

## 3. Модель фаз переключения

| Фаза | Состояние | Разрешено менять active? |
|---|---|---|
| P0 — Validate request/dependencies | Base active | Нет |
| P1 — Read/decode Target delta | Base active; Target staging | Нет |
| P2 — Apply XOR/FULL/REF | Base active; Target staging | Нет |
| P3 — Integrity verification | Base active; Target staging | Нет |
| P4 — Prepare device/model state | Base active; Target ready-to-commit | Нет |
| P5 — Atomic commit | Короткая критическая секция | Да, ровно один раз |
| P6 — Retire old resources | Target active | Нет; cleanup отдельно |

Для каждой попытки должен быть уникальный transaction/request ID. Повторная или устаревшая попытка не должна перезаписывать более новую активную версию.

## 4. Fault injection matrix

Инъекции выполняются только в отдельном тестовом harness/overlay. Не портить реальные checkpoints и не изменять пользовательский .rfsrf.

| ID | Инъекция | Ожидаемое поведение | Обязательные доказательства |
|---|---|---|---|
| D01 | Footer byte corruption в копии графа | Reader отвергает граф до публикации | footer error; Base active; никаких Target allocations retained |
| D02 | Leaf payload byte corruption | leaf checksum/CRC отвергает чтение | точный failing node/tensor; Base active |
| D03 | Неверный leaf SHA descriptor в тестовой копии manifest | integrity mismatch | hard failure; Target не commit |
| D04 | Ошибка CUDA SHA kernel / injected kernel exception | integrity backend возвращает failure | CPU fallback только если это явно разрешённая политика; иначе abort; Base active |
| D05 | CUDA allocation OOM при подготовке Target | abort + освобождение staging | Base active; VRAM после cleanup возвращается в допустимый диапазон |
| D06 | Host allocation OOM / injected MemoryError | abort + staging cleanup | Base active; no partial publication |
| D07 | I/O short read / injected OSError | abort | reader закрыт; Base active |
| D08 | Worker exception во время decode | все futures завершены/отменены безопасно; abort | exception сохранён; Base active; нет висящих workers |
| D09 | Cancellation до P5 | abort | Base active; staging released |
| D10 | Cancellation непосредственно перед P5 | deterministic winner: либо отмена до commit, либо commit; никогда partial | единый итог transaction state |
| D11 | Два параллельных switch запроса | сериализация или CAS/version guard | только одна допустимая публикация; stale request rejected |
| D12 | Ошибка cleanup после P5 | Target остаётся active; cleanup warning | commit marker неизменен; состояние не ложно откатывается |
| D13 | Ошибка после apply XOR, до integrity | staging discarded | Base tensors не изменились |
| D14 | Повторный commit одной транзакции | idempotent reject/no-op | active version не меняется повторно |

### Обязательные fault points

Fault points должны быть детерминированы и именованы по фазам, например:
- after_target_decode
- after_delta_apply
- during_target_integrity
- after_integrity_before_commit
- before_commit_lock
- after_commit_before_cleanup

Никаких sleep-based race tests. Использовать barriers/events и контролируемые исключения.

## 5. Проверки после каждой инъекции

Каждый сценарий фиксирует:
- transaction ID, fault ID, фазу и exception type/message;
- active version до/после;
- commit count (0 или 1);
- Base tensor identity/hash sentinel до/после;
- Target integrity state;
- количество/объём staging allocations до/после;
- CUDA allocated/reserved и host memory counters, если доступны;
- reader/file handle closure;
- worker/future termination;
- результат повторного штатного switch Base→Target после отказа.

Успешный fault case требует одновременно:
1. ожидаемый отказ наблюдаем;
2. active version соответствует commit boundary;
3. Base не повреждена;
4. staging resources очищены либо явно зарегистрированы как cleanup warning;
5. следующий штатный switch проходит и даёт прежнюю parity.

## 6. Безопасная архитектура транзакции

Рекомендуемая логическая модель (не утверждение о текущей реализации):

    Base ACTIVE
       |
       v
    Target STAGING -> Decode -> Apply -> Verify -> Prepare
       |                                      |
       | failure/cancel                       | all checks pass
       v                                      v
    Abort + release staging              ATOMIC COMMIT
       |                                      |
       v                                      v
    Base ACTIVE                           Target ACTIVE
                                              |
                                              v
                                        Retire old resources

Требования к реализации:
- staging должен быть отдельным от active state;
- не выполнять in-place XOR над единственными активными Base буферами;
- если переиспользуются общие REF/Base allocations, они должны быть immutable или иметь refcount/lease;
- commit должен менять единый version/state pointer под lock или через корректный compare-and-swap;
- читатель должен получать согласованный snapshot активной версии;
- освобождение Base allocations откладывается до завершения всех читателей старого snapshot;
- commit metadata записывается после всех обязательных проверок, но до публикации нового snapshot в соответствии с одной согласованной атомарной схемой.

Если текущая реализация не обеспечивает staging/atomic commit, W16.10-D сначала документирует gap и создаёт минимальный тестируемый transaction seam. Нельзя объявлять инвариант подтверждённым только по успешным happy-path тестам.

## 7. План реализации и запуска

**D-A — Source audit**
- Найти фактические места изменения active version, записи параметров и освобождения Base.
- Нарисовать текущую фазовую схему с конкретными функциями.
- Определить, есть ли staging или Target пишет поверх активных буферов.
- Проверить reader lifecycle, worker join/cancel и CUDA stream synchronization.
- Зафиксировать gaps до написания fault harness.

**D-B — Fault harness**
- Добавить opt-in fault injection в отдельный экспериментальный overlay.
- По умолчанию все fault points выключены.
- Harness запускает каждый сценарий в отдельном subprocess, чтобы OOM/CUDA context failure не загрязняли следующие случаи.
- Для повреждения данных работать только с временной копией графа/manifest.
- Не выполнять destructive tests на единственном пользовательском архиве.

**D-C — Matrix execution**
- Прогнать каждую инъекцию минимум 3 раза там, где это детерминировано.
- Race/cancellation сценарии запускать с контролируемыми barriers, не статистическим повторением.
- После каждого failure выполнить контрольный штатный switch и inference parity.
- Сохранить JSON на сценарий, CSV summary и общий PASS/FAIL.

**D-D — Acceptance**
- PASS только при полном покрытии обязательной матрицы.
- Любая ошибка Base preservation, partial publication, unhandled worker или resource leak = FAIL.
- Недоступный fault point отмечается NOT TESTED, а не PASS.
- После успешного overlay run повторить минимальный набор без overlay.
- Только затем рассматривать production changes отдельным PR.

## 8. Что не входит

- Изменение .rfsrf wire format или footer contract.
- Ослабление SHA-256/CRC проверки.
- Переключение глобального integrity backend.
- Перевод всех Runtime операций на новый transaction API.
- Производительная оптимизация decode/load.
- Изменения ветки main или merge без отдельного решения.

## 9. Стартовые baseline

W16.10-B (GTX 1650, Pythia-1.4B, три paired runs):
- GPU chunk-SHA Target hash median: 0.18795 s.
- Strict readback Target hash median: 2.14994 s.
- GPU Target D2H: 0 bytes; strict readback: 2,417,205,248 bytes.
- Target switch median: 9.15265 s vs 9.86969 s.
- All three runs per backend passed integrity and token parity.
- Full subprocess median: 111.909 s vs 112.174 s; difference small.
- These are instrumented diagnostic measurements, not production performance claims.

W16.10-C:
- Deferred parameter initialization experiment: 57.83x builder-only speedup (one standard reference build vs three measured candidate runs).
- 292/292 parameters, 72/72 archived structural buffers, derived root RoPE checks and inference parity passed.
- This does not establish transaction atomicity; it is separate evidence.

## 10. Exit criteria

W16.10-D may be marked **EXPERIMENTAL PASS** only when:
- source audit identifies the real commit boundary;
- all required deterministic fault cases are executed or explicitly justified as not applicable;
- every pre-commit failure preserves Base;
- post-commit cleanup failure preserves Target active state;
- no partial Target is ever observable;
- resources and workers are accounted for;
- normal switch after each injected failure passes integrity and inference parity;
- raw reports are archived and reviewed.

Until then the status remains **DESIGN / NOT RUN**.


## 11. Результат D-A: source audit

Подробный аудит: [W16.10-D Source Audit](W16_10_D_SOURCE_AUDIT_RU.md).

Аудит доступного baseline подтвердил, что текущая реализация является синхронным диагностическим runner, а не serving Runtime с единым `active_version` и модельным commit pointer. W16.5, W16.7 и W16.8 фиксируют результат на уровне отдельного параметра. При исключении на более позднем параметре ранее успешно изменённые параметры не откатываются общим model-level rollback. В W16.8 при сбое внутри XOR ring откатывается текущий параметр; W16.9 добавляет отдельную post-apply проверку метрик, отказ в которой требует явного теста судьбы текущего Target и его trust token.

Также найдены два независимых concurrency риска: module-global состояние/временные monkeypatch в W16.7–W16.9 не защищены общей блокировкой; Reader не синхронизирует независимые одновременные операции над file cursor, LRU и stats. Встроенный decode worker path читает encoded payload в вызывающем потоке последовательно, поэтому обычное использование decoder pool не следует путать с concurrent Reader access.

**Коррекция применимости D-матрицы:**
- D01 применим к текущему Reader. Для D02 и D03 нужно пересчитывать footer модифицированной тестовой копии, иначе сработает только общий footer check.
- D09 пока тестирует только фазовый abort: публичного cancellation API нет.
- D10 и D14 не имеют текущего model transaction commit seam/counter; не объявлять PASS до появления такого seam.
- D12 пока относится к cleanup runner, который swallowing cleanup exception должен начать отражать как warning; post-commit semantics отложить до появления общего commit boundary.
- D13 — приоритетная fault injection на границе после W16.8 success, но до завершения post-apply проверки W16.9.

D-A считается завершённым **для доступного source snapshot**. Поскольку бинарные payload-файлы RAR не были декодированы побайтно, перед привязкой fault hooks к точным строкам требуется контрольная сверка с рабочими исходниками из архива. Runtime code, archive format и глобальные defaults не менялись. W16.10-D остаётся **IMPLEMENTATION REQUIRED / NOT RUN**.


## 12. D-B CPU characterization probes

Реализованы:
- `experiments/w16_10_runtime_hardening/w16_10_d_cpu_probes.py`
- `experiments/w16_10_runtime_hardening/RUN_W16_10_D_CPU_PROBES.bat`

Две синтетические CPU probes вызывают реальный W16.7 orchestration loop и W16.9 post-apply wrapper seam. Per-tensor apply и нижний W16.8 successful-return boundary контролируются stub-инъекциями, чтобы изолировать именно две проверяемые границы без открытия пользовательского архива и без CUDA. Скрипт пишет JSON с source module SHA-256 и пост-fault state.

Запуск на Windows: выполнить `RUN_W16_10_D_CPU_PROBES.bat` из каталога `experiments\w16_10_runtime_hardening`. При необходимости поправить в BAT `PY` и `RFS2_SOURCE_ROOT` под локальные каталоги. Ожидаемый exit code 0 означает, что оба известных failure mode воспроизведены, но отчёт явно помечается `fault_matrix_pass=false`.

**Текущий статус:** D-A source audit COMPLETE; D-B harness IMPLEMENTED / NOT EXECUTED. Мы не утверждаем, что скрипт был запущен на машине пользователя или что D13 уже исправлен. Следующий шаг после получения JSON — проверить результаты и решить, где вводить минимальную транзакционную границу либо явную discard-on-failure семантику.


## 13. D-B CPU characterization — фактический запуск

**Дата запуска:** 2026-12-17 (локальная машина пользователя, Windows; Python 3.11.9, PyTorch 2.5.1+cu121).  
**Итог:** `REPRODUCED_KNOWN_GAPS_NOT_PASS`, exit code 0, `fault_matrix_pass=false`.

Обе пробы завершились ожидаемым воспроизведением известных failure modes:

| Probe | Фактический результат | Вывод |
|---|---|---|
| D-B-01 — multi-parameter partial update | `REPRODUCED_KNOWN_GAP`; вызовы `first`, `second`; первый параметр после fault `[11.0, 12.0]`, второй `[3.0, 4.0]` | W16.7 orchestration не откатывает параметр, успешно обработанный до исключения на следующем параметре. |
| D-B-02 — D13 post-apply / pre-wrapper-return | `REPRODUCED_KNOWN_GAP`; после fault байты `[42, 42, 42, 42, 42, 42, 42, 42]`; Target trust token сохранён | На проверяемой границе W16.9 exception после имитации успешного нижнего W16.8 apply оставляет Target bytes и Target trust token. |

**Ограничения доказательства:**
- Это две синтетические CPU characterization probes. D-B-01 вызывает реальный W16.7 orchestration loop, но per-tensor W16.6 apply подменён контролируемым stub.
- D-B-02 вызывает реальный W16.9 wrapper seam; успешный нижний W16.8 apply и установка Target trust token моделируются stub-функцией. Это воспроизводит fault boundary, но не заменяет полноценный GPU/integration fault test.
- `cuda_available=true` отражает доступность CUDA в окружении, а не использование GPU этими CPU probes.
- Ни пользовательский `.rfsrf` архив, ни production Runtime source не изменялись; `production_runtime_changed=false`, `archive_modified=false`.
- Исходные модули, загруженные локальным harness, были зафиксированы в JSON по SHA-256. Python 3.11.9, PyTorch 2.5.1+cu121.

**Решение:** D-B CPU characterization выполнена и обе целевые уязвимые границы воспроизведены. Это закрывает только characterization-подзадачу D-B, но **не** D-C matrix execution и **не** D-D acceptance. D01–D14 не считаются пройденными; неприменимые/неподдерживаемые fault points остаются NOT TESTED / NOT APPLICABLE до появления соответствующих API/seam. Следующий инженерный шаг — выбрать и спроектировать безопасную семантику: discard локальной модели после исключения и/или явную model-level transaction/staging boundary; отдельно устранить W16.9 D13 post-apply inconsistency. Никакие production изменения этим запуском не приняты.

## 14. D-C source identity gate — локальные runtime sources

Перед внесением D13 production-source patch были сопоставлены SHA-256 модулей, зафиксированные локальным D-B harness, с содержимым доступного source snapshot `W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt`.

Локальные файлы из D-B report:
- W16.7 `rfs2/w16_7_gpu_delta_runtime.py`: `c9a2ff06045490a58ae1b01769f9cc05920153d0c2c275e21df6c0f97da086ea`
- W16.8 `rfs2/w16_8_gpu_resident_runtime.py`: `1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea`
- W16.9 `rfs2/w16_9_gpu_integrity_runtime.py`: `4e5d065c1f4f6df22fdcda591cad326b67ac9aabd375a917373fe00d90738e39`

Проверка показала, что локальные хэши не совпадают с соответствующими исходниками snapshot даже после нормализации LF и CRLF. Отдельные Python-модули также не доступны как tracked paths в GitHub tree этой ветки; snapshot остаётся только audit baseline, не источником для слепого patch application.

**D-C safety gate:** не вносить patch в локальный Runtime до сверки точных локальных файлов W16.7–W16.9 и связанных unit tests. Следующее действие — передать эти исходники в виде узкого source bundle (только Python runtime/test файлы, без `.rfsrf`, checkpoints, моделей, sidecars и конфигурационных секретов). После проверки bundle создать patch, который:
1. фиксирует rollback context после успешного W16.8 XOR + успешной W16.9 chunk verification;
2. при любом последующем исключении до wrapper return повторно применяет тот же XOR через исходный known-good tiled path;
3. восстанавливает Base trust token с актуальным параметром `_version` только если rollback полностью завершился;
4. удаляет/инвалидирует trust token, если rollback завершился ошибкой, и сохраняет первичное и rollback исключения;
5. очищает временную hash metric для текущего тензора;
6. имеет регрессионные тесты на post-apply exception, успешный rollback и rollback failure.

До прохождения source identity gate D-C implementation остаётся **BLOCKED ON EXACT LOCAL SOURCE REVIEW**. Не считать, что Runtime уже исправлен.
## 15. D13 guarded patch prepared from exact source bundle

Пользовательский bundle `w16_10_d13_source_bundle.zip` получен из `main` и его `source_manifest.json` прочитан. Размер архива — 54,175 bytes, 10 ZIP entries. SHA локальных W16.7/W16.8/W16.9 и W16.9 test file совпадает с манифестом архива:
- W16.7 `c9a2ff06045490a58ae1b01769f9cc05920153d0c2c275e21df6c0f97da086ea`.
- W16.8 `1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea`.
- W16.9 `4e5d065c1f4f6df22fdcda591cad326b67ac9aabd375a917373fe00d90738e39`.
- W16.9 tests `3d1f69fe7a50afbfddf2481068c6d53f1b6e2bab8ff5954a30c46e5232f9790e`.

Изменение подготовлено как guarded local patcher, чтобы не класть непроверенный пользовательский runtime source в GitHub tree:
- `experiments/w16_10_runtime_hardening/w16_10_d13_apply_patch.py`.
- `experiments/w16_10_runtime_hardening/RUN_W16_10_D13_PATCH_AND_TEST.bat`.

Patch заменяет W16.9 `_patch_hashing_apply` и добавляет три CPU regression tests. После успешного W16.8 XOR + W16.9 chunk SHA wrapper сохраняет точные XOR args. При любой последующей ошибке wrapper повторяет прежний W16.8 tiled XOR, проверяет Base SHA через `w167._hash_resident_in_tiles`, и только после этого восстанавливает Base trust token с текущим `data_ptr`, PyTorch `_version` и `device`. При сбое повторного XOR или Base hash readback token удаляется. Временные `_HASH_METRICS[name]` и `_ACTIVE_TENSOR_NAME` очищаются в `finally`.

Тесты покрывают: (1) injected post-apply metrics lookup failure → bytes возвращены на Base, Base token обновлён и валиден; (2) happy path → Target bytes/token сохранены; (3) rollback failure → trust token инвалидирован. Все три теста синтетические CPU-only; `use_cuda=True` проходит через fake tiled/hash functions, CUDA API не вызывается.

Patch application имеет строгие SHA preconditions для W16.7, W16.8, W16.9 и W16.9 tests; создаёт `.w16_10_d13.bak` резервные копии двух изменяемых файлов; меняет файлы атомарно через temp + replace; при mismatch не пишет в исходники. `--check` проверяет наличие маркеров. BAT скачивает commit-pinned patcher, сверяет SHA-256 и запускает `unittest` для W16.9.

**Статус:** exact source identity gate PASSED; D13 patch + tests PREPARED / NOT YET APPLIED OR EXECUTED ON USER MACHINE. Никакие локальные файлы пользователя этим GitHub commit не менялись. До локального прогона нельзя объявлять D13 исправленным. D-B-01 whole-model partial update не входит в этот patch и остаётся отдельным открытым gap; весь D01–D14 matrix остаётся NOT PASS.

## 16. D13 guarded patch — локальное применение и CPU regression acceptance

Пользователь выполнил commit-pinned BAT после исправления ожидаемого SHA-256 patcher. Скачанный patcher прошёл проверку: `6be9316c55aea481c2803a3cfb80e9cf57040cce801a639da2583a2c70bd2287`.

Guarded patcher сообщил `W16.10-D13 patch applied.` Изменены два локальных файла:
- `rfs2/w16_9_gpu_integrity_runtime.py`, post-patch SHA-256: `fbbfeaa30b11ce7f01f9deebb1259754c6567021ebf726f94c4b674fdc57db6b`; исходная копия: `w16_9_gpu_integrity_runtime.py.w16_10_d13.bak`.
- `tests/test_rfs2_w16_9_gpu_integrity.py`, post-patch SHA-256: `7fae19aa289452d116715468727fac98d3dc329f02d0a5ae074572bcb6e52ded`; исходная копия: `test_rfs2_w16_9_gpu_integrity.py.w16_10_d13.bak`.

После patch application запущен W16 Python unittest discovery для W16.9 integrity module. Результат: **14 tests, 0.032 s, OK, exit code 0**. Все 11 прежних тестов прошли, а три новых D13 regression tests прошли:
- `test_post_apply_exception_rolls_back_and_restores_base_trust`;
- `test_rollback_failure_invalidates_resident_trust`;
- `test_successful_apply_keeps_target_and_clears_transient_metrics`.

**Что подтверждено:** локальный W16.9 source patch применён после exact-source SHA guards; три детерминированных CPU regression cases и все прежние W16.9 unit tests прошли. В post-apply exception case тест проверяет возврат bytes к Base и восстановление Base trust; rollback failure приводит к invalidation trust; happy path сохраняет Target.

**Границы доказательства:** три новых теста используют синтетические CPU tensors и fake tiled/hash seams; CUDA kernel/device execution не подтверждён. Это не GPU integration test и не полная проверка fault matrix. D13 считается **PATCHED + CPU REGRESSION TESTS PASSED**, но GPU integration validation остаётся открытой. D-B-01 — partial update нескольких параметров без whole-model rollback — не исправлен этим изменением. Полная D01–D14 acceptance остаётся **NOT PASS / INCOMPLETE**; D09, D10, D12 и D14 требуют API/seams, описанных в матрице.


## 17. D13 GPU integration seam — пользовательский прогон на GTX 1650

Пользователь выполнил commit-pinned GPU integration probe через Windows BAT. Source identity gate прошёл: локальные модули точно совпали с ожидаемыми SHA-256:
- W16.7: c9a2ff06045490a58ae1b01769f9cc05920153d0c2c275e21df6c0f97da086ea.
- W16.8: 1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea.
- W16.9 (после локального D13 patch): fbbfeaa30b11ce7f01f9deebb1259754c6567021ebf726f94c4b674fdc57db6b.

Фактическая среда:
- NVIDIA GeForce GTX 1650, compute capability 7.5 (SM75).
- PyTorch 2.5.1+cu121, CUDA 12.1.
- CUDA Toolkit 12.1 nvcc.exe и MSVC host compiler были обнаружены.
- W16.9 CUDA SHA-256 extension успешно собран/загружен и прошёл known-answer self-test.

**Результаты — все три GPU проверки PASS:**

1. cuda_tiled_xor_roundtrip — W16.8 реальный CUDA tiled XOR обработал 196,731 bytes с tile 32 KiB: 7 tiles вперёд и 7 назад. Полученные Target и восстановленный Base совпали с точными CPU byte-oracle SHA-256. Ring сообщил 0 внутренних D2H bytes; отдельная проверка oracle читала результат обратно на CPU.
2. d13_gpu_successful_target_path — нормальный путь через W16.9 wrapper оставил точные Target bytes, прошёл GPU SHA-256 для 13 чанков, сохранил Target trust token и очистил transient metrics.
3. d13_gpu_post_apply_fault_rollback — fault был внедрён после Target chunk verification и установки Target trust token. D13 реально выполнил обратный W16.8 CUDA XOR, затем W16.7 tiled GPU-to-pinned-host Base SHA-256 readback. Base восстановлен байт-в-байт; SHA-256 совпал; Base trust token восстановлен и прошёл проверку _trusted_base_matches; transient metrics и active tensor context очищены.

Контрольные SHA-256 тестового payload:
- Target: 2aef3e5ade70510c61e1433e7e5f805a07624be8893388ab7603b300d11955d6.
- Base: 1308398e426e4c955c1d4d2b7f78a729acba1f27f32099c61bbf7fa39360ced5.

Итоговый report: PASS_GPU_D13_INTEGRATION_SEAM, exit code 0.

**Точная граница доказательства:** W16.7/W16.8/W16.9 и CUDA операции исполнялись реально на GTX 1650. Reader metadata/footer flag и результат Delta decoder были синтетическими; тест не открывал настоящий .rfsrf archive и не проверял full end-to-end graph/reader/decode path. Ни runtime source, ни архив не изменялись этим GPU probe.

**Обновлённая оценка:** D13 теперь подтверждён на трёх уровнях: guarded local patch application, 14/14 W16.9 CPU unit tests, и targeted GPU integration seam на SM75. Это закрывает целевую D13 post-apply rollback boundary в пределах проверенного seam. Это не означает, что прошла вся D01–D14 fault matrix: D-B-01 whole-model partial update остаётся открытым; concurrency/cancellation/whole-model transaction и прочие отсутствующие API/seams не получают PASS от этого теста. Следующий отдельный этап — D-C/D-D fault matrix и проектирование model-level failure semantics.


## 18. D-B-01 — проект model-level failure rollback

### 18.1. Подтверждённая структура update path

Точный source bundle показывает две разные границы:
- W16.6 `_apply_recursive_delta_to_parameter` создаёт host/pinned staging для одного параметра, проверяет входной Base SHA-256, декодирует XOR/replace leaves, проверяет Target SHA-256 и только затем выполняет один commit copy. Это **per-tensor** validation/commit boundary.
- W16.7 `_adaptive_apply_version_to_model` последовательно обходит `model.named_parameters()`, вызывает W16.8/GPU путь либо W16.6 fallback и добавляет tensor report после успешного возврата helper. При исключении на следующем параметре уже выполненные предыдущие per-tensor commits остаются в model storage. Общего model-level rollback в этой функции нет.

W16.7 CPU fallback использует W16.6 с обратимо направляемыми аргументами версии; W16.9 D13 wrapper относится к GPU provenance path и не должен переиспользоваться для восстановления через W16.6 fallback.

### 18.2. Предпочтительный вариант: logical reverse journal

Не рекомендуется делать безусловный полный clone модели в VRAM/RAM: для крупной FP16 модели это удваивает resident footprint и может сделать переход невозможным на GPU с 4 GiB.

Предпочтительная гипотеза — transaction journal без копирования весов:
1. До первого изменения параметра заранее построить reverse plan для **каждого** параметра через `_collect_target_leaf_groups(reader, name, target_version, base_version)`. Проверить split geometry, shapes, dtype, roots и наличие обратимых leaf operations. Если preflight хотя бы одного параметра не прошёл, отклонить транзакцию **до первого commit**.
2. Во время прямого прохода вести ordered journal: текущий in-flight tensor плюс список tensor names, per-tensor commit которых подтвердился. Сохранять Base/Target SHA-256 и исходный Base trust token, но не копировать весь tensor payload.
3. При исключении обходить journal в обратном порядке. Для каждого кандидата классифицировать resident state:
   - SHA == Base: tensor не был изменён либо уже восстановлен; пропустить.
   - SHA == Target: вызвать реальный W16.6 helper в обратном направлении `base=target_version, target=base_version`. W16.6 сверит Target перед восстановлением и Base перед commit.
   - SHA не совпал ни с Base, ни с Target: считать tensor повреждённым и прекращать rollback с fail-closed статусом.
4. После обратного прохода проверить Base SHA всех параметров транзакции и восстановить только те trust tokens, которые существовали до транзакции, обновив `data_ptr`, PyTorch `_version` и `device`.
5. Если любой rollback шаг или финальная проверка не прошли: удалить все trust tokens модели, выставить model state `POISONED`, не разрешать повторный update/inference на этом объекте и потребовать discard/reinitialize.
6. При полном rollback вернуть состояние Base и выбросить исходное исключение как `transaction_aborted_rolled_back`, добавив имена восстановленных параметров и время rollback.

Для обратного восстановления следует использовать W16.6 verified host/pinned path, даже если прямой переход использовал W16.8/W16.9 GPU XOR. Это намеренный failure-only fallback: W16.9 sidecar содержит chunk hashes прямого Target и не должен ошибочно применяться к Base как к ожидаемому Target.

### 18.3. Reverse topology gate — обязательное условие

`_collect_target_leaf_groups` использует операцию **target node** для определения преобразования. Поэтому направленный обход нельзя без проверки считать симметричным для любого допустимого graph:
- При одинаковой split geometry на Base/Target split roots обратный проход может представить Base leafs как replacement leaves.
- При Base root SPLIT и Target root XOR на весь tensor прямой обход корректен, но обратный `_collect_target_leaf_groups` отклоняется: reverse Target SPLIT не paired с reverse Base SPLIT.

Следовательно, reverse plan для всех параметров должен быть построен до мутаций. Если текущий builder не гарантирует совместимую геометрию для всех версий, нужны либо другой Base materialization path, либо disk-backed undo snapshot для таких graph; нельзя обходить preflight и надеяться на rollback после partial commit.

### 18.4. In-flight tensor и границы гарантии

Даже W16.6 single-copy commit может выдать исключение после начала host-to-device commit/synchronization. Поэтому текущий in-flight tensor также входит в recovery journal. Перед обратным применением требуется SHA-классификация Base/Target/unknown; partial/corrupt bytes означают POISONED, а не предположение, что per-tensor helper обязательно оставил Base.

Эта схема даёт failure atomicity на границе завершения функции при единственном синхронном updater. Она **не** обеспечивает isolation/atomic visibility для параллельного inference reader во время самого перехода. Для serving Runtime дополнительно понадобятся model update lock или generation/active-model publication boundary; D10/concurrency остаётся отдельной задачей.

### 18.5. Подготовленная feasibility probe

Добавлены:
- `experiments/w16_10_runtime_hardening/w16_10_db01_reverse_rollback_probe.py`
- `experiments/w16_10_runtime_hardening/RUN_W16_10_D_B01_REVERSE_ROLLBACK_PROBE.bat`

Probe проверяет exact local SHA-256 W16.5–W16.9 и использует реальные W16.7 orchestration и W16.6 per-tensor apply на небольшом CPU synthetic graph/reader. Сценарии:
- fault до commit второго параметра → reverse restore первого;
- fault после commit второго → reverse restore второго и первого в обратном порядке;
- намеренно несовместимая reverse topology → отказ preflight до mutation;
- недоступный Base leaf во время rollback → очистка всех trust tokens и fail-closed POISONED status.

Synthetic reader/graph и payloads не являются настоящим .rfsrf; probe не меняет production source и не использует CUDA. Он подтверждает feasibility обратной per-tensor реконструкции и семантику fail-closed для тестовой модели, но **не** доказывает полную Runtime transaction.

**Статус:** D-B-01 failure mechanism подтверждён; reverse rollback design сформулирован; feasibility probe PREPARED / NOT YET EXECUTED. Production W16.7 не изменён. До пользовательского результата probe и отдельного patch review D-B-01 остаётся OPEN.


## 19. D-B-01 reverse-graph feasibility — пользовательский результат

Пользователь запустил `w16_10_db01_reverse_rollback_probe.py` на локальных исходниках W16.5–W16.9. Все source identity hashes совпали с ожидаемыми. Среда: Python 3.11.9, PyTorch 2.5.1+cu121, CPU-only probe; CUDA не инициализировалась.

Результаты:
- `reverse_topology_preflight`: PASS — прямой Base SPLIT → Target XOR-root допустим, но обратный collector отклонил маршрут до mutation: `Target SPLIT is not paired with Base SPLIT`.
- `fault_before_second_commit`: PASS_RESTORED_BASE — первый параметр восстановлен; второй остался Base; все параметры byte-exact Base; 3 Base trust tokens валидны.
- `fault_after_second_commit`: PASS_RESTORED_BASE — оба параметра восстановлены в обратном порядке `second → first`; все параметры byte-exact Base; trust tokens валидны.
- `rollback_failure_invalidates_all_trust`: PASS_FAIL_CLOSED_POISONED — Base leaf был намеренно удалён из synthetic reader cache; reverse apply не смог прочитать payload, модель переведена в POISONED, все trust tokens очищены.

Final status: `PASS_REVERSE_ROLLBACK_FEASIBILITY`, exit code 0.

Это подтверждает, что для preflight-совместимой topology реальные W16.7 orchestration + W16.6 reverse per-tensor apply способны восстановить несколько уже committed параметров без snapshot полного model weights. Отдельно подтверждено fail-closed поведение при невозможности выполнить reverse decode. Probe synthetic CPU; настоящий .rfsrf и CUDA не использовались.

## 20. W16.7 model-level rollback — guarded patch подготовлен

Добавлены:
- `experiments/w16_10_runtime_hardening/w16_10_db01_apply_patch.py`
- `experiments/w16_10_runtime_hardening/RUN_W16_10_D_B01_MODEL_TRANSACTION_PATCH_AND_TEST.bat`
- после применения patcher создаёт `tests/test_rfs2_w16_10_model_transaction.py`.

Guarded patcher:
- допускает изменение только при точном исходном SHA W16.7 и supporting SHA W16.5/W16.6/W16.8/W16.9 + текущего W16.7 regression test;
- компилирует patched W16.7 и новый regression module **до** создания backup/записи файлов;
- создаёт `w16_7_gpu_delta_runtime.py.w16_10_db01.bak`;
- заменяет per-model apply на transaction wrapper, сохраняя исходный алгоритм как `_adaptive_apply_version_to_model_nontransactional`.

Wrapper до первого commit строит reverse-plan для каждого параметра. Вперёд он запускает существующий W16.7 loop, журналируя каждый CPU/GPU per-tensor attempt. При exception восстанавливает dispatch hooks, обходит попытанные параметры в reverse order, классифицирует текущие bytes по Base/Target SHA-256 и для Target вызывает W16.6 reverse apply. После прохода повторно проверяет Base hashes и восстанавливает только ранее существовавшие Base trust tokens с обновлёнными pointer/version/device. Если состояние unknown или любой reverse step/verification не удался, trust map очищается и модель получает `POISONED`; дальнейший W16.7 version apply на этом объекте запрещается.

Recovery deliberately uses W16.6 host-staged verified path even when forward tensor used W16.8/W16.9 GPU XOR. Это failure-only cost; полная копия модели в VRAM не создаётся.

### Границы гарантии и до-применения статус

- Reverse preflight проверяет graph topology/leaf routing до commit, но не материализует все Base payloads заранее. При corruption/missing payload во время rollback модель fail-closed POISONED.
- Rollback обеспечивает failure atomicity **на выходе из синхронного вызова** для одного updater; это не atomic visibility для параллельных inference readers и не concurrency lock.
- POISONED означает, что caller обязан отбросить/reinitialize model. Данный patch не создаёт serving-level model publication/reader gate.
- D09 cancellation, D10 concurrency, D12 cleanup и D14 duplicate commit не закрываются этим изменением.

**Актуальный статус после локального прогона:** reverse rollback feasibility PASSED; guarded W16.7 patch локально APPLIED. Пользовательский BAT подтвердил компиляцию, существующие W16.7 regression tests `10/10 PASS` и новые D-B-01 transaction tests `4/4 PASS`. Это подтверждает patch + synthetic CPU regression suite. Последующий GPU integration probe также завершился PASS на NVIDIA GTX 1650; подробности зафиксированы ниже. Полный путь через настоящий файл `.rfsrf` ещё не проверен.

Подготовлена отдельная GPU integration probe: `experiments/w16_10_runtime_hardening/w16_10_db01_gpu_integration_probe.py`, runner `experiments/w16_10_runtime_hardening/RUN_W16_10_D_B01_GPU_INTEGRATION.bat` и план `experiments/w16_10_runtime_hardening/W16_10_D_B01_GPU_INTEGRATION_PLAN_RU.md`. Она использует реальную CUDA-память, настоящий W16.7 tiled XOR и W16.6 reverse host-staged recovery, но синтетический in-memory graph/Reader. Пользовательский отчёт завершился `PASS_GPU_D_B01_TRANSACTION_INTEGRATION`.

Production source patch остаётся локальным изменением пользователя; probe не меняет source/checkpoints/archives. Ветка `main` не менялась. CPU + GPU синтетические acceptance-сценарии D-B-01 пройдены; полноценная проверка Reader/Decoder/Runtime через настоящий `.rfsrf` остаётся следующим этапом. Не считать этим закрытыми D09/D10/D12/D14 или атомарную видимость для concurrent inference.

### GPU integration harness — исправление первой ошибки сборки fixture

Первый пользовательский запуск GPU probe завершился до вызова CUDA XOR: `UnboundLocalError` при изменении `offset` во вложенном `GpuModel.__init__`. Это была ошибка Python closure в тестовом harness, не ошибка W16.7/W16.6 и не результат runtime integration.

Harness исправлен добавлением `nonlocal offset` в `GpuModel.__init__`; BAT перепривязан к новому commit-pinned probe. Пользовательский повторный запуск нужен. Первый FAIL не засчитывается как GPU runtime failure и не как PASS. После исправления пользователь повторил запуск; второй отчёт завершился PASS (см. ниже).

Дополнительно проверен исходный W16.6 helper: при CUDA-параметре и `pinned_buffer=None` он выполняет pageable D2H, проверку Base SHA, сборку/проверку Target на CPU в host staging и синхронизированный H2D commit. Это выбранный аварийный recovery route в D-B-01 probe.


### W16.10-D-B01 — реальный CUDA transaction integration PASS

Дата пользовательского отчёта UTC: 2026-12-18T04:30:03.258061+00:00.
Окружение: Python 3.11.9, PyTorch 2.5.1+cu121, CUDA build 12.1, NVIDIA GeForce GTX 1650, SM75, 4,294,508,544 bytes VRAM.

Source identity gate PASS:
- W16.5: `ed8faed53611b33247999ed9616dafdaf502443ae90955cad723194c93cc8540`
- W16.6: `e1e3c735ce57159d0aded8066a70d8e45300a577539c7c542c97dad6d91e9d44`
- patched W16.7: `1b84a82aa6a4f745c53d1c24f66597e8f866179130f7d3e7c64ec99f4537c061`
- W16.8: `1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea`
- W16.9: `fbbfeaa30b11ce7f01f9deebb1259754c6567021ebf726f94c4b674fdc57db6b`
- W16.7 test: `9c4e0b7acafd3ad12a475e4ed81b24aa02c60d4a27492dadff3a4949fb510022`
- D-B-01 test: `b9b9015b1d65f2fbb0328f849826809ffa5233a7b12f15c4df80d48232a02379`

**Target commit subtest:** 2 CUDA parameters, 4 tiled XOR kernels, tile size 1,048,576 bytes, total GPU XOR bytes 4,194,304, CPU fallback 0. Both observed Target SHA-256 values exactly matched expected values; both Target trust tokens valid; model state `ACTIVE_TARGET`.

**Injected post-commit fault:** fault fired after both GPU Target commits. W16.6 reverse host-staged recovery ran in order `second → first`. Both resident parameters matched their expected Base SHA-256 exactly; both Base trust tokens were restored; final model state `RESTORED_BASE`; original injected exception carried `rfs2_transaction_status = RESTORED_BASE`.

Overall: `PASS_GPU_D_B01_TRANSACTION_INTEGRATION`, exit code 0.

**Proof boundary:** actual CUDA parameter storage, actual W16.7 tiled CUDA XOR, actual W16.6 reverse recovery. The Recursive Family graph/Reader is synthetic and in-memory; no actual .rfsrf was opened. W16.9 custom CUDA chunk-hash overlay was not exercised. Concurrent inference visibility was not tested. No checkpoint/archive or production source was modified by the probe.

**Interpretation:** D-B-01 now has positive synthetic CPU tests (4/4), existing W16.7 regressions (10/10), and a positive real-GPU transaction integration test. Next validation boundary is a genuine on-disk .rfsrf Reader→leaf decoder→W16.7 GPU apply→W16.6 rollback path. This result does not imply full W16.10-D matrix completion.

### Следующий acceptance probe — on-disk RFSRF → Reader → GPU → rollback

После PASS synthetic real-GPU integration подготовлен отдельный тест полного on-disk тракта:
- experiments/w16_10_runtime_hardening/w16_10_db01_on_disk_rfsrf_gpu_probe.py
- experiments/w16_10_runtime_hardening/RUN_W16_10_D_B01_ON_DISK_RFSRF_GPU_INTEGRATION.bat
- experiments/w16_10_runtime_hardening/W16_10_D_B01_ON_DISK_RFSRF_GPU_INTEGRATION_RU.md

Проба создаёт временный .rfsrf штатным RFSRecursiveFamilyWriter из двух синтетических пар Base/Target. Контент построен как псевдослучайный Base и сжимаемый периодический Delta, чтобы Writer выбрал XOR; до продолжения проверяется наличие минимум четырёх Target XOR leaf и отсутствие FULL leaf в fixture.

Затем штатный RFSRecursiveFamilyReader(verify_footer=True) открывает файл и валидирует footer/manifest/graph. cache_bytes=0 отключает Reader cache, чтобы W16.7 forward decode и W16.6 reverse recovery физически читали payload leaves с диска. Проверяются ненулевые encoded payload bytes и leaf decode counters. После Target apply и fault rollback вызывается reader.verify_all() для обеих версий.

Скрипт/runner закреплены commit-pinned. Пользовательское выполнение ещё ожидается. Архив помещён в Python TemporaryDirectory и удаляется после пробы; пользовательские checkpoints/archives и production source не изменяются.

Этот тест закрывает on-disk Reader/Decoder integration только при пользовательском PASS. Он всё ещё не проверяет W16.9 CUDA chunk-hash overlay, concurrent inference visibility, отмену операций, updater concurrency или всю D01–D14 matrix.

### W16.10-D-B01 — on-disk RFSRF + GPU transaction integration PASS

Пользовательский отчёт: `PASS_ON_DISK_RFSRF_GPU_TRANSACTION_INTEGRATION`, exit code 0, UTC 2026-12-18T04:42:15.626671+00:00.

Проверенная среда: Python 3.11.9; NumPy 1.26.4; PyTorch 2.5.1+cu121; CUDA 12.1; NVIDIA GeForce GTX 1650; SM75; 4,294,508,544 bytes VRAM.

**Source identity gate:** все семь ожидаемых локальных SHA совпали для W16.5, W16.6, patched W16.7, W16.8, W16.9, W16.7 tests и D-B-01 tests. Patched W16.7 SHA: `1b84a82aa6a4f745c53d1c24f66597e8f866179130f7d3e7c64ec99f4537c061`.

**Фактический on-disk archive:** штатный `RFSRecursiveFamilyWriter` создал временный `.rfsrf`, `archive_sha256 = 488ae92eeb50c9a50b84b05cf8b0c4cac4dfb467d9a0b4b804b41fce0d95b150`; размер 4,238,171 bytes; payload 4,233,369 bytes; 2 tensors; 4 XOR nodes; 4 SPLIT nodes; 4 Base regions; 4 Target XOR leaves; 0 Target FULL leaves. Файл был во временном каталоге и удалён после run.

**Production Reader:** открыл настоящий файл с `verify_footer=True`; footer и manifest валидированы; две версии `base`/`target`, два tensor entries; node_count 16; `cache_limit_bytes = 0`. В Target apply с диска прочитано 39,065 encoded Delta bytes и декодировано 4 leaves. W16.7 выполнил 2 GPU XOR tensors, 4 CUDA kernels, tile 1 MiB, всего 4 MiB GPU XOR, CPU fallback 0. Оба Target SHA-256 совпали с expected.

**Fault/rollback:** injected exception после двух успешных GPU Target commits. W16.6 reverse host-staged recovery выполнил `second → first`. Оба Base SHA-256 совпали с эталонами, точные Base bytes подтверждены, восстановлено 2 trust tokens, model state `RESTORED_BASE`, exception status `RESTORED_BASE`. Во время fault apply Reader декодировал с диска 8 leaves.

**Reader.verify_all():** PASS для обеих версий; Base — 2 tensors / 4,194,304 logical bytes; Target — 2 tensors / 4,194,304 logical bytes. Footer verified; total leaf decode count 20; cache hits 0; decoded raw bytes 20,971,520.

**Proof boundary:** этот результат подтверждает production Writer → реальный временный `.rfsrf` → production Reader/footer/manifest → on-disk leaf decode → W16.7 GPU XOR → injected fault → W16.6 reverse recovery → Reader.verify_all. Tensor payloads остаются синтетическими. Не проверены W16.9 CUDA chunk-hash overlay, concurrent inference visibility, concurrent updater requests, cancellation и вся D01–D14 matrix.

**Итог D-B-01:** synthetic CPU regressions 4/4, прежние W16.7 regressions 10/10, GPU in-memory integration PASS и on-disk RFSRF/GPU integration PASS. Следующий этап — оставшаяся fault matrix W16.10-D, начиная с безопасных on-disk reader corruption/I/O/decode cases. Не заявлять полную W16.10-D acceptance.

### W16.10-D-B01 — on-disk RFSRF + GPU transaction integration PASS

Пользовательский отчёт: `PASS_ON_DISK_RFSRF_GPU_TRANSACTION_INTEGRATION`, exit code 0, UTC 2026-12-18T04:42:15.626671+00:00.

Проверенная среда: Python 3.11.9; NumPy 1.26.4; PyTorch 2.5.1+cu121; CUDA 12.1; NVIDIA GeForce GTX 1650; SM75; 4,294,508,544 bytes VRAM.

**Source identity gate:** все семь ожидаемых локальных SHA совпали для W16.5, W16.6, patched W16.7, W16.8, W16.9, W16.7 tests и D-B-01 tests. Patched W16.7 SHA: `1b84a82aa6a4f745c53d1c24f66597e8f866179130f7d3e7c64ec99f4537c061`.

**Фактический on-disk archive:** штатный `RFSRecursiveFamilyWriter` создал временный `.rfsrf`, `archive_sha256 = 488ae92eeb50c9a50b84b05cf8b0c4cac4dfb467d9a0b4b804b41fce0d95b150`; размер 4,238,171 bytes; payload 4,233,369 bytes; 2 tensors; 4 XOR nodes; 4 SPLIT nodes; 4 Base regions; 4 Target XOR leaves; 0 Target FULL leaves. Файл был во временном каталоге и удалён после run.

**Production Reader:** открыл настоящий файл с `verify_footer=True`; footer и manifest валидированы; две версии `base`/`target`, два tensor entries; node_count 16; `cache_limit_bytes = 0`. В Target apply с диска прочитано 39,065 encoded Delta bytes и декодировано 4 leaves. W16.7 выполнил 2 GPU XOR tensors, 4 CUDA kernels, tile 1 MiB, всего 4 MiB GPU XOR, CPU fallback 0. Оба Target SHA-256 совпали с expected.

**Fault/rollback:** injected exception после двух успешных GPU Target commits. W16.6 reverse host-staged recovery выполнил `second → first`. Оба Base SHA-256 совпали с эталонами, точные Base bytes подтверждены, восстановлено 2 trust tokens, model state `RESTORED_BASE`, exception status `RESTORED_BASE`. Во время fault apply Reader декодировал с диска 8 leaves.

**Reader.verify_all():** PASS для обеих версий; Base — 2 tensors / 4,194,304 logical bytes; Target — 2 tensors / 4,194,304 logical bytes. Footer verified; total leaf decode count 20; cache hits 0; decoded raw bytes 20,971,520.

**Proof boundary:** этот результат подтверждает production Writer → реальный временный `.rfsrf` → production Reader/footer/manifest → on-disk leaf decode → W16.7 GPU XOR → injected fault → W16.6 reverse recovery → Reader.verify_all. Tensor payloads остаются синтетическими. Не проверены W16.9 CUDA chunk-hash overlay, concurrent inference visibility, concurrent updater requests, cancellation и вся D01–D14 matrix.

**Итог D-B-01:** synthetic CPU regressions 4/4, прежние W16.7 regressions 10/10, GPU in-memory integration PASS и on-disk RFSRF/GPU integration PASS. Следующий этап — оставшаяся fault matrix W16.10-D, начиная с безопасных on-disk reader corruption/I/O/decode cases. Не заявлять полную W16.10-D acceptance.

### Следующая волна D-C — on-disk Reader corruption / I/O / decode worker

После on-disk RFSRF/GPU transaction PASS подготовлен отдельный runner:
- `experiments/w16_10_runtime_hardening/w16_10_d_reader_worker_faults_probe.py`
- `experiments/w16_10_runtime_hardening/RUN_W16_10_D_READER_WORKER_FAULT_PROBES.bat`
- `experiments/w16_10_runtime_hardening/W16_10_D_READER_WORKER_FAULT_PROBES_RU.md`

Он проверяет пять применимых случаев на временном архиве production Writer:
- D01: footer corruption; Reader должен отклонить archive при open.
- D02: encoded payload corruption в отдельной копии с пересчитанным footer; Reader open проходит, leaf decode обязан отказать.
- D03: подмена leaf raw SHA descriptor в manifest-копии с пересчитанным footer; Reader open проходит, leaf decode обязан отказать.
- D07: injected short read через файловый proxy; decode прерывается, Reader закрывается.
- D08: decoder-worker exception на втором параметре реального on-disk GPU switch после успешного Target commit первого; transaction wrapper обязан восстановить first через W16.6, оставить second в Base, дождаться завершения workers и восстановить Base trust tokens.

D01–D03 corruptions применяются только к временным copies. D08 использует real CUDA W16.7/W16.6 и настоящий Reader с cache=0. Исходный archive fixture после тестов проверяется по SHA. Потребительские archives/checkpoints и production source не меняются.

Статус: D01/D02/D03/D07/D08 и D05/D06 USER RUN PASS (2026-12-18); D04 BLOCKED по MSVC PATH, retry harness подготовлен. D09–D12/D14 требуют недостающих API/seams и должны классифицироваться явно, не как PASS.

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

**USER RUN COMPLETE — D04/D05/D06: PASS.** Report timestamp: `2026-12-18T07:23:00.793263+00:00`; all pinned source identities matched. Environment: Python 3.11.9, PyTorch 2.5.1+cu121, CUDA build 12.1, GTX 1650 SM75.

- **D04 PASS:** real compiled CUDA SHA extension loaded and KAT passed. The injected failure occurred once at the `sha256_chunks` dispatch boundary after self-test. Tiled XOR first produced the expected Target hash and then restored exact Base hash. `final_base_exact=true`; trust token invalidated as expected (`no_trusted_source_hash`); Reader `verify_all()` passed. No illegal native memory access was induced.
- **D05 PASS:** deterministic CUDA tile allocation OOM disabled GPU XOR and both tensors used W16.6 fallback; both Target hashes exact; Reader verification passed. Not a physical full-VRAM exhaustion test.
- **D06 PASS:** first real CUDA Target commit preceded injected host Delta-buffer `MemoryError`; rollback `second → first`; both Base hashes exact; two trust tokens restored; model `RESTORED_BASE`; Reader verification passed.

Overall `PASS_D04_D05_D06`, exit code 0. This supersedes the earlier 06:02 UTC report where D04 was blocked by compiler discovery. The C1189 conforming-preprocessor build blocker was also cleared in the successful retry.

**Applicable D01/D02/D03/D07/D08 plus D04/D05/D06 now have user-run PASS evidence.** The full W16.10-D matrix remains INCOMPLETE: D09–D12/D14 need public cancellation/commit/concurrency/cleanup/idempotence seams; D13 and D-B-01 have narrower separately documented scope. Do not mark the entire D matrix accepted.


## D09/D10 isolated coordinator prototype — host test result (2026-12-18)

A standard-library-only prototype was added under \`experiments/w16_10_runtime_hardening/\` because the runtime package files under \`rfs2/\` are not tracked in this branch tree and could not be safely patched/reviewed here. Files:
- \`w16_10_d_transaction_coordinator_prototype.py\`
- \`test_w16_10_d_transaction_coordinator.py\`
- \`RUN_W16_10_D_D09_D10_COORDINATOR_PROTOTYPE.bat\`
- \`W16_10_D_D09_D10_COORDINATOR_PROTOTYPE_RU.md\`

Authoring-host test execution: Python 3.13.5; 6/6 test methods passed, exit code 0. D09 tests cover cancellation checkpoints after decode/apply/integrity, work-lease draining before staging release, and fail-closed cleanup failure with staging retained for diagnosis. D10 tests cover cancel-wins, commit-wins, and a barrier-driven cancel/commit contention test over 16 fresh coordinators without sleep-based timing.

**Scope boundary:** this is prototype-only host CPU evidence. It is not yet run in the user's Windows/Python 3.11.9 environment, is not integrated with W16.5–W16.9, does not pin executor/inference generation leases, and does not prove serving-level atomic publication. Production D09/D10 remain NOT ACCEPTED until Windows validation and reviewed serving/runtime integration. D11/D12/D14 remain NOT IMPLEMENTED / NOT TESTED.


## D09/D10 Windows prototype validation and D11 generation lease prototype — 2026-12-18

User-run D09/D10 JSON timestamp 2026-12-18T07:38:32.098588+00:00: **PASS_D09_D10_COORDINATOR_PROTOTYPE**, 6/6, zero failures/errors, exit 0. This verifies the isolated standard-library prototype on the target Windows/Python 3.11.9 environment; it does not constitute production Runtime/serving acceptance.

A subsequent isolated D11 prototype increment adds expected-generation CAS for concurrent switch requests, generation leases, and retired-generation tracking. Four D11 tests were added (same-base concurrent requests have one winner; old generation stays pinned until lease release; leased reader sees one generation across publication; stale request can rebase). The 10-test runner is prepared; D11 remains USER RUN REQUIRED / NOT ACCEPTED. Published payload immutability remains a caller contract; executor lease integration and concurrent Reader operations are not covered. D12 destruction/retry queue and D14 idempotent commit remain open.


## D09/D10/D11 user Windows prototype result — 2026-12-18

The user-run JSON report at 2026-12-18T07:44:26.280963+00:00 returned \`PASS_D09_D10_D11_COORDINATOR_PROTOTYPE\`, 11/11 tests, zero failures/errors, exit code 0. This includes D09 cancel/drain/cleanup, D10 cancel/commit arbitration, and D11 expected-generation CAS, old-generation pinning, consistent leased snapshot, stale-request rebase and concurrent idempotent lease close.

Scope remains an isolated standard-library prototype only: no production Runtime changes, no W16.5–W16.9 integration, no Executor snapshot/lease integration, no proof of immutable PyTorch tensor storage, and no concurrent Reader I/O/cache test. D09–D11 are prototype-level PASS; production acceptance remains open pending actual serving/executor integration. D12 retirement cleanup and D14 duplicate-commit idempotency remain next.


## D12/D14 prototype implementation status — 2026-12-18

After the user's D09/D10/D11 Windows prototype PASS (11/11), an isolated D12/D14 extension was added:
- D12 post-commit old-generation cleanup is attempted outside the publication lock and only after lease count reaches zero; failures retain the generation and callback, expose attempt/error metadata, and can be retried without undoing Target commit.
- D14 stores one process-local CommitOutcome by transaction ID; duplicate commit returns the same result without incrementing commit count; request fingerprint binds expected Base generation, Target version and mandatory caller-supplied request/content fingerprint when a transaction ID is explicit; mismatched reuse raises TransactionIdCollision.
- New combined probe reruns all D09/D10/D11 tests and adds D12 cleanup fail/retry, cleanup deferred by active lease, no-callback retirement, duplicate commit, concurrent duplicate commit, and ID collision cases.

Combined Windows BAT and report harness are prepared. D12/D14 have NOT been run yet. Expected suite: 19 methods. Process-restart exactly-once is not claimed; payload immutability, production Executor integration and concurrent Reader I/O remain outside prototype scope.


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
