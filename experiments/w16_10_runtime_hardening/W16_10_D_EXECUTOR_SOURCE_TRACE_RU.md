# W16.10-D — Executor Source Trace

**Статус:** trace runner подготовлен; требуется запуск на локальном рабочем дереве пользователя.  
**Ветка:** \`rfs2/w16-10-d-fault-hardening\`  
**Scope:** read-only AST/source inspection; без импорта RFS2-модулей, запуска PyTorch/CUDA, изменения production-кода или checkpoint-файлов.

## 1. Входные свидетельства

Использованы два источника:

1. \`W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt\` из \`main\` — содержит 56 исходных файлов, включая W15.12, W16.2 и снимки W16.5–W16.9.
2. Пользовательский отчёт \`w16_10_executor_source_inventory_20261218_081319.json\` — локальный Windows 10 / Python 3.11.9 AST inventory от 2026-12-18T08:13:19Z.

Inventory сообщил 33 Python-файла, 0 AST parse failures, 33 потенциальных mutation sites и 97 Reader/file-I/O call sites.

### Исправление pin mapping

Первоначальный inventory использовал неверные имена W16.5/W16.6. Фактические имена локальных файлов:

| Version | Actual source path | Expected SHA-256 |
|---|---|---|
| W16.5 | \`rfs2/w16_5_adaptive_delta_runtime.py\` | \`ed8faed53611b33247999ed9616dafdaf502443ae90955cad723194c93cc8540\` |
| W16.6 | \`rfs2/w16_6_pinned_transfer_runtime.py\` | \`e1e3c735ce57159d0aded8066a70d8e45300a577539c7c542c97dad6d91e9d44\` |
| W16.7 | \`rfs2/w16_7_gpu_delta_runtime.py\` | \`1b84a82aa6a4f745c53d1c24f66597e8f866179130f7d3e7c64ec99f4537c061\` |
| W16.8 | \`rfs2/w16_8_gpu_resident_runtime.py\` | \`1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea\` |
| W16.9 | \`rfs2/w16_9_gpu_integrity_runtime.py\` | \`fbbfeaa30b11ce7f01f9deebb1259754c6567021ebf726f94c4b674fdc57db6b\` |

В пользовательском inventory все пять observed hashes совпали с этими ожидаемыми значениями. Поле \`all_pinned_w16_5_to_w16_9_sources_match=false\` было ложным отрицанием из-за двух неправильных имён в pin table. Исправленная таблица уже записана в \`w16_10_executor_source_inventory.py\` этой ветки.

## 2. Подтверждённые execution paths

### W15.12 — диагностический full-model inference

Source snapshot показывает:

- CLI: \`main()\` → \`run()\` (\`rfs2/w15_12_all_gpu.py:815-837\`, \`553-680\`).
- Один HF model строится через \`_build_hf_model()\`, затем в него загружается Base (\`588-660\`).
- Transformer layers переносятся в CUDA, после чего вызывается \`_gpu_prefill_and_greedy_decode()\` (\`663-669\`).
- Target переход выполняется \`_transition_to_target_on_mixed_device()\` (\`411-532\`, вызов на \`714-716\`).
- Внутри перехода параметры обходятся последовательно; после Base SHA, Delta SHA и Target SHA проверок выполняется \`parameter.copy_()\` (\`454-509\`).
- После завершения такого перехода вызывается Target inference на том же объекте model (\`721-724\`).

Это transactional commit на уровне отдельного tensor, но не атомарная публикация всей модели. Нет serving-level pointer swap, который удерживал бы старый immutable model для текущих запросов.

### W16.2 — Recursive Family full-model path

Source snapshot показывает:

- CLI: \`main()\` → \`run()\` (\`rfs2/w16_2_recursive_runtime.py:480-499\`).
- Один HF model создаётся в \`run()\` (\`231-233\`), один \`RFSRecursiveFamilyReader\` открывается на весь прогон (\`242-246\`).
- Base загружается вызовом \`_load_model_from_recursive_graph()\` (\`299-302\`), затем модель выполняет inference (\`306-309\`).
- Target загружается повторным вызовом той же функции на тот же model (\`351-356\`), после чего выполняется Target inference (\`361-364\`).
- Загрузчик обходит \`named_parameters()\`; для каждого параметра читает и проверяет логический tensor, затем выполняет \`parameter.copy_()\` (\`48-120\`, commit на строке 100).

Сам W16.2 report явно указывает: одна model instance; Target загружается в существующую модель, второй экземпляр не создаётся (\`273-280\`).

### W16.5–W16.7 — resident update path

В baseline source snapshot:

- W16.5 \`_apply_recursive_version_to_model()\` перебирает параметры и вызывает tensor-level apply последовательно.
- W16.5 проверяет resident Base hash, декодирует Delta/Replacement, считает Target hash и только затем коммитит текущий tensor (\`w16_5_adaptive_delta_runtime.py:254-413\`; \`parameter.view(...).copy_()\` на строке 376).
- W16.6 обеспечивает pinned-host / bounded staging fallback и также меняет переданный resident parameter.
- W16.7 подменяет W16.5 apply callback на adaptive implementation и вызывает \`w165.run(args)\` (\`w16_7_gpu_delta_runtime.py:771-794\` в source snapshot).
- Для подходящих CUDA parameter W16.7 использует tiled GPU XOR; иначе выполняется W16.6 fallback. Параметры передаются как ссылки на существующий model.
- W16.8 in-place XOR и rollback относятся к текущему tensor. Whole-model rollback D-B-01 — отдельная локальная модификация W16.7 и должна быть подтверждена по текущему локальному SHA/AST trace; main snapshot от 2026-12-17 может предшествовать этой модификации.
- W16.9 overlay должен проверяться по текущему локальному исходнику, а не только по старому snapshot.

**Вывод:** GenerationLease adapter, оборачивающий callback вокруг ссылки на один изменяемый PyTorch model, не решает atomic visibility. Production path должен подготовить и проверить отдельный Target model/Executor, затем опубликовать один Generation handle; старый model остаётся доступен, пока не закрыты его leases.

## 3. KV-cache и граница запроса

В W15.12:

- \`_gpu_prefill_and_greedy_decode()\` запускает prefill с \`past_key_values=None\` и затем сохраняет возвращённый cache в локальной переменной \`past\` (\`rfs2/w15_12_all_gpu.py:309-365\)).
- \`_run_gpu_block_stack_step()\` создаёт \`DynamicCache\`, когда cache ещё отсутствует; затем передаёт этот объект в \`model.gpt_neox(..., past_key_values=cache, use_cache=True)\` (\`238-307\`).
- Тот же cache используется при следующих decode шагах одного запуска.

Это доказывает локальный cache scope одного диагностического prefill/decode прогона. Это **не** доказывает, что в production serving есть request-scoped cache manager, что cache привязан к GenerationLease, или что cache безопасно переживает/не переживает version publication. W15.7 layer cache — отдельный путь и не следует автоматически отождествлять его с DynamicCache W15.12.

## 4. Reader concurrency — точное уточнение

В W16.5 \`_decode_group_kind()\` текущего snapshot:

1. вызывающий поток делает \`reader._file.seek()\` и \`reader._file.read()\`;
2. уже считанные immutable \`encoded\` bytes передаются через \`executor.submit(_decode_encoded_leaf, ...)\`;
3. worker выполняет decode/checksum, а потребление результата и обновление LRU/stats выполняются в вызывающем потоке.

Поэтому нельзя утверждать, что сам W16.5 decode worker pool параллельно двигает один file cursor. Но \`RFSRecursiveFamilyReader\` владеет общим \`_file\`, mutable LRU и stats; \`_decode_leaf()\` выполняет последовательность \`seek/read\` без очевидной class-local Lock/RLock защиты. \`RFS2Reader.read_chunk()\` устроен аналогично. Параллельные независимые Reader операции на одном объекте не доказаны безопасными.

Production варианты: один Reader на transaction/request, либо lock вокруг compound seek+read и соответствующих cache/stats операций. Предпочтителен отдельный Reader per transaction, пока не проведён тест с общей синхронизацией.

## 5. Добавленный локальный trace runner

Файлы:

- \`w16_10_executor_source_trace.py\` — read-only AST trace выбранных точек исполнения, мутаций, Reader I/O, concurrency primitives и imports.
- \`RUN_W16_10_D_EXECUTOR_SOURCE_TRACE.bat\` — Windows runner, скачивает скрипт во временную папку, выбирает Python venv и пишет JSON + console log в \`experiments/w16_10_runtime_hardening/reports\`.

Runner проверит актуальные локальные исходники, включая модифицированный W16.7 D-B-01; старый source snapshot для этого недостаточен.

## 6. Что trace обязан подтвердить перед production integration

- Все пять W16.5–W16.9 pinned hashes совпадают.
- Для W16.7 присутствуют и связаны non-transactional inner apply и D-B-01 whole-model transaction wrapper; ошибочный или неполный trace не считается доказательством rollback coverage.
- W16.9 wrapper не оставляет Target bytes/trust token при ошибке после lower-level commit.
- Reader file cursor / cache / stats concurrency контракт определён отдельно от worker decode concurrency.
- Inference entrypoint действительно держит один GenerationLease на всю длительность synchronous, Future или streaming request.
- KV-cache жизненный цикл привязан к той же Generation и не переиспользуется между несовместимыми поколениями.

Пока все пункты не проверены реальными локальными исходниками и соответствующими тестами, production integration остаётся **NOT ACCEPTED**.

## 7. Запуск на Windows

Из корня проекта либо из папки, куда сохранён BAT:

\`\`\`bat
experiments\\w16_10_runtime_hardening\\RUN_W16_10_D_EXECUTOR_SOURCE_TRACE.bat
\`\`\`

Если запускается отдельная копия BAT из \`Desktop\\RFS2_AI\`, runner использует известный корень проекта \`C:\\Users\\Admin\\Desktop\\RFS2_Prototype\`.

После запуска загрузить в GitHub самый новый файл:

\`\`\`text
experiments/w16_10_runtime_hardening/reports/w16_10_executor_source_trace_*.json
\`\`\`

Trace не импортирует production modules, не исполняет модель/CUDA и не меняет исходники или веса.
