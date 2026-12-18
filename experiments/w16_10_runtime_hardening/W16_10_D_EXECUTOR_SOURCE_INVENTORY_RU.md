# W16.10-D — Executor source inventory (RU)

**Статус:** PREPARED / USER RUN REQUIRED  
**Ветка:** \`rfs2/w16-10-d-fault-hardening\`

## 1. Зачем нужен этот шаг

Изолированный stdlib-прототип D09–D14 и request-scoped Executor GenerationLease Adapter прошёл пользовательский Windows run: 27/27 тестов. Это закрывает только контракт прототипа lease. Реальный PyTorch Executor, модельное поколение, CUDA forward, KV-cache и конкурентная публикация ещё не проверялись.

Доступный snapshot на \`main\` содержит диагностический W16.2 runner, но не показывает общий serving Executor. Поэтому до production-патча нужно получить инвентаризацию актуального локального дерева, где находятся W16.5–W16.9 и возможный Executor.

## 2. Что делает runner

Файлы:

- \`w16_10_executor_source_inventory.py\`
- \`RUN_W16_10_D_EXECUTOR_SOURCE_INVENTORY.bat\`

Запуск:

\`experiments\\w16_10_runtime_hardening\\RUN_W16_10_D_EXECUTOR_SOURCE_INVENTORY.bat\`

Runner:
- работает на stdlib Python; не импортирует модули RFS2;
- только читает и хеширует Python-файлы;
- строит AST-индекс классов/функций-кандидатов Executor, inference, model construction, switch и generation;
- фиксирует возможные мутации модели (\`copy_\`, \`load_state_dict\`, \`.data\` assignment и похожие операции);
- фиксирует Reader/file-I/O вызовы (\`open\`, \`seek\`, \`read\`, \`write\`);
- сравнивает локальные W16.5–W16.9 с ранее подтверждёнными SHA-256;
- сохраняет timestamped JSON в \`experiments\\w16_10_runtime_hardening\\reports\\\`.

Он не запускает модель, CUDA, архив, inference или concurrency test и не меняет исходники/checkpoints.

## 3. Pinned source identities

Ожидаемые hashes основаны на ранее предоставленном пользователем PASS D-C source identity report:

| Файл | Expected SHA-256 |
|---|---|
| \`rfs2/w16_5_recursive_runtime.py\` | \`ed8faed53611b33247999ed9616dafdaf502443ae90955cad723194c93cc8540\` |
| \`rfs2/w16_6_gpu_delta_runtime.py\` | \`e1e3c735ce57159d0aded8066a70d8e45300a577539c7c542c97dad6d91e9d44\` |
| \`rfs2/w16_7_gpu_delta_runtime.py\` | \`1b84a82aa6a4f745c53d1c24f66597e8f866179130f7d3e7c64ec99f4537c061\` |
| \`rfs2/w16_8_gpu_resident_runtime.py\` | \`1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea\` |
| \`rfs2/w16_9_gpu_integrity_runtime.py\` | \`fbbfeaa30b11ce7f01f9deebb1259754c6567021ebf726f94c4b674fdc57db6b\` |

\`rfs2/recursive_family.py\` SHA-256 \`6d60488d75ad2e535a98f5f26cf54c66a1390c49a2eb039a610a925069e3a500\` — это recorded observed identity, а не production pin. Если pinned W16 hash не совпал, интеграционный анализ должен остановиться до выяснения source drift.

## 4. Предварительный source finding по доступному snapshot

В \`W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt\` (ветка \`main\`, snapshot SHA-256 \`bad1cbd2052562e02d348735852afa4f066f35234bfb9dd92198030f2f47ae8b\`):

- W16.2 \`_load_model_from_recursive_graph()\` последовательно обходит \`model.named_parameters()\`, читает и проверяет каждый tensor и затем вызывает \`parameter.copy_()\` на том же объекте модели.
- W16.2 \`run()\` создаёт один \`model = _build_hf_model(...)\`; далее Base graph load, reference reload и Target transition используют тот же model object. В report явно указано \`One FP16 model instance is resident at a time\`.
- W15.12 \`_load_safetensors_into_mixed_model()\` также копирует параметры по одному в существующий mixed CPU/CUDA model.
- W15.12 inference helper выполняет prefill и greedy KV-cache decode над переданным mutable model. Lease вокруг самого же объекта не запрещает updater-у менять параметры между шагами запроса.
- AST scan 56 Python file blocks доступного snapshot не обнаружил явных \`class *Executor\`, \`def *executor*\`, \`generate()\`, \`predict()\`, \`infer()\`, \`serve()\` или \`handle_request()\` entrypoints. Это не доказывает отсутствия Executor в актуальном локальном source tree или за пределами snapshot.

Следствие: не использовать sequential in-place \`Parameter.copy_()\` как publication boundary. Target нужно построить в отдельном private model/executor instance, полностью проверить, и только затем заменить один active-generation handle. Старый instance освобождается после drain всех GenerationLease. Альтернатива — доказуемо immutable/COW parameter storage.

## 5. Как использовать результат

После запуска проверить:
1. \`overall_status == SOURCE_INVENTORY_COMPLETE\`;
2. пять W16.5–W16.9 hashes совпали; если нет — не интегрировать до разрешения drift;
3. какие реальные классы/функции принимают inference requests и создают модель;
4. кто именно вызывает \`copy_\` / \`load_state_dict\` при version switch;
5. где создаётся и живёт KV-cache;
6. какие Reader operations используют общий file cursor/cache/stats и нужен ли lock или отдельный Reader на транзакцию.

Только после этого можно написать узкий PyTorch integration prototype для реального entrypoint. Не менять \`main\`, production runtime или checkpoints на этом этапе.

## 6. Ограничения

Это read-only static inventory, а не concurrency proof, а не performance benchmark и не model parity run. Имена функций являются только кандидатами; AST не доказывает runtime reachability. Отсутствие кандидата в просмотренных каталогах не доказывает, что внешний Executor отсутствует.
