# W16.10-B — аудит исходников и уточнение bottleneck

**Дата аудита:** 2026-12-17  
**Исходники:** [W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt на main](https://github.com/YearOR365/RFS2_Prototype/blob/main/W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt)  
**Связанный дизайн:** [W16_10_B_PHASE_TIMING_DESIGN_RU.md](W16_10_B_PHASE_TIMING_DESIGN_RU.md)

## 1. Главное открытие: Base load timer не измеряет полную загрузку

В `rfs2/w16_2_recursive_runtime.py` reader создаётся в `run()` до старта основного таймера:

- `RFSRecursiveFamilyReader(graph_path, verify_footer=True, cache_bytes=cache_bytes)` вызывается около строки 242;
- после reader construction выполняются `_validate_graph_schema(...)` и GPU preflight;
- `all_started = time.perf_counter()` вызывается только около строки 295;
- `graph_load.load_seconds` стартует ещё позже — внутри `_load_model_from_recursive_graph`, после подготовки словаря параметров и проверки missing names.

Следовательно, текущий `graph_load.load_seconds` (~25–27 s) не включает:
- открытие reader и чтение header;
- обязательную полную SHA-256 проверку footer;
- чтение и JSON parse manifest;
- `_validate_manifest`, включая проверку node metadata и `_validate_node_dag`;
- source checkpoint schema inspection для двух Safetensors файлов;
- `_validate_graph_schema`;
- модельную и RAM/VRAM подготовку, предшествующую `all_started`.

Более того, верхнеуровневый `elapsed_seconds` в текущем W16.2/W16.9 report также начинается только после перечисленных выше операций. Его нельзя трактовать как полный process startup или cold load.

## 2. Footer verification — большой невидимый проход по архиву

`RFSRecursiveFamilyReader.__init__` по умолчанию получает `verify_footer=True`. В `verify_footer()` reader:

1. получает фактический размер файла;
2. перематывает файл на offset 0;
3. читает последовательно все байты до последнего 32-byte footer;
4. считает SHA-256 блоками по 4 MiB;
5. сравнивает digest с footer.

Для наблюдавшегося graph размером 4,184,279,149 bytes это hashing примерно 4,184,279,117 bytes за один reader open. Проверка является обязательной частью текущего integrity-контракта; её нельзя просто отключить ради benchmark. Но её длительность сейчас не публикуется.

## 3. Manifest и граф валидируются до основного timer

После footer check reader повторно позиционируется на manifest и:
- читает manifest JSON;
- создаёт dictionary индексы `nodes`, `versions`, `tensors`;
- проверяет размер и границы payload, все leaf/split/xor/ref descriptors, tensor roots, shape/dtype/hash metadata;
- проверяет version ancestry;
- выполняет DFS по node DAG (`_validate_node_dag`) с ограничением глубины.

Эта работа обязательна для безопасного чтения графа, но её время сейчас смешано с неучтённой подготовкой и не попадает в `graph_load.load_seconds`.

Важная дополнительная деталь W16.9: `_graph_expected_tensor_hashes()` создаёт ещё один `RFSRecursiveFamilyReader(..., verify_footer=False)` для чтения target hashes перед sidecar check. Этот проход тоже разбирает manifest и выполняет `_validate_manifest`, хотя не делает полный footer scan. Затем основной W16.2 runtime создаёт отдельный reader с `verify_footer=True`. То есть manifest validation в одном W16.9 process выполняется как минимум дважды.

## 4. Что именно входит в измеряемые 25–27 секунд

`_load_model_from_recursive_graph()` перебирает 292 named parameters последовательно. Для каждого параметра:

1. проверяет dtype/shape descriptor;
2. вызывает `reader.read_tensor(version, name)`;
3. graph reader рекурсивно посещает split/xor/ref/leaf nodes;
4. для каждого холодного leaf читает encoded payload из файла;
5. при DEFLATE применяет inflate и обратный transform; для RAW использует payload напрямую;
6. проверяет leaf SHA-256 и CRC32;
7. собирает region/tensor в NumPy; `read_tensor()` дополнительно проверяет полный logical tensor SHA-256;
8. создаёт torch view через `torch.from_numpy` и копирует содержимое в model parameter через `parameter.copy_`.

Измерение `graph_load.load_seconds` охватывает этот последовательный tensor loop. Оно не разделяет I/O, decode/transform, leaf hashes, tensor hash, NumPy assembly/copy и parameter copy.

Фактические counters из auto_repeat_1:

| Счётчик | Значение |
|---|---:|
| Parameter tensors loaded | 292 |
| Leaf decodes | 3,196 |
| Node visits | 6,118 |
| Leaf cache hits | 6 |
| Decoded raw bytes | 2,829,271,040 |
| Logical source payload bytes | 2,829,295,616 |

При cache limit 512 MiB шесть cache hits означают, что leaf cache почти не переиспользовался в Base pass (6 hits при 3,196 cold leaf decodes). Это наблюдение не доказывает, что cache бесполезен для всех графов, но для данного двухверсионного прохода reuse низкий.

## 5. Сравнение Graph и Safetensors до сих пор не apples-to-apples

В исследованном отчёте:
- graph load возвращает parameters на CPU;
- затем отдельно `_move_transformer_stack()` переносит 24 слоя на GPU (0.505 s в auto_repeat_1);
- direct source reference load выполняется уже после размещения model layers на CUDA и сообщает 2,417,205,248 bytes copied to CUDA внутри `source_reference_load.load_seconds` (5.793 s).

Поэтому честное сравнение наблюдаемого времени после получения GPU-ready состояния — примерно 27.412 + 0.505 = 27.917 s против 5.793 s. Это всё ещё около 4.8×, но graph path и source path имеют разные операции внутри timed scope: graph path включает recursive decode, leaf SHA/CRC и logical tensor SHA; `_load_safetensors_into_mixed_model()` в своём `load_seconds` измеряет Safetensors read и parameter copy, включая CUDA copies, но не выполняет соответствующий полный набор graph leaf/tensor hashes внутри этого таймера. Поэтому существующее сравнение не изолирует чистую цену контейнера от цены integrity. B должен измерить subphases обоих путей и явно сопоставить гарантии, не ослабляя integrity.

## 6. Дополнительный невидимый preprocessing

До `all_started` также выполняются:
- imports и конфигурация;
- RAM preflight;
- HF model construction;
- source schema scans для Base и Target;
- Safetensors metadata reads для двух checkpoint;
- graph reader/footer/manifest/DAG initialization;
- graph/model/source schema cross-validation;
- GPU preflight;
- для W16.9: CUDA extension backend selection/build/load и sidecar preparation; `sidecar_prepare_seconds` измеряет sidecar preparation отдельно, но parent runner не фиксирует реальный subprocess wall time.

Таким образом, будущий отчёт должен различать `process_wall_seconds` (измеряет parent runner вокруг subprocess), `runtime_setup_wall_seconds`, `reader_open_wall_seconds`, `base_tensor_loop_wall_seconds`, `base_to_gpu_wall_seconds` и end-to-end GPU-ready load.

## 7. План точечного W16.10-B instrumentation

Не переписывать graph reader и не менять integrity semantics. Добавить пассивные timers/counters в существующие границы:

**W16.2/W16.9 outer phases:**
- process wall time в parent runner вокруг subprocess;
- Python runtime start до imports/config/preflight/model build;
- source schema inspection;
- sidecar preparation и CUDA backend build/load (уже есть часть sidecar timer; зафиксировать отдельно);
- graph reader constructor wall;
- graph schema validation wall;
- model/GPU preflight wall;
- Base tensor loop wall;
- Base post-load H2D wall;
- total time до GPU-ready Base и общий process wall.

**RFSRecursiveFamilyReader open metrics:**
- file open/header read;
- footer SHA pass wall и bytes hashed;
- manifest read wall/bytes;
- JSON parse wall;
- manifest structural validation wall;
- version graph validation wall;
- node DAG validation wall/node count;
- tensor/index map preparation wall.

**Base tensor loop subphases:**
- per-tensor descriptor lookup/validation;
- encoded leaf read wall + encoded bytes;
- leaf inflate/transform wall;
- leaf SHA-256 wall;
- leaf CRC32 wall;
- recursive node traversal counts/time;
- tensor assembly/NumPy copy wall;
- whole logical tensor SHA-256 wall;
- torch wrapping and `parameter.copy_` wall.

Все wall timers, суммарные CPU worker durations и CUDA event durations публиковать раздельно. Не складывать nested timers и не считать per-tensor sums общим wall-clock.

## 8. Оптимизационные гипотезы — только после измерения

1. Reuse одного validated reader/manifest между W16.9 sidecar preparation и W16.2 runtime может убрать повторный parse и DAG validation в одном процессе; полный footer check при этом должен остаться выполненным до доверия к archive.
2. Если последовательные leaf decode/transform/hash доминируют, проверить безопасный bounded parallel decode; текущий reader использует общий seekable file object и общий LRU cache, поэтому наивный multithreading небезопасен без отдельных file handles/pread и определённой cache policy.
3. Если full footer SHA dominant, исследовать безопасный validation cache или amortized verification только с явной file identity/content binding и сохранением integrity contract. Простое отключение проверки запрещено.
4. Если tensor assembly/CPU copies dominant, рассмотреть более прямой bounded path в destination tensor; сохранить exact dtype/shape/bytes и memory cap.
5. Cache tuning оценивать по реальным reuse traces; в текущем Base pass 512 MiB дают только шесть leaf cache hits.

Эти пункты — гипотезы, не доказанные ускорения. До измерений никаких оптимизаций не включено.

## 9. Статус

- Исходный snapshot разобран: reader open, footer verification, manifest validation, DAG validation, Base load loop и W16.9 sidecar interaction изучены.
- Главный вывод: текущие 25–27 s — только Base tensor loop, а не full archive load. Footer/manifest/setup выпадают из основного runtime elapsed.
- W16.10-B source audit — COMPLETE.
- Timer instrumentation patch — NEXT; пока не создан и не применён.
- Archive/family formats, runtime algorithms, CUDA kernels, model weights и global worker default не менялись.


## 10. Подготовлен способ измерения без изменения Runtime

Создан opt-in profiling overlay в `experiments/w16_10_runtime_hardening/sitecustomize.py` и runner `w16_10_b_phase_timing_runner.py`. Overlay подключается только в child process через `PYTHONPATH` и `RFS_W16_10_B_TIMING=1`; никаких файлов в `rfs2/` он не переписывает.

За счёт wrapper probes записываются reader constructor/footer/manifest/DAG, leaf read/decode, inflate/inverse-transform, leaf SHA/CRC, logical tensor SHA, inclusive region/tensor reads и длительности основных W16.2/W16.9 helper calls. Для каждого вызова Base/Target graph tensor loader собирается разница reader timers.

Runner делает один auto primer и три measured warm auto runs по умолчанию, сохраняет полные JSON, CSV и медианы; валидация требует успешный runtime, целостность всех параметров, target tensor D2H=0 и inference parity.

Инструмент не меняет формат архива, runtime algorithms, kernel code, weights или глобальную worker policy. Timer wrappers добавляют небольшой Python overhead; поэтому это диагностическое профилирование, а не итоговый throughput benchmark. Любую последующую оптимизацию надо повторно подтвердить без overlay.

**Статус:** instrumentation prepared; локальное выполнение и проверка отчётов — PENDING.
