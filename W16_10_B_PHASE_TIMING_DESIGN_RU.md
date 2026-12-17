# W16.10-B — фазовое профилирование Base graph load

**Статус:** design + source audit complete; non-invasive profiling overlay и runner подготовлены; эксперимент ещё не выполнен. Исходники Runtime не изменены.

## 0. Source audit: важное уточнение границ таймеров

После чтения исходников уточнено: текущие 25–27 s `graph_load.load_seconds` — только последовательный Base tensor loop. `RFSRecursiveFamilyReader(..., verify_footer=True)` и `_validate_graph_schema()` выполняются до `all_started` в W16.2 runner. Поэтому полный footer SHA-256 pass по ~4.184 GB, manifest JSON parse/validation и DAG validation не входят ни в `graph_load.load_seconds`, ни в верхний `elapsed_seconds` report. См. [W16_10_B_SOURCE_AUDIT_RU.md](W16_10_B_SOURCE_AUDIT_RU.md).

Дополнительно W16.9 `_graph_expected_tensor_hashes()` открывает отдельный reader с `verify_footer=False`, что всё равно парсит manifest и валидирует graph DAG; затем W16.2 runtime создаёт второй reader и делает footer verification. Таким образом, manifest validation повторяется внутри одного процесса. Оптимизацию reuse reader можно рассмотреть только после instrumentation и с сохранением обязательного footer validation.

В Base loop уже включены recursive leaf reads, DEFLATE/inverse transforms (когда leaf сжат), leaf SHA-256 + CRC32, whole-tensor SHA-256, NumPy materialization и `parameter.copy_`. Их пока не разделить по времени.
## 1. Что уже измеряется в полных W16.10 отчётах

Проверены полные JSON auto_repeat_1 и workers4_repeat_1 из repeat_20261217_181217.

Для Base graph load уже записывается:
- versions[0].graph_load.load_seconds — один aggregate wall timer;
- graph_reader_stats_delta.leaf_decode_count, leaf_cache_hits, node_visit_count, decoded_raw_bytes;
- versions[0].gpu_layer_transfer_seconds — отдельный timer post-load GPU transfer;
- versions[0].graph_load.parameter_devices — в исследованном запуске Base graph tensors были на CPU после graph load.

Для direct source reference уже записывается:
- source_reference_load.load_seconds;
- source_payload_bytes, loaded_parameter_tensors;
- bytes_copied_to_cuda_parameters;
- parameter_devices — CPU и CUDA после reference load.

Важное различие: сам `_load_safetensors_into_mixed_model()` внутри `load_seconds` делает Safetensors read и parameter copy, включая copy на CUDA, но не выполняет leaf SHA/CRC и полный logical tensor SHA, которые присутствуют в graph path. Поле `source_tensor_sha256_count` в обогащённом report не означает, что эти hash операции входят в `source_reference_load.load_seconds`.

Для Delta apply уже есть детальные таймеры и счётчики, поэтому B не должен их дублировать:
- delta_payload_read_seconds и delta_decode_wall_seconds;
- base_copy_seconds и base_hash_seconds;
- cpu_xor_seconds;
- gpu_xor_seconds, gpu_xor_pipeline_wall_seconds, per-tensor gpu_pipeline_device_seconds и gpu_host_stage_copy_seconds;
- target_hash_seconds и per-tensor gpu_chunk_hash_seconds;
- commit_seconds, H2D/D2H bytes, host_stage_peak_bytes;
- per-tensor elapsed_seconds и reader_stats_delta.

Важно: payload read вложен в Delta decode wall. GPU kernel/device event вложен в GPU pipeline. per-tensor elapsed и агрегаты по worker threads могут перекрываться и не должны суммироваться как end-to-end wall.

## 2. Наблюдаемая проблема Base

На auto_repeat_1: graph Base load = 27.412 s; отдельный GPU layer transfer = 0.505 s; direct source reference load = 5.793 s. Graph reader за Base load посетил 6,118 узлов, декодировал 3,196 листьев и 2,829,271,040 decoded raw bytes, при шести cache hits. Основной reader выполняет один полный footer scan; manifest/DAG validation выполняется дважды внутри W16.9 process: sidecar reader (verify_footer=false) и основной reader (verify_footer=true). Их отдельные длительности не публикуются.

На workers4_repeat_1: graph Base load = 27.148 s; GPU layer transfer = 0.547 s; direct source reference load = 5.697 s. Структура счётчиков совпадает.

Это пока не строгое apples-to-apples сравнение: graph path сообщает CPU-resident Base и отдельный post-load GPU transfer; source reference уже содержит 2,417,205,248 bytes copied to CUDA внутри своего load boundary. При этом graph path timed scope включает дополнительные leaf/tensor integrity операции, отсутствующие внутри timed scope direct source loader. B должен явно размечать конечное состояние и разложить оба пути на сопоставимые подфазы, отдельно показывая цену integrity.

## 3. Целевой фазовый контракт для Base

Добавить только отсутствующие неперекрывающиеся wall-clock boundaries:

1. graph_reader_construct_wall — создание reader и открытие контейнера;
2. footer_verify_wall — проверка footer/hash;
3. manifest_parse_wall — чтение и разбор manifest;
4. index_init_wall — построение индекса/таблиц доступа;
5. base_payload_read_wall — суммарная wall длительность чтения encoded leaf payloads;
6. base_leaf_decode_wall — wall длительность декодирования листьев; дополнительно отдельно хранить сумму worker CPU durations, если она нужна;
7. base_leaf_integrity_wall — CRC/SHA/leaf verification, не смешивать с decode;
8. base_tensor_assemble_wall — сборка tensor storage/shape/dtype/strides;
9. base_model_bind_wall — привязка собранных тензоров к model/executor representation, если эта операция реально присутствует;
10. base_graph_load_end_to_end_wall — единый внешний start/end всей Base graph load операции;
11. graph_base_h2d_wall и graph_base_h2d_cuda_event — отдельная post-load GPU transfer;
12. direct_source_open_index_wall, direct_source_read_materialize_wall, direct_source_integrity_wall и direct_source_h2d_wall — аналогичные границы source reference.

Для каждой фазы определить start/end scope в коде и описать вложенность. Внешний end-to-end wall остаётся главным временем; subphase wall не складывается с ним повторно. Worker CPU sum и CUDA event durations публикуются как отдельные типы измерений.

## 4. Экспериментальный протокол B

- worker policy: auto;
- одинаковые Base/Target checkpoints, graph, dtype/device, RAM/VRAM reserves и inference smoke settings;
- cold-cache и warm-cache прогоны размечать отдельно;
- минимум три повтора каждого сравнимого режима после устранения ошибок;
- сравнивать одинаковое конечное состояние: CPU Base и GPU-resident Base должны быть разными тестовыми режимами, а не смешанными итогами;
- сохранить все JSON и CSV, включить source path/version/commit и точные cache semantics;
- integrity и parity gates не ослаблять.

## 5. Источники для source audit

Source snapshot найден на main: `W16_10_B_SOURCE_SNAPSHOT_20261217_183502.txt`. Изучены RFSRecursiveFamilyReader, W16.2 loader, W16.8/W16.9 wrappers и связанные функции Safetensors loader. Source review завершён; подробные выводы находятся в `W16_10_B_SOURCE_AUDIT_RU.md`.

Следующий шаг — подготовить отдельный instrumentation-only patch и tests. До применения и проверки этого patch изменения Runtime не заявляются.

## 5A. Реализация профилирования без правки Runtime

Вместо прямого изменения файлов `rfs2/` подготовлен opt-in runtime overlay:
- `experiments/w16_10_runtime_hardening/sitecustomize.py` — загружается только при `RFS_W16_10_B_TIMING=1` и оборачивает существующие функции для записи wall timers;
- `experiments/w16_10_runtime_hardening/w16_10_b_phase_timing_runner.py` — запускает один auto primer и заданное число warm auto trials, собирает полный JSON/CSV и проверяет integrity/parity;
- `experiments/w16_10_runtime_hardening/w16_10_worker_sweep.py` используется как общий источник путей и компактного summary.

Overlay измеряет reader constructor, footer SHA, manifest validation, version graph и node DAG, leaf read/decode, inflate/inverse transform, leaf SHA/CRC, logical tensor SHA, read_region/read_tensor inclusive scopes и helper walls W16.2/W16.9. Для Base и Target graph tensor loader wrapper сохраняет отдельные per-call reader timing deltas.

Это instrumentation-only: исходники Runtime, `.rfsrf`, checkpoints, sidecar, CUDA kernels и worker defaults не изменяются. Overlay добавляет Python wrapper overhead, поэтому эти замеры диагностические, не финальный performance benchmark. Для итоговых оптимизационных сравнений после локализации bottleneck потребуется подтвердить эффект без overlay.

Запуск: `python experiments/w16_10_runtime_hardening/w16_10_b_phase_timing_runner.py --runs 3` из корня package repository при установленном `RFS2_PROJECT_ROOT`. Рекомендуемый Windows launcher закрепляет commit и подготавливает MSVC/CUDA 12.1 environment.

## 6. Acceptance criteria

- каждый phase timer имеет документированный start/end и единицы измерения;
- outer Base graph load wall reconciles with its own total scope, without summing nested timers;
- Base reader counters remain semantically unchanged;
- graph/source comparison uses equal output device residency or explicitly reports separate cases;
- integrity 292/292, exact smoke logits/tokens, target data D2H=0 for GPU-SHA path;
- no changes to .rfsrf format, archive bytes, family graph semantics, Tile8/HEL, or global runtime worker default.

