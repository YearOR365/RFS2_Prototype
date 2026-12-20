# Outputs and evidence

Здесь хранятся результаты экспериментов, а не runtime-библиотеки.

- `w16_10_runtime_hardening/` — W16.10-A/B/C measurement sets, E3 CUDA validation log, source snapshots, executor inventories and traces.
- `hel_int4_cuda_sm75/` — HEL LM-head inspection, Tile8 measurements and profiling trace.

Сохранять первичные JSON/CSV, warmups, repeated trials, logs и baseline hashes, если они связаны с отчётами или нужны для воспроизводимости. Performance claims должны включать hardware, runtime version, context length, parameters and exact commit. Raw output не заменяет отчёт с интерпретацией.
