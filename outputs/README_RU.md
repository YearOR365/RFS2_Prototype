# Outputs and evidence

Здесь хранятся результаты экспериментов, а не runtime-библиотеки.

- `w16_10_runtime_hardening/` — W16.10-A/B/C measurement sets, E3 CUDA validation log, source snapshots, executor inventories and traces.
- `hel_int4_cuda_sm75/` — HEL LM-head inspection, Tile8 measurements и обезличенная сводка trace metadata. Исходный Chrome trace с локальным hostname/path удалён из текущего дерева.

Сохранять первичные JSON/CSV, warmups, repeated trials, logs и baseline hashes, если они связаны с отчётами или нужны для воспроизводимости. Performance claims должны включать hardware, runtime version, context length, parameters and exact commit. Raw output не заменяет отчёт с интерпретацией.

Все содержимое `outputs/` должно проходить обезличивание до публикации. Не включать hostname, Windows username/profile, абсолютные пути к checkpoint, virtualenv, домашним каталогам или локальным отчетам.
