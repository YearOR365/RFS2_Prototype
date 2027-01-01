# F2 — SQLite external-memory discovery

**Статус:** opt-in analysis path в PR #5. Существующий
`FractalPatternDiscoverer.discover()` оставлен без изменения.

API: `discover_fractal_patterns_external(blocks, config, index_path=None,
sqlite_cache_kib=32768)`.

Внешний путь однократно потребляет iterable. Исходные байты блоков, exact
digest index и SimHash/LSH buckets хранятся в SQLite на диске. Поиск текущей
цели происходит до её индексации, поэтому источник любого кандидата строго
предшествует цели. В памяти остаются только текущая цель, выбранный source
variant и ограниченный shortlist; список результатов ограничен
`max_total_candidates`.

Сохранены exact byte-match, exact XOR кандидаты и ограниченные affine/
quantized controlled-loss diagnostics. Это analysis-only: candidate edges
проверяются заново exact encoder; controlled-loss candidates не допускаются
в lossless RFSRF2 writer.

Это снимает Python block-list и dict exact/LSH indexes с RAM. Но весь
RFSRF2 archive builder ещё не out-of-core: текущий writer сохраняет входные
массивы и граф/manifest metadata в памяти. SQLite page-cache cap не является
ограничением RSS и не контролирует OS cache, Python allocator, zlib/native
workspace.
