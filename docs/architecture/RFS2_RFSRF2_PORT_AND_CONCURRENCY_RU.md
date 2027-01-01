# RFSRF2 exact graph — перенос и Reader concurrency

**Целевая ветка:** `fix/rfs2-reader-writer-hardening-2027-01-01` (PR #5)  
**Форматы:** существующий RFSRF1 без изменения бинарного контракта; отдельный RFSRF2 exact graph.  
**Статус этого коммита:** RFSRF2 Writer/Reader перенесён в отдельный модуль; CPU reference F4 перенесён в `rfs2/fractal_approx.py`.

## Изоляция форматов

- `rfs2/recursive_family.py` остаётся текущей реализацией RFSRF1, включая PR #5 concurrency/region hardening.
- `rfs2/rfsrf2.py` содержит RFSRF2 Writer, Reader и Runtime. Он реализует отдельный magic/version и `DOMAIN_REF`, не меняя RFSRF1 Reader.
- `RFSRF2Writer` / `RFSRF2Reader` экспортируются лениво из `rfs2`.
- `rfs2/fractal_approx.py` — CPU reference controlled-loss descriptor/decoder/operators. Это не физический RFSRF3 архив.

## Reader concurrency

RFSRF2 Reader теперь имеет отдельные file/cache/stats locks и per-node single-flight:
- shared file cursor удерживается только на короткую пару seek/read;
- декодирование и SHA/CRC выполняются вне file/cache locks;
- одновременные cache misses одного leaf разделяют один Future и один decode;
- stats/cache inspection защищены соответствующими locks;
- footer SHA-256 scan использует абсолютные позиции и берёт file lock на каждый блок;
- закрывать Reader разрешено только после завершения активных read/iterator operations.

## Working-set admission

`max_concurrent_working_bytes` — общий бюджет одного Reader для одновременных read операций:
- `cache_bytes` учитывается один раз как persistent baseline reservation;
- каждая region decode резервирует оценку явных временных буферов;
- запросы ждут освобождения бюджета; операция, которая сама не помещается, завершается `MemoryError`;
- `working_set_info()` показывает лимит, текущую и пиковую оценку зарезервированных байтов.

Это admission control по модели явных Python/NumPy byte buffers, не hard RSS limit: Python object overhead, allocator fragmentation, zlib/native workspace, память caller-owned outputs и внешние операции не включены. Встроенный writer пока также удерживает block/index graph metadata в RAM; mmap source spool не делает graph build полностью out-of-core.

## Проверки

Workflow `rfs2-core` запускает dedicated RFSRF2 tests: exact archive round-trip/footer, 12 concurrent misses на один leaf и общий Reader working-set budget. Успех GitHub Actions является runtime evidence; static code inspection сам по себе тестированием не считается.
