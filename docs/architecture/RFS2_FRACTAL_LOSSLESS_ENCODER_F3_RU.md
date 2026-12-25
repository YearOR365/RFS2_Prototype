# RFS2 — F3 Lossless Fractal Encoder: архитектурный контракт

**Родительская линия:** [RFS2 Fractal Weights & Compute Track](../roadmap/RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md)  
**Предыдущая фаза:** [F2 Pattern Discovery](RFS2_FRACTAL_DISCOVERY_F2_RU.md)  
**Текущий graph prototype:** rfs2/recursive_family.py  
**Статус:** RFSRF2 writer/reader prototype added; static review only, no runtime validation  
**Рабочая ветка:** feature/fractal-pattern-discovery

---

## 1. Цель F3

F3 превращает подтверждённого кандидата F2 в точное, адресуемое и восстанавливаемое выражение графа.

Первый encoder поддерживает только LOSSLESS FRACTAL:

\[
B_i = T^{byte}_i(B_j) \oplus \Delta_i
\]

Где:

- \(B_j\) — ранее созданный блок-источник в том же family graph;
- \(T^{byte}_i\) — ограниченное обратимое преобразование;
- \(\Delta_i\) — точный bytewise XOR residual;
- \(B_i\) — исходный target block.

При восстановлении обязаны совпадать исходные bytes, dtype, shape и заявленный порядок элементов. Никаких affine floating-point коэффициентов, quantization, sparse thresholding или SVD approximation в F3 нет. Это область F4.

## 2. Почему F3 развивается из RFSRF

В текущем RFSRF1 уже присутствуют:
- рекурсивное разбиение SPLIT;
- самостоятельные LEAF с физическими RAW/DEFLATE/transformed payloads;
- точный XOR для Base/Target области;
- REF для повторного использования идентичного leaf;
- region reads;
- node DAG validation и максимальная глубина.

F3 сохраняет все эти операции без изменения смысла.

Единственная новая операция — DOMAIN_REF. Она описывает зависимость одного логического блока от другого блока, который не обязан быть идентичным target:

\[
target = transform(source) \oplus residual
\]

REF и DOMAIN_REF не взаимозаменяемы:

| Узел | Семантика |
|---|---|
| REF | Переиспользовать уже существующий идентичный объект/leaf |
| XOR | Восстановить exact target из Base bytes XOR Delta bytes |
| DOMAIN_REF | Преобразовать другой source block и применить exact residual |
| LEAF | Самостоятельно сохранить raw block через действующий codec |
| SPLIT | Рекурсивно разбить область на child nodes |

Это расширение графовой модели, а не новый параллельный компрессор.

## 3. Формат и совместимость

### 3.1. Версионирование

Решение F3:

- существующий RFSRF1 остаётся неизменным;
- фрактальный graph с DOMAIN_REF сериализуется как major version 2 семейства .rfsrf;
- физическая magic v2: RFSRF2 CRLF;
- header/footer layout и integrity envelope могут сохранить общую структуру, если все offsets/limits остаются валидными;
- .rfs2 container не меняется;
- отдельное расширение файла для fractal representation не вводится.

Новый Reader должен явно dispatch-ить RFSRF1 и RFSRF2. Старый Reader, знающий только RFSRF1, увидит неизвестную magic и откажется открыть новый файл. Это намеренный fail-closed behavior.

Нельзя оставлять magic RFSRF1 и лишь менять manifest version: это создаст неоднозначность между physical format version и node schema version.

### 3.2. Принцип совместимости

1. RFSRF1 archives остаются читаемы без миграции.
2. RFSRF2 имеет явную версию schema и required capabilities.
3. Старый Reader не интерпретирует неизвестный узел как LEAF или REF.
4. Unknown required op/capability вызывает отказ до выдачи данных.
5. Новый Reader обязан сохранить точную семантику старых SPLIT/LEAF/XOR/REF.
6. RFS2 .rfs2 tensor archive продолжает работать прежним путём.

## 4. Узел DOMAIN_REF

Минимальная логическая схема:

~~~~json
{
  "op": "domain_ref",
  "shape": [128, 128],
  "dtype": "F16",
  "itemsize": 2,
  "source_node": "n000000017",
  "source_locator": {
    "object_id": "checkpoint-A",
    "version_id": "base",
    "tensor_name": "layer.0.weight",
    "region": [[0, 128], [0, 128]]
  },
  "transform": "transpose_2d",
  "residual_node": "n000000023",
  "source_sha256": "<64 lowercase hex>",
  "target_sha256": "<64 lowercase hex>"
}
~~~~

Поля:

- op — фиксированное имя операции;
- shape/dtype/itemsize — логическая схема target block;
- source_node — ID другого узла внутри этого же graph archive;
- source_locator — provenance/логическое происхождение source, не физический offset;
- transform — enum из разрешённых transform operations;
- residual_node — ID LEAF с exact XOR residual либо null, если residual равен нулю;
- source_sha256 — digest полной canonical source region до transform;
- target_sha256 — digest восстановленного target block.

Физические offsets не входят в source_locator. DOMAIN_REF должен оставаться корректным при переупаковке payload и изменении файловых offsets.

### 4.1. Разрешённые transform operations

Первая версия:

| Transform | Условие | Результат |
|---|---|---|
| identity | source shape == target shape | элементы сохраняют исходный порядок |
| transpose_2d | source rank == 2 и target shape == reversed source shape | перестановка двух осей |

Transforms работают на уровне перестановки элементов и сохраняют байтовое представление каждого элемента. Никакой floating-point арифметики.

Будущие channel maps, arbitrary permutations, reshape и tiled gather требуют отдельных schema contracts и оценки стоимости metadata; в F3 они запрещены.

### 4.2. Residual

Если residual_node задан:

\[
residual = bytes(target) \oplus bytes(transform(source))
\]

Residual LEAF имеет target shape/dtype/itemsize и raw_size, равный target nbytes. Декодер обязан проверить его собственный raw SHA-256 и CRC32 через существующий leaf path.

Если residual_node = null, decoded source после transform должен быть побайтно равен target.

Для нулевого XOR остатка нельзя создавать пустой payload leaf. Это снижает metadata и не усложняет восстановление.

### 4.3. Digest semantics

- source_sha256 — хеш canonical contiguous bytes исходной source region до transform;
- residual leaf digest — хеш raw XOR residual;
- target_sha256 — хеш canonical contiguous bytes результата DOMAIN_REF.

Полное чтение DOMAIN_REF node проверяет target_sha256. Region read проверяет целостность прочитанных physical leaves и dependencies, но не заявляет полную проверку target block SHA, если вся область узла не была прочитана. Это та же граница между selective read и full object verification, что и у существующего Reader.

## 5. Графовые ограничения

F3 использует конечный ориентированный ациклический граф.

1. source_node и residual_node обязаны существовать.
2. source_node должен предшествовать DOMAIN_REF node в топологическом порядке записи.
3. self-reference запрещён.
4. Все node dependencies входят в один RFSRF2 archive; external archive references пока не поддерживаются.
5. source dtype должен совпадать с target dtype.
6. Для identity source shape обязан равняться target shape.
7. Для transpose_2d source shape обязан быть обратным target shape.
8. residual node, если указан, обязан иметь target shape/dtype/itemsize.
9. source_sha256 и target_sha256 должны быть корректными 64-символьными lower-case hex digests.
10. Общая глубина graph ограничена 128 узлами; число узлов — 2 000 000; manifest — 128 MiB; leaf bytes — 64 MiB максимум. Data-dependency chain (LEAF/REF/XOR/DOMAIN_REF) в writer и reader ограничена 64 узлами; SPLIT geometry path учитывается отдельно в общем лимите128. Узлы имеют не более двух зависимостей. Payload ranges обязаны без пропусков и пересечений покрывать весь payload.
11. Каждый node, на который ссылается DOMAIN_REF, должен быть достижим из tensor/version root. Orphan source nodes не принимаются как скрытое хранилище.
12. GC/compaction сохраняет все source dependencies, достижимые из оставшихся roots.

Source block может сам быть SPLIT, REF, XOR или DOMAIN_REF. Это позволяет строить рекурсивное reuse-дерево, но DAG depth остаётся ограниченной.

## 6. Encoder: порядок решения

F3 encoder не доверяет предварительному размеру F2. Для каждого target block он сравнивает фактические candidate encodings, но число дорогих codec probes ограничено отдельным encoder budget.

### 6.1. Baseline

1. Получить canonical raw target bytes.
2. Вычислить current best standalone leaf encoding через допустимый действующий leaf-codec portfolio.
3. Учесть raw/deflate transform descriptor, node metadata и payload overhead.

### 6.2. DOMAIN_REF candidate

Для каждого F2 candidate, чей source node уже создан и на который хватает encoder cost-probe budget:

1. Разрешить source node из map block_id → graph node ID.
2. Прочитать исходный source block в canonical bytes.
3. Применить допустимый exact transform.
4. Вычислить XOR residual.
5. Если residual весь нулевой — записать residual_node=null.
6. Иначе закодировать residual через действующий exact leaf codec.
7. Подсчитать DOMAIN_REF node metadata и полную стоимость residual.
8. Сравнить с standalone target leaf.

Encoder cost-probe budget на одну сборку: не более 100 000 кандидатов и не более 4 GiB суммарных residual raw bytes, переданных на точную codec-оценку. При исчерпании бюджета оставшиеся кандидаты пропускаются; Writer записывает число проверенных/пропущенных кандидатов и флаг `encoder_candidate_cost_probe_budget_exhausted`. Это ограничивает объём raw codec inputs, но не является точной оценкой CPU времени: один residual проходит несколько transform/compression вариантов.

### 6.3. Выбор

Выбирается минимальная фактическая стоимость:

\[
C_{candidate} =
C_{domain\_node} +
C_{residual\_leaf} +
C_{new\_metadata}
\]

В сравнение входят только дополнительные байты: source node уже обязан быть сохранён как доступный root/subtree и учитывается один раз в общей стоимости graph.

Правила:
- candidate принимается только если фактический размер строго меньше baseline;
- равная стоимость выбирает standalone LEAF, чтобы минимизировать graph complexity;
- при равной стоимости нескольких DOMAIN_REF выбирается кандидат с меньшей dependency depth, затем с меньшим source order;
- если ни один candidate не выигрывает, используется обычный LEAF;
- F2 candidate с approximate mode игнорируется F3;
- source node ID назначается только после того, как его payload/выражение создано и проверено на уровне encoder contract.

Это локальный deterministic policy. Глобальная оптимизация shared source DAG может быть отдельным улучшением, но не должна усложнять первую точную версию.

## 7. Reader и region decode

Новая операция добавляется в dispatch существующего recursive region reader.

### identity

Запрошенные target bounds передаются source node без изменения. Residual читается по тем же bounds. Результат — bytewise XOR.

### transpose_2d

Для source shape [rows, columns] и target shape [columns, rows] область target:

\[
[(r_0,r_1),(c_0,c_1)]
\]

соответствует source области:

\[
[(c_0,c_1),(r_0,r_1)]
\]

Reader читает только эту source region, транспонирует полученный tile, читает соответствующую residual region и применяет XOR.

### Ограничения

- Region decoder не должен материализовать весь source tensor при запросе маленькой target region.
- Temporary tile size ограничивается исходным region request и существующими decode limits.
- Source cache использует node identity и корректный accounting.
- Compound seek/read/cache operations должны быть безопасны либо Reader используется изолированно в одном контексте.
- Неизвестный transform отклоняется до обращения к payload.
- Ошибка source/residual не должна возвращать частично восстановленные bytes.

### 7.1. Working-set admission для Reader

Три размера являются независимыми:
- `max_output_bytes` ограничивает только логический byte size возвращаемой области;
- `cache_bytes` — retained decoded LEAF raw bytes в LRU;
- `max_working_bytes` — optional admission limit для консервативной оценки working set конкретного decode path.

Reader предоставляет `estimate_region_working_bytes(version, name, region, include_output_array=False)`. Оценка рекурсивно учитывает:
- физический encoded LEAF, inflate/inverse-transform buffers, полный decoded leaf и selected region copy;
- одновременное удержание первого результата во время чтения второго в XOR;
- source/transformed buffers во время DOMAIN_REF, включая transpose и residual XOR;
- destination array, child byte results и final serialization в SPLIT;
- configured `cache_limit` как консервативный reserve, а для `read_region()` — также итоговую NumPy array copy.

Пусть `R` — output bytes текущего region, `S` — physical LEAF stored bytes, `L` — full raw LEAF bytes, `L_left` — размер результата левой ветви SPLIT. Код использует следующие conservative recurrences для явных live buffers (все пики включают возвращаемые child bytes):

| Node | Conservative peak |
|---|---|
| REF | `P(target)` |
| LEAF | `max(S + 4*L, L + 2*R)` |
| XOR | `max(P(base), R + P(delta), 4*R)` |
| DOMAIN_REF без residual | `max(P(source), T)` |
| DOMAIN_REF с residual | `max(P(source), T, H + P(residual), H + 3*R)` |
| SPLIT | `max(2*R, R + P(left), R + L_left + P(right), 3*R)` |

Для DOMAIN_REF identity `H=R, T=R`; для transpose `H=2*R, T=3*R`. `T` покрывает source bytes, transpose ndarray и serialized transpose bytes. Множитель `4*L` для LEAF покрывает composite byte-unshuffle + inverse-predictor path с одновременно живыми transformed/unshuffled/result buffers. Финальная оценка равна `cache_limit + P(root)`, плюс `R` для array-returning API.

`read_region_bytes()`, `read_region()`, `read_tensor()` и `iter_tensor_blocks()` принимают необязательный `max_working_bytes`; проверка выполняется до traversal конкретной области/tile. Для streaming лимит применяется к каждому выдаваемому tile, а не суммируется между последовательными tiles. `verify_all(max_working_bytes=...)` также передаёт admission limit каждому проверяемому tile. Для array API учитывается дополнительная копия результата. `RFSRecursiveFamilyRuntime.stream_linear()` и `stream_recursive_family_linear()` принимают `reader_max_working_bytes` и передают его в Reader отдельно для weight/bias tiles.

Это **консервативный admission estimate, не hard cap process RSS**. Он не включает Python object overhead, allocator fragmentation, native zlib/NumPy/BLAS workspaces, память вызывающего кода и другие одновременные операции. Default остаётся `None` для обратной совместимости; caller явно включает admission limit. Нельзя называть его измеренным peak RAM без отдельного OS-level evidence.

## 8. Метрики и acceptance

F3 оценивается отдельно по четырём направлениям.

### Exactness
- полный target tensor SHA-256;
- byte parity для каждого reconstructed block;
- dtype/shape preservation;
- correct transpose and partial region mapping.

### Storage
- target standalone leaf bytes;
- DOMAIN_REF + residual bytes;
- source storage counted once;
- manifest/index/footer overhead;
- total RFSRF2 size против RFSRF1 и независимых checkpoint baseline.

### Read path
- bytes прочитано и decoded;
- число source dependency traversals;
- region amplification;
- decode cache hits;
- peak host RAM.

### Graph validity
- DAG/cycle constraints;
- source/residual existence;
- root reachability and orphan detection;
- dependency depth and node limits;
- version compatibility and corruption behavior.

## 9. Кодовая декомпозиция

Предполагаемые новые компоненты:

| Компонент | Фактическое состояние prototype |
|---|---|
| rfs2/fractal_discovery.py | F2 candidate discovery; analysis-only report |
| RFSRecursiveFamilyV2Writer в rfs2/recursive_family.py | принимает NumPy tensors, разбивает на блоки, discovers candidates, сравнивает LEAF и DOMAIN_REF cost в пределах encoder budget, пишет RFSRF2 |
| RFSRecursiveFamilyReader | dispatch RFSRF1/RFSRF2, schema validation, DAG/reachability, source locator validation, region decode |
| RFSRecursiveFamilyRuntime | использует общий Reader; может читать RFSRF2 и отдавать decoded blocks существующему streaming linear path |
| F2 adapter | передаёт кандидатов в writer; writer повторно проверяет dtype/shape/order и стоимость |

RFSRF1 writer/reader semantics сохранены в том же модуле. Новый writer и reader добавлены в существующий Recursive Family subsystem; отдельный Fractal Engine/package не создаётся.

## 10. Выход F3: prototype implementation status

### Добавлено в код

- [x] RFSRF2 physical magic and manifest version dispatch.
- [x] RFSRF2 snapshot writer с узлами SPLIT/LEAF/REF/DOMAIN_REF.
- [x] Exact bytewise XOR residual; zero residual represented by null.
- [x] identity и transpose_2d byte-preserving transforms.
- [x] Для каждого кандидата, прошедшего bounded encoder budget, cost повторно пересчитывается через текущий W16 _best_leaf; сравнивается фактический residual/leaf payload и сериализованный marginal JSON-entry cost новых узлов. Fixed manifest fields и уже записанные source nodes общие для сравниваемых вариантов; глобальный graph optimizer не выполняется. При исчерпании бюджета shortlist может быть рассмотрен не полностью.
- [x] Final build report выполняет точный file-size reconciliation: header + manifest + payload + footer = физический file size. Отдельно сообщает header_bytes, manifest_bytes, node_descriptor_bytes, fixed_manifest_bytes, payload_bytes, footer_bytes, container_overhead_bytes, logical_tensor_bytes, payload_ratio, storage_ratio и space_savings относительно исходных logical tensor bytes; при Safetensors import дополнительно source_container_ratio и source_container_savings.
- [x] Reader validates source/residual nodes, dtype/shape, declared/known capabilities, canonical block_id derived from object/version/tensor/region, tensor roots, source locator to exact tensor/version/region node mapping, DAG depth, node order, reachability and orphan nodes.
- [x] Reader.iter_tensor_blocks() emits row-major C-contiguous tiles bounded by max_block_bytes, splitting oversized rows along an inner axis.
- [x] Existing stream_linear_from_chunks consumer correctly accepts fragments that split rows; its carry buffer can grow to one full row plus the next tile, so wide layers may exceed max_block_bytes without materializing the full matrix.
- [x] Region reader dispatches DOMAIN_REF, including transpose region mapping.
- [x] RFSRF1 remains a separate magic/version path in the same Reader.
- [x] Existing Recursive Family Runtime uses the unified Reader and therefore has an L1 decoded-block path for RFSRF2.
- [x] Public API exports the new writer/reader, Safetensors builder and F2 discovery symbols lazily from rfs2.__init__, preserving lightweight imports of the base archive.
- [x] Added build-rfsrf2 CLI command for a single Safetensors checkpoint.
- [x] Scalar tensors are represented as rank-0 LEAF/DOMAIN_REF nodes without shape coercion.

### Ограничения prototype

- Direct Writer принимает NumPy arrays и хранит ссылки/буферы до finalize. Safetensors adapter обходит это ограничение: он последовательно пишет входные tensor blocks в один disk-backed mmap spool и передаёт zero-copy NumPy views. Полная модель не копируется в Python heap.
- Safetensors adapter делит source tensors на row-major contiguous tiles по max_chunk_bytes; если одна leading-dimension row больше лимита, она дополнительно режется по внутренней оси. Для RFSRF2 max_chunk_bytes ограничен 64 MiB.
- Runtime Reader stream делит reconstructed tensors на row-major tiles по max_block_bytes; произвольный read_region по-прежнему материализует запрошенную область. В RFSRF2 decode одной физической LEAF ограничен raw_size <= leaf_bytes; Reader проверяет, что DEFLATE stored_size строго меньше raw_size (такое же правило использует Writer), поэтому encoded payload одной RFSRF2 LEAF также не превосходит leaf_bytes. Это явная гарантия RFSRF2; у RFSRF1 сохранена прежняя validation semantics без нового leaf_bytes cap.
- LRU ограничивает сумму len(raw) закэшированных decoded LEAF bytes, а не число узлов и не полный process RAM. Reader.cache_info() возвращает limit_bytes/current_bytes/entries для точного raw-byte accounting; clear_cache() освобождает retained LEAF buffers, а close() вызывает clear_cache().
- Вставка новой LEAF сначала вытесняет старые cache entries, чтобы retained LRU accounting никогда не превышал cache_limit. Однако новая decoded LEAF создаётся до вставки, поэтому resident cache и in-flight decode buffers могут сосуществовать.
- max_output_bytes ограничивает конечную область, но не промежуточные графовые allocations. Optional max_working_bytes использует estimate_region_working_bytes() для консервативного preflight рекурсивных LEAF/XOR/DOMAIN_REF/transpose/SPLIT buffers и configured cache reservation. Это admission estimate, не process-RSS hard cap: Python overhead, allocator fragmentation и native zlib/NumPy workspaces исключены.
- max_block_bytes ограничивает размер выдаваемого stream tile, но не полный peak одной операции. iter_tensor_blocks() может применять max_working_bytes отдельно к каждому tile; последовательные tile estimates не суммируются. read_region/read_region_bytes ограничены размером запрошенной области, а read_tensor намеренно материализует полный tensor.
- CPU stream_linear_from_chunks собирает неполные строки в carry buffer. Это не полная матрица, но память может достигать размера одной строки плюс входной tile; для очень широкой матрицы это может быть больше max_block_bytes и является отдельной границей L1 runtime.
- Runtime `reader_max_working_bytes` ограничивает только Reader decode одного tile. Он не включает накопленный полный bias в bytearray и его Torch clone, caller input, final operator output, stream carry buffer или параллельные операции. Эти allocations остаются отдельным consumer/runtime memory budget; runtime statistics сохраняют переданное per-tile значение.
- При add_tensor фиксируется SHA-256 исходного массива; finalize проверяет неизменность входа до discovery и перед записью roots. Metadata копируется через JSON snapshot. Число ожидаемых tiles, максимальный tile bytes и суммарный input byte budget проверяются при add_tensor до регистрации массива. Вызывающая сторона обязана не модифицировать input arrays во время finalize; hash checks не заменяют синхронизацию с конкурентной записью в массивы.
- F2 discovery ограничивает блоки (по умолчанию 32 768), общий вход (16 GiB; hard cap 1 TiB), число candidate pairs, candidate scan bytes и число кандидатов на блок. Отдельно RFSRF2 encoder ограничивает точные candidate-cost probes: 100 000 кандидатов / 4 GiB residual raw bytes на сборку. При исчерпании бюджета остальные shortlist entries пропускаются, это отражается в build_stats. Safetensors builder динамически масштабирует лимиты блоков/байтов по размеру source. При этом block list и hash/LSH indexes остаются in-memory.
- Default block layout shape-aware: выбирается максимально крупный near-proportional rectangular tile в рамках leaf_bytes. Safetensors builder заранее вычисляет точное количество tiles из shape/block_shape; hard limit — 100 000 blocks.
- Первая версия создаёт один snapshot/version; append versions, branching, cross-archive source refs и external anchors не реализованы.
- Разрешены только identity и transpose_2d. Нет affine floating-point transforms, low-rank/SVD, sparse residuals или quantized residuals.
- DOMAIN_REF пока не выполняет native matrix compute. Runtime восстанавливает нужные bytes/region и передаёт их обычному оператору.
- Local candidate ranking остаётся greedy и использует точный marginal cost новых node entries/payload; глобальное сравнение альтернативных графов, shared-source lifetime и поиск оптимального source pool остаются открытыми. Final archive accounting уже точный и включает полный manifest/header/payload/footer.
- Safetensors builder требует временного дискового mmap-spool примерно размера исходных несжатых тензоров; при недостатке свободного места сборка остановится. RAM не содержит полной копии checkpoint, но индекс и block metadata остаются in-memory, поэтому peak process RAM растёт с числом блоков.
- CLI команда build-rfsrf2 добавлена; append/branching и настройки глобального graph optimizer пока не предусмотрены.

### API прототипа

Примеры интерфейса; не запускались в рамках статического review:

~~~~python
from rfs2 import (
    RFSRecursiveFamilyV2Writer,
    RFSRecursiveFamilyReader,
    build_rfsrf2_from_safetensors,
)

# Disk-backed import from one Safetensors checkpoint.
report = build_rfsrf2_from_safetensors(
    "model.safetensors",
    "model.rfsrf",
    leaf_bytes=8 * 1024 * 1024,
)

with RFSRecursiveFamilyReader("model.rfsrf") as reader:
    restored = reader.read_tensor("base", "layer.0.weight")

# In-memory array path remains available for smaller inputs.
with RFSRecursiveFamilyV2Writer(
    "small-model.rfsrf",
    version="base",
    object_id="checkpoint-A",
) as writer:
    writer.add_tensor("layer.0.weight", weight_array)
    build_report = writer.finalize()
~~~~

CLI:
~~~~bash
python -m rfs2.recursive_family build-rfsrf2 \
  --source model.safetensors \
  --output model.rfsrf \
  --leaf-mib 8 \
  --chunk-mib 4
~~~~

Для BF16 adapter сохраняет исходные 16-bit bit patterns без числового преобразования. Scalar tensors также сохраняются как rank-0 tensors. Safetensors путь требует временное место на диске примерно под весь uncompressed tensor payload.

### Evidence boundary

Код и документация статически прочитаны после внесения изменений. **Не выполнялись** импорты, исполнение Python, тесты, сериализация/десериализация на реальном файле, сборки, benchmarks или GPU checks. Поэтому:

- exactness, writer/reader interoperability и RFSRF1 compatibility описаны как кодовые контракты, но не как runtime-proven PASS;
- экономия размеров пока не измерена;
- bounded RAM/VRAM не заявляется;
- native compute не реализован.

F3 prototype implementation начата, но фаза **не принята** до разрешённой владельцем проекта проверки и последующего закрытия оставшихся границ.
