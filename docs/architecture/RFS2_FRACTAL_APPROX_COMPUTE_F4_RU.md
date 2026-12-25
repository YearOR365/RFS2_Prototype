# RFS2 — F4 Controlled-Loss Fractal Compute: архитектурная спецификация

**Предыдущая фаза:** F3 Lossless Fractal Encoder  
**Общая линия:** RFS2 Fractal Weights & Compute Track  
**Статус:** архитектурная спецификация + изолированный CPU reference prototype; physical RFSRF3 archive/runtime ещё не реализованы.

---

## 1. Назначение F4

F4 добавляет второй, отдельно маркированный режим представления весов:

- F3 LOSSLESS FRACTAL сохраняет исходные байты без числовой погрешности.
- F4 CONTROLLED-LOSS FRACTAL разрешает аппроксимацию с явным error budget и измеряемой стоимостью.

F4 должен решать не только задачу «как сохранить меньше байтов», но и задачу «как выполнить оператор, не восстанавливая всю плотную матрицу».

Факт наличия похожих блоков в обученных весах не предполагается заранее. Pattern Discovery предлагает кандидатов; только encoder, quality policy и фактическая стоимость могут разрешить представление.

## 2. Математическое представление

Для target-блока весов \(W_i\) выбирается source-блок \(D_j\), преобразование \(T_i\), масштаб \(\alpha_i\), сдвиг \(b_i\) и остаток:

\[
W_i \approx \alpha_i T_i(D_j) + b_i\mathbf{1}_{n}^{T} + R_i
\]

Здесь \(T_i\) — строго обратимое переставляющее преобразование: identity, transpose или явно объявленная permutation. Сначала F4 поддерживает только identity и transpose из F3.

Остаток допускает несколько взаимоисключающих или комбинируемых профилей:

\[
R_i \approx U_iV_i^T + S_i + Q_i
\]

- \(U_iV_i^T\) — low-rank компонент ранга \(r\);
- \(S_i\) — sparse residual с явными индексами и значениями;
- \(Q_i\) — quantized dense residual с явно записанными scale/zero-point и форматом.

Не каждый target обязан использовать все компоненты. Разрешены простые профили AFFINE_ONLY, LOW_RANK, SPARSE, QUANTIZED_DENSE и гибридные профили, только если их полная стоимость и quality gates лучше альтернатив.

### 2.1. Разложение по форме

Для матрицы \(W\in\mathbb{R}^{m\times n}\), source \(D\) той же формы и входа \(X\in\mathbb{R}^{n\times k}\):

\[
WX \approx \alpha T(D)X + b(\mathbf{1}_{n}^{T}X) + U(V^TX) + SX + QX
\]

Здесь vector b in R^m задаёт per-output-channel offset каждого элемента строки W, поэтому его вклад равен b(1_n^T X). Альтернативный scalar-per-block offset c задаёт c 1_m 1_n^T и даёт c 1_m(1_n^T X). Это не обычный post-matmul layer bias; layer bias остаётся отдельной операцией и не включён в descriptor v1.

Если \(T(D)=P_rDP_c\), оператор обязан выполнить перестановку выходных строк и входных каналов с точно заданными inverse mappings. Реализация не должна молча менять layout/contiguity или трактовать transpose как арифметическое преобразование.

## 3. Residual profiles

### AFFINE_ONLY

\[
R_i \approx 0
\]

F2 discovery currently estimates only one scalar \(\alpha\) and one scalar \(b\) per flattened block; this is an analysis-only candidate, not an encoder codec. F4 must declare the coefficient granularity explicitly:
- scalar-per-block;
- per-output-channel;
- per-group with a versioned axis/group-size contract.

A vector \(b\in\mathbb{R}^{m}\) broadcasts over input columns and contributes \(b(\mathbf{1}^{T}X)\). A scalar offset is a different representation and contributes \(b\mathbf{1}_{m}(\mathbf{1}_{n}^{T}X)\). The manifest must not infer one from the other.

Хранит coefficients и измеренную ошибку аппроксимации. Сам по себе affine reuse **не уменьшает плотные FLOPs**: умножение на source matrix всё ещё выполняется.

### LOW_RANK

\[
R_i \approx U_iV_i^T,\quad U_i\in\mathbb{R}^{m\times r},\;V_i\in\mathbb{R}^{n\times r}
\]

Вычисление:

\[
R_iX \approx U_i(V_i^TX)
\]

Стоимость плотных умножений пропорциональна \(r(n+m)k\), а не \(mnk\), но прибавляются чтение факторизованных параметров и промежуточный буфер \(V^TX\). Профиль выгоден только при достаточно малом \(r\) и подходящей форме входного batch.

Rank не выбирается только по норме остатка: он выбирается по совместной storage/compute/error objective.

### SPARSE

\[
R_i \approx S_i
\]

Хранит sparse indices + values. Native operator может пропустить нулевые значения, но только если layout, sparsity pattern и hardware kernel обеспечивают реальное преимущество. Низкая математическая плотность не гарантирует меньшую latency: metadata, irregular memory access и малый batch могут сделать sparse path медленнее dense.

### QUANTIZED_DENSE

Остаток квантуется blockwise/groupwise:

\[
Q_i \approx scale_g \cdot q_i
\]

В каждом профиле фиксируются signedness, bit width, group axis/size, scale dtype, rounding rule, saturation behavior и zero-point semantics. Для symmetric INT8 reference profile предлагается signed range [-127, 127], zero-point=0 и round-to-nearest-even; scale хранится в явно объявленном dtype и scope. Не допускается «неявная INT8»: decode и native operator обязаны использовать один и тот же численный контракт.

### HYBRID

Low-rank + sparse или low-rank + quantized residual допускаются только если компоненты непересекающиеся либо имеют однозначный порядок сложения. Для первого прототипа рекомендован выбор одного residual profile на block, а не произвольное число вложенных профилей.

## 4. Error budget

Каждый approximate node обязан содержать:

- error_metric_id и версию определения метрики;
- relative_l2_error;
- max_abs_error;
- rmse;
- cosine_similarity;
- source/target hashes и dtype/shape;
- заданный error_budget;
- quality_gate и статус approval;
- параметры quantization/rank/sparsity, достаточные для точного воспроизведения объявленного approximate decoder.

Для весового блока основной screening metric:

\[
e_W=\frac{\lVert W-\hat W\rVert_F}{\max(\lVert W\rVert_F,\epsilon)}
\]

Для оператора на representative calibration inputs:

\[
e_{op}=\frac{\lVert WX-\hat W X\rVert_F}
{\max(\lVert WX\rVert_F,\epsilon)}
\]

e_op часто ближе к реальной ошибке слоя, поскольку учитывает распределение входных активаций. Но он зависит от calibration set и потому не заменяет weight-level metric.

Не вводится единый универсальный budget для всех моделей. Budget назначается на block/layer/workload, затем агрегируется на model-level policy. Не прошедший budget кандидат остаётся analysis-only или отбрасывается.

### 4.1. Накопление ошибки в сети

Для последовательности слоёв локальная ошибка весов распространяется на последующие активации. Упрощённая оценка для Lipschitz-ограниченной активации:

\[
\lVert \delta h_{\ell}\rVert
\le
L_{\ell}\left(
\lVert W_{\ell}\rVert\,\lVert\delta h_{\ell-1}\rVert
+
\lVert W_{\ell}-\hat W_{\ell}\rVert\,\lVert h_{\ell-1}\rVert
\right)
\]

Это мотивирует распределять общий budget между слоями, а не независимо отдавать каждому слою одинаковую ошибку. Реальная approval policy должна учитывать модельный output, а не только локальные нормы.



## 4.2. Numerical reference semantics

До GPU backend фиксируется один CPU reference arithmetic profile:

- все параметры codec и все исходные элементы approximate block должны быть конечными числами; NaN/Inf ведут к exact fallback, если отдельный non-finite preservation profile не объявлен;
- decoder parameters имеют явные dtype и endianness в schema;
- порядок применения source transform, affine term, low-rank branch и residual фиксирован schema version;
- accumulator dtype объявляется отдельно от storage dtype; первый CPU reference profile использует FP32 accumulation для F16/BF16/FP32 inputs и FP64 только при явно заявленном F64 path;
- rounding, saturation, zero-point и dequantization order определены до сериализации;
- CPU reference decoder обязан быть детерминированным для одинаковых bytes, schema и arithmetic profile; backend допускает небольшие численные отклонения только в пределах отдельного backend tolerance.

F2 affine/FP16/INT8 values остаются только estimates. Их нельзя использовать как RFSRF3 codec parameters без повторного fit, полной сериализации metadata и проверки тем же reference decoder.

## 5. Native compute contract

F4 добавляет structured operator path (L2). Для linear layer Runtime должен уметь:

1. разрешить source block и его transform;
2. выполнить source matmul;
3. выполнить low-rank residual branch, если объявлен;
4. выполнить sparse/quantized residual branch, если объявлен;
5. сложить ветви с зафиксированной точностью accumulator;
6. применить bias ровно один раз;
7. вернуть output dtype/layout, заданный оператором.

Не должно быть скрытого декодирования в плотную W перед запуском. Если backend не поддерживает конкретную комбинацию профилей, Runtime явно выбирает L1 decode-to-tile fallback либо отклоняет запрос согласно policy. L1 fallback использует reconstructed approximate weight; он не должен маркироваться как native compute.

### 5.1. Вычислительная стоимость

| Представление | Storage | FLOPs | Что определяет выгоду |
|---|---|---|---|
| F3 exact DOMAIN_REF | source ref + exact residual | как у плотного W при обычном linear | экономия хранения, но не FLOPs |
| F4 AFFINE_ONLY | ref + coefficients | примерно плотный matmul | reuse/storage, а не compute |
| F4 LOW_RANK | ref + U/V | source dense matmul + low-rank branch | rank, batch size, reuse |
| F4 SPARSE | ref + sparse indices/values | зависит от nnz и kernel | sparsity, layout, memory coalescing |
| F4 QUANTIZED_DENSE | ref + packed residual | может снизить bandwidth; FLOPs не обязательно ниже | dequantization cost и kernel fusion |

Storage bytes, peak RAM/VRAM, memory bandwidth, FLOPs и latency публикуются раздельно. Ни один показатель не подменяет другой.

## 6. Формат и совместимость

F4 не расширяет RFSRF2 молча. Ввиду численно новой семантики вводится новая major версия семейства — предварительно RFSRF3 — с capability declarations для approximate operators.

RFSRF3 должен:
- сохранять точные RFSRF2 SPLIT/LEAF/XOR/REF/DOMAIN_REF semantics;
- добавлять отдельные approximate node operations;
- хранить decoder parameters и error metadata в manifest;
- fail closed при неизвестном residual profile или operator contract;
- отличать EXACT и APPROXIMATE при inspect/verify/report;
- не заявлять byte-exact parity для approximate nodes.

Старый RFSRF1/RFSRF2 Reader не должен принимать RFSRF3 по совпадению manifest fields. Для approximate node требуется новая magic/schema dispatch.

## 6.1. RFSRF3 approximate-block descriptor v1

Первый CPU reference descriptor имеет schema id `RFSRF3_APPROX_BLOCK` и `schema_version=1`. Это контракт одного двумерного блока, не физический manifest всего RFSRF3 archive.

Обязательные поля верхнего уровня:

| Поле | Контракт |
|---|---|
| `schema` | `RFSRF3_APPROX_BLOCK` |
| `schema_version` | integer `1` |
| `shape` | две положительные размерности `[m,n]` |
| `dtype` | `F16/BF16/F32/F64` |
| `arithmetic_profile` | `CPU_REFERENCE_V1` |
| `accumulator_dtype` | `F32` для F16/BF16/F32, `F64` для F64 |
| `rounding_mode` | `ROUND_TO_NEAREST_EVEN` |
| `nonfinite_policy` | `REJECT` |
| `profile` | один из AFFINE_ONLY / LOW_RANK / SPARSE / QUANTIZED_DENSE |

`source` содержит `shape`, `transform` (identity/transpose_2d) и lowercase `sha256` исходных canonical little-endian bytes. В schema v1 source и target обязаны иметь один dtype, объявленный полем `dtype`. Верхнеуровневый `target_sha256` фиксирует bytes оригинального target, по которому encoder получил error metrics; decoder не может проверить его без оригинального target. `affine` содержит finite scalar `scale` и `bias_mode`:
- `none` — без bias;
- `scalar` — один scalar offset для всех элементов блока;
- `output_channel` — payload vector `[m]`, broadcasting по input columns.

`residual.kind` обязан соответствовать profile:
- AFFINE_ONLY → `none`;
- LOW_RANK → `low_rank`, payload U `[m,r]`, V `[n,r]`, explicit rank и factor_dtype F32/F64;
- SPARSE → `sparse_coo`, signed rows/cols I32/I64 и values F32/F64; индексы строго row-major sorted, unique и in bounds;
- QUANTIZED_DENSE → `quantized_dense`, signed INT8 matrix, `zero_point=0`, values в `[-127,127]`, scale dtype F32/F64 и per-tensor или group-wise scale mapping через group_axis/group_size.

`error` содержит `metric_id=RELATIVE_FROBENIUS_L2_V1`, relative_l2, max_abs_error, rmse, cosine_similarity, error_budget и `quality_gate=APPROVED`. Descriptor validator проверяет конечность чисел и `relative_l2 <= error_budget`, но это не доказывает заявленную ошибку: исходный target отсутствует на decode path. Это обязательство encoder/calibration pipeline.

Опциональный `reconstructed_sha256` — digest canonical output bytes после output dtype rounding. Он проверяет воспроизводимость decoder, но не заменяет error metrics.

В schema v1 **нет HYBRID profile**. Комбинации нескольких residual branches требуют отдельной schema version с фиксированным execution order и отдельным payload cost model.

### CPU reference encoder, decoder and structured operator prototypes

Добавлен `rfs2/fractal_approx.py`:
- `validate_approximate_descriptor()` валидирует schema, shape/dtype, arithmetic profile, error budget и shape/dtype payload references; неизвестные поля fail closed, payload keys должны точно соответствовать ссылкам descriptor, floating payloads проверяются на конечность;
- `fit_affine_only_approximation()` строит AFFINE_ONLY candidate и возвращает его только при прохождении post-rounding error budget;
- `fit_low_rank_approximation()` строит AFFINE + заданный-rank SVD residual descriptor для одного source/target pair; после факторизации вызывает тот же decoder, измеряет post-rounding error и возвращает descriptor только если заданный error budget пройден;
- `fit_sparse_approximation()` выбирает до max_nnz наибольших по модулю affine residual values, с deterministic index tie-break, и сериализует sorted unique COO;
- `fit_quantized_dense_approximation()` квантует affine residual в symmetric signed INT8 с per-tensor или group-wise scale по axis 0/1;
- LOW_RANK fitter принимает явно заданный rank; sign convention факторов нормализуется, но при кратных singular values LAPACK backends могут выбрать разные базисы в вырожденном подпространстве. Hashes фиксируют фактически полученные source/factors/target; межмашинный bit-identical fit пока не обещается.
- SPARSE fitter использует deterministic top-|residual| selection и возвращает row-major unique COO; фактическое число nnz может быть ниже max_nnz после удаления значений, обнулившихся при storage cast.
- QUANTIZED_DENSE fitter использует round-to-nearest-even и scale в accumulator/storage-compatible dtype; group_axis=0 задаёт группы output rows, group_axis=1 — группы input columns.
- Fitter имеет input/output/payload byte limits, но SVD workspace зависит от NumPy/LAPACK backend и не является строго bounded-RAM.
- `decode_approximate_block()` выполняет affine base + один residual branch на CPU;
- `apply_approximate_linear()` вычисляет L2 operator для всех четырёх профилей при X layout [in_features, batch]; source matmul и residual branches выполняются отдельно, полная target matrix не восстанавливается.
- `apply_approximate_linear_group()` принимает несколько descriptors с одним source SHA-256, source shape, transform, dtype и одним X; выполняет общий source@X один раз, затем отдельные affine/residual branches для каждого target. Редукция `sum(X)` для affine weight-offset общая и учитывается один раз. Для scalar offset произведение `c·sum(X)` вычисляется один раз на target и broadcast-add выполняется по строкам; для output-channel offset multiply/add считаются отдельно по каждой строке. Отчёт показывает source matmul FLOPs, которые были бы повторены при independent calls, и оценку сэкономленных FLOPs.
- LOW_RANK считает U(V^T X) с row-tiled output contribution; SPARSE COO аккумулирует ненулевые вклады по индексам; QUANTIZED_DENSE деквантует один output row и сразу умножает его на X.
- Per-output-channel weight offset в операторе даёт вклад b(1_n^T X), scalar offset даёт c 1_m(1_n^T X). В CPU operator scalar-вклад вычисляется через одну vector multiply на batch и broadcast-add по m строкам; channel-вклад требует отдельные multiply/add для каждой строки.
- L2 result возвращается в accumulator dtype (F32 для F16/BF16/F32 storage, F64 для F64); обычный layer bias и последующее output cast — отдельные операции.
- **Граница численной семантики:** L1 `decode_approximate_block()` восстанавливает матрицу и округляет каждый weight к storage dtype; L2 `apply_approximate_linear*()` вычисляет factorized expression напрямую в accumulator dtype без такого per-element weight rounding. Поэтому результат L2 не гарантированно равен `decode_approximate_block(...) @ X`. Post-rounding relative-L2 gate fitters оценивает ошибку весов, но не operator error для calibration inputs; до отдельного измерения e_op нельзя заявлять равенство или сохранение качества слоя.
- Grouped operator уменьшает повторный source matmul с N×2mnB до 2mnB для N targets с общим source/transform/X; residual branches остаются отдельными. Это аналитическая оценка CPU reference API, не end-to-end latency claim.
- LOW_RANK fitter принимает rank от вызывающей стороны; автоматический rank search, сравнение storage cost с leaf/quantized/sparse вариантами и global profile selection не реализованы. На сегодня это один rank candidate builder с post-rounding quality gate.
- L2 SPARSE/QUANTIZED_DENSE — reference CPU loops, не optimized sparse/INT8 kernels и не доказательство ускорения. Quantized residual остаётся плотным по числу элементов, хотя не собирается в отдельную dense FP matrix.
- Все descriptor/payload arrays в v1 используют canonical little-endian representation; payloads должны быть integrity-verified будущим graph Reader до передачи decoder-у. Текущий reference decoder не заменяет physical leaf digest verification.
- BF16 передаётся как uint16 bit patterns, compute выполняется в FP32, а output BF16 округляется round-to-nearest-even;
- source SHA-256 проверяется до вычисления; optional reconstructed SHA-256 — после output rounding;
- decoder не принимает target block, поэтому не может заново измерить относительную ошибку; он только валидирует сериализованное quality attestation.

Это reference implementation для дальнейшей статической интеграции, не RFSRF3 physical Reader/Writer и не performance kernel. Single-target L2 вызов по-прежнему выполняет dense source matmul. Explicit grouped API может сократить повторный source matmul для caller-supplied совместимых targets, но automatic group discovery, persistent runtime cache и end-to-end измерения не реализованы.

**Границы памяти (это не process-wide hard cap):**
- По умолчанию L1 decoder ограничивает output storage bytes 64 MiB и сумму supplied payload arrays 128 MiB. output cap считается в storage dtype; accumulator array при F16/BF16 использует FP32 и может быть вдвое больше output storage. Decoder материализует reconstructed matrix; LOW_RANK дополнительно создаёт dense U @ V.T. L1 API не имеет отдельного scratch limit, поэтому source canonicalization/conversion и промежуточные массивы не входят в эти два лимита.
- Single-target L2 operator по умолчанию ограничивает result bytes 256 MiB, supplied payload arrays 128 MiB и оценку explicit local scratch 64 MiB. Grouped L2 API имеет отдельные defaults: aggregate result bytes 512 MiB, суммарные supplied payload arrays 256 MiB и explicit local scratch 128 MiB. Для grouped path max_result_bytes учитывает все возвращаемые outputs, max_payload_bytes суммирует payload arrays всей группы, а scratch estimate включает shared source product и максимальную branch workspace. Single/grouped estimates также учитывают source staging/conversion, input conversion и affine vectors.
- Payload budget считает ndarray.nbytes caller-supplied arrays; это не лимит памяти, уже занятой этими arrays, и не включает дополнительные NumPy validation temporaries. Scratch estimate также не является точной границей peak RSS: NumPy temporaries, BLAS/LAPACK workspaces, allocator fragmentation, Python objects и runtime overhead могут потребовать дополнительную память. Fitters имеют отдельные input/output/payload byte limits, но SVD workspace backend-dependent.
- Все пределы можно переопределить явно. BF16 на входе/выходе представлен uint16 bit patterns, а не несуществующим в NumPy native dtype.
## 6.2. Per-block cost selector prototype

Добавлен `select_approximate_candidate()` для выбора среди уже fitted candidates одного блока и exact LEAF fallback. Он также учитывает affine offset operations и отдельные INT8 dequant multiply operations в арифметической оценке.

Вход включает:
- candidate_id, descriptor и payload arrays для каждого кандидата;
- source_anchor_bytes — дополнительный размер source leaf, если source ещё не сохранён/не разделяется;
- exact_leaf_total_bytes — стоимость exact fallback, уже включающую его leaf payload и descriptor;
- batch_size и веса storage/FLOPs/scratch objective;
- graph_reference_overhead_bytes и payload_record_overhead_bytes для явного учёта incremental metadata.

Для каждого кандидата вычисляются:
- canonical JSON descriptor bytes;
- payload array bytes и per-payload record overhead;
- graph reference overhead и optional new source anchor bytes;
- analytical source/residual FLOPs estimates;
- explicit CPU workspace estimate для source compute buffer, output и residual branch scratch;
- normalized objective score относительно exact LEAF baseline.

Нормированная objective:

\[
J(c)=w_B\frac{B_c}{B_{exact}}+
w_F\frac{F_c}{F_{exact}}+
w_M\frac{M_c}{M_{exact}}
\]

где (B) включает descriptor/payload/reference/source-anchor bytes, (F) — source matmul + affine offset + residual/dequant operations, (M) — explicit source compute buffer + output + branch scratch estimate. Веса задаются вызывающей стороной; по умолчанию (w_B=1,w_F=0,w_M=0).

Выбор детерминирован: objective score, затем total storage bytes, FLOPs, profile и candidate_id. Approximate candidate выбирается только если score строго меньше exact baseline; при равенстве или проигрыше остаётся EXACT_LEAF.

Это **per-block selector**, не global graph optimizer. Он не включает полный RFSRF3 manifest/index growth, cross-block shared-source lifetime, dedup/compaction или automatic group discovery. Отдельный explicit API apply_approximate_linear_group() переиспользует source@X, когда caller уже передал совместимую группу. Caller должен передать точные/оценённые exact-leaf bytes и bytes нового source anchor. Scratch estimate не включает BLAS workspace и весь process overhead. Latency model помечается NOT_ESTIMATED; score нельзя трактовать как прогноз времени инференса.

## 7. Порядок реализации F4

1. **F4.0 — Numeric schema:** residual profile IDs, parameter encodings, error metadata и mode separation.
2. **F4.1 — CPU reference decoder:** детерминированное восстановление approximate block по сериализованным параметрам.
3. **F4.2 — Low-rank profile:** candidate fitter для заданного rank, factors и exact shape/dtype contract; automatic rank search остаётся отдельной задачей.
4. **F4.3 — Sparse profile:** COO candidate fitter/decoder, index bounds/order/uniqueness; physical archive packing и bounded region decode остаются отдельной задачей.
5. **F4.4 — Quantized residual:** per-tensor/group-wise INT8 candidate fitter/decoder и accumulator contract; archive-level quantized payload integration ещё не реализовано.
6. **F4.5 — CPU structured linear operator:** вычисление ветвей без сборки полной dense matrix. Reference prototype добавлен для всех четырёх профилей; explicit grouped source@X reuse API также добавлен. Optimized kernels и automatic group discovery/cache не реализованы.
7. **F4.6 — Cost-aware planner:** per-block selector prototype уже есть; global graph planner, shared-source lifetime/reuse, full archive accounting и measured latency model остаются отдельными задачами.
8. **F4.7 — GPU kernels:** только после фиксации CPU semantics и соответствующих backend contracts.

## 8. Что F4 не обещает

- Наличие полезного self-similarity в каждом checkpoint.
- Автоматическое уменьшение FLOPs от DOMAIN_REF или affine scaling.
- Ускорение sparse path без подходящего kernel.
- Универсальную допустимую ошибку для всех слоёв/моделей.
- Сохранение качества модели только на основании Frobenius norm весов.
- Полностью bounded RAM только за счёт disk-backed tensor spool.
- GPU acceleration до появления structured CPU operator contract.

**Статус F4:** descriptor v1, single-candidate fitters AFFINE_ONLY/LOW_RANK/SPARSE/QUANTIZED_DENSE, CPU reference decoder и L2 CPU reference operator для всех четырёх профилей уже есть в изолированном модуле. RFSRF3 physical Reader/Writer, graph/source-locator integration, automatic rank search, global graph/profile planner, full archive accounting, measured latency model, optimized sparse/INT8 kernels, automatic group discovery/source-lifetime planner, global graph optimizer и GPU kernels ещё не добавлены; имеется explicit grouped L2 API и per-block objective selector. Runtime-проверок и измерений нет.
