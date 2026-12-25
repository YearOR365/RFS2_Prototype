# RFS2 — F2 Pattern Discovery: спецификация и текущее состояние

**Родительский документ:** [RFS2 Fractal Weights & Compute Track](../roadmap/RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md)  
**Код:** [rfs2/fractal_discovery.py](../../rfs2/fractal_discovery.py)  
**Рабочая ветка:** feature/fractal-pattern-discovery  
**Статус:** первая реализация discovery-компонента добавлена; статический review выполнен; эксплуатационные результаты не заявляются.

---

## 1. Назначение F2

F2 отвечает только на вопрос:

**Какие более ранние адресуемые блоки модели могут служить источниками для представления текущего блока, и есть ли у такой связи потенциальная выгода после учёта residual и metadata?**

F2 не создаёт Fractal Graph, не записывает архив и не изменяет модель. Он формирует кандидатов для последующей работы F3/F4.

Обнаруженное сходство ещё не является безопасной сериализуемой зависимостью. Encoder должен повторно проверить адресацию, dtype/shape, DAG, точность, размер реально закодированного residual и целостность источника.

## 2. Входной контракт

Главная единица поиска — FractalBlock:

- уникальный block_id;
- массив значений;
- object_id и version_id;
- имя тензора;
- координаты исходной области;
- необязательная группа/область модели.

Массив передаётся как ссылка/view и не изменяется. Вызывающая сторона обязана не менять его во время Discovery.

Функция iter_tensor_blocks() выдаёт неперекрывающиеся views с исходными region bounds. Порядок обхода сохраняется и имеет смысл для зависимостей. RFSRF2 Writer по умолчанию подбирает shape-aware rectangular block shape, максимально заполняя leaf-byte budget с учётом пропорций тензора; это уменьшает число мелких блоков у узких матриц.

### Порядок источников

Для любого найденного кандидата требуется:

\[
source\_order < target\_order
\]

Это простое и проверяемое правило строит топологически упорядоченные DOMAIN_REF предложения и исключает циклы на этапе discovery.

Практические схемы подачи блоков:

- **внутри одного checkpoint:** блоки идут в фиксированном порядке по тензорам и координатам; ранние блоки могут быть источниками для поздних;
- **между версиями:** сначала все допустимые source/base blocks, затем target blocks;
- **между слоями:** порядок слоёв фиксируется вызывающей стороной; несовместимые dtype/shape автоматически исключаются.

Если источник должен быть доступен всегда, включая будущие incremental appends, он должен принадлежать явно закреплённому anchor/base object. Порядок discovery сам по себе не заменяет политику жизненного цикла source object.

## 3. Реализованный поиск

В первой версии рассматриваются только два source transforms:

- identity;
- transpose для двумерных блоков, включая квадратные матрицы.

Другие перестановки и layout transforms отложены.

### 3.1. Exact identity / transpose

Для каждой source variant вычисляется SHA-256 по canonical contiguous bytes. Ключ поиска содержит dtype string, transformed shape и SHA-256 raw bytes.

При совпадении выполняется дополнительное побайтовое сравнение. Это точный DOMAIN_REF без residual. Сам digest не считается достаточным доказательством равенства.

### 3.2. Candidate shortlist

Для недублирующих блоков строится детерминированный SimHash fingerprint:

1. равномерная выборка до 128 значений по плоскому представлению блока;
2. центрирование и нормализация RMS;
3. 64 фиксированных случайных знаковых проекции с фиксированным seed;
4. поиск через 8 LSH bands по 8 бит;
5. учёт обеих полярностей fingerprint для поиска отрицательной affine-корреляции.

Это только дешёвый фильтр кандидатов. Hamming similarity fingerprint не является метрикой ошибки тензора и не используется как quality guarantee.

Кандидаты ранжируются по fingerprint similarity. Поиск ограничен сразу несколькими независимыми пределами: max_blocks, max_block_bytes, max_total_input_bytes, max_candidates_per_target (общий лимит всех типов кандидатов на target), max_bucket_entries_per_target, max_pair_evaluations и max_pair_raw_bytes. При срабатывании любого search cap отчёт выставляет search_truncated=true; отсутствие кандидата при усечённом поиске не является свидетельством отсутствия сходства.

### 3.3. LOSSLESS residual probe

Для shortlisted source variant рассчитывается точный bytewise XOR:

\[
\Delta_i = bytes(W_i) \oplus bytes(T(D_j))
\]

Оцениваются:

- baseline target: фактический лучший payload из текущего RFS2/W16 helper _best_leaf, плюс descriptor estimate;
- candidate: source reference metadata + transform metadata + exact XOR residual, закодированный тем же _best_leaf, плюс residual descriptor estimate.

Этот путь сохраняет точные исходные байты, если encoder сериализует тот же transform и весь XOR residual. Он не эквивалентен floating-point subtraction.

### 3.4. CONTROLLED-LOSS affine probe

Только для конечных floating-point блоков в пределах отдельного max_approximate_block_bytes fit-ится:

\[
W_i \approx \alpha D_j + b
\]

Затем оцениваются два варианта residual:

- FP16;
- symmetric INT8 с одним scale на блок.

Для каждого варианта вычисляются relative L2, max absolute error, RMSE и cosine similarity реконструкции. Payload estimate включает zlib-оценку residual и metadata для scale/параметров.

По умолчанию max_relative_l2=None. В таком случае варианты остаются UNREVIEWED_ERROR_BUDGET и eligible_for_encoder=false. Для допуска нужен отдельный бюджет, принятый владельцем конкретной модели/workload. Универсального quality threshold для всех весов RFS2 не вводит.

## 4. Стоимость и смысл результата

Отчёт содержит:

- baseline estimated bytes;
- DOMAIN_REF metadata bytes;
- transform and coefficient bytes;
- residual metadata/payload bytes;
- candidate estimated bytes;
- estimated storage savings;
- reconstruction error metrics;
- quality gate;
- source/target logical identities и порядок.

Размеры являются screening estimates, а не финальным writer output. Baseline и exact XOR residual используют текущий W16 _best_leaf helper, общий с текущим RFSRF leaf encoder; quantized FP16/INT8 residual пока оцениваются zlib size. Полный RFSRF2 manifest/index overhead, root descriptors и фактическая сериализация DOMAIN_REF остаются оценочными.

Поэтому eligible_for_encoder означает только прохождение discovery screen, а не разрешение на production encoding. F3 обязан сравнить реально сериализованный candidate с реально сериализованным standalone leaf и учесть source retention cost.

DOMAIN_REF сам по себе не уменьшает FLOPs. Ни один F2 candidate не разрешает заявлять ускорение inference. Для compute gains потребуются отдельные низкоранговые/разреженные структуры и native operators.

## 5. API и ожидаемое использование

Пример вызова, не запускавшийся в рамках этой работы:

~~~~python
from rfs2.fractal_discovery import (
    DiscoveryConfig,
    FractalPatternDiscoverer,
    iter_tensor_blocks,
)

blocks = iter_tensor_blocks(
    {
        "layer.0.weight": layer0_weight,
        "layer.1.weight": layer1_weight,
    },
    block_shape=(128, 128),
    object_id="checkpoint-A",
    version_id="base",
)

report = FractalPatternDiscoverer(
    DiscoveryConfig(
        max_relative_l2=0.01,  # только пример; не универсальная рекомендация
        max_candidates_per_target=24,
    )
).discover(blocks)
~~~~

Для controlled-loss discovery бюджет в примере должен быть заменён на предел, утверждённый для конкретной модели и назначения. Если бюджет не задан, approximate candidates могут появиться в отчёте, но не становятся encoder-eligible.

Для межверсионного поиска следует создать отдельные block iterators для source и target и объединить их так, чтобы source/base блоки шли первыми.

## 6. Ограничения первой версии

1. Источники ограничены теми блоками, которые поданы до target.
2. Fingerprint LSH может пропускать подходящие блоки; отсутствие кандидата не доказывает отсутствие самоподобия.
3. Реализованы identity и transpose; нет произвольных permutations, channel maps и block rotations.
4. Affine fit использует одну пару scalar alpha/bias на flattened block; это предварительная analysis estimate, не сериализуемый codec contract.
5. FP16/INT8 оценки не являются готовым сериализуемым codec contract.
6. Low-rank SVD, sparse residual fitting, group-wise quantization и blockwise affine пока не реализованы.
7. Нет глобального графового optimizer: локальная экономия одного блока может быть неоптимальной для всей модели.
8. Payload baseline и exact residual уже оцениваются через действующий W16 _best_leaf; полный archive/index/write-size accounting ещё не закрыт.
9. Discovery принимает массивы блоков. RFSRF2 Safetensors builder подаёт ему disk-backed NumPy views через единый mmap-spool; adapter от существующего RFS2/Recursive Family Reader и полноценный external-memory LSH index остаются открытыми.
10. group — descriptive metadata; в текущей версии оно не ограничивает candidate pools.
11. Поиск предназначен для offline analysis. Его стоимость не включается в inference latency и должна отдельно учитываться в полном build lifecycle.
12. LSH bucket scan ограничен max_bucket_entries_per_target; memory footprint всё равно зависит от числа уже индексированных block variants и остаётся in-memory.
13. Суммарный объём обрабатываемых блоков ограничен max_total_input_bytes; текущий default — 16 GiB, hard cap — 1 TiB. Лимит max_blocks по умолчанию — 32 768 (hard cap 100 000); Safetensors builder масштабирует эти два defaults по размеру source checkpoint и числу тензоров, чтобы F2 не отсеивал типичные многогигабайтные checkpoints из-за числа 1 MiB tiles.
14. Все candidate byte comparisons ограничены общим max_pair_evaluations и max_pair_raw_bytes (default 4 GiB, hard cap 16 GiB): единый pair counter учитывает exact hash-equality byte confirmations и LSH-derived source/target comparisons для XOR/affine probes. Pair byte estimate учитывает bytes, участвующие в этих проверках; summary выводит pair_raw_bytes_processed_estimate.
15. Общий discovery report ограничен max_total_candidates (default 100 000, hard cap 1 000 000); при достижении cap выдаётся search_truncated=true.
16. iter_tensor_blocks() создаёт views, а discover() удерживает ограниченный список блоков и in-memory exact/LSH indexes; это не streaming/bounded-RAM discovery pipeline.

## 7. Критерии завершения F2

F2 считается архитектурно завершённым после фиксации API/формата отчёта и следующих статических гарантий:

- [x] source order однозначно задаёт acyclic dependency direction;
- [x] точные совпадения проверяются bytes equality после hash lookup;
- [x] approximate candidates явно отделены от lossless;
- [x] без заданного error budget approximate кандидаты не считаются encoder-approved;
- [x] candidate size учитывает reference, transform, coefficient и residual estimates;
- [x] search и block sizes имеют конфигурируемые пределы;
- [x] отчёт помечен ANALYSIS_ONLY и содержит ограничения;
- [x] baseline payload и exact residual сопоставлены с текущим W16 _best_leaf portfolio;
- [ ] полный RFSRF2 manifest/index/write-size overhead включён в сравнение;
- [ ] source pools и anchor lifetime согласованы с будущим encoder;
- [x] disk-backed Safetensors adapter добавлен в RFSRF2 builder;
- [ ] direct Reader-to-discovery adapter и external-memory LSH index остаются открытыми.

Пункты без отметки остаются незавершёнными. F2 не считается подтверждённым по качеству или производительности до получения разрешённых проектом evidence; текущая работа ограничена статическим чтением и review.

## 8. Следующий шаг — F3 design

F3 должен использовать F2 только как генератор кандидатов и построить самостоятельный Lossless Fractal Encoder contract:

1. решить, какие блоки остаются самостоятельными anchors;
2. выбрать representation на основе фактически закодированных размеров;
3. записать DOMAIN_REF + transform + exact residual;
4. включить узлы в versioned graph schema с fail-closed validation;
5. доказать точное восстановление каждой области по contract;
6. не менять семантику существующих RFSRF1 SPLIT/LEAF/XOR/REF.

До завершения F3 discovery report не должен использоваться как manifest или как готовый graph.
