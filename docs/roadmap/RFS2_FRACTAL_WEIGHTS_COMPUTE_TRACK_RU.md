# RFS2 — фрактальное представление весов и вычисления

**Тип документа:** специализированная архитектурно-инженерная линия RFS2  
**Статус:** каноническая дорожная карта F0–F7; прототипы имеются до F4 включительно, F5–F7 не завершены  
**Рабочая ветка:** feature/fractal-pattern-discovery  
**PR:** [#2 — W17-F: fractal discovery, RFSRF2 lossless and F4 CPU reference](https://github.com/YearOR365/RFS2_Prototype/pull/2) — Draft, не объединён  
**Дата обновления:** 2026-12-25

Связанные канонические документы:
- [RFS2 Research Vision and Roadmap](RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md)
- [Project Architecture](PROJECT_ARCHITECTURE_RU.md)
- [RFS2 Architecture Memory](RFS2_ARCHITECTURE_MEMORY_RU.md)
- [Master Roadmap](../roadmap/RFS2_MASTER_ROADMAP_RU.md)
- [Unified Static Source Audit](../reports/RFS2_UNIFIED_STATIC_SOURCE_AUDIT_RU.md)

Этот документ не заменяет общую визию RFS2 и не создаёт отдельную систему. Он выделяет конкретную инженерную линию для первого домена — модельных весов — и связывает её с P2 (recursive graph contracts), P9 (controlled-loss codecs) и P10 (native operations on compact representation) общей дорожной карты.

---

## 1. Цель и границы

Цель линии — научить RFS2 представлять матричные и тензорные веса не только как независимые блоки или XOR-дельты между версиями, но и как **рекурсивную систему зависимых блоков**, в которой один блок может быть описан через другой блок, обратимое или числовое преобразование, остаток и дополнительные структурные компоненты.

Результат должен охватывать три отдельных свойства:

1. **Компактное хранение:** уменьшать общий размер весов за счёт самоподобия, повторного использования, низкоранговой структуры, разреженности и кодирования остатков.
2. **Выборочное восстановление:** восстанавливать только нужные блоки и области, сохраняя ограниченный рабочий набор RAM/VRAM.
3. **Вычисление над представлением:** для выбранных структур выполнять математические операции без полной предварительной реконструкции соответствующей матрицы.

Это три разных цели. Успех в первой не доказывает успех во второй или третьей.

### В область первой реализации входят

- веса dense-слоёв Transformer и другие обычные матричные тензоры;
- повторяющиеся или похожие блоки внутри одного тензора;
- повторное использование блоков между тензорами одной модели, если dtype, форма и семантика позволяют;
- повторное использование структур между checkpoint и версиями модели;
- lossless-представление;
- controlled-loss-представление с явным бюджетом ошибки;
- on-demand decode, CPU operators и затем GPU operators.

### В первую реализацию не входят

- токены, контекст и KV-cache — это отдельные домены общей визии;
- утверждение, что все веса нейросетей обладают полезным самоподобием;
- утверждение о наличии математической фрактальной размерности;
- автоматическое обещание ускорения inference только из-за уменьшения архива;
- произвольные циклические зависимости между фрактальными узлами;
- немедленная замена всех существующих RFS2/RFSRF/RFSREC форматов.

Сначала доказывается применимость модели на весах. Расширение на другие домены — позже, через ту же логическую архитектуру.

---

## 2. Фактическая стартовая точка

По исходникам ветки main и уже сохранённому статическому аудиту стартовая позиция следующая.

| Компонент | Что уже присутствует | Чего это пока не означает |
|---|---|---|
| RFS2 Archive | Контейнер, manifest, индекс, chunks, RAW/DEFLATE, Reader/Writer, integrity | Сам по себе не описывает самоподобие между разными областями тензоров |
| Family | Base + bytewise XOR Delta для пары версий | XOR — не числовое вычитание float и не фрактальное преобразование блоков |
| RFSRF1 Recursive Family Graph | SPLIT, LEAF, XOR, REF; рекурсивное дерево, exact leaf reuse, region read | REF означает повторное использование идентичного leaf; XOR связывает Base/Target области. Это ещё не общий domain-range graph |
| W16.0 RFSREC | Рекурсивное разбиение, leaf-кодеки, reversible predictors и byte shuffle | Преобразования в leaf улучшают кодирование самого leaf; они не описывают один блок через другой блок словаря |
| Low-rank SVD probe | Исследовательский анализ матричных patch | Это не готовый codec, не часть точного восстановления и не native compute |
| W15/W16 Runtime | Потоковое чтение, CPU/GPU data path, resident transitions, integrity mechanisms | Обычная потоковая распаковка не является вычислением непосредственно над compressed representation |

### Ключевой архитектурный разрыв

В текущем RFSRF1 коде узлы графа имеют операции split, leaf, xor и ref. Выбор трансформаций leaf в W16.0/RFSRF включает identity, byte shuffle и XOR-predictors по соседним элементам/строкам/столбцам.

Это полезная рекурсивная и lossless-основа. Но пока не выражен отдельный тип зависимости:

**«Блок назначения является преобразованной версией другого, независимо адресуемого блока-источника плюс явно описанный остаток».**

Именно эта связь и составляет ближайшую цель фрактального представления весов.

Не следует переименовывать существующие SPLIT/LEAF/XOR/REF в «фрактальные» и считать работу выполненной. Нужно добавить отсутствующую семантику source-domain reference, transform и residual, сохранив значение существующих узлов.

---

## 3. Целевая математическая модель

У RFS2 должны быть два строго разделённых режима.

### 3.1. LOSSLESS FRACTAL — точное представление байтов

Пусть исходный блок назначения представлен байтовой последовательностью \(B_i\), а блок-источник — \(B_j\).

\[
B_i = T^{byte}_i(B_j) \oplus \Delta_i
\]

Где:

- \(T^{byte}_i\) — обратимое преобразование размещения байтов/элементов;
- \(\Delta_i\) — точный XOR-остаток;
- \(\oplus\) — побитовое XOR;
- восстановление обязано вернуть исходные байты, dtype и shape без потерь.

На первом этапе допустимые межблочные преобразования должны быть строго обратимыми и недорогими: перестановка блоков, permutation осей, transpose, reshape/view при совместимой раскладке, фиксированное индексное отображение. Их описание должно быть компактным и однозначным.

В этом режиме нельзя использовать произвольный floating-point коэффициент \(\alpha\) и утверждать, что восстановление останется bit-exact. Числовая арифметика может изменить округление, NaN payload, signed zero и другие особенности исходного битового представления.

Точный остаток может храниться как RAW, DEFLATE, существующий leaf codec или другой lossless codec. Выбор выполняется по полной стоимости, включая metadata и ссылки.

**Гарантия режима:** точные исходные байты восстанавливаются всегда. Если ссылка/преобразование/остаток не дают реального выигрыша, блок хранится обычным LEAF/FULL представлением.

### 3.2. CONTROLLED-LOSS FRACTAL — числовая аппроксимация

Для приближённого режима матричный блок может быть представлен так:

\[
W_i \approx \alpha_i P_r D_j P_c + b_i\mathbf{1}^{T}
               + U_iV_i^{T} + S_i
\]

Где:

- \(D_j\) — выбранный матричный блок-источник;
- \(P_r\), \(P_c\) — перестановки строк и столбцов либо другие разрешённые индексные отображения;
- \(\alpha_i\), \(b_i\) — числовые коэффициенты масштаба/сдвига;
- \(U_iV_i^T\) — низкоранговая поправка;
- \(S_i\) — остаток, который может быть sparse, quantized или смешанным.

Это общая модель, а не требование всегда хранить все слагаемые. Кодировщик сравнивает допустимые варианты: преобразованный источник, source + low-rank, source + sparse residual, source + quantized residual, комбинированная модель или обычный leaf.

Для каждой аппроксимации обязательно записывать:
- dtype коэффициентов и residual;
- точный порядок операций декодирования;
- rank и форму low-rank факторов;
- sparse layout и index dtype;
- quantization scale / zero point / block size;
- метод оценки ошибки и полученные значения;
- заявленный error budget и профиль качества.

**Гарантия режима:** точное восстановление исходных весов не обещается. Система обязана выдавать приближённое представление и проверяемые границы/метрики ошибки по объявленному контракту.

### 3.3. Смысл слова «фрактальный»

В RFS2 «фрактальность» означает конечную рекурсивную многоуровневую структуру, в которой области могут ссылаться на преобразованные области других уровней и дополняться остатками. Это принцип самоподобного представления и адресации.

Нельзя заявлять математическую фрактальную размерность, бесконечную самоподобность или классическую IFS-гарантию сходимости без отдельной математической модели и доказательства. Для первой реализации используется конечный ориентированный ациклический граф.

---

## 4. Целевая логическая модель графа

Фрактальный тензор должен иметь один ROOT, описывающий исходный логический объект, его schema, точностной режим и корни блоков.

Предлагаемые логические операции:

| Операция | Назначение |
|---|---|
| ROOT | Описывает тензор, dtype, shape, layout, режим точности и корневые области |
| SPLIT | Разбивает область на независимо адресуемые подобласти |
| DOMAIN_REF | Ссылается на блок-источник по object/version/tensor/region identity |
| TRANSFORM | Описывает точное индексное или приближённое числовое преобразование |
| AFFINE | Описывает scale/offset для controlled-loss режима |
| LOW_RANK | Содержит U/V факторы и rank |
| SPARSE | Содержит sparse indices/values и layout |
| RESIDUAL_EXACT | Хранит точный XOR-остаток или другой lossless residual |
| RESIDUAL_Q | Хранит quantized residual с параметрами декодирования |
| LEAF | Хранит самостоятельный блок без внешнего source reference |
| REF | Переиспользует уже существующий идентичный объект/leaf, согласно действующей семантике dedup |

DOMAIN_REF и REF нельзя смешивать: первая операция — семантическая зависимость одного блока от другого, вторая — повторное использование уже идентичного объекта.

XOR тоже сохраняет отдельное значение. В существующем graph это exact bytewise Base/Target relationship. В новом представлении XOR может использоваться как lossless residual, но это не превращает его в числовую операцию над матрицей.

### 4.1. Адрес источника

DOMAIN_REF должен однозначно задавать:

- идентификатор логического объекта;
- идентификатор версии/checkpoint;
- имя тензора;
- координаты и форму source region;
- dtype и byte order;
- layout/stride contract, если он влияет на чтение;
- digest исходного блока или другой проверяемый content identity;
- ссылку на узел-источник, если блок сам рекурсивен.

Нельзя полагаться только на смещение в физическом файле: ссылки должны оставаться логическими и проверяемыми при переупаковке/compaction.

### 4.2. Графовые ограничения

Для первой версии:

1. Граф зависимостей ациклический.
2. Все ссылки должны разрешаться в пределах объявленной области доверия/контейнера.
3. Максимальная глубина, количество узлов, число зависимостей и размер payload имеют явные лимиты.
4. Размер каждого decoded block и суммарный working set контролируются независимо.
5. Несовместимые dtype/shape/layout отклоняются до декодирования.
6. Нельзя допускать тихое fallback-преобразование неизвестного узла.
7. Ошибка источника или residual делает зависимый блок недействительным.
8. Удаление и compaction выполняются только с учётом достижимости из ROOT/версий.

Циклические зависимости и итеративные fixed-point схемы не входят в MVP. Они могут исследоваться отдельно, если для них будет сформулирован contraction/termination contract.

---

## 5. Как выбирать фрактальное представление

Для каждого целевого блока кодировщик строит набор кандидатов:

1. Обычный leaf с действующим lossless codec.
2. REF на идентичный блок.
3. DOMAIN_REF + обратимое transform + exact residual.
4. DOMAIN_REF + affine transform + low-rank residual.
5. DOMAIN_REF + sparse residual.
6. DOMAIN_REF + quantized residual.
7. Смешанная структурная модель.
8. Обычный полный блок, если ни один вариант не выгоден.

Кандидаты ищутся по совместимым группам: сначала в том же тензоре и слое, затем в других тензорах модели, затем в допустимых базовых версиях. Сопоставление между объектами разных dtype или несовместимой формы исключается, если конкретное преобразование не определяет корректное отображение.

Поиск должен иметь несколько уровней стоимости:
- дешёвые fingerprints и shape buckets для отсева;
- sampled signatures для предварительного ранжирования;
- точная оценка остатка только для лучших кандидатов;
- полный подсчёт байтов и metadata до выбора победителя.

Глобальный перебор всех пар блоков не является приемлемым базовым алгоритмом: сложность поиска и объём индекса также являются частью стоимости RFS2.

### 5.1. Целевая функция

Для кандидата \(c\) оценивается:

\[
J(c)=
\lambda_B B(c)+
\lambda_D D(c)+
\lambda_M M(c)+
\lambda_F F(c)+
\lambda_L L(c)
\]

Где:

- \(B\) — физические байты, включая metadata, индексы, ссылки и residual;
- \(D\) — стоимость декодирования;
- \(M\) — peak working memory;
- \(F\) — вычислительная работа;
- \(L\) — ожидаемая latency доступа или операции.

Ошибка не должна скрываться внутри произвольного веса. В LOSSLESS режиме действует жёсткое ограничение \(E=0\). В CONTROLLED-LOSS режиме кандидат допускается только при \(E(c)\leq E_{max}\) для явно выбранного профиля.

Planner не должен выбирать фрактальное представление, если оно уменьшает payload, но увеличивает полную стоимость за пределами заданного бюджета.

---

## 6. Принципиальное различие: хранение и вычисление

Это центральное правило разработки RFS2.

### 6.1. Что можно делать в LOSSLESS режиме

Представление:

\[
B_i=T^{byte}(B_j)\oplus\Delta_i
\]

гарантирует точное восстановление байтов. Однако XOR байтов не является линейной операцией над числовой матрицей. Поэтому нельзя автоматически заменить умножение исходной матрицы на умножение source block плюс XOR residual.

В LOSSLESS режиме первая полезная оптимизация — **on-demand execution**:
- получить только требуемый блок;
- разрешить его зависимости;
- декодировать только этот блок;
- передать его CPU/GPU оператору;
- не материализовать всю модель.

Это уменьшает полный объём предварительной распаковки, но ещё не является native compute над compressed representation.

### 6.2. Что можно делать в CONTROLLED-LOSS режиме

Для числовой декомпозиции:

\[
W_i \approx \alpha_i P_rD_jP_c + U_iV_i^T+S_i
\]

умножение на вход \(X\) можно вычислить как:

\[
W_iX \approx
\alpha_i P_rD_j(P_cX)
+U_i(V_i^TX)
+S_iX
\]

Это даёт возможность:
- выполнять low-rank term через меньшие матричные операции;
- обрабатывать sparse residual только по ненулевым элементам;
- повторно использовать промежуточный результат для идентичных domain/operator/input mapping;
- fused-вычислением избегать сборки полной матрицы назначения.

Но dense source multiplication может сохранить исходную асимптотику FLOPs. Сам факт ссылки на D_j не уменьшает вычисление. Выигрыш появляется, если структура сокращает rank/nnz, даёт reuse вычисленного промежуточного результата или снижает память/трафик без чрезмерного overhead.

### 6.3. Три уровня исполнения

| Уровень | Что выполняется | Как правильно называть |
|---|---|---|
| L0 | Весь тензор сначала восстанавливается, затем вызывается обычный оператор | Full reconstruction |
| L1 | Восстанавливаются только нужные tiles непосредственно перед оператором | On-demand / streaming execution |
| L2 | Оператор понимает DOMAIN_REF / LOW_RANK / SPARSE / residual и вычисляет непосредственно по этим компонентам | Native operations on compact representation |

RFS2 должен явно показывать, какой уровень использован. L1 нельзя выдавать за L2.

---

## 7. Канонический план разработки Fractal Core — F0–F7

Эта нумерация является основной для планирования проекта, статусов, PR и следующих инженерных задач. Каждый этап имеет самостоятельный артефакт и критерий выхода. Прототип в исходниках не считается завершённым этапом без предусмотренного evidence/acceptance.

| Этап | Работа | Основной артефакт | Критерий перехода |
|---|---|---|---|
| **F0. Архитектура и математика** | Блоки, transforms, residuals, graph, exactness/error contracts и cost model | Утверждённая спецификация | Нет неоднозначности между lossless/controlled-loss, REF/DOMAIN_REF, restore/compute и их гарантиями |
| **F1. Поиск самоподобия** | Поиск повторяющихся и похожих структур между блоками весов | Fractal Pattern Analyzer | Deterministic discovery report, известны стоимость поиска, ограничения индекса и потенциальные savings на репрезентативных checkpoint |
| **F2. Фрактальное хранение** | Кодирование блоков через leaf, ссылки, обратимые transforms и exact residuals | Fractal Tensor Representation | Полная стоимость архива учитывает payload/metadata; graph provenance и schema валидируются; exact round-trip подтверждён evidence |
| **F3. Рекурсивное восстановление** | Выборочное восстановление областей без полной распаковки модели | Region Decoder | Region/tile decode имеет явные лимиты результата и working set; correctness, read amplification и peak RAM подтверждены |
| **F4. Вычисления без полной распаковки** | CPU operators непосредственно над поддерживаемыми компонентами представления | Fractal Compute CPU | Оператор не материализует полную target matrix; error/arithmetic contract, scratch и fallback явно определены |
| **F5. GPU-вычисления** | GPU kernels, VRAM working-set planner и transfer policy | Fractal Compute GPU | Ограниченный VRAM, контроль CPU↔GPU traffic, корректный fallback и измеренная полная стоимость |
| **F6. Интеграция в модель** | Подключение representation и операторов к RFS2 Runtime и адаптерам | Fractal Model Runtime | End-to-end model path выбирает и выполняет representation через существующие RFS2 API; fallback и lifecycle определены |
| **F7. Адаптивное представление** | Выбор обычного, XOR, fractal, low-rank или sparse представления для каждого блока/группы | Adaptive RFS2 | Global planner сравнивает storage, metadata, decode/compute cost, error, memory, reuse lifetime и latency; выбор воспроизводим |

### Текущий статус по каноническим этапам

**F0 — спецификация существует, требуется поддерживать её в актуальном состоянии.** Математические режимы, графовые узлы и различие хранения/восстановления/compute описаны в разделах 1–6 и architecture docs. Открытая часть — численно обоснованный полный memory/workset contract и acceptance criteria для будущих backend.

**F1 — Fractal Pattern Analyzer prototype существует.** `rfs2/fractal_discovery.py` реализует exact fingerprint lookup с byte confirmation, identity/transpose варианты, deterministic SimHash/LSH shortlist, exact XOR residual probe и предварительные affine/quantization оценки. Это analysis/discovery prototype; реальная эффективность на репрезентативных checkpoint и external-memory index не подтверждены.

**F2 — RFSRF2 storage prototype существует.** `RFSRecursiveFamilyV2Writer` создаёт SPLIT/LEAF/REF/DOMAIN_REF, identity/transpose_2d и exact XOR residual; Safetensors path использует disk-backed mmap spool. Поддерживается один snapshot/version. Exact candidate-cost search имеет бюджет 100 000 probes / 4 GiB cumulative residual raw bytes на build, поэтому shortlist может быть усечён. Build report сверяет header + manifest + payload + footer. Код не проходил runtime acceptance.

**F3 — RFSRF2 Region Reader prototype существует; runtime acceptance остаётся открытым.** Reader поддерживает region decode, dependency/DAG validation, row-major tiles, LRU raw-byte cache, optional `max_output_bytes` и новый optional `max_working_bytes` preflight. `estimate_region_working_bytes()` консервативно моделирует explicit buffers для LEAF, XOR, DOMAIN_REF/transpose/residual и SPLIT; учитывает cache reservation и дополнительную NumPy output copy для array API. `verify_all(max_working_bytes=...)` применяет limit к каждому verify tile. Вставка LRU вытесняет до добавления; `clear_cache()` и `close()` освобождают retained leaves. RFSRF2 single-LEAF encoded/raw size ограничен `leaf_bytes`. `RFSRecursiveFamilyRuntime.stream_linear()` и one-shot wrapper передают `reader_max_working_bytes` в Reader по каждому weight/bias tile. Лимит не включает полный bias/Torch clone, model inputs/outputs и stream carry. Admission estimate — не process-wide RSS hard cap: Python/native allocator overhead и zlib/NumPy workspaces исключены. OS-level peak RAM и read amplification пока не измерялись.

**F4 — CPU reference compute prototype существует изолированно.** `rfs2/fractal_approx.py` содержит descriptor/validator, fitters AFFINE_ONLY/LOW_RANK/SPARSE/QUANTIZED_DENSE, L1 decoder, L2 CPU reference operators, grouped source@X reuse и per-block selector. F4 не интегрирован с физическим RFSRF3 Reader/Writer; operator-error на calibration inputs и network-level propagation не закрыты. Это reference loops, не optimized CPU kernels.

**F5 — GPU compute не реализован.** До начала нужны принятые CPU numerical semantics, profile capability matrix, VRAM accounting, transfer policy и явный fallback.

**F6 — интеграция частичная.** Существующий Recursive Family Runtime имеет L1 streaming path через Reader tiles для RFSRF2. Нет end-to-end Fractal Model Runtime, который связывает representation-aware F4 operators, модельные адаптеры и lifecycle source/cache.

**F7 — адаптивный планировщик не реализован.** F4 `select_approximate_candidate()` — только per-block prototype для выбора между exact LEAF и переданными approximate candidates. Он не является глобальным graph planner и не решает cross-block source lifetime, совместный choice обычный/XOR/fractal/low-rank/sparse или полную latency optimization.

### Связь со старыми метками engineering work packages

В ранее созданных документах и кодовых комментариях сохранены исторические обозначения F2/F3/F4. Это названия первоначальных технических work packages, а не новая нумерация программы:

- прежний **F2 Discovery** соответствует текущему **F1**;
- прежний **F3 RFSRF2 Writer/Encoder** соответствует текущему **F2**;
- прежние задачи **F3 Reader/Region Decode** соответствуют текущему **F3**;
- прежний **F4 Controlled-Loss CPU Compute** соответствует текущему **F4**;
- прежний F5 selective decoder уточняется как расширение текущего **F3** для approximate profiles;
- прежние F6 CPU / F7 GPU / F8 Runtime+Adaptive разделяются на текущие **F4 / F5 / F6+F7** соответственно.

Существующие имена файлов и API не переименовываются только ради нумерации. В новых задачах, PR и roadmap status используется исключительно канонический F0–F7.

---

## 8. Формат и совместимость

RFS2 — архитектура. .rfs2, .rfsrf и .rfsrec — разные артефакты и сохраняют собственные контракты.

По текущему исходнику RFS2 Reader требует manifest format_version 2.0. Поэтому нельзя предполагать, что произвольное добавление полей в manifest автоматически безопасно для старого Reader. RFSRF1 также имеет собственную версию и фиксированную семантику операций.

Решение о физическом размещении принято по результатам F1/F3:
- .rfs2 container и его manifest 2.0 остаются без изменений;
- exact fractal graph развивается внутри Recursive Family как отдельная major physical/schema version RFSRF2;
- старый Reader, который не знает RFSRF2 magic, должен fail closed;
- новые capability flags и неизвестные required operations валидируются до чтения payload;
- RFSRF2 сохраняет RFSRF1 SPLIT/LEAF/XOR/REF semantics и добавляет DOMAIN_REF;
- approximate residuals не смешиваются с RFSRF2: для них предусмотрена отдельная major schema RFSRF3;
- footer SHA-256, leaf checksums, graph provenance, DAG и region reads валидируются существующим Reader path.

Принципы совместимости:

1. Существующие архивы продолжают читаться прежним путём.
2. Новый reader различает обычный tensor и fractal representation явно.
3. Старый reader не должен молча трактовать неизвестный representation как обычный leaf.
4. Новые узлы имеют versioned schema и required capabilities.
5. Неизвестная обязательная операция вызывает понятный отказ, а не частичное восстановление.
6. Физические chunks, индексы, metadata и graph payload проверяются на согласованность.
7. Нельзя вводить новый standalone format только ради отдельного экспериментального encoder, если тот же контракт естественно размещается в существующей системе.

---

## 9. Зафиксированные архитектурные решения F0

| ID | Решение |
|---|---|
| F0-01 | Развиваем RFS2; отдельная альтернативная Fractal Engine не создаётся |
| F0-02 | Первый домен — матричные и тензорные веса моделей |
| F0-03 | RFSRF1 SPLIT/LEAF/XOR/REF сохраняют текущую семантику |
| F0-04 | DOMAIN_REF — новая логическая связь с source block; она не равна существующему REF |
| F0-05 | LOSSLESS использует только обратимые byte-preserving transforms и точный residual |
| F0-06 | CONTROLLED-LOSS использует числовые transforms и явные low-rank/sparse/quantized residual contracts |
| F0-07 | Exact reconstruction и approximate reconstruction — разные режимы, descriptors и отчёты |
| F0-08 | Рекурсивные зависимости первой версии образуют DAG; циклические fixed-point схемы отложены |
| F0-09 | On-demand decode и native compute имеют разные API/метрики и не смешиваются в заявлениях |
| F0-10 | Любой codec может проиграть обычному leaf; fallback является штатным вариантом |
| F0-11 | Сжатие не считается ускорением вычисления без отдельного выигрыша в FLOPs, bytes moved, memory или latency |
| F0-12 | Новая физическая схема выбирается после статического source-to-design mapping, не до него |

---

## 10. Метрики и отчётность

Для каждого эксперимента и каждого представления отдельно фиксируются:

### Хранение
- исходные tensor bytes;
- фактические payload bytes;
- metadata/index/graph bytes;
- общий размер контейнера;
- storage ratio;
- объём shared source и residual.

### Восстановление
- bytes прочитано и декодировано;
- число посещённых graph nodes;
- cache hit/miss;
- read amplification;
- decode latency;
- peak host RAM и pinned RAM;
- peak VRAM и scratch buffers.

### Вычисление
- FLOPs и/или фактические kernel operations;
- bytes moved CPU↔GPU;
- число матричных умножений и размер промежуточных результатов;
- operator latency;
- end-to-end layer latency;
- cache/reuse hit rate.

### Качество
- LOSSLESS: byte equality, dtype/shape/layout identity;
- CONTROLLED-LOSS: max absolute error, relative error, RMSE, cosine similarity и профильные модельные метрики;
- модельное качество оценивается отдельно от tensor reconstruction error.

Сравнения выполняются с сопоставимым baseline и одинаковым объёмом учитываемых данных. Полный размер archive нельзя сравнивать с payload-only альтернативой. Пиковые allocations нельзя суммировать как независимые пики. Локальный результат не распространяется на все модели и GPU.

---

## 11. Текущий статус и ближайшая последовательность

| Область | Статус |
|---|---|
| F0 Architecture & Mathematics | Спецификация и exact/approx contracts существуют; memory/acceptance contracts уточняются |
| F1 Pattern Analyzer | Discovery prototype присутствует; benchmark-quality evidence и external-memory index отсутствуют |
| F2 Fractal Tensor Representation | RFSRF2 Writer и graph schema prototype присутствуют; runtime acceptance не выполнен |
| F3 Region Decoder | RFSRF2 Reader/region/tile path присутствует; process peak-RAM и read amplification не измерены |
| F4 Fractal Compute CPU | Изолированный CPU reference decoder/operator и per-block selector присутствуют; физическая schema/runtime integration отсутствует |
| F5 Fractal Compute GPU | Не реализован |
| F6 Fractal Model Runtime | Есть L1 streaming integration point; полноценная representation-aware model integration отсутствует |
| F7 Adaptive RFS2 | Есть per-block prototype selector; global adaptive planner отсутствует |

### Ближайшая последовательность

1. Продолжить закрытие **F3**: статически расширить cost model на межоперационные/параллельные reads и подтвердить, что admission estimate консервативен для всех поддерживаемых graph paths. Не называть его hard RSS cap.
2. Подготовить acceptance plan для F3: exact region parity, read amplification, cache behavior и OS-level peak host RAM. Исполнение остаётся запрещённым до отдельного разрешения владельца проекта.
3. Затем двигаться к **F4 integration**: связать CPU operators с физическим representation contract, не смешивая lossless RFSRF2 и controlled-loss RFSRF3.
4. **F5 GPU** не начинать, пока CPU semantics, working-set accounting и fallback не будут определены.
5. F6 и F7 строить поверх одного representation/capability/cost contract, без отдельной параллельной Fractal Engine.

Этот roadmap отражает текущее наличие прототипов и открытые acceptance gates; он не утверждает runtime-proven свойства. По действующему ограничению владельца тесты, импорты, запуски, сборки и benchmarks не выполняются.


---

## 12. F1 — статическая карта точек интеграции

**Статус:** первичная карта ядра выполнена по текущему main.  
**Метод:** чтение исходников и сопоставление функций с целевой моделью. Исполнение кода не проводилось.

### 12.1. Recursive Family Graph

Файл: rfs2/recursive_family.py

| Текущий участок | Фактическая роль | Что использовать / чего не хватает |
|---|---|---|
| RFSRecursiveFamilyWriter._build_pair_region | Рекурсивно делит область по наибольшей оси, читает Base/Target region, строит XOR Delta и выбирает XOR или полный leaf | Переиспользовать разбиение и получение region bytes. Добавить отдельную стадию поиска source-domain кандидата |
| RFSRecursiveFamilyWriter._store_leaf | Кодирует leaf, сохраняет digest/CRC и создаёт REF при идентичном dtype/shape/content hash | Сохранить как exact dedup. Не перегружать REF семантикой преобразованного source block |
| RFSRecursiveFamilyWriter._encode_leaf | Вызывает существующий lossless leaf codec и ведёт статистику transforms | Переиспользовать для физического кодирования exact residual и независимых leaves |
| RFSRecursiveFamilyReader._validate_manifest | Проверяет типы узлов, размеры, зависимости и schema | Расширить валидатор новыми op только через новую versioned schema/capability; unknown op должен fail closed |
| RFSRecursiveFamilyReader._validate_node_dag | Проверяет графовые циклы и предельную глубину | Использовать как основу для проверки DOMAIN_REF dependencies и достижимости |
| RFSRecursiveFamilyReader._read_node_bytes | Делает region-aware dispatch для REF, LEAF, XOR, SPLIT | Естественная точка расширения для DOMAIN_REF/TRANSFORM/RESIDUAL |
| read_region_bytes / read_region | Публичный выборочный доступ к области тензора | Сохранить региональную семантику: source region должен запрашиваться только в объёме, нужном transform |
| iter_tensor_blocks | Потоковая выдача восстановленных блоков | Использовать для L1 on-demand path и ограниченного CPU working set |
| RFSRecursiveFamilyRuntime.stream_linear | Передаёт iter_tensor_blocks в stream_linear_from_chunks | Это существующий L1 путь: данные декодируются в tiles и подаются обычному линейному оператору. Это ещё не L2 native compute |

### 12.2. Recursive codec

Файл: rfs2/w16_recursive_codec.py

- _encode_tree делит 1D/2D массив по наибольшей оси, пока размер региона не станет меньше leaf_bytes.
- _candidate_transforms формирует преобразования внутри leaf: identity, byte shuffle, flat/row/column XOR predictors.
- _best_leaf выбирает lossless storage/transform для одного raw leaf.
- _decode_node_array сначала восстанавливает leaf, затем объединяет split children.

Вывод: текущий W16.0 codec даёт готовую основу для recursive partition и lossless leaf coding. Он не содержит межблочного source dictionary, DOMAIN_REF, affine mapping или остатка между двумя независимо адресуемыми матричными блоками.

### 12.3. Базовый Archive

Файлы: rfs2/format.py, rfs2/reader.py, rfs2/writer.py, rfs2/codecs.py

| Текущий участок | Роль | Граница для Fractal Core |
|---|---|---|
| RFS2Writer._store_piece | Хранит chunks и deduplicates идентичные raw content по digest и codec | Полезен для физического хранения residuals и source payloads |
| add_tensor_stream | Принимает tensor bytes потоковыми блоками и переупаковывает в bounded chunks | Может принимать сериализованные блоки, но пока не сохраняет их семантические зависимости |
| RFS2Writer.finalize | Формирует manifest версии 2.0 и chunk index | Текущая schema описывает tensor→chunks; она не описывает граф выражений над тензорами |
| RFS2Reader._load_metadata | Строго проверяет manifest format_version 2.0, tensor descriptors и chunk references | Нельзя предполагать, что новые graph-поля автоматически совместимы со старым Reader |
| read_chunk / iter_tensor_chunks | Декодирует и выдаёт физические chunks | Физический data path для leaf/residual; семантический graph resolver должен быть отдельным уровнем |
| read_tensor | Собирает полный tensor в bytes | Не использовать как основной path для больших фрактальных объектов |
| verify_integrity / verify_all | Проверяет archive body и восстанавливаемые tensor bytes | Для approximate mode потребуется отдельная семантика provenance и reconstruction integrity |
| codecs.py | RAW/DEFLATE codecs | Можно сохранить как базовые физические codecs для leaf/residual payloads |

### 12.4. Family и Runtime

- rfs2/family.py реализует точную bytewise Base XOR Delta модель для пары версий. Она остаётся механизмом version delta, а не становится numeric fractal transform.
- rfs2/runtime.py содержит потоковую линейную операцию поверх chunks.
- RFSRecursiveFamilyRuntime.stream_linear в recursive_family.py строит тот же путь поверх iter_tensor_blocks.
- Оба runtime пути уже отделяют чтение блоков от линейного оператора. Это полезный интерфейсный зазор для дальнейшего выбора между L1 decode-to-tile и L2 structured operator.

### 12.5. Вывод F1

Текущая архитектура предоставляет четыре пригодных опорных механизма:

1. Recursive partition и region addressing.
2. Lossless leaf codecs и chunk storage.
3. Exact deduplication и Base/Target XOR.
4. Streaming handoff от Reader к CPU operator.

Недостающая часть — отдельный **expression graph для матричных блоков**, который может разрешать source-domain dependency, transform и residual, а затем передавать эти компоненты оператору.

### 12.6. Конкретные границы расширения

Предварительное разделение ответственности:

- **Archive / Writer:** физически хранит новые payloads и metadata, не принимает решений о математической пригодности source block.
- **Pattern Discovery:** находит и ранжирует кандидаты, но не декодирует и не изменяет runtime representation.
- **Fractal Encoder:** выбирает выражение блока и строит узлы нового graph schema.
- **Fractal Reader:** проверяет schema/dependencies и восстанавливает region.
- **Operator Planner:** решает, доступен ли L2 native kernel или нужен L1 decode fallback.
- **CPU/GPU Backend:** выполняет только операции, для которых schema задаёт однозначную математику.

Нельзя помещать поиск кандидатов в RFS2Writer._store_piece: эта функция работает на уровне физических байтов/chunks, не знает о матричной геометрии, слоях, rank или error budget.

### 12.7. Следующий предмет работы — F2

Следующая спецификация должна описать Pattern Discovery до реализации encoder:

1. Иерархию размеров блоков и стратегию разбиения.
2. Набор совместимых candidate pools: внутри тензора, внутри слоя, между слоями, между версиями.
3. Fingerprints и дешёвые фильтры для отбрасывания неподходящих кандидатов.
4. Метрики сходства, пригодные отдельно для lossless и controlled-loss поиска.
5. Расчёт точного размера metadata + transform + residual.
6. Ограничения времени поиска, размера индекса и памяти.
7. Формат discovery report: не только compression ratio, но и доля блоков, для которых найден выгодный source, стоимость поиска и ожидаемая цена декодирования.

F1 описывает интеграционные границы. Он не утверждает, что новая схема узлов уже реализована, что найдено полезное самоподобие в конкретной модели или что native compute уже существует.


---

## 13. F2 implementation update — feature/fractal-pattern-discovery

**Status:** isolated first implementation and design document committed to a feature branch; not merged into main.

Files:
- rfs2/fractal_discovery.py — FractalBlock, DiscoveryConfig, FractalPatternDiscoverer, discover_fractal_patterns(), iter_tensor_blocks().
- docs/architecture/RFS2_FRACTAL_DISCOVERY_F2_RU.md — F2 algorithm, API, caveats and acceptance gates.

Implemented in this increment:
- exact content fingerprint lookup for identity and transpose variants;
- byte comparison after digest match;
- deterministic SimHash/LSH shortlist for similar blocks, including negative affine correlation;
- exact XOR residual size probe;
- affine scalar fit and FP16/INT8 residual-size/error estimates;
- explicit error-budget gate for approximate candidates;
- per-block and per-search limits;
- input-order topological rule for source candidates;
- JSON-safe analysis report with savings estimates and limitations.

Static review corrections made while authoring:
- affine reconstruction and residual arrays use a consistent flattened shape;
- unreviewed approximate candidates remain visible in the report but are not encoder-approved;
- square-matrix transpose variants are included;
- disabling approximate probes does not disable LOSSLESS XOR candidate discovery.

F2 follow-up: baseline and exact residual estimates now call the existing W16 _best_leaf helper, which is also used by the current RFSRF leaf encoder. This closes the leaf-codec shortlist comparison, but not the complete archive-size comparison.

Open F2 work:
- define source anchor retention/lifetime and candidate-pool policy;
- add a direct Reader-to-discovery adapter and external-memory LSH/index path;
- finalize full manifest/index/write-size accounting and discovery report aggregation;
- add a global graph-level candidate selection policy;
- compare measured candidate quality against representative real checkpoints once project-approved evidence is available.

No tests, imports, Python execution, builds, benchmarks or runtime checks were run. The code has only been inspected statically. F2 is a research prototype, not yet accepted as production or as a source of final encoder decisions.


---

## 14. F3 design update — RFSRF2 / DOMAIN_REF

Спецификация: [RFS2_FRACTAL_LOSSLESS_ENCODER_F3_RU.md](../architecture/RFS2_FRACTAL_LOSSLESS_ENCODER_F3_RU.md).

Зафиксировано для F3:
- расширять существующий RFS Recursive Family Graph, не создавать отдельную Fractal Engine;
- сохранить семантику RFSRF1 SPLIT/LEAF/XOR/REF;
- добавить exact DOMAIN_REF как source node + разрешённый byte-preserving transform + exact XOR residual;
- в первой версии разрешить identity и transpose_2d;
- хранить source/residual dependencies в одном graph archive и поддерживать DAG;
- использовать отдельную major schema/magic RFSRF2, чтобы старый reader fail closed;
- F3 остаётся LOSSLESS; controlled-loss, low-rank and sparse codecs принадлежат F4.

F3 implementation update: первый RFSRF2 prototype добавлен в rfs2/recursive_family.py в feature branch.

Добавлено:
- RFSRecursiveFamilyV2Writer — offline snapshot writer для NumPy tensor arrays;
- RFSRecursiveFamilyReader dispatch между RFSRF1 и RFSRF2;
- DOMAIN_REF с identity/transpose_2d и exact bytewise XOR residual;
- source locator, object/version/tensor/region provenance;
- source-region ↔ graph-node binding validation;
- DAG, depth, root reachability, orphan, node-count, leaf-size и version-root validation;
- выбор DOMAIN_REF только если предварительная полная стоимость node+residual ниже standalone best-leaf representation;
- региональное чтение DOMAIN_REF, включая транспонированные координаты;
- существующий Recursive Family Runtime использует общий Reader.

Ограничения и hardening:
- Direct Writer принимает NumPy arrays, фиксирует input SHA-256 snapshots, JSON-snapshots metadata и проверяет неизменность входа до discovery и до фиксации tensor roots. Это не заменяет caller-side synchronization с конкурентными записями.
- Добавлен build_rfsrf2_from_safetensors / CLI build-rfsrf2: Safetensors читается блоками, данные пишутся в единый временный disk-backed mmap-spool, тензоры передаются как zero-copy views. Полная копия checkpoint в Python heap не создаётся.
- Discovery сохраняет block views и exact/LSH indexes в RAM; это уменьшает память весов, но ещё не external-memory/fully bounded-RAM search.
- Временный spool требует свободное дисковое место примерно под uncompressed tensor payload.
- Discovery defaults: до 32 768 блоков и 16 GiB входа; hard caps 100 000 блоков и 1 TiB. Pair probing ограничен count/raw-byte budgets, общий отчёт — 100 000 candidates (hard cap 1 000 000) с явным search_truncated. Safetensors builder подбирает max_blocks/max_total_input_bytes по source checkpoint size и tensor count и предварительно вычисляет точное число tiles по shape-aware block layout.
- Реализован один snapshot/version; append/branching и external archive refs пока отсутствуют.
- Только identity и transpose_2d; controlled-loss, low-rank, sparse и quantized codec profiles остаются F4.
- Native matrix compute не реализован: текущий runtime восстанавливает нужные bytes/tiles и вызывает обычный оператор.
- Reader дополнительно проверяет точную coverage leaf payload без пересечений/пропусков, source locator → tensor/version/region root mapping, orphan nodes, node order, schema limits и exact root/version coverage. Поддержаны rank-0 scalar tensors без shape coercion.
- Автоматический block layout выбирает near-proportional rectangular tiles в пределах leaf_bytes; Safetensors builder рассчитывает число tiles до создания mmap spool и отказывает до записи, если превышен hard cap 100 000 blocks.
- RFSRF2 graph depth limit — 128; source DOMAIN_REF dependency chain conservatively capped at 64, оставляя запас для tensor-root SPLIT depth.
- Reader.iter_tensor_blocks() выдаёт C-order tiles не больше max_block_bytes, включая oversized rows, которые режутся по внутренним осям; декодирование отдельной физической leaf ограничено leaf_bytes, а кэш — cache_bytes.
- L1 stream_linear_from_chunks накапливает неполный row в carry buffer; peak этого consumer может достигать одной полной строки плюс входной tile, то есть для очень широких матриц превышать max_block_bytes, но не требует полной matrix materialization.
- Публичные символы F2/RFSRF2 экспортируются из rfs2 лениво; обычное подключение RFS2 Archive не обязано импортировать Recursive Family / NumPy stack.
- Final RFSRF2 report точно сверяет header + manifest + payload + footer с физическим размером архива; сообщает descriptor/fixed manifest bytes, payload/storage ratios и space savings относительно logical weights, а Safetensors path дополнительно сравнивает полный output с исходным Safetensors container.

Это статически просмотренный prototype, не runtime-accepted результат. Код не исполнялся; exactness, RFSRF1 interoperability, archive output и memory behavior не подтверждались запуском. F3 остаётся IN PROGRESS до отдельного принятия по проектным evidence.


---

## 15. F4 design — Controlled-Loss Fractal Compute

Спецификация: [RFS2_FRACTAL_APPROX_COMPUTE_F4_RU.md](../architecture/RFS2_FRACTAL_APPROX_COMPUTE_F4_RU.md).

Зафиксированы следующие принципы:
- F3 RFSRF2 остаётся строго LOSSLESS; approximate nodes не добавляются в RFSRF2.
- F4 вводит отдельные residual profiles: AFFINE_ONLY, LOW_RANK, SPARSE, QUANTIZED_DENSE; hybrid-профили разрешаются только при однозначном порядке операций.
- Каждый approximate node несёт версионированный error metric, explicit budget и quality gate.
- F2 scalar affine fit остаётся analysis-only; F4 должен отдельно сериализовать coefficient granularity и broadcasting semantics (scalar offset против per-output-channel bias).
- CPU reference арифметика фиксирует finite-input policy, accumulator dtype, rounding/saturation и порядок применения residual branches.
- Weight error и operator error на calibration inputs учитываются раздельно; локальная ошибка должна агрегироваться по сети, а не только по блокам.
- DOMAIN_REF и affine reuse сами по себе не уменьшают dense FLOPs.
- Native L2 operator обязан вычислять source и residual branches без реконструкции полной dense matrix; иначе это L1 decode-to-tile fallback.
- Для approximate schema вводится отдельный major format — предварительно RFSRF3 — с capability dispatch и fail-closed behavior.
- CPU numerical semantics и reference decoder предшествуют GPU kernels.

F4 implementation update — isolated CPU reference prototype:

- **F4.0 descriptor v1:** rfs2/fractal_approx.py содержит RFSRF3_APPROX_BLOCK v1, strict schema validator, CPU_REFERENCE_V1, accumulator dtype, finite-only policy, canonical little-endian payload contract, source/target digests и explicit error budget.
- **F4.1 L1 CPU decoder:** decode_approximate_block() восстанавливает AFFINE_ONLY, LOW_RANK, SPARSE COO и QUANTIZED_DENSE symmetric INT8 residual; один profile на block, HYBRID в v1 отвергается.
- **F4.2–F4.4 single-candidate fitters:** fit_affine_only_approximation(), fit_low_rank_approximation(rank=...), fit_sparse_approximation(max_nnz=...) и fit_quantized_dense_approximation(group_axis/group_size) формируют descriptor/payloads, затем измеряют error после output rounding тем же reference decoder. При превышении заданного budget кандидат не возвращается.
- LOW_RANK fitter использует truncated SVD и canonicalizes signs, но повторные/кратные singular values могут приводить к разным базисам на разных LAPACK backends; фактические payload hashes фиксируют конкретный результат. Автоматический rank search отсутствует.
- SPARSE fitter выбирает до max_nnz крупнейших по модулю residual values с deterministic row-major tie-break; QUANTIZED_DENSE использует symmetric signed INT8 [-127,127], zero-point=0 и per-tensor/group-wise scales по axis 0/1.
- **F4.5 L2 CPU reference operator:** apply_approximate_linear() поддерживает все четыре профиля при X layout [in_features,batch], не materialize target matrix. LOW_RANK считает U(V^T X), SPARSE COO аккумулирует ненулевые вклады по индексам, QUANTIZED_DENSE деквантует один output row за раз. Это reference loops, не optimized kernels.
- **Explicit grouped L2 reuse:** apply_approximate_linear_group() для compatible target descriptors с общим source hash/shape/transform/dtype и одним X вычисляет source@X один раз и переиспользует результат; общая редукция sum(X) для affine offset также считается один раз. Scalar offset использует одну vector multiply на target и broadcast-add по строкам; output-channel offset требует multiply/add по каждой строке. Source matmul FLOPs savings оцениваются аналитически. Automatic grouping/cache и model-runtime integration остаются открытыми.
- **F4.6 per-block selector:** select_approximate_candidate() сравнивает fitted profiles с exact LEAF по descriptor JSON, payloads, record/reference overhead и optional source_anchor_bytes; objective нормирует storage, FLOPs и scratch относительно exact baseline. Scratch включает source staging/accumulator, input X, shared source product, output и residual branch. При score >= exact baseline выбирается EXACT_LEAF. Это incremental per-block estimate, не global graph planner; full manifest/index/anchor lifetime и latency не входят.
- L2 operator всё равно выполняет source dense matmul O(m*n*batch); QUANTIZED_DENSE residual также плотный по числу элементов. Это само по себе не доказывает снижения FLOPs или latency. Для нескольких targets с одним и тем же source@X explicit grouped API apply_approximate_linear_group() выполняет source matmul один раз; automatic group discovery/cache и полный runtime planner пока отсутствуют.
- Fitters проверяют weight-level relative-L2 после output rounding. Layer/operator error e_op на calibration inputs и его накопление по сети пока не рассчитываются; поэтому weight error budget не является доказательством сохранения качества inference. L2 factorized expression вычисляется напрямую в accumulator dtype без per-element target-weight storage rounding, поэтому его результат не гарантированно равен decode_approximate_block(...) @ X; weight-level gate не задаёт operator equivalence.
- BF16 передаётся как uint16 bit patterns, compute выполняется в FP32; F16/BF16/F32 результаты L2 выдаются в accumulator dtype F32, F64 — в F64.
- Default input limits: fit source+target 128 MiB; output storage block 64 MiB; supplied payload arrays 128 MiB; L2 result limit 256 MiB; affine/low-rank/sparse/quantized row scratch limit 64 MiB. Это не строгая гарантия общего process peak RAM; SVD/BLAS workspace может требовать дополнительную память.
- Все payload arrays требуют canonical little-endian и integrity verification будущим graph Reader; reference decoder проверяет source/reconstructed digests, но не заменяет physical leaf checks.
- Fitters, apply_approximate_linear(), apply_approximate_linear_group(), select_approximate_candidate(), decode_approximate_block() и validator экспортируются лениво из rfs2.__init__; базовый RFS2 import path не должен eagerly загружать NumPy reference module.

Это isolated numerical reference prototype. RFSRF3 physical Reader/Writer, graph integration, source-locator binding, automatic rank search, automatic group discovery/runtime source cache, global graph/profile planner, full archive accounting, measured latency model, optimized sparse/INT8 kernels и GPU kernels не добавлены. Explicit grouped L2 API требует, чтобы caller сам передал compatible targets с общим source. Per-block selector не включает полный manifest/index growth или cross-block source lifetime. Descriptor error metrics проверяются на внутреннюю согласованность, но не перемеряются decoder-ом без оригинального target. Никакие численные результаты, качество модели или ускорение пока не заявляются; runtime checks не выполнялись.
