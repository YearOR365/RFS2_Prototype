# RFS2 — фрактальное представление весов и вычисления

**Тип документа:** специализированная архитектурно-инженерная линия RFS2  
**Статус:** F0 — архитектурный контракт зафиксирован; F1 — статическая карта интеграции выполнена; F2 — read-only анализатор добавлен в main как статический прототип, реальные отчёты и acceptance ещё не выполнены  
**Базовая ветка:** main  
**Снимок исходников F1:** 6af6941e4a753ec3fa0f2e52eb8831043e27c746f08695d032cefdcfd28d7491  
**Обновление F2:** 2026-12-25; анализатор: `rfs2/fractal_discovery.py`; F2 static prototype, no runtime evidence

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

## 7. Порядок разработки

Работа разбита на девять фаз. Каждая фаза имеет собственный артефакт и критерий завершения. Следующую фазу не начинаем, пока не определены интерфейсы и ограничения предыдущей.

| Фаза | Работа | Основной артефакт | Условие перехода |
|---|---|---|---|
| F0 | Математика и архитектурный контракт | Этот документ и утверждённые решения | Нет неоднозначности между exact/approx, REF/DOMAIN_REF, decode/compute |
| F1 | Карта интеграции с текущим кодом | Source-to-design map | Для каждого нового узла определено место в Archive, graph, Reader и Runtime |
| F2 | Pattern Discovery | Анализатор самоподобия и отчёт кандидатов | Понятны распределения сходства, стоимость поиска и реальные потенциальные savings |
| F3 | Lossless Fractal Encoder | Exact graph encoder | Каждый блок либо точно представлен, либо сохранён обычным leaf; все зависимости адресуемы |
| F4 | Controlled-Loss Encoder | Low-rank / sparse / quantized codec profiles | Каждый профиль содержит error contract и source provenance |
| F5 | Recursive Region Decoder | Bounded selective decoder | Можно получить произвольную область без полной реконструкции тензора и с контролем памяти |
| F6 | CPU Native Compute | Reference CPU operators | Операции используют структурные компоненты, а не скрытую полную распаковку |
| F7 | GPU Native Compute | CUDA kernels и GPU planner | Есть ограниченный VRAM working set, корректный fallback и измеримая полная стоимость |
| F8 | Model Runtime и Adaptive Planner | Интеграция с RFS2 Runtime/Executor | Representation выбирается с учётом bytes, error, memory, decode и compute |

### F0 — сейчас

Фиксируются математическая модель, термины и запреты на смешение гарантий. Результат — текущие разделы 1–6 и таблица решений в разделе 9.

### F1 — следующий этап

Статически сопоставить логические операции с текущими точками расширения:
- rfs2/format.py, reader.py, writer.py и codecs.py;
- rfs2/family.py и rfs2/recursive_family.py;
- rfs2/w16_recursive_codec.py;
- текущие runtime и GPU data paths.

Результат — карта: существующий механизм, требуемое расширение, совместимость, влияние на manifest/index/payload, путь чтения и гарантии ошибки. На этом этапе не менять исходный код.

### F2 — поиск структур

Сначала разработать алгоритм discovery и спецификацию отчёта. Исследовать отдельно:
- intra-tensor similarity;
- межтензорное сходство внутри слоя;
- сходство между слоями одной модели;
- сходство между checkpoint;
- domain reuse, low-rank structure и sparse residual.

Обязательно учитывать стоимость индекса и времени поиска, иначе «найденное сжатие» может оказаться дороже хранения.

### F3–F5 — сначала точная основа

Сначала вводится lossless source-reference graph, затем bounded region decoder. Только после корректной exact модели добавляются controlled-loss профили. Это исключает смешение исходной семантики и аппроксимации.

### F6–F7 — вычисление

Сначала формируется CPU reference contract. GPU — не отдельная математика, а backend того же операционного контракта. Если для конкретного узла native kernel отсутствует, применяется явный L1 fallback.

### F8 — интеграция

Fractal representation становится допустимым вариантом внутри общей политики RFS2 наряду с RAW/DEFLATE, FULL, XOR/DELTA, REF, low-rank и sparse. Выбор — по полной стоимости и контракту точности, а не по одному коэффициенту сжатия.

---

## 8. Формат и совместимость

RFS2 — архитектура. .rfs2, .rfsrf и .rfsrec — разные артефакты и сохраняют собственные контракты.

По текущему исходнику RFS2 Reader требует manifest format_version 2.0. Поэтому нельзя предполагать, что произвольное добавление полей в manifest автоматически безопасно для старого Reader. RFSRF1 также имеет собственную версию и фиксированную семантику операций.

Решение о физическом размещении фрактального graph должно быть принято в F1 после проверки:
- можно ли выразить representation как расширение существующего graph без изменения смысла старых узлов;
- какие feature/capability flags нужны;
- как неподдерживаемые узлы отклоняются fail-closed;
- как обеспечиваются atomicy, footer/hash integrity и region reads;
- как graph компактизируется и мигрируется.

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
| Общая RFS2 vision | Уже определена в каноническом Research Vision |
| RFS2 Archive / chunks | Существуют |
| Recursive Family Graph | Существующий exact recursive prototype |
| Self-similar domain-to-range references | Требуемая новая семантика; в изученном graph не обнаружена |
| Exact fractal residual contract | Определён на уровне F0 |
| Approximate fractal codec contract | Определён концептуально; конкретные профили предстоит уточнить |
| Native CPU operations | Исследовательская задача |
| Native GPU operations | Исследовательская задача |
| Adaptive representation selection | Целевая задача |

### Ближайшие действия

1. **Закрыть F0:** зафиксировать этот документ как архитектурную основу линии.
2. **Выполнить F1 статически:** составить точную карту текущих классов, функций и сериализационных границ для интеграции DOMAIN_REF / TRANSFORM / RESIDUAL.
3. **Подготовить F2:** описать алгоритм поиска кандидатов, сигнатуры, фильтры, оценку стоимости и формат discovery report.
4. **Только после F1/F2 определить** минимальный совместимый формат графа и интерфейсы encoder/decoder.
5. **Не переходить к GPU**, пока CPU representation и operator semantics не определены.

Этот план фиксирует архитектурную работу. Он не утверждает, что код уже изменён или что какие-либо runtime свойства подтверждены. Исходники в рамках подготовки документа только читались; тесты, импорты, запуски, сборки и benchmarks не выполнялись.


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

## 13. F2 — спецификация Pattern Discovery

**Статус:** алгоритм специфицирован; read-only анализатор присутствует в main; результаты на реальных checkpoint и acceptance ещё не выполнены.  
**Цель:** найти и ранжировать выгодные source-domain связи до построения нового graph. Discovery не создаёт архив, не меняет веса и не выбирает окончательную кодировку.

### 13.1. Переиспользуемые механизмы main

F2 не реализует заново уже готовые операции:

| Задача Discovery | Переиспользовать |
|---|---|
| Получение Safetensors regions и сохранение точных байтов, включая BF16 | `rfs2/recursive_family.py`: `_raw_from_safetensors_region`, `_raw_from_numpy_region`; `rfs2/safetensors_adapter.py`: `_torch_tensor_to_bytes`, `_iter_tensor_blocks` |
| Общая геометрия разбиения и logical region identity | `RFSRecursiveFamilyWriter._build_pair_region`, `_split_recursive_region`, `_iter_recursive_leaf_regions`, `_validate_shape` |
| Честный baseline обычного leaf | `rfs2/w16_recursive_codec.py`: `_best_leaf`; его внутренняя таблица `_candidate_transforms` остаётся единственным источником leaf transform choices |
| Exact XOR residual | `rfs2/family.py`: `_xor_block`; не заводить вторую реализацию XOR |
| Измерение существующего low-rank patch baseline | `w16_recursive_codec.lowrank_patch_probe`; не копировать SVD probe в Discovery |
| Будущая проверка/запись graph | `RFSRecursiveFamilyWriter._store_leaf`, `_encode_leaf`; F2 их не вызывает и не меняет |

Новый код F2 должен содержать только то, чего в main пока нет: candidate indexing, shortlist, pairwise candidate accounting и discovery report. Поиск нельзя помещать в `RFS2Writer._store_piece`: физический chunk writer не знает о матричной геометрии и source-domain semantics.

### 13.2. Блоки и candidate pools

1. Разбиение по умолчанию совпадает с текущим RFSRF1 Writer: `RFSRecursiveFamilyWriter._build_pair_region` и Discovery используют общий `_split_recursive_region` / `_iter_recursive_leaf_regions` и одинаковый `leaf_bytes`. Явный `block_shape` допустим только для специальных контролируемых probes.
2. Каждый block получает стабильную логическую identity: object/checkpoint, version, tensor name, region bounds, dtype, shape и content digest. Физические file offsets в identity не входят.
3. Область поиска задаётся явно через `FractalBlock.group` и mapping `groups` у iterators: по умолчанию сравниваются блоки одной группы (например, одного tensor); одинаковая group label может объединять tensors одного layer.
4. `cross_group_search=True` разрешает поиск по всем group labels, но только внутри одного `object_id`. Между разными логическими объектами source references запрещены.
5. Предыдущими source становятся только блоки, уже поступившие в детерминированный input order. Для исследования нескольких версий caller передаёт их в согласованном порядке; Discovery не переупорядочивает версии сам.
6. Для identity source dtype и shape должны совпадать. Для transpose разрешены только двумерные блоки с согласованным обратным shape. Любой иной layout mapping допускается только после отдельного явного контракта.

### 13.3. Многоступенчатый поиск

**Stage A — exact index.** Рассчитать SHA-256 исходных байтов для каждого блока и индексировать по dtype, shape и digest. Каждый hash hit подтвердить сравнением байтов. Для exact transpose индексировать отдельный contiguous transpose view. Exact match имеет нулевой residual и нулевую reconstruction error.

**Stage B — cheap shortlist.** Для совместимых dtype/shape/group использовать детерминированную sampled signature и LSH/SimHash. Fingerprint применяется только для сокращения числа пар; он не доказывает ни равенство, ни близость с заданной error guarantee. Float signatures строятся по конечным sampled values с нормализацией масштаба/сдвига. NaN/Inf не допускаются в numeric approximate ranking, но остаются допустимыми в byte-exact path.

**Stage C — exact residual cost.** Для shortlisted пары вычислить exact bytewise XOR через существующий `_xor_block`, затем измерить payload тем же `_best_leaf`, который применяется к обычным leaves. Candidate принимается только после полного расчёта reference metadata, transform metadata, residual payload и descriptor. Если сумма не меньше baseline, candidate не является storage win.

**Stage D — numeric diagnostics.** Для floating-point блоков Discovery измеряет affine residual, relative-L2, max-abs, RMSE, cosine similarity, non-zero fraction и оценку sparse COO bytes. Sparse-поля являются только диагностикой; sparse payload не строится. Low-rank diagnostics остаются отдельным исследованием через существующий `w16_recursive_codec.lowrank_patch_probe`; этот probe не запускается автоматически из `FractalPatternDiscoverer`. F2 не сериализует AFFINE/LOW_RANK/SPARSE/INT8 representation и не превращает диагностический candidate в encoder-ready codec.

### 13.4. Сравнение стоимости

Для каждого target baseline считается через существующий `_best_leaf`:

`baseline_bytes = leaf_payload + leaf_descriptor`.

Для exact DOMAIN_REF candidate:

`candidate_bytes = reference_metadata + transform_metadata + residual_leaf_payload + residual_descriptor`.

Отчёт отдельно показывает:
- payload и descriptor для baseline;
- размер source reference и transform metadata;
- payload и descriptor exact residual;
- полные оценочные bytes candidate и savings;
- число логических source dependencies и raw bytes выбранного source variant;
- поиск/shortlist counters, размеры exact/LSH index и флаги исчерпания budgets.

Размер полного будущего manifest/index/archive пока оценивается отдельно: F2 не должен выдавать оценку пары блоков за окончательный размер готового .rfsrf. Аналогично, decode latency не выводится из числа bytes — это будущая измеряемая метрика F3/F5. Все входные блоки остаются адресуемыми до завершения прохода; поэтому `max_total_input_bytes` одновременно ограничивает удерживаемые исходные данные (default 1 GiB, hard cap 16 GiB), а не только объём сканирования. При достижении `max_blocks` или `max_total_input_bytes` проход детерминированно обрывается до следующего блока, а отчёт получает `input_truncated=true`, reason и `search_truncated=true`. Отчёт продолжает анализ принятого префикса, но не может считаться глобальным результатом по checkpoint. Это не гарантия process RSS.

### 13.5. Бюджеты поиска

Обязательные независимые hard limits:
- максимальное число блоков и максимальный размер одного блока;
- общий объём удерживаемых входных raw bytes;
- максимальное число exact/LSH index entries (`max_index_entries`) и число bucket entries, просматриваемых на target;
- число candidate entries на target и общее число candidates;
- число exact pair evaluations;
- суммарный объём входных raw bytes пар (source + target) для exact confirmation / pair evaluation; выходной residual payload в этот счётчик не входит.

При достижении лимита поиск останавливается детерминированно, а отчёт получает `search_truncated=true` и точные counters. Это bound на объём работы, а не гарантия CPU wall time. В отчёте нельзя скрывать пропущенные пары или трактовать усечённый поиск как глобальный optimum.

### 13.6. Discovery report contract

JSON report версии 1 должен включать:
- logical source identity (`object_id`, `version_id`, tensor, region, dtype/shape), caller-defined порядок версий и параметры разбиения;
- полную конфигурацию всех лимитов и fingerprint seed;
- checkpoint file digests/run metadata должны прикладываться вызывающей стороной: low-level API получает blocks и не вычисляет digest исходного checkpoint файла; CLI вычисляет SHA-256/size/name для каждого source до и после прохода и отклоняет отчёт, если файл изменился;
- число блоков, tensors, groups и входных raw bytes;
- exact hits, shortlist candidates, evaluated pairs и число пропущенных/отсечённых кандидатов;
- для каждого candidate: target/source logical identity, pool, transform, mode, один logical source dependency, source-variant raw bytes, baseline/candidate bytes, savings, raw residual bytes и quality metrics; для exact XOR также `residual_raw_sha256`;
- `eligible_for_encoder` только для exact кандидатов с положительной оценочной экономией; approximate candidates остаются unapproved без явно заданного domain error budget;
- отрицательные результаты, search truncation и известные ограничения.

F2 не вычисляет физические Reader I/O counts, decoder peak-working-set или process RSS: это не результат работы анализатора и остаётся предметом F3/F5. Статус отчёта — `ANALYSIS_ONLY`. Он является рекомендацией для F3, а не сериализуемым graph fragment. Controlled-loss кандидаты сохраняют свои error diagnostics, но всегда имеют `eligible_for_encoder=false`: наличие discovery error budget ещё не означает, что F4 codec и encoder готовы.

### 13.7. F2 acceptance

F2 можно закрыть только после того, как:
1. Discovery повторно выдаёт идентичный report для одинаковых source bytes и config.
2. Каждый exact match подтверждён сравнением исходных байтов, а residual reconstruction algebraically exact.
3. Dtype/shape/group/version incompatibilities исключаются до дорогого pair evaluation.
4. Все budgets соблюдаются, включая случай исчерпания лимита.
5. Baseline и candidate используют один и тот же leaf codec и сопоставимую metadata accounting.
6. Сохранены report и отрицательные результаты по представительным tensors/checkpoints.
7. Подтверждена полезность поиска по нескольким candidate pools; единичный удачный tensor не считается доказательством для всей модели.

**CLI:** `python -m rfs2.fractal_discovery --source base.safetensors --version-id base --source target.safetensors --version-id target --report discovery.json --object-id model-a`. Повторяющиеся `--source` и `--version-id` передаются парами и в нужном source-before-target порядке. Optional `--groups-json` maps tensor names to search groups; `--cross-group-search` widens the pool only inside that object. `--max-relative-l2` opens only the discovery quality gate; controlled-loss candidates remain encoder-ineligible. `--max-index-entries` bounds exact/LSH index growth. Optional repeated `--lowrank-tensor` invokes existing `w16_recursive_codec.lowrank_patch_probe()` separately for each checkpoint; these patch-level results are not merged into F2 candidate ranking.

**Следующий шаг:** получить пользовательский read-only report на представительных checkpoint/tensor groups и сохранить также отрицательные результаты. До evidence не менять `.rfs2`, RFSRF1 schema, graph Writer/Reader dispatch, W16 Runtime или GPU kernels.

 
### 13.8. Фактическое состояние реализации в main

В main добавлен read-only модуль rfs2/fractal_discovery.py и lazy exports через rfs2/__init__.py. Он использует:
- общий partition helper из rfs2/recursive_family.py, который также вызывается текущим RFSRecursiveFamilyWriter._build_pair_region;
- _raw_from_safetensors_region и _NP_DTYPE_BY_NAME существующего Recursive Family reader path, сохраняя BF16 как отдельный логический dtype;
- _best_leaf из rfs2/w16_recursive_codec.py для общего baseline и точного residual cost;
- _xor_block из rfs2/family.py вместо повторной реализации bytewise XOR.

Discovery не пишет .rfsrf или .rfs2, не изменяет tensor data, не меняет RFSRF1 manifest/ops и не вызывает Runtime. По умолчанию поиск ограничен одним object_id и точной group label; cross_group_search расширяет scope только внутри того же object. Для controlled-loss AFFINE probes `max_relative_l2` управляет только quality gate; даже одобренные диагностикой кандидаты всегда остаются `eligible_for_encoder=false`, пока F4 codec и encoder не реализованы.

Статическая граница F2: analyzer materializes block descriptors and retains source block arrays/views for the duration of a discovery pass; default input budget is 1 GiB. It bounds entry count for the in-memory exact/LSH index, but does not estimate actual Python object overhead or process RSS. Candidate-level fields currently expose one logical source dependency and the raw bytes of the referenced source variant; they do not estimate Reader I/O counts, decoder peak-working-set or RSS. Max-block/max-input admission returns a deterministic partial report with `input_truncated` and `search_truncated`; an individually oversized block is rejected. Returned report is JSON-serializable. The module includes a multi-checkpoint CLI that writes the report and attaches source checkpoint filenames, byte sizes and SHA-256, with pre/post digest comparison. Optional low-rank probe calls the existing W16.0 `lowrank_patch_probe()` separately; it is not part of F2 candidate selection. The lower-level `discover_fractal_patterns()` API still returns a report without file-level provenance; callers supply that metadata themselves. No real-checkpoint report is yet accepted.

Поэтому текущий статус — кодовый prototype присутствует, F2 acceptance не закрыт. Не выполнялись Python imports/execution, tests, builds, benchmarks или runtime checks; результаты остаются не подтверждёнными исполнением.
