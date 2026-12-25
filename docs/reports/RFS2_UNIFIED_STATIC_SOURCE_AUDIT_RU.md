# RFS2 — Единый статический аудит исходного кода

**Репозиторий:** YearOR365/RFS2_Prototype  
**Ветка:** main  
**Тип документа:** сводный технический анализ RFS2, W15 и W16  
**Метод:** статическое чтение предоставленных исходников

---

## 1. Резюме

RFS2 — это не только контейнер для сжатых тензоров. В изученной архитектуре присутствуют бинарный формат хранения, chunk codecs, семейства версий, граф зависимостей между версиями, CPU streaming runtime, гибридные и GPU runtime, механизмы обновления resident-модели и несколько уровней проверки целостности.

Основная архитектурная идея — хранить базовую версию параметров и точные изменения между версиями. Для чистого XOR-перехода:

    Target = Base XOR Delta

XOR работает над байтами, а не над числовыми значениями весов. При одинаковой длине Base и Delta операция обратима и сохраняет точное битовое представление.

Развитие W15 показывает переход от CPU-прототипов отдельных линейных операций к полному Pythia runtime и затем к гибридному/GPU исполнению. Развитие W16 показывает переход от recursive codec к graph-based version storage, resident delta updates, tiled GPU XOR и GPU-side chunk SHA-256.

**Общий вывод:** архитектура содержательная и последовательно развивалась. Наиболее значимые системные риски находятся не в самой идее XOR/Recursive Family, а в сквозных гарантиях памяти, trust-token semantics, model-wide rollback, concurrency, sidecar validation и точности отчётных метрик.

## 2. Объём и границы

Непосредственно прочитаны и статически проанализированы:
- 32 Python-модуля RFS2, W15 и W16;
- CUDA/C++ binding sha256_chunks.cpp;
- CUDA implementation sha256_chunks.cu, полученный отдельно после первоначального inventory.

Всего изучено 34 текста исходных файлов. Первоначальный inventory показывал 33 пути и один skipped file, имя которого не было раскрыто. Позднее sha256_chunks.cu был прочитан отдельно, однако нельзя доказать, что именно он соответствовал первоначально пропущенному файлу. Поэтому этот документ не утверждает, что абсолютно каждый файл всего проекта был обнаружен и изучен.

Отдельные source-audit заметки №002–035 сохранены в рабочем пространстве LocalBridge.

**Не выполнялись:** тесты, импорты модулей, запуск Python, сборка, компиляция CUDA, CUDA self-check, benchmarks, профилирование или runtime-проверки. Исходный код не изменялся. Все оценки поведения GPU и памяти являются статическими выводами из кода, а не измеренными результатами.

## 3. Архитектурная карта

Изученная архитектура состоит из следующих уровней:

1. RFS2 binary container — header, manifest, data, index и footer.
2. Reader/Writer — проверка геометрии, чтение/запись chunks, metadata и digest.
3. Chunk codecs — RAW и DEFLATE с независимой обработкой chunks.
4. Family XOR — базовая версия плюс побайтовая дельта.
5. Recursive Family Graph — version graph, split/leaf/XOR/REF dependencies, region reads и cache.
6. Safetensors adapter — импорт, извлечение и сравнение параметров.
7. CPU runtime — потоковое восстановление и inference.
8. W15 runtime — переход от отдельных операций и слоя к CPU/GPU model execution.
9. W16 runtime — graph-based delta application, resident updates, adaptive decode, pinned transfers и GPU integrity.
10. CUDA SHA-256 backend — независимое хеширование фиксированных блоков результата на GPU.

Такое разделение является сильной стороной проекта: storage format, version representation, decoding и inference не сведены в один монолит.

## 4. Базовый формат RFS2

### 4.1. Структура

По исходнику format.py:

| Свойство | Значение |
|---|---|
| Header magic | RFS2 CRLF 1A LF |
| Footer magic | RFS2END! |
| Версия | 2.0 |
| Header size | 96 байт |
| Footer structure | 40 байт |
| Byte order | Little-endian |
| CRC32 header | Offset 84 |
| Manifest/index limit | 64 MiB |
| Tensor entries limit | 2 000 000 |
| Chunk entries limit | 8 000 000 |

Поддерживаются BOOL, U8, I8, F16, BF16, U16, I16, F32, U32, I32, F64, U64 и I64.

Canonical JSON использует UTF-8, сортировку ключей, компактные separators и запрет NaN.

### 4.2. Reader и Writer

Reader проверяет фактический размер файла, section geometry, metadata schema, dtype/shape/nbytes, chunk IDs, offsets, raw sizes, codec, ссылки тензоров на chunks и footer structure. Отдельные chunk reads проверяют декодированные SHA-256 и CRC32.

Writer использует spool, chunking, deduplication по digest и codec, checkpoint rollback при ошибке stream input и временный output с последующим replace.

Это достаточно серьёзная основа для бинарного формата.

### 4.3. Ограничения

- Открытие Reader не эквивалентно полной проверке body SHA. Полная проверка выполняется отдельно, в том числе через verify_integrity() и verify_all().
- parse_header() проверяет локальную структуру header, но не является полной проверкой offsets и geometry всего контейнера.
- Minor version и flags не проверяются непосредственно parse_header().
- Некоторые metadata numeric fields недостаточно строго проверяются на тип; в Python bool является подклассом int.
- Ограничение размера отдельного chunk не является универсальным hard limit на суммарный распакованный tensor.
- Общий seek/read объект не объявлен thread-safe.
- У Writer есть mutable metadata references до finalize.
- os.replace обеспечивает замену имени файла, но не автоматически полную crash durability всей directory transaction.
- SHA-256 без подписи/ключа не подтверждает издателя архива.

### 4.4. Вывод

Формат обладает явной структурой и полезными ограничениями. Главная рекомендация — сохранять строгую границу между header validation, archive structural validation, per-chunk integrity и full-body integrity. Эти уровни нельзя представлять как одну и ту же гарантию.

## 5. Family и Recursive Family

### 5.1. Family XOR

Family хранит Base и XOR Delta для соответствующих параметров. Совместимость определяется именами, dtype и shape. Verification проверяет Base, Delta и reconstructed Target hashes, а также отсутствие неиспользуемых физических tensor/chunk records.

Сильная сторона — возможность проверять не только присутствие данных, но и фактическое восстановление target bytes.

Ограничения: отдельные API материализуют полные Base/Delta tensors; streaming integrity checks зависят от полного исчерпания iterator; source consistency при нескольких независимых чтениях требует внимания; precheck перед replace не устраняет race между проверкой и записью.

### 5.2. Recursive Family Graph

W16.1 вводит отдельный формат RFSRF1, который следует отличать от RFS2 container и legacy RFSREC.

Используются split/leaf/xor/ref nodes, tensor roots по версиям, digest и graph dependencies. При выборе представления target может использовать XOR или FULL leaf, повторяющиеся области могут быть REF. Есть region reads и LRU leaf cache.

Положительные стороны:
- представление нескольких версий в одном graph;
- точные XOR-переходы;
- повторное использование одинаковых областей;
- region-based reads;
- проверка graph/node DAG и циклов;
- контроль глубины;
- footer verification при обычном открытии reader.

Ограничения:
- не все manifest/payload relations гарантируют полное покрытие payload без пробелов;
- orphan nodes могут оставаться;
- отдельные поля преобразуются через int вместо строгой проверки исходного типа;
- большой leaf может нарушить ожидаемое ограничение block memory;
- cache учитывает cached leaf data, но не все временные allocations;
- некоторые writer operations не имеют полноценного rollback checkpoint;
- фиксированные временные payload filenames создают риск конфликтов параллельных построений;
- независимые чтения source могут привести к несогласованности между записанными leaf bytes и позднее вычисленным root hash.

### 5.3. W16.0 recursive codec

W16.0 использует отдельный experimental RFSRC1 format с reversible predictors, byte shuffle, XOR predictors и DEFLATE. Это не тот же механизм, что Recursive Family Graph W16.1.

Есть более слабая validation tree schema, отсутствующая полная проверка payload overlap/coverage, риск в zlib output cap при некорректном raw_size и фиксированные temporary filenames.

Low-rank SVD probe является lossy analysis-only инструментом, не частью exact archive representation и не доказательством сохранения качества модели.

## 6. Safetensors adapter, CPU runtime и CLI

### Safetensors adapter

Реализован мост между Safetensors и RFS2, включая BF16 bit preservation, streaming import, extraction и source comparison.

Отмечены риски:
- пара raw tensor + sidecar не записывается как единая атомарная транзакция;
- source mutation между чтениями явно не исключается;
- не каждый extraction path выполняет full archive-body verification;
- управление временными файлами требует аккуратности при исключениях.

### CPU runtime

CPU runtime выполняет streaming Family linear inference. Это снижает необходимость материализовать всю весовую матрицу целиком, но не означает строгий hard RAM cap для всего pipeline. Output parts могут накапливаться до объединения, bias может загружаться целиком, compute block size зависит от chunk configuration.

### CLI

CLI разделяет inspect, verify, import, extract, compare, family и stream-check operations. Это полезно, но inspect не должен трактоваться как full integrity verification.

Отмечены fixed temp paths, потенциальные collisions, --force с удалением старого target перед replace, отдельная запись sidecar и report paths, которые могут конфликтовать с другими файлами.

## 7. Развитие W15

W15 реализует поэтапное развитие runtime:

- W15.4: CPU streaming MVP для отдельных linear projections.
- W15.5: custom CPU GPT-NeoX layer.
- W15.6: parity одного слоя с Transformers implementation.
- W15.7: layer cache.
- W15.8: full Pythia CPU runtime в FP32 и FP16 вариантах.
- W15.9: persistent reader и переиспользование Reader при переходах версий.
- W15.10: resident Base-to-Target delta transition.
- W15.11: GPU execution одного слоя.
- W15.12: GPU execution transformer layers и final norm при CPU-resident embeddings/LM head.

### Общие ограничения W15

- Parity logits/token IDs не эквивалентен доказательству byte-exact identity всех model parameters.
- Отдельные runtime modules не выполняют full archive-body verification на каждом пути.
- RAM/VRAM preflight является оценкой, а не гарантированным hard cap.
- KV cache и временные transfer buffers могут быть учтены неполно.
- Есть фиксированные temp/report names и неатомарные outputs.
- Model-wide rollback не везде доступен.
- W15.10 monkeypatch глобальной функции loader временно меняет поведение модуля и небезопасен для конкурентных запусков.
- W15.12 — гибридный runtime: embeddings и LM head остаются на CPU.

W15 показывает последовательный инженерный прогресс, но метрики inference parity, archive integrity и parameter identity должны оставаться разными категориями доказательств.

## 8. Развитие W16

W16 расширяет graph storage и resident updates:

- W16.0 — recursive codec experiment.
- W16.1 — Recursive Family Graph.
- W16.2 — integration graph runtime с mixed CPU/CUDA model.
- W16.3 — per-parameter resident XOR update.
- W16.4 — measurement-only sparse delta audit.
- W16.5 — adaptive CPU leaf decoding и host-staged XOR.
- W16.6 — pinned buffer и CUDA stream.
- W16.7 — tiled in-place GPU XOR с полным target SHA readback.
- W16.8 — provenance integrity без полного target readback.
- W16.9 — GPU-side SHA-256 digest независимых chunks результата.

### W16.5/W16.6

W16.5 использует worker pool и bounded pending tasks, но memory preflight опирается на предположение о leaf buffer size. Это не строгая гарантия RAM. В W16.5 aggregate host_stage_peak_bytes суммирует per-parameter значения, хотя peak должен отражать максимум одновременного использования.

W16.6 корректирует ряд staging metrics, переиспользует pinned buffer и CUDA stream. Его overlap duration — приближённая метрика, а не реальное измерение пересечения временных интервалов D2H и decoding.

### W16.7

Pure XOR CUDA parameter обновляется плитками. Полученный результат считывается через pinned host staging и проверяется полным SHA-256. При ошибке предусмотрен локальный XOR rollback, затем дополнительный model-level reverse apply.

Однако:
- полная Delta сначала выделяется в RAM;
- pinned_full резервируется размером с крупнейший CUDA tensor;
- host_stage_peak_bytes не включает весь pinned backing allocation;
- используется workspace на первом CUDA device без явной проверки всех остальных devices;
- trust token зависит от SHA source, data_ptr и PyTorch version counter;
- direct current resident hash перед применением не пересчитывается;
- есть global monkeypatch и общие module globals;
- atomic visibility для конкурентного inference не обеспечена.

### W16.8

Provenance mode исключает полный D2H-readback. Он проверяет footer, trusted Base token, SHA/CRC Delta leaves и использует детерминированный XOR.

Это сильная проверка входной цепочки, но не прямой hash результата VRAM. Arbitrary post-kernel memory corruption не обнаруживается direct target hash.

Дополнительно:
- полный delta_host остаётся в RAM;
- наследуется большая pinned allocation W16.7;
- ring_buffer_count на верхнем уровне всегда сообщает 2 даже при fallback к одному slot;
- host_stage metrics не включают полный pinned allocation;
- expected leaf count в одном fallback case может выводиться из того же decode result, с которым затем сравнивается;
- остаётся узкое окно между enqueue XOR и обновлением queued_end при ошибке.

### W16.9

W16.9 добавляет CUDA-side SHA-256 для независимых chunks. Ожидаемые chunk digests строятся из target Safetensors после проверки full source tensor SHA против target SHA графа. CUDA digest outputs сравниваются с ожидаемой матрицей на GPU; target data обратно не передаётся, возвращается scalar match status.

Это заметно сильнее provenance-only проверки W16.8, но не является canonical whole-tensor SHA-256 recomputation на GPU.

Отмечены ограничения:
- sidecar cache hit не открывает и не перепроверяет текущий Safetensors source;
- cache validator не проверяет все внутренние offsets/count relations и возможные пересечения digest ranges;
- source dtype явно не сравнивается с graph dtype при sidecar build;
- aggregate parameter coverage считается по количеству reports, а не по множеству уникальных имён;
- source tensor целиком materialize-ится при sidecar creation;
- полный delta_host и большая pinned allocation наследуются от W16.7/W16.8;
- global state и monkeypatch не обеспечивают безопасные параллельные/вложенные запуски.

## 9. CUDA SHA-256 backend

Связанные файлы: sha256_chunks.cpp и sha256_chunks.cu.

C++ binding является тонкой PyBind11 обвязкой. CUDA файл содержит основную реализацию.

По статическому чтению видны:
- стандартные SHA-256 initial state;
- таблица 64 round constants;
- big-endian load/store;
- 64 compression rounds;
- rolling message schedule;
- Ch/Maj и стандартные rotations;
- padding одного либо двух завершающих blocks;
- 64-bit bit length;
- независимая обработка chunks;
- CUDA device guard и current stream;
- launch error check.

Структура алгоритма выглядит внутренне согласованной со стандартным SHA-256. Явной алгоритмической ошибки при чтении не обнаружено.

Но это не runtime proof. Встроенный W16.9 known-answer check охватывает только короткое сообщение abc. Он не покрывает много-блочную обработку, padding boundary, последний неполный chunk и одновременную обработку большого количества chunks.

Один CUDA thread обрабатывает один целый chunk последовательно. Для chunk size 16 KiB это 256 полных compression blocks на thread. Производительность, occupancy и local-memory spills неизвестны без профилирования.

Проверки input CUDA/uint8/contiguous/chunk_bytes/nonempty присутствуют в C++/CUDA host wrapper. Теоретические integer/grid upper bounds явно ограничены не во всех местах.

## 10. Сквозные системные риски

### 10.1. Память

Наиболее повторяющийся риск — отличие memory estimates от фактического полного footprint.

Следует отдельно учитывать:
- pageable host RAM;
- pinned host RAM;
- full CPU Delta buffers;
- decoded leaf buffers;
- model parameter storage;
- temporary CPU arrays;
- CUDA tiles;
- GPU model weights;
- KV cache;
- temporary GPU workspaces.

Tile-limited GPU transfer не означает RAM-bounded Delta decode. Scheduler worker count не является hard memory governor. Большая pinned allocation W16.7 может превышать сумму небольших tile ring slots W16.8.

### 10.2. Integrity semantics

Нужно строго различать:

1. CRC32 — обнаружение случайной порчи.
2. Chunk SHA-256 — совпадение конкретного блока с ожидаемым digest.
3. Full tensor SHA-256 — совпадение целого параметра.
4. Archive footer SHA-256 — целостность охваченного содержимого относительно доверенного digest.
5. Digital signature/MAC — аутентификация происхождения при доверенном ключе.

Наличие SHA-256 само по себе не означает digital signature или identity verification.

Provenance token не равнозначен повторному хешированию текущих resident bytes. Chunk-hash verification W16.9 сильнее provenance-only W16.8, но имеет другую семантику, чем canonical full tensor SHA.

### 10.3. Transaction и concurrency

Per-tensor commit не равен model-wide atomic publication. Model-level reverse rollback не обеспечивает невидимость промежуточного состояния для concurrent inference readers.

POISONED state — полезный fail-closed механизм, но он не заменяет механизм публикации Target version только после полной валидации.

### 10.4. Глобальное состояние

W16 runtime временно monkeypatch-ит функции соседних модулей и использует module-level registries/configuration. Это создаёт риски nested/parallel runs в одном Python process.

Рекомендуется явное dependency/context injection: отдельный runtime instance, apply strategy, integrity backend, trust registry, scheduler и per-device workspace.

### 10.5. Sidecars и file transaction

Fixed temporary names, частичные outputs, отдельная запись нескольких связанных файлов и отсутствие source snapshot consistency повторяются в различных компонентах.

Нужны атомарные artifact groups, уникальные temp paths, durable writes при необходимости, source identity/snapshot policy и явное поведение при partial failure.

### 10.6. Report correctness

Отчётные показатели должны иметь строгие определения:
- peak memory — максимум одновременных allocations, а не сумма нескольких peaks;
- overlap — фактическое пересечение измеренных intervals;
- ring buffer count — фактически использованное число slots;
- coverage — сравнение множества ожидаемых и проверенных parameter names;
- savings — сравнение одинаково учитываемых container/payload quantities.

В W16.0 full archive size сравнивается с payload-only DEFLATE baseline, поэтому процент savings несопоставим по методике.

## 11. Приоритетный список инженерных направлений

Это рекомендации из статического аудита, не утверждение о том, что изменения уже внесены.

| Приоритет | Направление | Причина |
|---|---|---|
| P0 | Сквозной memory accounting | Нужен реальный peak RAM/pinned/VRAM budget |
| P0 | Trust token и hash semantics | Нужно точно описывать, что проверено и каким способом |
| P0 | Model-wide update/publication transaction | Нельзя допустить чтение частично обновлённой модели |
| P1 | Устранение глобальных monkeypatch | Изоляция runtime и конкурентных запусков |
| P1 | Полная sidecar schema/range validation | Предотвращение неверного digest mapping |
| P1 | Source snapshot/provenance policy | Защита от изменения исходников между этапами |
| P1 | Error recovery и artifact transactions | Предотвращение неоднозначных partial outputs |
| P2 | Единая методика отчётных метрик | Корректное сравнение и диагностика |
| P2 | Более широкий CUDA SHA known-answer coverage | Проверка padding и multi-block branches |
| P2 | Сравнимый compression baseline | Честная оценка размера container и payload |

## 12. Сводная оценка компонентов

| Область | Статическая оценка |
|---|---|
| RFS2 format | Хорошая структурная основа; full integrity отдельно |
| Reader/Writer | Продуманная chunk architecture; нужны строгие metadata и transaction boundaries |
| Codecs | Защита от части decompression overrun; границы публичных helper требуют внимания |
| Family XOR | Простая и точная модель перехода |
| Recursive Family | Сильное расширение; сложная graph/schema validation |
| Safetensors adapter | Полезная интеграция; multi-file atomicity и source consistency |
| CPU runtime | Хорошая streaming идея; не строгий full-process RAM cap |
| W15 | Последовательная эволюция; гибридные GPU claims нужно формулировать точно |
| W16.5/W16.6 | Улучшение host staging; память и overlap metrics требуют уточнения |
| W16.7 | Direct target full SHA; значительный host/pinned footprint |
| W16.8 | Меньше readback; доверие к provenance chain вместо direct VRAM hash |
| W16.9 | Реальная проверка output chunks по SHA-256; sidecar/backend assumptions остаются |
| CUDA SHA kernel | Статически структурно правдоподобен; не исполнялся |

## 13. Индекс отдельных source-audit заметок

В рабочем пространстве LocalBridge подтверждены отдельные заметки №002–035:

- №002 Reader; №003 Writer; №004 codecs.
- №005 Family; №006 Recursive Family; №007 W16.0 recursive codec.
- №008 Safetensors adapter; №009 CPU runtime; №010 CLI.
- №011 public API; №012 entrypoint.
- №013 W15.10 delta transition; №014 W15.10 Family runtime; №015 W15.9 persistent reader.
- №016 W15.11 GPU layer; №017 W15.12 all-GPU/hybrid runtime.
- №018 W15.8 FP16 model; №019 W15.8 full model.
- №020 W15.4 CPU runtime; №021 W15.5 GPT-NeoX layer; №022 W15.6 Transformers parity; №023 W15.7 layer cache.
- №024 W16.2 recursive runtime; №025 W16.3 resident delta; №026 W16.4 sparse delta audit.
- №027 W16.5 adaptive delta runtime; №028 W16.6 pinned transfer runtime.
- №029 W16.7 GPU delta runtime; №030 W16.8 GPU resident runtime; №031 W16.9 GPU integrity runtime.
- №032 W16 runner; №033 CUDA SHA-256 C++ binding; №034 CUDA SHA-256 kernel; №035 RFS2 format review.

№001 не включён в перечень подтверждённых сохранений. Его содержательные выводы по format.py отражены в №035.

## 14. Итоговый вердикт

RFS2 имеет сильную и интересную архитектурную основу: независимые chunks, точное XOR representation, Family и Recursive Family Graph, streaming чтение, гибридные runtime и GPU-resident updates.

Самые существенные вопросы — не концептуальная пригодность XOR или graph storage, а доказуемость эксплуатационных гарантий:
- сколько RAM/pinned RAM/VRAM действительно требуется;
- когда resident Base можно считать доверенным;
- какую именно целостность подтверждает каждый режим;
- как исключается наблюдение частично обновлённой модели;
- как система ведёт себя при ошибке во время rollback;
- насколько достоверны sidecar и отчётные aggregates.

**Итог:** по исходному коду проект выглядит как перспективная система хранения версий и обновления моделей, но его гарантии bounded-memory, transactional visibility и end-to-end integrity не следует считать полностью доказанными только по статическому анализу.

## 15. Статус и ограничения

Этот документ — сводка статического чтения исходников, переданных в ходе аудита. Он не подтверждает успешную работу кода на конкретном CPU/GPU, корректность compiled CUDA binary, фактическую производительность или прохождение тестов.

Тесты, импорты, исполнение Python, сборки, CUDA self-checks, benchmarks и профилирование не выполнялись. Исходники не изменялись.

Первоначальный inventory сообщил об одном skipped file без имени. CUDA-файл sha256_chunks.cu был позднее отдельно прочитан и проанализирован; нельзя доказать, что он был тем самым skipped file. Поэтому охват отражает все полученные и прочитанные исходные тексты, но не служит абсолютным доказательством полноты всего репозитория.
