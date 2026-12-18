# W16.10-C — Безопасный API отложенной инициализации параметров

**Статус:** design proposal; production implementation не создана и не включена.  
**Связанный эксперимент:** W16.10-C_SKIP_REDUNDANT_PARAMETER_INITIALIZATION.  
**Область:** model construction / loader hand-off. Не меняет RFS Archive, Family Graph, Runtime version-switch semantics или Executor.

## 1. Зачем нужен отдельный API

W16.10-C показал на Pythia-1.4B / GPT-NeoX, что стандартное создание модели выполняло много записей случайной/константной инициализации в parameter storages, после чего эти значения полностью перезаписывались аутентифицированными Base checkpoint tensors.

На исследованной конфигурации:
- стандартный builder reference: 55.122397 s;
- candidate builder median: 0.953177 s;
- builder-only speedup: 57.83x;
- экономия builder wall: 54.169220 s (98.2708%);
- полная длительность candidate process: 56.99–59.66 s, поэтому 57.83x нельзя переносить на полную загрузку модели или на RFS graph decode.

Экспериментальный overlay пропускал записи только в storage зарегистрированных nn.Parameter, оставляя буферы и другие tensor initialization paths нетронутыми. Он использовал временную замену PyTorch initializer entry points и Tensor in-place methods внутри child process. Такой механизм полезен как экспериментальное доказательство, но не должен стать production Runtime API: эти monkeypatches являются process-global и могут затронуть сторонний код/параллельные потоки, которые не участвуют в соглашении о блокировке.

Поэтому production API должен выражать намерение "эти параметры будут полностью заменены проверенным checkpoint до публикации модели", а не временно менять глобальное поведение Torch.

## 2. Контракт API

Предлагаемая поверхность:

    policy = ModelBuildPolicy(
        parameter_init="checkpoint_only",
        buffer_init="eager",
        publication="verified_only",
    )

    with ModelBuildSession(
        model_spec=spec,
        policy=policy,
        expected_manifest=base_manifest,
        architecture_adapter=adapter,
    ) as session:
        session.construct()
        session.load_base(family_reader, version="step142000")
        session.verify_base()
        ready_model = session.commit(device_plan=device_plan)

Это псевдокод контракта, не существующий код или обещание совместимости с текущим Runtime.

### Обязательная семантика

- **checkpoint_only** действует только на явно зарегистрированные parameter slots; он не меняет initialization buffers или произвольные tensors.
- **eager buffers** — буферы модели создаются обычным способом, если architecture adapter явно не задаёт отдельную проверенную процедуру их материализации.
- **verified_only** запрещает получить исполняемую модель из session до полной проверки параметров, буферов, aliases/tied weights и обязательных derived buffers.
- commit() — единственная операция, публикующая готовую модель вызывающему коду. Любая ошибка до commit переводит session в ABORTED и не меняет active model.
- Обычный стандартный builder остаётся явно доступной политикой parameter_init="standard".
- Неподдерживаемая архитектура должна завершить deferred build явной ошибкой либо быть запрошена вызывающим кодом в standard mode. Нельзя незаметно ослаблять проверки или публиковать partially initialized object.

## 3. Предпочтительная реализационная модель

### 3.1 Architecture adapter + meta parameter slots

Предпочтительный production путь — архитектурный adapter, способный создать структуру модели с parameter slots на meta device (без выделения инициализированных весов), оставив buffers materialized/eager.

Adapter обязан предоставить:
- полный и стабильный список параметров и buffers;
- shape/dtype/device contract каждого параметра;
- карту aliases и tied weights, включая ожидаемую identity/storage-sharing семантику;
- правила загрузки одного параметра из Base tensor;
- список derived buffers и детерминированный способ их создания/проверки;
- тест, что построенная структура эквивалентна стандартному builder по schema и buffers.

Конкретный механизм materialization параметров нельзя считать решённым только фактом успешного meta construction. До выбора между assign-based loading, безопасной заменой parameter slots или иным PyTorch механизмом необходимо доказать, что он сохраняет registration, tied weights, hooks, parametrizations и module references для каждой поддерживаемой архитектуры.

Для Pythia/GPT-NeoX сначала проверяется путь с eager buffers и meta parameters. В частности, необходимо удостовериться, что buffer registration / RoPE и causal-mask semantics не превращаются в meta tensors и не получают неинициализированную память при materialization.

### 3.2 Запрещённый production shortcut

Не использовать временный глобальный monkeypatch на torch.nn.init.* и Tensor.*_ как универсальный production API. Даже при process-local lock такой подход не защищает от стороннего потока, который вызывает initializer вне протокола lock. Вариант из эксперимента остаётся диагностическим overlay, включаемым в отдельном процессе.

### 3.3 Область fallback

Если adapter не умеет безопасно конструировать/материализовать модель checkpoint-only способом, используется standard builder только по явному выбору policy. Runtime не должен автоматически переходить в режим с неполными гарантиями. В отчёт записать выбранный construction backend и причину fallback.

## 4. Жизненный цикл и атомарная публикация

Рекомендуемая state machine:

    NEW
      -> CONSTRUCTED_DEFERRED
      -> LOADING_BASE
      -> BASE_LOADED
      -> VERIFIED
      -> COMMITTED

    Any non-terminal state -> ABORTED on exception/cancellation.

Семантика состояний:

| Состояние | Разрешено | Запрещено |
|---|---|---|
| NEW | проверка конфигурации/manifest | inference |
| CONSTRUCTED_DEFERRED | осмотр schema, выделение staging ресурсов | forward, active publication |
| LOADING_BASE | загрузка именованных параметров, учёт bytes/hashes | inference, version switch |
| BASE_LOADED | полные integrity checks | публикация до verify |
| VERIFIED | подготовка device placement, финальные проверки | изменение проверенных weights |
| COMMITTED | inference и штатная передача Executor | невалидированная мутация |
| ABORTED | cleanup, диагностика | повторное использование объекта |

Сначала строится staging model. Active model pointer не меняется до успешного commit. При ошибке загрузки, проверки, H2D или CUDA preparation staging instance удаляется, а прежняя active/last-good version остаётся опубликованной. Если подготовка устройства входит в transaction, commit выполняется после неё; если нет — требуется отдельный проверенный двухфазный протокол device promotion.

## 5. Порядок обязательных проверок

1. **Manifest/schema preflight:** точные version ID, ожидаемые имена, shape, dtype, количество параметров, bytes, archive/graph provenance.
2. **Model structure:** число и schema parameter slots совпадают с adapter manifest; неизвестные/пропущенные имена запрещены.
3. **Alias/tied-weight map:** все группы sharing восстанавливаются; проверяется не только равенство значений, но и требуемая identity/storage relationship.
4. **Base load:** каждый parameter slot заполнен ровно один раз ожидаемым Base tensor. Повторная запись, отсутствующий tensor или неожиданное имя приводят к отказу.
5. **Parameter integrity:** все 292 параметра исследованной модели сверялись с authenticated graph hashes; production обязан сохранить эквивалентную проверку для каждой модели.
6. **Buffers:** eager buffers сравниваются со стандартной архитектурой и с архивным schema contract. Разрешённые dtype normalization правила должны быть явными, архитектурно ограниченными и exact после преобразования.
7. **Derived buffers:** Pythia root RoPE buffer проверяется против 24 archived layer copies. Для других моделей требуется собственный адаптер; универсальное правило не предполагается.
8. **Inference gate:** forward невозможен, пока все обязательные parameter slots и buffers не готовы и не прошли проверки.
9. **Commit:** только после integrity/parity проверки staging model может стать active.

Для текущего Pythia experiment разрешены только две buffer normalizations:
- model bool attention mask -> graph uint8, только если каждое значение graph равно 0 или 1;
- model float32 RoPE frequency -> graph float16 с точным сравнением байтов после cast в dtype архива.
24 masked_bias buffers сравнивались без conversion. Эти правила не являются общими правилами для произвольных buffers или моделей.

## 6. Ошибки и восстановление

API должен возвращать структурированную ошибку с полями:
- stage/state;
- parameter or buffer name (если применимо);
- expected vs actual shape/dtype/device;
- expected vs actual byte count/hash (без вывода содержимого весов);
- archive/version identity;
- cleanup/rollback outcome;
- active model version до и после отказа.

Если ожидаемая Base version не проходит verification, commit() невозможен. Нельзя подменять недостающие веса случайными initializer values, silently skip имя, автоматически cast параметры или возвращать model handle со статусом ready=false в inference API.

## 7. Наблюдаемость и benchmark

Для каждого build report сохранять:
- construction backend / policy и adapter ID/version;
- architecture, config hash, Torch/Transformers versions;
- standard builder reference и candidate builder wall;
- construction wall отдельно от Base archive read/decode, integrity, H2D и commit;
- число параметров, parameter bytes, количество buffers;
- skipped initializer calls/bytes — только если backend их реально считает; не трактовать cumulative bytes как unique storage size;
- количество exact parameter hashes и buffer checks;
- alias/tie checks;
- peak RAM/VRAM и H2D/D2H;
- error state / abort cleanup;
- logits, KV-cache и token parity.

Builder wall не включает последующую загрузку Base и verification. End-to-end model availability time публикуется отдельной метрикой. Вложенные timers не складываются повторно.

## 8. Критерии реализации для Pythia-1.4B

До изменения Runtime production code выполнить отдельную implementation series:

1. Prototype adapter construction с meta parameters и eager buffers на текущих PyTorch 2.5.1 / Transformers 4.46.3.
2. Проверить materialization одного параметра и всего набора; подтвердить, что tied weights / aliases не сломаны.
3. Подтвердить schema match стандартной модели: 292 parameters и 73 model buffers.
4. Загрузить Base step142000; проверить 292/292 exact parameter hashes и 72/72 archived structural buffers, плюс derived root RoPE.
5. Проверить отказ при пропущенном параметре, неправильном dtype/shape, повреждённом leaf/hash и прерванной загрузке.
6. Проверить, что до commit forward и публикация недоступны; после commit logits/decode/token parity совпадает.
7. Повторить не менее трёх пар standard/candidate builder runs в одинаковом порядке/условиях; отдельно измерить end-to-end model-ready time.
8. Только после PASS включить policy как opt-in для этой architecture/version pair. Не менять global default.
9. Для следующей архитектуры — отдельный adapter и полный повтор этих gates.

## 9. Не входит в этот дизайн

- Изменение RFS2 Archive / Family Graph формата или manifest semantics.
- Ослабление footer, leaf, logical tensor или Target integrity.
- Автоматическая quantization или lossy conversion весов.
- Глобальный monkeypatch PyTorch initializer functions.
- Изменение worker policy, CUDA XOR/hash kernels, Tile8 или HEL 3B.
- Полная замена model executor или version-switch transaction.

**Решение:** принять W16.10-C как завершённое доказательство потенциала на Pythia-1.4B, но оставить deferred initialization экспериментальной opt-in возможностью до реализации architecture adapter с meta parameter slots, безопасной materialization и обязательной atomic publication.
