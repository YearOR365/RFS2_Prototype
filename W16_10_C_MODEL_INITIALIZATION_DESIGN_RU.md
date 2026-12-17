# W16.10-C — эксперимент по исключению лишней инициализации параметров

**Статус:** подготовлен к локальному запуску; фактического измерительного запуска W16.10-C на Windows-машине ещё не было.  
**База для сравнения:** W16.10-B, прогон `phase_timing_20261217_190357`.  
**Модель:** Pythia-1.4B / GPT-NeoX, 24 слоя.  
**Окружение из W16.10-B:** PyTorch 2.5.1+cu121, Transformers 4.46.3, Python 3.11.9.  
**Исходная медиана `_build_hf_model`:** 52.259 s (три warm-cache прогона W16.10-B).

## 1. Гипотеза

W16.10-B показал, что построение стандартного GPT-NeoX-экземпляра занимает около 52.3 секунды. В текущем RFS Runtime этот экземпляр затем полностью перезаполняется параметрами Base из Recursive Family Graph до первого inference.

W16.10-C проверяет узкую гипотезу: можно ли пропускать записи случайной/стандартной инициализации только в зарегистрированные `nn.Parameter`, оставляя штатное создание модулей, регистрацию параметров, конфигурацию, structural buffers, post-init/finalization и все последующие проверки без изменений.

Это не оптимизация фрактального декодера и не изменение формата. Эксперимент изолирует стоимость построения стандартной плотной модели перед загрузкой RFS Base.

## 2. Почему перехватываются два семейства операций

GPT-NeoX на установленной версии Transformers может инициализировать параметры как через публичные функции `torch.nn.init`, так и прямыми in-place методами тензора, например `weight.data.normal_()`, `bias.data.zero_()` и `weight.data.fill_()`.

Поэтому overlay временно перехватывает:
- распространённые `torch.nn.init` функции: `normal_`, `zeros_`, `ones_`, `uniform_`, Xavier/Kaiming, `trunc_normal_` и другие;
- in-place Tensor методы: `normal_`, `uniform_`, `zero_`, `fill_` и ряд других методов инициализации.

Во время построения модели overlay отслеживает storage зарегистрированных `nn.Parameter` через `nn.Module.register_parameter`. В режиме кандидата no-op выполняется только тогда, когда изменяемый storage принадлежит зарегистрированному Parameter. Инициализаторы для прочих тензоров продолжают вызывать исходные функции. Патчи снимаются сразу после завершения конструктора.

## 3. Защита structural buffers

Неинициализированная память параметров допустима только до успешной загрузки Base. Служебные buffers нельзя оставлять неинициализированными.

Протокол строит стандартную baseline-модель в отдельном процессе и сохраняет reference manifest:
- имена, shapes, dtypes и размеры всех 292 параметров;
- имена, shapes, dtypes, размеры и SHA-256 всех buffers;
- стандартное wall time построения;
- профиль вызовов стандартных initializer-функций.

Кандидат создаётся в отдельном процессе с теми же Torch/Transformers, seed и CPU thread count. До загрузки RFS сравниваются:
- полное множество параметров, их shapes/dtypes/devices;
- все 73 buffer-тензора HF-модели по имени, shape, dtype, device, размеру и SHA-256.

Важное уточнение по Transformers 4.46.3: HF GPTNeoXModel регистрирует дополнительный корневой buffer `gpt_neox.rotary_emb.inv_freq`. Он создаётся из конфигурации и используется в `GPTNeoXModel.forward()` для общих position embeddings. В RFS manifest находятся 72 per-layer non-parameter тензора; корневого buffer там нет. Поэтому этот один buffer не считается пропущенным архивным весом: после загрузки Base он должен побайтно совпасть с каждым из 24 архивных `gpt_neox.layers.*.attention.rotary_emb.inv_freq` буферов.

Для текущего GPT-NeoX граф содержит 72 non-parameter тензора — attention bias, masked bias и rotary `inv_freq` для 24 слоёв. HF-модель содержит 73 buffers: эти 72 плюс производный корневой `gpt_neox.rotary_emb.inv_freq`.

## 4. Независимая проверка после загрузки Base

Сразу после штатного `_load_model_from_recursive_graph(..., "step142000")`, но до перемещения Transformer stack на CUDA и до inference, overlay выполняет независимые проверки:

1. Для каждого из 292 model parameters вычисляет SHA-256 уже скопированных байтов в модели и сравнивает его с Base SHA-256 из Recursive Family manifest.
2. Проверяет, что 72 model buffers за исключением единственного корневого `gpt_neox.rotary_emb.inv_freq` точно соответствуют 72 non-parameter тензорам graph.
3. Для каждого из 72 archived buffers читает Base tensor через `RFSRecursiveFamilyReader.read_tensor()`. Этот вызов сохраняет стандартную проверку integrity листьев и полного логического тензора.
4. Побайтно сравнивает полученный graph tensor с соответствующим model buffer.
5. Отдельно побайтно сравнивает корневой `gpt_neox.rotary_emb.inv_freq` с каждым из 24 archived per-layer RoPE buffers. Все 24 копии должны совпасть с корневым буфером.

Таким образом, проверяются и фактические веса после копирования, и buffers как до загрузки относительно стандартного конструктора, так и после загрузки относительно архива.

Эти post-load hash/byte checks добавляют диагностическое время после конструктора. Они не входят в измеряемый `model_build_wall_seconds`.

## 5. Полный протокол

1. Compile package и обычные regression tests.
2. Отдельный subprocess строит стандартную модель и сохраняет structural reference.
3. Отдельный subprocess строит модель с `skip_parameter_init`, сверяет схему и buffers.
4. Загружает Base из RFS и выполняет 292 post-copy hash checks + 72 buffer checks.
5. Продолжает неизменённый W16.9 GPU SHA-256 / resident Delta path.
6. Один candidate warm-up, затем три measured warm-cache прогона.

В каждом measured прогоне обязательны:
- 292/292 post-copy Parameter SHA-256 совпадений с graph Base;
- 72/72 exact buffer совпадений с graph Base;
- 292/292 итоговая W16.9 model parameter integrity;
- Target tensor D2H = 0 bytes;
- prefill/decode logits и generated token IDs совпадают с Safetensors reference;
- стандартный Base -> Target transition проходит без изменения Runtime.

## 6. Условия PASS / FAIL

**PASS возможен только при выполнении всех условий:**
- кандидат действительно пропустил initializer writes в зарегистрированные Parameter storage;
- все 292 parameter schema совпадают со standard builder;
- все 73 HF buffer hashes совпадают со standard builder;
- все 292 post-copy parameter hashes совпадают с graph Base;
- все 72 archived buffers совпадают побайтно с graph Base;
- дополнительный корневой RoPE buffer совпадает с каждой из 24 архивных per-layer копий;
- W16.9 integrity, zero Target D2H и inference parity сохранены.

Любая проблема со схемой, buffer hash, post-copy parameter hash или inference parity означает FAIL. В таком случае нельзя продвигать no-init путь в Runtime.

Скорость оценивается по медиане `model_build_wall_seconds` кандидата против однократного standard-builder reference в том же окружении. Для принятия оптимизации будет нужен последующий подтверждающий прогон без диагностического overlay или с минимальным overhead.

## 7. Изменяемые файлы

Экспериментальные файлы находятся только в `rfs2/w16-10-runtime-hardening`:
- `experiments/w16_10_runtime_hardening/w16_10_c_overlay.py`
- `experiments/w16_10_runtime_hardening/w16_10_c_initialization_runner.py`
- `experiments/w16_10_runtime_hardening/sitecustomize.py`

Overlay opt-in, не редактирует `rfs2/` runtime source. Не меняются .rfsrf архивы, checkpoints, manifest, CUDA kernels, формат или worker defaults. В `main` ничего не переносится.

## 8. Ограничения

Подготовленные файлы ещё не исполнены в пользовательском Windows/PyTorch 2.5.1+cu121 окружении. В частности, до локального прогона остаётся проверить:
- что все необходимые Tensor initializer methods перехватываются именно в установленной сборке PyTorch;
- что все 73 baseline/candidate HF buffers совпадают;
- что все 292 post-copy hashes, 72 archived buffer comparisons и root RoPE comparison проходят;
- что фактическая экономия на конструкторе превосходит instrumentation overhead.

Пока локальный прогон не завершён, W16.10-C считается **prepared / not yet validated**, а не PASS.
