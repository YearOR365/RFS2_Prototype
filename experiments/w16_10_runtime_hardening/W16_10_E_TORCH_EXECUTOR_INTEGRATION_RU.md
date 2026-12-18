# W16.10-E — PyTorch Executor / Generation integration seam

**Статус:** CI PASS 10/10 in initial suite (Python 3.11.18, PyTorch 2.5.1 CPU, Transformers 4.46.3; [GitHub Actions run 50271925711](https://github.com/YearOR365/RFS2_Prototype/actions/runs/50271925711)); latest expanded CI PASS 10 + 2 CUDA-only skipped ([run 50273514679](https://github.com/YearOR365/RFS2_Prototype/actions/runs/50273514679)). Windows user run PASS 10/10 (Python 3.11.9, PyTorch 2.5.1+cu121, Transformers 4.46.3; CUDA detected). The 10 completed tests exercised CPU tensors; optional CUDA forward/stream tests have now been added and still require a local GPU run.  
**Предыдущий этап:** W16.10-D Serving Generation Isolation, 24/24 локальных теста пользователя PASS и отдельный CI PASS.

## Что добавлено

- `w16_10_torch_executor_integration.py` — адаптер реальных `torch.nn.Module` поверх `ServingGenerationRuntime`.
- `TorchRequestExecutor` закрепляет одну Generation на весь синхронный inference-запрос, запускает callback под `torch.inference_mode()` и передаёт ему request-local KV-cache.
- `LeasedTorchIterator` удерживает Generation и cache до exhaustion/close/error стрима.
- Возврат `concurrent.futures.Future` ожидается до освобождения lease. Worker, выполняющий сам forward, обязан устанавливать собственный `torch.inference_mode()`: режим PyTorch привязан к потоку.
- Native awaitable не принимается синхронным API. Обычная coroutine закрывается; cancellable Future-like awaitable удерживает lease до completion callback; неизвестный awaitable удерживает lease до явного `release_deferred_awaitable()`.
- `assert_private_torch_module()` проверяет класс модели, схему параметров/буферов, shape/dtype/device/layout, затем проверяет backing storages на совпадение/пересечение. Разные Python Module/Parameter-объекты больше не считаются достаточным доказательством независимости.
- `build_target_generation()` удерживает Base через BuildTicket, вызывает приватный Target builder, выполняет storage isolation и передаёт результат в CAS publication. Verifier обязан вернуть именно boolean `True`.

## Подключение

```python
from transformers.cache_utils import DynamicCache

artifact = ServingArtifact(
    version="base",
    model=base_model,
    executor=TorchExecutorKernel(existing_forward_callback, label="base"),
    kv_cache_factory=DynamicCache,
    fingerprint="base-fingerprint",
)
runtime = ServingGenerationRuntime(artifact)
executor = TorchRequestExecutor(runtime)

# Forward callback получает именно закреплённые model/cache:
# callback(model, request_cache, input_ids, ...)
result = executor.run(input_ids)
```

Target builder получает `base_artifact` и версию Target. Он обязан создать или загрузить **отдельный** PyTorch Module, применить RFS2 Delta только к этому объекту и вернуть новый ServingArtifact с новым Executor и cache factory. Затем `build_target_generation()` проверяет независимость tensor storage и вызывает внешний verifier для integrity/manifest/Target checks.

## Тестирование

Тесты используют настоящий маленький `torch.nn.Module` и `transformers.cache_utils.DynamicCache`, а не fake Torch tensors. CI запускает CPU build PyTorch 2.5.1 и Transformers 4.46.3. Проверяются request-local cache, inference mode, независимость backing storage параметров и буферов, schema mismatch, Base retention во время стрима, failed Target verification, cleanup retry и coroutine rejection. В набор добавлены ещё два CUDA-теста: фактический forward на CUDA с GPU DynamicCache и удержание Base-generation во время CUDA-stream после публикации Target. На CPU CI они должны быть помечены skipped, а на Windows с доступной GTX 1650 должны выполняться.

Windows runner сохраняет лог и JSON report в `experiments/w16_10_runtime_hardening/reports`. Пользователь подтвердил 10/10 CPU-тестов в Windows-среде с CUDA runtime cu121. Расширенный Windows runner добавляет два CUDA-теста; ожидается повторный пользовательский прогон для подтверждения фактического GPU forward и CUDA DynamicCache; наличие `torch.cuda.is_available() == True` само по себе её не заменяет. GPU проверка специально не подменяется CPU CI.

## Что пока НЕ сделано

Это реальный PyTorch integration seam, но ещё не сквозная интеграция W15.12/W16.5–W16.9:

- Production `rfs2/` Python modules не присутствуют как распакованные файлы в текущем GitHub branch tree; в репозитории есть source/audit bundles и статические source-trace отчёты.
- `w15_12_all_gpu.py` не изменён. Его текущий transition path по source trace всё ещё использует `parameter.copy_()` на активной модели.
- Вызов существующего RFS2 decoder/Delta applier не встроен автоматически. Это обязанность Target builder, когда production source будет доступен в рабочей ветке.
- Не проверены Pythia-1.4B, реальный W15.12 prefill/decode, CUDA stream semantics, GPU tensor storage alias, production DynamicCache growth/memory pressure, concurrent Reader safety или serving atomic visibility.

Поэтому сейчас нельзя объявлять W16.10-E production-ready. Успех этих тестов докажет стык Runtime ↔ настоящий PyTorch Module ↔ Transformers DynamicCache на CPU; следующий production gate — перенести/подключить реальные RFS2 source modules и заменить in-place W15.12 transition на private Target build + verifier + atomic Generation publish.

## Инварианты интеграции

1. Опубликованный model/executor/tensor storage неизменяем.
2. Builder не вызывает W16.5–W16.9 apply на Base; он применяет Delta только к private Target.
3. Каждый запрос получает ровно один Generation и отдельный DynamicCache.
4. Streaming lease живёт до конца стрима, а не только до возврата generator object.
5. Base не retire, пока существуют request/build leases.
6. Storage alias приводит к отказу публикации; identity различие обёрток не считается достаточным.
7. Ошибка verifier не меняет active Generation.


## Windows CUDA probe follow-up

Пользователь запустил расширенный набор на Windows/PyTorch CUDA 12.1. CUDA stream test PASS; CUDA generation test дошёл до Target forward, но тестовый observer callback был подключён только к Base artifact, поэтому Target не добавил cache в тестовый список и возник IndexError при проверке второго cache. Это ошибка test fixture: build_target теперь принимает и передаёт тот же observer callback для Target. CUDA runtime и Target publication не завершились ошибкой. Повторный запуск полного набора обязателен для подтверждения.
