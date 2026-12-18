# W16.10-D — Serving Generation Isolation prototype

**Статус:** CI PASS 24/24 (Python 3.11.18, GitHub Actions run 50267410612); Windows user run pending.  
**Ветка:** rfs2/w16-10-d-fault-hardening.

## Назначение

Отделить безопасность версии модели для инференса от отката мутаций параметров. В этом прототипе опубликованное поколение никогда не меняется на месте: Target строится отдельно, проверяется и становится active одной заменой ссылки Generation.

## Модель жизненного цикла

1. Request атомарно захватывает активное Generation и получает собственный KV-cache.
2. Lease удерживает поколение до завершения синхронного запроса/стрима и закрытия cache.
3. BuildTicket фиксирует Base generation и удерживает build pin во время построения и проверки Target.
4. Builder создаёт отдельные model и Executor внутри ticket.work(); этот worker scope удерживает Base pin, а checkpoint позволяет заметить отмену. Проверка выполняется после выхода всех builder workers.
5. Публикация сравнивает текущий Base generation с тем, от которого стартовала сборка (CAS), затем меняет active generation под одним lock.
6. Старое поколение освобождается только когда request leases и build pins равны нулю. Ошибка очистки KV-cache сохраняет request lease до успешного повторного close().
7. Ошибки cleanup не скрывают публикацию: запись остаётся pending и может быть повторена через retry_retirement.

## API-пример

    runtime = ServingGenerationRuntime(base_artifact)
    with runtime.acquire_request() as request:
        logits = request.artifact.executor(
            request.artifact.model, request.kv_cache, inputs
        )

    ticket = runtime.begin_build("target-v2")
    with ticket.work() as base:
        candidate = build_private_model(base)
    new_generation = ticket.publish(candidate, verify_all_tensors)

Factory KV-cache обязана возвращать новый объект на каждый запрос. Runtime отслеживает одновременно активные cache identity и weakrefable cache, пока объект ещё существует, без хранения голых id() после уничтожения объекта. Для non-weakrefable cache factory обязана сама гарантировать отсутствие повторного использования после закрытия запроса; runtime отлавливает одновременный alias. Target не может переиспользовать model или Executor, пока соответствующее поколение ещё живо.

## Локальные проверки

В комплект включены 24 stdlib unit probes. GitHub Actions run `50267410612` на source snapshot `9f077d52570a944ebd9e905f3edbdd5fe0aaeb4fc6f62f7170cae989c5a1d6d1` завершился PASS: `py_compile` успешен, 24 tests, 0 failures, 0 errors, Python 3.11.18.
Проверки покрывают:
- atomic publication / Base request lease;
- request-local KV-cache, concurrent alias rejection and weakref-based reuse rejection;
- verifier fail-closed;
- Base build pin and stale CAS;
- Base pin drain при отмене builder worker и runtime close;
- cancel-vs-Target-verifier race;
- private model/Executor identity;
- alias rejection без dispose потенциально общего live-объекта;
- retryable model/staging cleanup and cache-cleanup pin retention;
- close while request remains active;
- concurrent request/publication consistency.

Важно: CI PASS не заменяет запуск на Windows пользователя; этот запуск ещё не выполнен. BAT runner сохраняет текстовый вывод тестов и итоговый код возврата в experiments/w16_10_runtime_hardening/reports.

## Границы и запреты на выводы

- Нет импорта PyTorch, Transformers, CUDA или реального RFS2 Runtime.
- Не интегрирован с W16.5–W16.9 и не изменяет Serving API.
- Не выполняет real model forward, generation parity или GPU/KV-cache integration.
- Нельзя публиковать изменяемый PyTorch Module, а затем мутировать его. Внешний код обязан считать model, Executor и backing tensors immutable на всё время жизни Generation.
- Проверка identity не доказывает отсутствие общих Tensor storage между разными обёртками nn.Module. В production нужна верификация независимого storage либо отдельный model build с проверенным ownership.
- KV-cache изолируется через factory contract, активные identity и weakref там, где тип cache его поддерживает; фактическая структура DynamicCache и семантика её очистки требуют отдельного теста с целевой версией Transformers. Для non-weakrefable cache повторное использование между уже завершившимися запросами остаётся обязанностью factory.
- Reader seek/read/cache/stats concurrency остаётся отдельной задачей.
- Координатор process-local; это не durability/HA механизм.

## Следующий production gate

Подключить реальный Executor через Generation handle, построить Target в приватном экземпляре, проверить каждый параметр и backing storage, выполнить реальный prefill/decode с request-local DynamicCache, затем concurrent publish test на настоящем Torch-моделе. Только после этого обсуждать serving atomicity.
