# HELRuntime — эксплуатационное подтверждение Persistence/Recovery

**Статус:** процедура подготовлена; на целевом хосте не выполнялась.  
**Область:** один процесс HEL, локальные checkpoint-каталоги и восстановление после полного завершения процесса.  
**Важно:** это операционный протокол для реального deployment, а не тестовый набор. Он не создаёт синтетические данные, тестовые специалисты или фиктивные model callbacks. Тесты не добавляются и не запускаются.

## 1. Что именно подтверждаем

Этап 1 считается эксплуатационно подтверждённым только после выполнения на целевой машине полного цикла:

1. Запущенный deployment открывает существующее состояние HELRuntime и регистрирует реальные application-owned callbacks.
2. Runtime создаёт manifest-committed checkpoint со всеми семью каталогами.
3. Приложение прекращает ingress, HELRuntime.close() дожидается запросов, сохраняет финальный checkpoint и закрывает управляемые backend/provider ресурсы.
4. Первый процесс действительно завершается.
5. Второй, новый OS-процесс создаёт новый HELRuntime с теми же persistent roots и восстанавливает состояние из committed checkpoint.
6. Приложение повторно регистрирует callbacks; runtime_status() подтверждает восстановленные graph/agent/serving pins и готовность активной generation.

Один вызов save_persistent_state() в том же процессе, чтение JSON вручную или повторное создание объекта в том же Python-процессе не подтверждают restart recovery.

## 2. Предварительные условия

Перед началом зафиксировать в deployment evidence:

- полный Git commit SHA и имя feature-ветки, из которой развёрнут код;
- ОС, файловую систему и тип persistent-диска для state_dir;
- версию Python и точные версии runtime dependencies;
- конфигурацию allowlist-корней archive_roots, graph_roots, blob_roots и расположение state_dir (без секретов);
- идентификаторы активной Family Graph revision и serving generation;
- способ и список application-owned bindings, которые приложение регистрирует после старта.

На обоих запусках использовать тот же commit SHA и те же корни. Восстановление каталогов не переносит сами внешние graph-файлы, RFS2/RFSRF archive, model/tokenizer artifacts, blob payloads или KV-cache objects: их байты должны оставаться доступными под теми же allowlisted roots и соответствовать закреплённым URI/hash.

Для production-like serving deployment нужен один writer-процесс на данный state_dir. Этот механизм не реализует межпроцессный CAS/fencing или distributed lease coordinator. Не запускать одновременно два экземпляра HELRuntime, записывающих в один state_dir.

Если восстанавливается schema-v1 checkpoint с serving generations, сохранить исходные RouteWeights: старый формат не закреплял их в manifest. Для schema-v2 route weights восстанавливаются из checkpoint manifest.

## 3. Снимок перед остановкой

Создать runtime штатным deployment-конфигом:

~~~python
from hel import HELRuntime

runtime = HELRuntime(
    archive_roots=APP_ARCHIVE_ROOTS,
    graph_roots=APP_GRAPH_ROOTS,
    blob_roots=APP_BLOB_ROOTS,
    state_dir=APP_STATE_DIR,
)
~~~

После создания runtime выполнить обычную startup-регистрацию приложения: trusted executors, custom data providers/writers, tokenizer backends, modality handlers, trainers/evaluators и local model backend. На restart эта регистрация обязательна — Python callbacks не сериализуются в checkpoint. Для local Transformers использовать штатный rebind существующего immutable model-executor node; не создавать новую graph revision ради восстановления callback.

Снять metadata-only baseline:

~~~python
baseline = runtime.runtime_status()

assert baseline["runtime"] == "open"
assert baseline["state_dir_configured"] is True

active_generation = baseline["active_serving_generation"]
if active_generation is not None:
    assert baseline["active_generation_dependencies"]["ready"] is True
~~~

Для active generation дополнительно сохранить в evidence поля families, agent_counts, active_serving_generation, active_generation_dependencies, required_data_providers, required_executors, required_tokenizers, tokenizers и modality_adapters. Если generation отсутствует, это должно быть явно согласовано как допустимый режим данного deployment, а не засчитано как serving-ready.

Создать отдельный checkpoint и зафиксировать возвращённые checkpoint_id и file_sha256:

~~~python
saved = runtime.save_persistent_state()
assert saved["persisted"] is True
assert saved["checkpoint_id"]
assert set(saved["file_sha256"]) == {
    "agents.json",
    "family_graphs.json",
    "memory.json",
    "context.json",
    "improvement.json",
    "serving_generations.json",
    "kv_cache.json",
}
~~~

Этот checkpoint не является финальным: close() ниже создаёт ещё один финальный snapshot после quiesce запросов.

## 4. Остановка первого процесса

Сначала остановить ingress на уровне приложения/load balancer, чтобы не принимать новые пользовательские задачи. Затем штатно закрыть runtime:

~~~python
closed = runtime.close()
assert closed["closed"] is True

final_checkpoint = closed["persisted_state"]
assert final_checkpoint["persisted"] is True
expected_checkpoint_id = final_checkpoint["checkpoint_id"]
expected_file_hashes = final_checkpoint["file_sha256"]
~~~

close() должен дождаться уже активных HEL requests, сделать финальный checkpoint и затем закрыть managed model backends и built-in providers. После этого завершить весь OS-процесс. Сохранить expected_checkpoint_id, expected_file_hashes, время закрытия и exit status процесса во внешнем deployment evidence.

Если close() сообщает ошибку persistence, не объявлять остановку успешной и не продолжать запуск новой serving generation поверх частично изменённого состояния. Runtime после checkpoint error работает fail-closed; сохранить state directory и диагностические сведения для восстановления из последнего committed checkpoint.

## 5. Восстановление во втором процессе

Запустить новый OS-процесс на том же deployment commit и с теми же roots. Создать новый HELRuntime; restore происходит в конструкторе до повторной регистрации Python callbacks:

~~~python
restored_runtime = HELRuntime(
    archive_roots=APP_ARCHIVE_ROOTS,
    graph_roots=APP_GRAPH_ROOTS,
    blob_roots=APP_BLOB_ROOTS,
    state_dir=APP_STATE_DIR,
)
~~~

Затем выполнить ту же startup-регистрацию реальных callbacks и exact artifact bindings, что и при первом старте. Только после этого снимать runtime_status():

~~~python
restored = restored_runtime.runtime_status()

assert restored["runtime"] == "open"
assert restored["checkpoint_id"] == expected_checkpoint_id
assert restored["families"] == baseline["families"]
assert restored["active_serving_generation"] == baseline["active_serving_generation"]
assert restored["agent_counts"] == baseline["agent_counts"]

if restored["active_serving_generation"] is not None:
    assert restored["active_generation_dependencies"]["ready"] is True
~~~

Дополнительно сверить, что для активной generation пусты списки missing_executors, missing_data_providers, missing_data_provider_writers, missing_tokenizers, invalid_tokenizers, missing_input_modalities, missing_output_modalities и missing_agents. Проверить exact tokenizer artifact SHA-256/vocabulary size и immutable model execution profile по процедуре application rebind. Не считать регистрацию callback успешной только по совпадению executor ID: active-generation readiness должна быть True.

Сохранить полный runtime_status() второго процесса в evidence. После фиксации результата штатно вызвать restored_runtime.close(); записать идентификатор нового финального checkpoint.

## 6. Условия PASS / FAIL

**PASS этапа 1** можно записать, только если одновременно выполнены все условия:

- первый процесс завершился штатно после успешного финального checkpoint;
- второй OS-процесс восстановил именно expected_checkpoint_id;
- опубликованные Family Graph revisions, active serving generation и agent counts совпали с baseline;
- внешние graph/model/tokenizer/blob artifacts доступны и проходят закреплённые проверки;
- после повторной регистрации callbacks active_generation_dependencies.ready == True (когда deployment использует active serving generation);
- второй процесс штатно закрылся и создал следующий committed checkpoint;
- отдельно пройден fallback drill на изолированной копии state_dir по следующему разделу;
- evidence содержит commit SHA, сведения о filesystem, checkpoint IDs, file SHA-256, before/after status и exit status обоих процессов.

**FAIL / BLOCKED:** checkpoint отсутствует или не совпадает; restore завершился fail-closed; изменилась pinned graph/generation/agent identity; отсутствует внешний artifact; tokenizer/model profile отличается; активная generation не ready; close() не подтвердил persistence. Не включать ingress до выяснения причины.

## 7. Контролируемый fallback drill на изолированной копии

Этот drill входит в полное подтверждение recovery-механизма, но выполняется только на отдельной disposable-копии persistent state. Не повреждать manifest, snapshot или blob/model artifacts исходного deployment.

1. После штатного двухпроцессного round-trip остановить оба процесса. Скопировать весь state_dir в отдельную директорию восстановления. Убедиться, что копия содержит current и previous manifest и обе ссылаемые checkpoint-директории.
2. Зафиксировать checkpoint_id из current manifest и из previous manifest. Они должны различаться; если previous manifest отсутствует, создать ещё один штатный checkpoint в disposable deployment и повторить копирование.
3. Только в disposable-копии изменить один байт current manifest или дописать к файлу лишний байт, не затрагивая previous manifest и snapshot-файлы. Сохранить hash повреждённого файла как evidence.
4. Запустить новый OS-процесс HELRuntime с теми же allowlisted archive/graph/blob roots, но с state_dir, указывающим только на disposable-копию.
5. Ожидается, что конструктор отвергнет current manifest, проверит previous manifest и каждый файл предыдущего snapshot, после чего runtime_status() вернёт checkpoint_id, равный заранее записанному previous checkpoint_id.
6. Повторно зарегистрировать application callbacks и сверить сохранённые graph/agent/serving identity. Не ожидать прежний active-generation readiness, если application-owned callbacks не удалось зарегистрировать в recovery процессе.
7. Штатно закрыть runtime в disposable-копии и сохранить его диагностику. Исходный production state_dir должен остаться побайтно неизменным.

**PASS fallback drill:** current manifest с неверным digest отвергнут; previous manifest и все семь catalog files проверены; HELRuntime стартовал на ожидаемом previous checkpoint; исходная копия state_dir не менялась. **FAIL:** startup использовал пустое/legacy состояние, не смог проверить backup snapshot либо не восстановил ожидаемый checkpoint_id.

Этот drill проверяет только fallback manifest/checkpoint. Он не подтверждает отказ самого диска, потерю одновременно current и previous manifests или восстановление внешних model/blob artifacts из резервной копии.

## 8. Что эта процедура не подтверждает

- Повреждение current manifest и автоматический fallback на previous manifest должны быть отдельно подтверждены контролируемым recovery drill на изолированной копии state directory. Не повреждать manifest, каталоги или blob/model artifacts на production-диске ради этой проверки. Такой destructive drill не входит в эту процедуру и требует отдельного согласования.
- Процесс-локальные serving/KV leases не переживают рестарт и не возобновляют старые запросы. Процедура подтверждает восстановление durable catalog state, а не продолжение незавершённых запросов.
- Этот этап не подтверждает multi-process/multi-host coordination, distributed fencing, аппаратный RSS/CUDA VRAM telemetry, качество модели или качество экспертов.
- Compute Layer operational acceptance — следующий отдельный этап, только после PASS этапа 1. Для него нужны отдельные реальные execution traces и измерения целевого deployment.

## 9. Форма записи результата

| Поле | Результат |
|---|---|
| Deployment commit SHA | |
| Host / OS / filesystem | |
| Python / dependency lock | |
| state_dir location (без секретов) | |
| First process exit status | |
| Final checkpoint ID before restart | |
| Seven catalog file SHA-256 verified | |
| Restored checkpoint ID | |
| Restored Family Graph revisions | |
| Restored active serving generation | |
| Restored agent counts | |
| Active generation dependencies ready | |
| Isolated previous-manifest fallback drill | PASS / FAIL / BLOCKED |
| Original state_dir unchanged during fallback drill | yes / no |
| Second process exit status | |
| Final result: PASS / FAIL / BLOCKED | |
| Operator / timestamp / evidence location | |

До заполнения этой формы по данным целевого хоста этап 1 остаётся **implementation complete / operational confirmation pending**. Наличие данного runbook не является доказательством выполнения процедуры.
