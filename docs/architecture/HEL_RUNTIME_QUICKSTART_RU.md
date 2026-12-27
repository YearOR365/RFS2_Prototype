# HEL Runtime — сквозная интеграция RFS2 и когнитивного слоя

Этот quickstart описывает сборку одного процесса HEL через `hel.HELRuntime`. Он соединяет RFS2 providers, Family Graph executor, модельный backend, агентный каталог, MoE, память, token-aware context, KV-cache и serving generations. Конкретный нейронный backend, его веса и модальные энкодеры подключаются приложением.

## 1. Создание runtime

~~~python
from hel import HELRuntime

runtime = HELRuntime(
    archive_roots=["D:/HEL/models", "D:/HEL/checkpoints"],
    graph_roots=["D:/HEL/graphs"],
    blob_roots=["D:/HEL/data", "D:/HEL/artifacts", "D:/HEL/kv"],
    state_dir="D:/HEL/state",
)
~~~

`archive_roots` и `graph_roots` обязательны. Archive/blob providers не читают произвольные локальные пути из графа: путь должен находиться внутри настроенного allowlist-каталога. `blob_roots` включает provider `blob` для token/context/artifact/KV/state объектов. `state_dir` использует manifest-committed checkpoints schema v2: семь каталогов сохраняются в отдельный snapshot directory, затем одним атомарным обновлением `runtime_state.json` публикуется новый checkpoint. Manifest также закрепляет route-scoring weights. При старте HEL проверяет хеш manifest и каждого файла и загружает только целиком committed snapshot; если основной manifest или его snapshot повреждён, runtime пробует `runtime_state.previous.json` и соответствующий предыдущий snapshot. Если ни основной, ни резервный checkpoint не проходит полную проверку, startup завершается fail-closed и не использует частичное состояние. Schema-v1 checkpoints мигрируются; поскольку они не содержали route weights, при наличии активных serving generations для такого checkpoint нужно передать исходную `RouteWeights`, иначе route-policy integrity validation не позволит запустить runtime. Legacy-файлы старого формата без manifest поддерживаются для миграции. Сами бинарные KV-cache payloads остаются внешними blob-объектами по data_ref. Snapshot symlinks и manifest file symlinks запрещены. Перед переключением нового pointer прежний `runtime_state.json` атомарно копируется в `runtime_state.previous.json`; при повреждении основного manifest startup проверяет и использует предыдущий manifest. Его snapshot сохраняется как recovery fallback; более старые checkpoints удаляются только при подтверждённой directory-entry durability основного и резервного manifest. Если файловая система не поддерживает directory fsync/write-through rename, garbage collection откладывается и старые snapshots остаются на диске.

## 2. Регистрация tokenizer и привязка модели
Перед первым bind_model зарегистрируйте все image/audio/video/document handlers, которые будут нужны моделям. После успешного bind modality adapter registry замораживается: нельзя незаметно заменить обработчик под уже закреплённым model contract. Идентификаторы адаптеров должны включать версию, например vision-preprocessor-v1.

Для KV-cache adapter-set hash берётся из того же набора обработчиков:

~~~python
adapter_set_sha256 = runtime.modality_adapter_set_sha256(
    input_modalities=('text',),
    output_modalities=('text',),
)
~~~

Укажите его в KVCacheCompatibility.adapter_set_sha256. ModelContract затем включает manifest адаптеров и KV compatibility fingerprint в собственный contract SHA-256.


Реализация tokenizer регистрируется под неизменяемой парой `tokenizer_id@version`:

~~~python
class HelTokenizer:
    vocab_size = 16000

    def encode(self, text: str):
        # Return exact token IDs from this tokenizer version.
        ...

    def decode(self, token_ids):
        # Return decoded text.
        ...

runtime.register_tokenizer(
    "hel-bpe",
    "v1",
    HelTokenizer(),
    vocab_size=16000,
    artifact_sha256="<sha256-of-exact-tokenizer-vocabulary-and-merges>",
)
~~~

Модельный контракт закрепляет architecture, tokenizer, modality, context window и точные tensor bindings. Для модели с KV-cache сначала создайте точный compatibility contract. Все SHA-256 должны относиться к реальным артефактам/конфигурациям, а tokenizer fields должны совпадать с уже зарегистрированным tokenizer:

~~~python
from hel import KVCacheCompatibility, ModelContract, TensorBinding

kv_cache_compatibility = KVCacheCompatibility(
    model_id="hel-base",
    model_version="v1",
    architecture="custom-transformer",
    tokenizer_id="hel-bpe",
    tokenizer_version="v1",
    tokenizer_artifact_sha256="<sha256-of-exact-tokenizer-vocabulary-and-merges>",
    tokenizer_vocab_size=16000,
    layer_count=32,
    num_kv_heads=8,
    head_dim=128,
    dtype="F16",
    rope_scheme="rope",
    rope_config_sha256="<sha256-of-exact-rope-configuration>",
    attention_layout="grouped-query",
    adapter_set_sha256=adapter_set_sha256,
)

contract = ModelContract(
    model_id="hel-base",
    model_version="v1",
    architecture="custom-transformer",
    tokenizer_id="hel-bpe",
    tokenizer_version="v1",
    tokenizer_artifact_sha256="<sha256-of-exact-tokenizer-vocabulary-and-merges>",
    tokenizer_vocab_size=16000,
    input_modalities=frozenset({"text"}),
    output_modalities=frozenset({"text"}),
    max_context_tokens=8192,
    compute_dtype="F16",
    tensor_bindings=(
        TensorBinding(
            parameter_name="model.embed_tokens.weight",
            data_node_id="weights.embed",
            dtype="F16",
            shape=(16000, 2048),
        ),
        # Bind every other required model parameter explicitly.
    ),
    kv_cache_compatibility=kv_cache_compatibility,
)
~~~

Этот объект закрепляет модель/tokenizer, KV head layout, dtype, attention layout, RoPE config hash и adapter-set hash. Backend обязан использовать тот же layout/configuration при создании и чтении cache snapshots.

`runtime.bind_model(graph, contract, backend, executor_id=...)` создаёт узел `model_executor`, проверяет dtype/shape всех bindings, добавляет `READS` edges и регистрирует доверенный backend callback.

Backend implements `execute(contract, inputs, tensors, dependencies, context)`. Он получает lazy RFS2 tensor views. Через `context.services` доступны `kv_cache_catalog`, `tokenizer_registry`, `modality_adapter_registry`, `agent_catalog`, `memory_catalog` и `context_catalog`. Backend отвечает за реальные prefill/decode, tokenizer, attention, rotary positions, normalization и CPU/CUDA kernels.

Регистрация выше выполняется один раз для неизменяемой пары `tokenizer_id@version`; повторная регистрация под тем же ID/version отклоняется. Укажите один и тот же digest и vocabulary size в TokenizerRegistry, ModelContract и KVCacheCompatibility.

## 3. Базовый Family Graph и первая опубликованная версия агента

Сначала создаётся базовая ревизия r0: она содержит data refs, model executor и router, но ещё не содержит экспертного target.

~~~python
from rfs2.family_graph import FamilyGraph

graph_base = FamilyGraph(
    family_id="hel-core",
    revision="r0",
    metadata={"system": "HEL"},
)

graph_base.add_data_ref(
    "weights.embed",
    provider="rfsrf",
    uri="models/hel/weights.rfsrf",
    key="model.embed_tokens.weight",
    version="base",
    data_kind="tensor",
    dtype="F16",
    shape=[16000, 2048],
)

runtime.bind_model(
    graph_base,
    contract,
    model_backend,
    executor_id="hel.model.v1",
    node_id="model.executor.v1",
)

graph_base.add_router_node(
    "router.cognition",
    top_k=1,
    policy_id="deterministic-capability-v1",
    routing={
        "required_capabilities": ["reasoning"],
        "max_latency_ms": 500,
        "max_memory_bytes": 2147483648,
        "min_quality": 0.75,
    },
)
~~~


### Альтернатива: подключение готового локального Transformers checkpoint

Этот путь использует готовые локальные веса в формате safetensors вместо ручного набора TensorBinding для каждого параметра. Он не загружает модель из сети и не исполняет удалённый Python custom code. Нужны зависимости приложения: PyTorch, Transformers, Accelerate и Safetensors. Manifest-файл строится по явному списку файлов: включите config.json, все safetensors shards (и index json для multi-shard модели), а также все файлы токенизатора, которые использует AutoTokenizer.

Пример ниже заменяет вызов runtime.bind_model(...) выше. Выполните его после создания graph_base и до регистрации r0. В этом варианте также удалите/не создавайте предшествующий `graph_base.add_data_ref("weights.embed", ...)`: веса берутся из явно проверенного локального HF каталога, а не из RFS2 tensor refs.

~~~python
from hel import (
    LocalTransformersManifest,
    ModelContract,
    write_local_transformers_manifest,
)

model_directory = "D:/HEL/models/hel-base"

write_local_transformers_manifest(
    model_directory,
    model_id="hel-base",
    model_version="v1",
    architecture="LlamaForCausalLM",  # Must match config.json architectures.
    max_context_tokens=8192,
    tokenizer_id="hel-tokenizer",
    tokenizer_version="v1",
    tokenizer_vocab_size=32000,
    model_files=[
        "config.json",
        "model.safetensors",
    ],
    tokenizer_files=[
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ],
)
manifest = LocalTransformersManifest.load(
    model_directory,
    allowed_roots=["D:/HEL/models"],
    max_model_bytes=200 * 1024**3,
)

local_contract = ModelContract(
    model_id=manifest.model_id,
    model_version=manifest.model_version,
    architecture=manifest.architecture,
    tokenizer_id=manifest.tokenizer_id,
    tokenizer_version=manifest.tokenizer_version,
    tokenizer_artifact_sha256=manifest.tokenizer_artifact_sha256,
    tokenizer_vocab_size=manifest.tokenizer_vocab_size,
    input_modalities=frozenset({"text"}),
    output_modalities=frozenset({"text"}),
    max_context_tokens=manifest.max_context_tokens,
    compute_dtype="F32",
    tensor_bindings=(),
    metadata={"artifact_manifest_sha256": manifest.manifest_sha256},
)

runtime.bind_local_transformers_model(
    graph_base,
    local_contract,
    manifest,
    executor_id="hel.transformers.local.v1",
    node_id="model.executor.v1",
    device="cpu",
    max_new_tokens_limit=1024,
    resources={
        "estimated_memory_bytes": 2 * 1024**3,
        "resident_memory_bytes": 16 * 1024**3,
    },
)
~~~

Укажите точные имена файлов вашей модели; для sharded checkpoint перечислите index и каждый shard. Значение architecture должно присутствовать в config.json["architectures"]. SHA-256 manifest закрепляет точные байты, но сам по себе не подтверждает издателя модели: получайте checkpoint из доверенного источника и проверяйте его происхождение отдельно. При GPU используйте подходящий CUDA device и dtype, поддерживаемый моделью и hardware. `resident_memory_bytes` — declared estimate памяти загруженных model/expert weights, резервируемый один раз на executor в рамках request; `estimated_memory_bytes` — per-call working set. Оба значения — оценки для scheduler, не автоматическое измерение RAM/VRAM. Фактические веса, tokenizer files и зависимости поставляет deployment; в репозитории этих модельных артефактов нет. Graph node дополнительно pins `local_execution_profile`: backend version, device, max_prompt_chars, max_new_tokens_limit, generation_defaults и SHA custom prompt builder. При рестарте передайте те же значения в `register_local_transformers_model()`; смена execution profile требует новой model/FamilyGraph revision. Custom `prompt_builder` указывается вместе с `prompt_builder_sha256` — SHA кода из доверенной сборки deployment, не просто вычисление в runtime. Если модельные веса должны храниться как RFS2 tensor refs, используйте обычный TensorBinding/provider путь вместо этого прямого локального Transformers loader.

Зарегистрируйте trainer/evaluator и создайте первую версию reasoning-агента из отдельных training и held-out sources:

~~~python
from rfs2.learning_pipeline import SkillTrainingSpec

runtime.register_trainer("reasoning-trainer-v1", trusted_trainer)
runtime.register_evaluator("reasoning-evaluator-v1", trusted_evaluator)

runtime.create_agent_candidate(
    SkillTrainingSpec(
        skill_id="reasoning",
        version="1",
        goal="Provide the initial reasoning expert",
        capabilities=("reasoning", "planning"),
        trainer_id="reasoning-trainer-v1",
        evaluator_id="reasoning-evaluator-v1",
        executor_id="hel.reasoning.v1",
        min_quality_score=0.8,
    ),
    sources=training_sources_v1,
    evaluation_sources=held_out_sources_v1,
)
runtime.register_executor("hel.reasoning.v1", reasoning_handler)
runtime.publish_agent_candidate("reasoning", "1")
~~~


### Streaming compute executor для больших матриц

Для row-block операций над lazy RFS2/RFSRF/Family XOR views зарегистрируйте готовый CPU reference executor. Matrix tensor связывается с operation node через READS, а имя data node закрепляется в config. Task payload содержит vector. Этот пример добавляется до регистрации r0, чтобы опубликованная FamilyGraph revision оставалась неизменяемой:

~~~python
runtime.register_streaming_linear_executor(
    "rfs2.linear.cpu.v1",
    max_block_bytes=4 * 1024 * 1024,
    max_output_bytes=256 * 1024 * 1024,
)

graph_base.add_data_ref(
    "weights.projection",
    provider="rfs2",
    uri="models/hel/projection.rfs2",
    key="model.projection.weight",
    version="archive",
    data_kind="tensor",
    dtype="F32",
    shape=[8192, 4096],
)
graph_base.add_compute_node(
    "operation.projection",
    node_type="operation",
    executor_id="rfs2.linear.cpu.v1",
    config={"matrix_data_node_id": "weights.projection"},
    resources={
        "estimated_memory_bytes": 64 * 1024 * 1024,
        "stream_block_bytes": 4 * 1024 * 1024,
        "max_output_bytes": 32 * 1024 * 1024,
    },
)
graph_base.add_edge("READS", "operation.projection", "weights.projection")
~~~

CPU path использует NumPy reference kernel для W @ x и резервирует declared vector, matrix row-block, intermediate и output buffers. Для BF16/quantized/fused CUDA kernels передайте доверенный accelerator callback в register_streaming_linear_executor; device-resident vector и outputs не преобразуются неявно в NumPy. Callback обязан сам учитывать CUDA allocations, lifetime и synchronization своего kernel stack. Request budget считает открытие data refs и каждый физический lazy block, а также router candidates и writes. estimated_memory_bytes — оценка scheduler; аппаратная RAM/VRAM автоматически не измеряется.

Перед созданием дочерней ревизии зарегистрируйте и опубликуйте r0 в FamilyGraphCatalog. После этого опубликованный агент связывается с router-ом в новой ревизии:

~~~python
graph_base_record = runtime.register_graph_revision(
    graph_base,
    "hel-core-r0.json",
    provenance={"purpose": "base-model-and-router-contract"},
)
runtime.validate_graph_revision(
    "hel-core", "r0",
    evidence_id="graph-r0-validation",
    evaluator="hel-graph-evaluator-v1",
    gates={
        "graph_schema": True,
        "data_refs": True,
        "compute_dag": True,
        "agent_versions": True,
        "resource_budget": True,
        "security": True,
    },
)
runtime.publish_graph_revision("hel-core", "r0")

graph = runtime.extend_graph_with_published_agent(
    graph_base,
    "reasoning",
    "1",
    new_revision="r1",
    node_id="expert.reasoning.v1",
    router_node_ids=("router.cognition",),
)
graph.add_edge("DEPENDS_ON", "expert.reasoning.v1", "model.executor.v1")
graph.validate()

graph_r1_record = runtime.register_graph_revision(
    graph,
    "hel-core-r1.json",
    provenance={"purpose": "initial-reasoning-expert"},
)
runtime.validate_graph_revision(
    "hel-core", "r1",
    evidence_id="graph-r1-validation",
    evaluator="hel-graph-evaluator-v1",
    gates={
        "graph_schema": True,
        "data_refs": True,
        "compute_dag": True,
        "agent_versions": True,
        "resource_budget": True,
        "security": True,
    },
)
runtime.publish_graph_revision("hel-core", "r1")
~~~

Граф содержит две разные семантики: data refs и lineage остаются data graph; операции, dependencies, experts и routing остаются compute graph. Связи данных и вычислений типизированы, а обе части используют общий family_id/revision/provenance.

## 4. Рост агента и следующая graph revision

Новая версия агента не редактирует опубликованный артефакт. Она создаётся как новый immutable key agent_id@version, оценивается на независимом наборе, а затем публикуется отдельной командой.

~~~python
runtime.create_agent_candidate(
    SkillTrainingSpec(
        skill_id="reasoning",
        version="2",
        goal="Improve multi-step reasoning",
        capabilities=("reasoning", "planning"),
        trainer_id="reasoning-trainer-v1",
        evaluator_id="reasoning-evaluator-v1",
        executor_id="hel.reasoning.v2",
        min_quality_score=0.85,
    ),
    sources=training_sources_v2,
    evaluation_sources=held_out_sources_v2,
)

# Register the immutable executor before explicit publication.
runtime.register_executor("hel.reasoning.v2", reasoning_handler_v2)
runtime.publish_agent_candidate("reasoning", "2")

graph_v2 = runtime.extend_graph_with_published_agent(
    graph,
    "reasoning",
    "2",
    new_revision="r2",
    node_id="expert.reasoning.v2",
    router_node_ids=("router.cognition",),
)
graph_v2.add_edge("DEPENDS_ON", "expert.reasoning.v2", "model.executor.v1")
graph_v2.validate()

graph_r2_record = runtime.register_graph_revision(
    graph_v2,
    "hel-core-r2.json",
    provenance={"purpose": "reasoning-expert-v2"},
)
runtime.validate_graph_revision(
    "hel-core", "r2",
    evidence_id="graph-r2-validation",
    evaluator="hel-graph-evaluator-v1",
    gates={
        "graph_schema": True,
        "data_refs": True,
        "compute_dag": True,
        "agent_versions": True,
        "resource_budget": True,
        "security": True,
    },
)
runtime.publish_graph_revision("hel-core", "r2")

~~~

create_candidate не публикует агента. Для публикации нужны все шесть gates: provenance, schema, held-out quality, regression, safety и resource budget. Для graph revision применяется отдельный набор gates: graph schema, data refs, compute DAG, agent versions, resource budget и security. Предыдущие agent versions и Family Graph revisions остаются доступными для pinned serving generations и rollback.

## 5. Failure → skill proposal → новый эксперт

Если задача отклонена critic-ом и у неё заданы required capabilities, HELController сохраняет компактный FailureSignal: owner scope, objective summary, capability labels, pinned agent versions, critic feedback, quality score и source references. Payload запроса в improvement ledger не копируется.

После накопления повторных сигналов можно сформировать proposal:

~~~python
proposal = runtime.propose_skill_gap(
    "reasoning",
    owner_scope="workspace",
    min_support=3,
)

if proposal is not None:
    candidate = runtime.create_agent_candidate_from_proposal(
        proposal,
        version="1",
        trainer_id="reasoning-specialist-trainer-v1",
        evaluator_id="reasoning-specialist-evaluator-v1",
        executor_id="hel.reasoning.specialist.v1",
        training_sources=specialist_training_sources,
        evaluation_sources=specialist_held_out_sources,
        min_quality_score=0.85,
    )
    # Publish only as a separate explicit action after validation.
    if candidate.status == "validated":
        runtime.register_executor(
            candidate.executor_id,
            specialist_reasoning_handler,
        )
        runtime.publish_agent_candidate(candidate.agent_id, candidate.version)

        graph_v3 = runtime.extend_graph_with_published_agent(
            graph_v2,
            candidate.agent_id,
            candidate.version,
            new_revision="r3",
            node_id=f"expert.{candidate.agent_id}.v{candidate.version}",
            router_node_ids=("router.cognition",),
        )
        graph_v3.add_edge(
            "DEPENDS_ON",
            f"expert.{candidate.agent_id}.v{candidate.version}",
            "model.executor.v1",
        )
        graph_v3_record = runtime.register_graph_revision(
            graph_v3,
            "hel-core-r3.json",
            provenance={
                "purpose": "failure-driven-specialist",
                "improvement_proposal_id": proposal.proposal_id,
            },
        )
        runtime.validate_graph_revision(
            "hel-core", "r3",
            evidence_id="graph-r3-validation",
            evaluator="hel-graph-evaluator-v1",
            gates={
                "graph_schema": True,
                "data_refs": True,
                "compute_dag": True,
                "agent_versions": True,
                "resource_budget": True,
                "security": True,
            },
        )
        runtime.publish_graph_revision("hel-core", "r3")

        generation_id = f"hel-gen-skill-{proposal.proposal_id[:8]}"
        runtime.register_serving_candidate(
            generation_id=generation_id,
            family_id="hel-core",
            graph_revision="r3",
            graph_sha256=graph_r3_record.sha256,
            graph_uri=graph_r3_record.uri,
            model_id="hel-base",
            model_version="v1",
            model_contract_sha256=graph_v3.nodes["model.executor.v1"].spec["config"]["contract_sha256"],
            agent_versions={
                "reasoning": "2",
                candidate.agent_id: candidate.version,
            },
            route_policy_id="deterministic-capability-v1",
            route_policy_sha256=runtime.route_policy_sha256(
                graph_v3, "deterministic-capability-v1"
            ),
            input_modalities=("text",),
            output_modalities=("text",),
            provenance={
                "entrypoints": {
                    "reasoning": "router.cognition",
                    "critic": None,
                },
                "improvement_proposal_id": proposal.proposal_id,
            },
        )
        runtime.validate_serving_generation(
            generation_id,
            evidence_id=f"validation-{generation_id}",
            evaluator="hel-release-evaluator-v1",
            gates={
                "graph_schema": True,
                "model_contract": True,
                "agent_versions": True,
                "held_out_quality": True,
                "regression": True,
                "safety": True,
                "resource_budget": True,
            },
        )
        runtime.activate_serving_generation(generation_id)

        # A previous active generation can be restored while retaining
        # the already-pinned in-flight requests.
        # runtime.rollback_serving_generation("hel-gen-2")
~~~

Новый skill получает ID вида `skill.<capability-hash>`; pinned agent versions и supporting failure-signal IDs входят в training provenance. FailureSignal сам по себе не запускает trainer, не меняет weights, не обновляет router и не публикует агента. Training/evaluation sources по-прежнему должны быть независимо подготовлены, лицензированы и разделены по SHA-256.

## 6. Token-aware context

Сегменты регистрируются в `runtime.context_catalog`. Каждый сегмент содержит `source_id`, token offsets/count, tokenizer ID/version, SHA-256 исходных данных, data reference и provenance.

~~~python
runtime.add_context_segment(
    "doc-001-part-03",
    owner_scope="workspace",
    source_id="document:architecture-notes",
    segment_kind="document",
    data_ref={
        "provider": "blob",
        "uri": "context/architecture-part-03.tokens",
        "key": "document:architecture-notes:part-03",
        "version": "v1",
        "data_kind": "token",
        "sha256": "<sha256-of-token-payload>",
    },
    tokenizer_id="hel-bpe",
    tokenizer_version="v1",
    token_start=4096,
    token_count=768,
    content_sha256="<sha256-of-original-text>",
    summary="Part 3: graph and runtime architecture",
    tags=("architecture", "rfs2"),
    priority=0.9,
    provenance={"source": "local-document", "revision": "v1"},
)
~~~

Задача задаёт `context_budget_tokens`, обязательные `required_context_segment_ids` и фильтры тегов. HELController выбирает только сегменты с tokenizer ID/version текущего model executor, затем передаёт backend-у manifest pack и lazy data views. Compaction создаёт новый summary segment с `derived_from`; исходные сегменты не удаляются.

## 7. Serving generation

Serving использует immutable revision, уже зарегистрированную и опубликованную в FamilyGraphCatalog. Новое generation validation/activation выполняйте через `runtime.validate_serving_generation()` и `runtime.activate_serving_generation()` — эти методы проверяют согласованность graph head, model contract, route policy и активных agent versions. Для отката используйте `runtime.rollback_serving_generation()`, который заранее проверяет graph/agent gates и выполняет согласованный rollback. Каталог сохраняет файл внутри настроенного graph_roots и возвращает точные URI и SHA-256:

~~~python
graph_uri = graph_r2_record.uri
graph_sha256 = graph_r2_record.sha256
~~~

Generation закрепляет точный graph URI/hash, Family ID/revision, model ID/version/contract hash, route policy, agent-version map и modality contract. В provenance поколения указываются entrypoints:

~~~python
generation = runtime.register_serving_candidate(
    generation_id="hel-gen-2",
    family_id=graph_v2.family_id,
    graph_revision=graph_v2.revision,
    graph_sha256=graph_sha256,
    graph_uri=graph_uri,
    model_id="hel-base",
    model_version="v1",
    model_contract_sha256=graph_v2.nodes["model.executor.v1"].spec["config"]["contract_sha256"],
    agent_versions={"reasoning": "2"},
    route_policy_id="deterministic-capability-v1",
    route_policy_sha256=runtime.route_policy_sha256(
        graph_v2, "deterministic-capability-v1"
    ),
    input_modalities=("text",),
    output_modalities=("text",),
    provenance={
        "entrypoints": {
            "reasoning": "router.cognition",
            "critic": None,
        }
    },
)

runtime.validate_serving_generation(
    "hel-gen-2",
    evidence_id="validation-hel-gen-2",
    evaluator="hel-release-evaluator-v1",
    gates={
        "graph_schema": True,
        "model_contract": True,
        "agent_versions": True,
        "held_out_quality": True,
        "regression": True,
        "safety": True,
        "resource_budget": True,
    },
)
runtime.activate_serving_generation("hel-gen-2")
~~~

До запуска запроса HELService проверяет graph SHA-256, Family ID/revision и published/retained статус FamilyGraphCatalog, model contract, route policy, pinned experts, artifact hashes, executor IDs и modality contract. Запрос закрепляет одну generation lease; после switch уже идущий запрос завершится на своей версии, новые запросы получат новую.

## 8. Запрос и сохранение состояния

~~~python
from hel import HELTask
from rfs2.compute_runtime import ExecutionBudget

response = runtime.handle(
    HELTask(
        task_id="req-001",
        objective="Summarize the supplied text",
        modality="text",
        payload="...",
        owner_scope="workspace",
        required_capabilities=("reasoning", "planning"),
        max_reasoning_steps=3,
        context_budget_tokens=4096,
        context_tags_any=("architecture",),
    ),
    # The default request memory budget is 8 GiB; raise it for the declared
    # 16 GiB resident model plus per-call working set in this deployment.
    execution_budget=ExecutionBudget(
        max_estimated_memory_bytes=24 * 1024**3,
        max_parallelism=4,  # bounded independent graph branches per request
    ),
)

# Persist all durable runtime catalogs; leases remain process-local.
runtime.save_persistent_state()
~~~

`max_parallelism` bounds concurrent independent control branches and selected MoE experts within one graph request. The default is 4; set it to 1 to force sequential execution. Before forking, the scheduler compares reachable `READS/WRITES/PRODUCES` references across sibling branches: declared write↔write and write↔read conflicts on the same `provider + uri + key + version` resource force stable sequential execution, while read↔read remains parallel. Shared upstream graph nodes are executed once per request. Resource aliases and side effects not declared in graph edges remain the provider/application's responsibility. Sequential hazard fallback preserves the scheduler's stable child order but does not infer producer-before-consumer semantics. Control-edge direction is consumer/source → dependency/target: add `graph.add_edge("DEPENDS_ON", reader_node_id, writer_node_id)` when the read must observe the write; the writer is the dependency that must execute first.

Registered executor and custom provider callbacks are serialized by default (`max_concurrency=1`). Raise `max_concurrency` when calling `runtime.register_executor(...)` or `runtime.register_data_provider(...)` only if that specific callback is safe for concurrent calls. A running Python callback cannot be forcibly interrupted: handlers should periodically call `ExecutionContext.check_deadline()` so cancellation and request deadlines are observed; the runtime waits for worker branches to unwind before returning.

Рабочую память нужно привязать явным `working_memory_ref` и TTL. Долгосрочную память можно пополнять только явными data references через `remember_output_ref`; чаты и ответы не записываются автоматически в веса.


После рестарта Python callbacks не загружаются из JSON. До первого `handle()` повторно зарегистрируйте app-owned executors и custom data providers. Для local Transformers rebind также передайте исходные device, max_prompt_chars, generation_defaults, max_new_tokens_limit и prompt_builder fingerprint: они входят в immutable execution profile graph node. Для локальной HF модели используйте сохранённую graph revision и метод `register_local_transformers_model()` — он проверяет contract fingerprint/hash/context/modalities и привязывает executor к существующему immutable `model_executor` node без изменения graph revision:

~~~python
restored_graph = runtime.load_graph_revision("hel-core", "r0")
runtime.register_executor("hel.reasoning.v1", reasoning_handler)
runtime.register_local_transformers_model(
    restored_graph,
    local_contract,
    manifest,
    executor_id="hel.transformers.local.v1",
    node_id="model.executor.v1",
    device="cpu",
    max_new_tokens_limit=1024,
)
# Re-register custom providers and any modality handlers listed as missing before dispatch.
status = runtime.runtime_status()
print(status["missing_data_providers"])
print(status["missing_executors"])
print(status["missing_input_modalities"], status["missing_output_modalities"])
print(status["missing_tokenizers"])
print(status["invalid_tokenizers"])
print(status["active_generation_dependencies"])
~~~

Проверка доступности data providers, executors, tokenizer ID/version + exact artifact SHA/vocab, и model modality adapters выполняется при graph validation/activation и перед каждым dispatch, потому что пользовательские callbacks регистрируются после создания HELRuntime. `runtime_status()` показывает missing/invalid dependencies для всех published/retained graphs, а `active_generation_dependencies.ready` — readiness именно текущей serving generation, включая pinned agents и write-provider capabilities.

Для операций с KV-cache используйте фасады HELRuntime: `create_kv_cache_snapshot`, `acquire_kv_cache_lease`, `renew_kv_cache_lease`, `advance_kv_cache_snapshot`, `release_kv_cache_lease` и `purge_expired_kv_cache`. Создание/advance/expiry purge включаются в единый checkpoint; live leases остаются процесс-локальными. Для memory/context доступны `search_memory`, `delete_memory_record`, `purge_expired_working_memory`, `pack_context` и `compact_context`. `runtime.runtime_status()` возвращает metadata-only inventory runtime, каталогов, executor/provider IDs и активной serving generation.


KV-cache reuse — отдельный контракт: `KVCacheCompatibility`, prefix SHA-256, sequence position, owner scope и lease должны совпасть. KV-cache snapshots — самостоятельные versioned data resources; catalog доступен backend-у через request-scoped services.

## 9. Жизненный цикл и границы текущего слоя

~~~python
runtime.close()
~~~

`HELRuntime` создаёт полный checkpoint после каждого изменения через публичные runtime-методы и после завершения запроса (включая failure-ledger/KV-cache mutations внутри backend). `save_persistent_state()` создаёт checkpoint вручную. `close()` прекращает принимать новые запросы, дожидается завершения уже запущенных HELService requests, создаёт финальный checkpoint и затем закрывает archive readers/blob providers. Рабочую память по умолчанию не сериализует; передайте include_working_memory=True только когда это осознанно нужно. При старте восстанавливаются каталоги и active serving generation. KV-cache payloads остаются внешними объектами, доступными через blob data_ref. Serving/KV request leases процесс-локальны, не сохраняются и не восстанавливаются после перезапуска: старые запросы не продолжаются автоматически. При ошибке создания checkpoint runtime переходит в fail-closed состояние; в работе остаётся последний committed checkpoint, и runtime нужно перезапустить. Не вызывайте методы внутренних каталогов в обход `HELRuntime`; для внешних KV-cache maintenance operations после изменений вызывайте `runtime.save_persistent_state()`. Для multi-process/multi-host deployments по-прежнему требуются внешний durable coordinator, CAS/fencing epochs, cross-host lease renewal, crash recovery и persistent object store.

Checkpoint сохраняет метаданные и references, но не сериализует Python callbacks: после каждого старта приложение должно заново зарегистрировать model/agent executors, tokenizer backends, modality handlers, trainers и evaluators, а также передать прежние allowlisted archive/graph/blob roots. Runtime проверяет существование executor/provider bindings перед активацией и при dispatch.

Для этого примера deployment environment должен содержать PyTorch, Transformers, Accelerate и Safetensors совместимых версий; optional integration не устанавливает эти зависимости автоматически.

Этот runtime не поставляет фактические веса модели, tokenizer vocabulary, CUDA kernels, multimodal encoders/decoders, learned MoE gate или готовый trainer. Он задаёт единые контракты хранения, маршрутизации, безопасного исполнения, памяти, кандидатов агентов и serving. Модельный backend, тренировка и evaluation jobs остаются подключаемыми trusted integrations.

Тесты в этом implementation pass не создавались и не запускались.
