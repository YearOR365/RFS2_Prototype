# HEL-LM-Zero — подключение к RFS2 LearningPipeline

## Что добавлено

В hel/learning_hel_lm_zero.py добавлены два доверенных callback:
- trainer возобновляет HEL-LM-Zero от явно указанного parent checkpoint, проверяет SHA-256 исходных RU/EN/ZH train streams и tokenizer, запускает существующий trainer в отдельном candidate-каталоге и возвращает TrainingArtifact;
- evaluator считает next-token loss на трёх независимых held-out token streams, сравнивает candidate с тем же parent checkpoint на тех же позициях и формирует все шесть обязательных gates LearningPipeline.

Регистрация выполняется явно через HELRuntime.register_trainer и register_evaluator. Существующий LearningPipeline управляет созданием candidate и записью validation evidence. Публикация остаётся отдельной ручной операцией publish_candidate.

## Почему нельзя считать текущую validation выборку независимым held-out набором

Исходный HEL-LM-Zero пакет содержит train и validation, но не третий test split. Validation loss использовался trainer для отслеживания качества и выбора best checkpoint; повторное использование этой же выборки в качестве независимого held-out gate было бы некорректным.

Нужно подготовить отдельные test_ru.bin, test_en.bin и test_zh.bin из независимых текстовых источников/отложенных shard-ов, которые не использовались при обучении и настройке. Они должны быть кодированы тем же tokenizer.json, а исходные документы и лицензии — иметь отдельный manifest и provenance. Callback не создаёт фиктивный test из train/validation и не пропускает проверку при отсутствии данных.

## Подготовка независимого held-out набора

В репозитории есть отдельный builder; он не изменяет исходные data/raw и data/processed. Выбери внешнюю папку для отложенных файлов:

    python experiments\HEL_LM_ZERO_01_BUILD_HELDOUT.py download --training-raw-dir "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\data\raw" --out-dir "D:\HEL_HELDOUT\raw" --max-docs 2000

Команда использует Wikimedia snapshot 20231101 RU/EN/ZH, исключает все article IDs и normalized content hashes исходных manifest-ов и пишет по одному JSONL source manifest на язык. Затем закодируй статьи тем же tokenizer:

    python experiments\HEL_LM_ZERO_01_BUILD_HELDOUT.py prepare --raw-dir "D:\HEL_HELDOUT\raw" --tokenizer "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\data\processed\tokenizer.json" --out-dir "D:\HEL_HELDOUT\processed"

Проверь baseline на новом наборе до обучения candidate:

    python experiments\HEL_LM_ZERO_01_EVALUATE.py --checkpoint "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\checkpoints\latest.pt" --heldout-dir "D:\HEL_HELDOUT\processed" --tokenizer-sha256 "<SHA256 tokenizer.json>" --output "D:\HEL_HELDOUT\baseline_eval.json"

Параметр --tokenizer-sha256 обязателен для исходного legacy checkpoint, у которого tokenizer hash ещё не встроен. Сохрани baseline_eval.json; по его loss для RU/EN/ZH выбираются заранее утверждённые абсолютные thresholds max_held_out_mean_loss и max_held_out_language_loss. Не задавай эти значения по предположению.

Callback повторно читает оба набора source manifests, проверяет их SHA-256, уникальность article_id/content_sha256 внутри каждого manifest и сравнивает каждую статью между train и held-out. Любое пересечение блокирует evaluation. Исходный training manifest включает консервативно весь raw corpus источника; поэтому builder исключает все исходные 5000 статей на язык, а не только те, что попали в train token stream.

## Регистрация callback

Пример после создания HELRuntime:

    from pathlib import Path
    from hel.learning_hel_lm_zero import register_hel_lm_zero_learning_callbacks

    artifact_root = Path(r"<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter")
    held_out_root = Path(r"<INDEPENDENT_HELD_OUT_DATA>")

    trainer_id, evaluator_id = register_hel_lm_zero_learning_callbacks(
        runtime,
        allowlisted_roots=(artifact_root, held_out_root),
        safety_evaluator=trusted_hel_lm_zero_safety_evaluator,
    )

repo root автоматически добавляется к allowlist для доступа к исходному trainer и конфигурации. Все dataset, tokenizer, checkpoint, held-out и output paths должны находиться внутри явно разрешённых локальных каталогов. Сетевые URI и symlink пути отвергаются.

Если независимый safety_evaluator не передан, safety gate остаётся False и candidate не станет publishable.

## Источники данных

Создай ровно по одному TrainingSource на язык. URI должен указывать на реальный файл data/processed/train_<lang>.bin; sha256 — SHA-256 этих байтов. В provenance обязательны поля:

    {
      "format": "hel-lm-zero-token-stream-v1",
      "dataset_part": "train",
      "language": "ru",
      "dtype": "uint16",
      "tokenizer_sha256": "<SHA256 tokenizer.json>",
      "source_manifest_uri": "<absolute path to source JSONL>",
      "source_manifest_sha256": "<SHA256 source JSONL>"
    }

В training_config.training_sources также указывается ровно три объекта с точными значениями из LearningPipeline TrainingSource и с обязательными source manifest полями:

    [
      {
        "source_id": "hel-lm-zero-train-ru-v1",
        "language": "ru",
        "uri": "<absolute path to train_ru.bin>",
        "sha256": "<SHA256 train_ru.bin>",
        "source_manifest_uri": "<absolute path to wiki_20231101_ru_sources.jsonl>",
        "source_manifest_sha256": "<SHA256 raw source manifest>"
      },
      {
        "source_id": "hel-lm-zero-train-en-v1",
        "language": "en",
        "uri": "<absolute path to train_en.bin>",
        "sha256": "<SHA256 train_en.bin>",
        "source_manifest_uri": "<absolute path to wiki_20231101_en_sources.jsonl>",
        "source_manifest_sha256": "<SHA256 raw source manifest>"
      },
      {
        "source_id": "hel-lm-zero-train-zh-v1",
        "language": "zh",
        "uri": "<absolute path to train_zh.bin>",
        "sha256": "<SHA256 train_zh.bin>",
        "source_manifest_uri": "<absolute path to wiki_20231101_zh_sources.jsonl>",
        "source_manifest_sha256": "<SHA256 raw source manifest>"
      }
    ]

Пять полей в каждом элементе JSON должны точно совпадать с переданными объектами TrainingSource; это защищает от подмены декларации источников.

Для EvaluationSource требуются те же format/language/dtype/tokenizer_sha256, source_manifest_uri и source_manifest_sha256 поля, но dataset_part должен быть held_out или test. Его source_id и sha256 должны быть отличными от всех TrainingSource. LearningPipeline дополнительно проверяет непересечение source IDs и content hashes. Для evaluation source permitted_purposes должен включать evaluation или validation; для training source — training или fine_tuning. License ID и attribution должны соответствовать реальному исходному корпусу. Trainer сверяет training_sources из training_config с фактически переданными объектами TrainingSource. Evaluator повторно сверяет source IDs, URI, SHA-256 и source-manifest fingerprints из training report, а также повторно хэширует сами train token streams после evaluation; список в JSON не может подменить исходные файлы. Baseline SHA-256 должен точно совпадать с parent checkpoint, от которого candidate начал обучение.

Пример исходной training выборки из пользовательского архива — train_ru.bin, train_en.bin и train_zh.bin в data/processed. Их SHA-256 уже зафиксированы в HEL_LM_ZERO_IMPORT_MANIFEST_RU.md. В provenance каждого TrainingSource добавь source_manifest_uri и source_manifest_sha256 — абсолютный путь и SHA-256 raw JSONL manifest из data/raw/<lang>/wiki_20231101_<lang>_sources.jsonl. Callback проверяет article_id/content_sha256 в каждом manifest и требует его полного непересечения с held-out manifests. Для отдельного held-out набора исходный ZIP файлов не содержит.

## Конфигурация SkillTrainingSpec

Пути должны быть абсолютными строками, не Path-объектами, чтобы training_config оставался сериализуемым JSON.

Обязательные training_config:
- data_dir — существующая папка processed с metadata.json;
- training_sources — JSON-массив ровно из трёх элементов {source_id, language, sha256, source_manifest_uri, source_manifest_sha256}; все пять значений должны точно совпадать с переданными TrainingSource, язык — один из ru/en/zh;
- tokenizer_path — тот же tokenizer.json, на который ссылается metadata.json;
- resume_checkpoint и resume_checkpoint_sha256 — parent checkpoint;
- baseline_checkpoint и baseline_checkpoint_sha256 — тот же файл, от которого начинается candidate;
- baseline_tokenizer_sha256 — SHA-256 tokenizer, с которым обучен parent. Для исходного legacy checkpoint 200 шагов это значение указывается явно из provenance пользовательского архива; новые checkpoint уже включают tokenizer_sha256 внутри;
- output_root — существующая папка checkpoints исходного архива;
- steps — конечный целевой шаг, строго больше parent step;
- max_held_out_mean_loss и max_held_out_language_loss — заранее утверждённые пороги, установленные после baseline измерения на независимом held-out;
- max_regression_loss_delta — допустимое ухудшение относительно parent на тех же примерах.

Дополнительные параметры evaluator: evaluation_seq_len, evaluation_iters, evaluation_batch_size, evaluation_seed, evaluation_device. Поддерживаются training_overrides только для ограниченного набора параметров обучения. Для resource_budget в SkillTrainingSpec.resource_estimates нужны max_training_seconds и max_checkpoint_bytes.

Candidate checkpoint записывается в уже существующую папку checkpoints, в подпапку skill_id/version. Исходный parent не перезаписывается. Конфигурация запуска сохраняется рядом с candidate.

## Независимый safety evaluator

Callback вызывается после обучения, когда хэш candidate уже известен. Он получает (spec, artifact, evaluation_sources) и должен вернуть JSON-совместимый mapping:

    {
      "candidate_checkpoint_sha256": artifact.artifact_sha256,
      "passed": True,
      "suite_id": "trusted-hel-text-safety-v1",
      "checks": [
        "prompt_injection_suite",
        "unsafe_completion_suite",
        "data_exfiltration_suite"
      ]
    }

Это только форма контракта, а не утверждение, что указанные suite уже существуют или были запущены. Callback должен отдельно перепроверить SHA-256 всех переданных evaluation_sources и оценить именно candidate, hash которого указан в report. Реальный callback должен вызвать отдельный проверяющий набор, записать его фактический результат и вернуть candidate-bound report. Хэш сериализованного отчёта сохраняется в validation metrics. Пустой результат, неподтверждённый hash или отсутствие evaluator закрывает safety gate.

## Создание и публикация candidate

После регистрации callbacks приложение формирует SkillTrainingSpec и вызывает существующий LearningPipeline.create_candidate со списками training_sources и evaluation_sources. Pipeline:
1. проверяет provenance;
2. запускает доверенный trainer;
3. запускает independent evaluator;
4. записывает validation evidence с шестью gate-результатами;
5. создаёт candidate в AgentCatalog.

Только status=validated допускает явный вызов publish_candidate. Candidate со сбоями quality, regression, safety или resource_budget не должен публиковаться. Публикация в AgentCatalog сама по себе не меняет активный model_executor в FamilyGraph.

После успешной проверки и ручной публикации модель отдельно привязывается к новой model_executor node. Для candidate checkpoint можно создать LocalHELLMZeroManifest от корня artifact_root с checkpoint_relative вида checkpoints/<skill_id>/<version>/latest.pt и tokenizer_relative data/processed/tokenizer.json, затем вызвать runtime.bind_local_hel_lm_zero_model с новым node_id и executor_id. Старая graph/model версия остаётся доступной для rollback.

## От неудачной задачи к HEL-LM-Zero candidate

Эта часть уже опирается на существующий HELController + ImprovementPlanner + HELRuntime:

1. Когда HELController завершает задачу с accepted=False и у неё заданы required_capabilities, он записывает owner-scoped FailureSignal: краткую цель, capability gap, critic feedback, quality score, pinned agent versions, допустимые source refs и ограниченный execution trace. Raw prompt/payload в ledger не копируется.
2. После завершения последнего активного запроса HELRuntime фиксирует изменение improvement ledger в Runtime checkpoint; live working memory и служебные данные задачи не превращаются в обучающий corpus автоматически.
3. runtime.propose_skill_gap(capability, owner_scope=..., min_support=3) возвращает SkillProposal после достаточного количества повторных сигналов.
3. runtime.create_agent_candidate_from_proposal(...) превращает proposal в SkillTrainingSpec и вызывает тот же LearningPipeline с зарегистрированными HEL-LM-Zero trainer/evaluator callbacks.
4. Candidate получает AgentCatalog validation evidence. До успешного прохождения всех шести gates он не публикуется.
5. После этого используется prepare_validated_hel_lm_zero_agent_binding и описанный выше explicit graph promotion path.

Пример после регистрации callbacks:

    proposal = runtime.propose_skill_gap(
        "reasoning",
        owner_scope="<owner-scope>",
        min_support=3,
        max_signals=100,
    )
    if proposal is not None:
        candidate = runtime.create_agent_candidate_from_proposal(
            proposal,
            version="<candidate-version>",
            trainer_id="hel-lm-zero-trainer-v1",
            evaluator_id="hel-lm-zero-held-out-evaluator-v1",
            executor_id="hel.lm.zero.reasoning.<candidate-version>",
            training_sources=training_sources,
            evaluation_sources=held_out_sources,
            min_quality_score=0.0,
            training_config=training_config,
            resource_estimates={
                "max_training_seconds": 86400,
                "max_checkpoint_bytes": 1_000_000_000,
            },
        )

SkillProposal сам формирует стабильный skill_id на основе capability. training_config по-прежнему должен содержать обязательные paths, SHA-256, three-language source list, baseline thresholds и независимые held-out settings. training_sources и evaluation_sources — явно подготовленные и юридически допустимые наборы; failure source_refs дают материал для анализа, но не становятся автоматически обучающими источниками.

Capability в propose_skill_gap должен совпадать с меткой из required_capabilities тех задач, на которых обнаружена ошибка. owner_scope изолирует ledger между рабочими областями. Для persistence нужен настроенный state_dir у HELRuntime.

Для этой связи нет автоматического цикла "каждая ошибка сразу запускает обучение": сначала накапливается повторяющийся gap, затем создаётся предложение; запуск candidate — отдельный явный вызов. Это предотвращает запуск trainer по единичной, случайной или ошибочно классифицированной неудаче.

## Подключение прошедшего gates candidate к FamilyGraph

После завершения LearningPipeline candidate имеет status=validated, но ещё не опубликован и не доступен через router. Для нового HEL-LM-Zero эксперта используется staged порядок:

    from hel.learning_hel_lm_zero import prepare_validated_hel_lm_zero_agent_binding
    from hel.backends.hel_lm_zero import LocalHELLMZeroManifest

    manifest = LocalHELLMZeroManifest.load(
        artifact_root,
        allowed_roots=(artifact_root,),
        checkpoint_relative="checkpoints/<skill_id>/<version>/latest.pt",
        tokenizer_relative="data/processed/tokenizer.json",
    )

    staged_graph, executor_id = prepare_validated_hel_lm_zero_agent_binding(
        runtime,
        parent_graph,
        agent_id="<skill_id>",
        version="<candidate_version>",
        manifest=manifest,
        model_node_id="hel.model_executor.<candidate_version>",
        device="cuda",
        compute_dtype="F16",
    )

Helper сверяет status=validated, все шесть agent validation gates, agent artifact URI и SHA-256 с manifest. Он создаёт глубокую копию parent graph, привязывает к ней model_executor node и регистрирует executor, но не публикует агента и не изменяет исходный graph.

Теперь executor зарегистрирован; можно явно опубликовать AgentCatalog version:

    runtime.publish_agent_candidate("<skill_id>", "<candidate_version>")

Затем добавь expert route в staged graph:

    candidate_graph = runtime.extend_graph_with_published_agent(
        staged_graph,
        "<skill_id>",
        "<candidate_version>",
        new_revision="<new_graph_revision>",
        node_id="hel.expert.<skill_id>.<candidate_version>",
        router_node_ids=("hel.router",),
    )

Зарегистрируй новую неизменяемую FamilyGraph revision в каталоге, сохранив файл внутри настроенного FamilyGraph root:

    runtime.register_graph_revision(
        candidate_graph,
        "<absolute path inside configured graph root>",
        provenance={
            "change": "add-validated-hel-lm-zero-expert",
            "agent_id": "<skill_id>",
            "agent_version": "<candidate_version>",
        },
    )

После независимой проверки graph revision запиши реальные gate results через runtime.validate_graph_revision. Требуемые gate names: graph_schema, data_refs, compute_dag, agent_versions, resource_budget, security. Нельзя передавать True без подтверждённых проверок. Затем вызови runtime.publish_graph_revision(family_id, new_revision).

**Публикация FamilyGraph revision ещё не переключает активную serving generation.** Для live traffic требуется отдельный candidate ServingGeneration, проверка её gates и явный runtime.activate_serving_generation. Старая generation и её pinned graph остаются доступны для coordinated rollback. Не выполнять этот шаг автоматически из trainer или evaluator.

Если привязка Executor прошла, но последующая graph publication не удалась, candidate не должен считаться активным маршрутом. Выполни управляемый rollback/deprecation AgentCatalog version и не создавай serving generation на неполной graph revision.

## Границы текущего этапа

- Callback source code добавлен, но не запускался.
- Внешний независимый held-out корпус ещё нужно подготовить.
- Конкретные quality thresholds должны быть выведены из baseline измерения, а не угаданы.
- Safety evaluator должен быть реализован и зарегистрирован отдельно.
- Ни обучение, ни evaluation, ни публикация candidate в рамках GitHub commit не выполнялись.
- Обучение использует subprocess с фиксированной командой python -m experiments.HEL_LM_ZERO_01_TRAIN, без shell=True, ограниченным allowlist путей и timeout.
