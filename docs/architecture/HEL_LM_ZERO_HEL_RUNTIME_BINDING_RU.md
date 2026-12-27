# Подключение HEL-LM-Zero к HELRuntime

## Статус

Добавлен native PyTorch backend для собственного HEL-LM-Zero. Он использует существующие контракты HEL — ModelContract, ModelExecutorAdapter, TokenizerRegistry, FamilyGraph model_executor и HELRuntime. Новый runtime и новые каталоги не создаются.

Backend умеет:
- разрешать checkpoint и tokenizer только внутри локальной allowlist-папки;
- проверять SHA-256 и размеры артефактов;
- проверять формат checkpoint, архитектуру, vocab size и обязательные языковые токены;
- безопасно загружать tensor checkpoint с weights_only=True; для исходного checkpoint допускается только служебный torch.torch_version.TorchVersion;
- лениво загружать собственную модель на CPU или CUDA;
- выполнять текстовую генерацию для ru, en, zh;
- создать новую model_executor-ноду в FamilyGraph;
- восстановить обработчик существующей model_executor-ноды после перезапуска, сверив полный контракт и execution profile.

Никакой код модели или checkpoint не загружается из сети. Pickle deserialization с weights_only=False не используется.

## Где должны лежать локальные артефакты

После распаковки исходного пользовательского ZIP корень модели:

    <EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter

Внутри ожидаются:
- checkpoints/latest.pt (или checkpoints/best.pt);
- data/processed/tokenizer.json.

Путь к корню передаётся явно. Он должен входить в allowlisted roots. Файлы с symlink, traversal через .. или выходом за корневую папку не принимаются.

## Первичная привязка

Пример после создания HELRuntime и FamilyGraph:

    from pathlib import Path
    from hel.backends.hel_lm_zero import LocalHELLMZeroManifest

    artifact_root = Path(r"<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter")
    manifest = LocalHELLMZeroManifest.load(
        artifact_root,
        allowed_roots=(artifact_root,),
        checkpoint_relative="checkpoints/latest.pt",
        tokenizer_relative="data/processed/tokenizer.json",
    )

    runtime.bind_local_hel_lm_zero_model(
        graph,
        manifest,
        executor_id="hel.lm.zero.0.1",
        node_id="hel.model_executor",
        device="cuda",
        compute_dtype="F16",
        generation_defaults={
            "max_new_tokens": 128,
            "do_sample": True,
            "temperature": 0.8,
            "top_k": 50,
        },
    )

Метод создаёт model_executor узел и регистрирует его обработчик в существующем Compute Runtime. Дальше графовая ревизия должна пройти обычные validation/publication gates проекта.

## Восстановление после перезапуска HELRuntime

После перезапуска открой тот же HELRuntime, загрузи ту же FamilyGraph revision, заново создай manifest и вызови:

    runtime.register_local_hel_lm_zero_model(
        graph,
        manifest,
        executor_id="hel.lm.zero.0.1",
        node_id="hel.model_executor",
        device="cuda",
        compute_dtype="F16",
        generation_defaults={
            "max_new_tokens": 128,
            "do_sample": True,
            "temperature": 0.8,
            "top_k": 50,
        },
    )

Rebind не изменяет граф. Он сверяет идентификатор и версию модели, токенизатор, checkpoint hash, execution profile, adapter manifest и digest ModelContract с неизменяемой model_executor-нодой, затем регистрирует правильный ComputeRequest handler. Другой checkpoint, tokenizer, generation profile или версия требуют новой model_executor-ноды и новой ревизии графа, а не silent overwrite.

Версия модели по умолчанию формируется из шага обучения и SHA-256 checkpoint. После каждого нового checkpoint создай новый LocalHELLMZeroManifest; старый manifest остаётся привязан к прежнему checkpoint.

## Продолжение обучения с сохранением в исходную папку

Trainer поддерживает CLI-параметр --output-dir. Чтобы после продолжения сохранять latest.pt и best.pt в той же папке checkpoints исходного ZIP:

    python -m experiments.HEL_LM_ZERO_01_TRAIN --config experiments.HEL_LM_ZERO_01_GTX1650.json --data-dir "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\data\processed" --steps 5000 --resume "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\checkpoints\latest.pt" --output-dir "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\checkpoints"

Перед запуском сделай резервную копию best.pt и latest.pt. Значение --steps 5000 — конечный номер шага; существующий checkpoint уже содержит шаг 200. Не запускай trainer на неподтверждённых checkpoint-файлах. Для исходного checkpoint используется weights_only=True с allowlist единственного служебного TorchVersion типа; новые checkpoint сохраняют torch_version как строку и состояние GradScaler для корректного resume FP16.

## Текущие ограничения

HEL-LM-Zero — небольшая next-token language model, обученная на энциклопедическом корпусе. Она не instruction-tuned, не является reasoning/critic агентом и не должна пока считаться полноценным ассистентом. Backend выполняет текстовое продолжение, поддерживает ru/en/zh, по умолчанию выбирает ru. Другие модальности не поддерживаются.

Пока не реализованы:
- подключение trainer/evaluator callbacks к rfs2.learning_pipeline.LearningPipeline;
- независимый held-out split третьего уровня: исходный пакет содержит train и validation, а не отдельный test;
- обученные reasoning/critic агенты на базе HEL-LM-Zero;
- автоматический запуск candidate training и публикация новых весов;
- GPU training в рамках GitHub commit.

Следующий шаг — подготовить отдельный, независимый held-out набор без утечки из train/validation, затем подключить trainer и evaluator к LearningPipeline и использовать существующий candidate → validation → promotion gate.
