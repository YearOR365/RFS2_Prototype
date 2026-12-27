# HEL-LM-Zero и Cognitive Core — импортный манифест

**Назначение:** зафиксировать пользовательский архив в истории проекта и обеспечить ссылки на исходный код, архитектуру, данные и checkpoint для следующих этапов.
**Исходная ветка:** feature/rfs2-family-compute-graph-2026-12-26
**Дата исходного ZIP по имени пакета и отчету загрузки данных:** 26.12.2026
**SHA-256 исходного ZIP:** 0985697e769d3de706bab1c3798af1e10836de6b4a422c54660a4908e85844a7

## 1. Как разложено в GitHub

Новые каталоги не создавались. Файлы добавлены в уже существующие директории:

- experiments/ — плоский комплект HEL-LM-Zero 0.1 с префиксом HEL_LM_ZERO_01_;
- hel/ — изолированный программный каркас Cognitive Core с префиксом experimental_core_starter__;
- docs/architecture/ — vision, архитектура, roadmap и этот манифест.

Существующие production-модули hel/, RFS2 package, CUDA experiment и runtime files не заменялись. Исходный RFS2 snapshot из архива не накладывался на текущие версии репозитория.

Для переноса в плоскую структуру изменены только относительные импорты Cognitive Core и HEL-LM-Zero trainer/generator; они адресуют новые файлы по префиксам. Trainer сохраняет в outputs/ по умолчанию, но поддерживает --output-dir для записи checkpoint в выбранную существующую папку.

## 2. HEL-LM-Zero 0.1

Это decoder-only Transformer с нулевой инициализацией параметров, не использующий pretrained weights. Byte-Level BPE токенизатор обучен на RU/EN/ZH.

Зафиксированная архитектура checkpoint:
- vocab_size: 16000
- 6 Transformer layers
- d_model: 256
- 8 attention heads
- d_ff: 1024
- max_seq_len: 512
- RoPE, RMSNorm, SwiGLU
- training seq_len: 256
- micro-batch: 1
- gradient accumulation: 16
- FP16 на CUDA при доступности.

Статус существующих весов по метаданным checkpoint:
- step: 200
- best_val_loss: 7.394615650177002
- tokens_seen: 819200
- torch_version: 2.15.0+cu132
- конфигурация: vocab 16000, 6 layers, 8 heads, d_model 256, d_ff 1024, max_seq_len 512.

Эта отметка подтверждает наличие сохраненного training checkpoint, но не доказывает хорошее качество генерации, развитое рассуждение или самоулучшение. Это минимальный инженерный baseline.

## 3. Состав и статистика датасета

Источник: wikimedia/wikipedia, snapshot 20231101, конфигурации ru/en/zh. Исходная выгрузка содержит 5000 отобранных статей на язык, 20 текстовых shard-файлов на язык и отдельный JSONL provenance manifest для каждого языка.

Processed token streams, uint16:

| Язык | Train documents | Train tokens | Validation documents | Validation tokens |
|---|---:|---:|---:|---:|
| RU | 38 413 | 4 637 892 | 1 782 | 188 430 |
| EN | 40 324 | 5 161 199 | 2 409 | 306 103 |
| ZH | 68 078 | 11 561 240 | 3 323 | 553 478 |
| **Итого** | **146 815** | **21 360 331** | **7 514** | **1 048 011** |

Split исходного pipeline группируется по файлам исходных shard, чтобы части одного исходного файла не попадали одновременно в train и validation. Это не заменяет отдельный независимый held-out benchmark для оценки навыков и рассуждения.

## 4. Почему binary artifacts не приложены к Git tree

Два checkpoint больше стандартного лимита GitHub для одного обычного файла в 100 MB. Через доступный канал GitHub API здесь нельзя передать локальный binary upload или залить LFS object. Не создаются фиктивные LFS pointer-файлы: без фактических LFS objects они не восстановили бы checkpoint.

Бинарные корпуса, tokenizer и веса остаются в исходном ZIP пользователя. Для них приведены точные размеры и SHA-256. Исходный ZIP следует сохранить; эти контрольные суммы позволяют проверить его содержимое после распаковки.

| Артефакт | Размер, bytes | SHA-256 |
|---|---:|---|
| checkpoints/best.pt | 124744863 | aebbf53275e004fdee671293541bbdba3b85949250e943c9277d5c564bf49f62 |
| checkpoints/latest.pt | 124745803 | 304adc0ccc7395c0bd1ea34b55109b629194ea0bbcb1f3598789b7d163fef6bf |
| data/processed/tokenizer.json | 1225155 | 8a9573a1a383ff8f5c2649c3dc042350b0dfee10df4a097340130185ad6ae297 |
| train_en.bin | 10322398 | a9b472ec047c27366f0bca973f17cb7af6e174225740688431996e2b39d77401 |
| train_ru.bin | 9275784 | 07efb38a7b0a8b7cc08602260fbd05d5304ce31ff9c75e5a2df1e6074610550f |
| train_zh.bin | 23122480 | 93efa81f75058b99842017b0c5f91e60bfa9f8bb1cc3700dcf38e38e4f47a037 |
| val_en.bin | 612206 | 51705c81cea57a6e943a74fee4340e3c096b6a7665357e290bd627714b538de9 |
| val_ru.bin | 376860 | a659f8a6fc189090abd99b3800e464ef21a86d3d5ef8cf67e9af7c22e75e4be7 |
| val_zh.bin | 1106956 | f33a23138a31a06c9fc8ef6e21cc387066828f22352bc81f5ab14fc210029404 |

Сводные размеры из исходного ZIP:
- raw corpus: 101 420 330 bytes;
- processed artifacts: 46 043 114 bytes;
- оба checkpoint: около 249.5 MB в сумме;
- весь архив: около 298.3 MB, распакованное содержимое около 397.6 MB.

Оригинальный download_report.json намеренно не коммитится: в нём обнаружен абсолютный локальный Windows-путь. Машинные и пользовательские пути не нужны для provenance и не должны публиковаться.

## 5. Продолжение обучения на машине с CUDA

После распаковки исходного ZIP сначала сделай резервную копию обеих папок checkpoint. Затем из корня репозитория:

    python -m experiments.HEL_LM_ZERO_01_TRAIN --config experiments/HEL_LM_ZERO_01_GTX1650.json --data-dir "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\data\processed" --steps 5000 --resume "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\checkpoints\latest.pt" --output-dir "<EXTRACTED_ARCHIVE>\experiments\hel_from_scratch_starter\checkpoints"

Здесь 5000 — конечное значение шага; существующий checkpoint уже содержит шаг 200. Новые candidate checkpoints trainer пишет в ту же исходную папку checkpoints; перед запуском сделай резервную копию best.pt и latest.pt.

Для возобновления используй checkpoint только из доверенного собственного архива. Текущая реализация использует torch.load(..., weights_only=True) с узким allowlist для служебного torch.torch_version.TorchVersion, присутствующего в первоначальном checkpoint. Новые checkpoint сохраняют torch_version строкой. Не загружай неизвестные checkpoint-файлы.

## 6. HEL Cognitive Core Starter

Исходный cognitive starter размещён изолированно в hel/ и не заменяет действующие HEL runtime/controller. Он содержит:
- typed task workspace и graph nodes/edges;
- валидацию части graph relations и state updates;
- event journal, который в этом starter остаётся in-memory;
- StructuralCritic с ограниченными структурными проверками;
- deterministic RuleBasedMetaController;
- CognitiveLoop и интерфейсы ReasoningEngine/ActionExecutor;
- EvaluationReport и promotion gate;
- WeightFamilyStore protocol без реализации реального RFS2 adapter.

Это scaffold, не обученный reasoner: нет реальной модели для ReasoningEngine, нет реального executor, долговременной persistence и запуска training/evaluation jobs. Этот статус должен сохраняться во всех дальнейших описаниях.

## 7. Native backend и HELRuntime

Для собственной модели добавлен native PyTorch backend в hel/backends/hel_lm_zero.py. Он подключает checkpoint и Byte-Level BPE tokenizer через существующие ModelContract / ModelExecutorAdapter / TokenizerRegistry / FamilyGraph / HELRuntime, проверяет SHA-256 и поддерживает rebind после рестарта без изменения графа. Инструкции: HEL_LM_ZERO_HEL_RUNTIME_BINDING_RU.md. Также исправлен путь rebind существующего local Transformers backend: регистрируется обработчик ComputeRequest через ModelExecutorAdapter, а не backend object напрямую.

## 8. Trainer/evaluator callbacks в LearningPipeline

Добавлен opt-in adapter hel/learning_hel_lm_zero.py. Он запускает существующий trainer в candidate-папке, требует точный parent checkpoint/tokenizer SHA-256 и отдельные train/held-out RU/EN/ZH streams. Evaluator сравнивает candidate с parent на одинаковых независимых тестовых позициях; quality/regression/resource/schema/provenance gates вычисляются явно. Safety gate закрыт без отдельно зарегистрированного trusted safety_evaluator. Существующий LearningPipeline публикует только после прохождения всех gates и отдельного publish_candidate. Инструкции: HEL_LM_ZERO_LEARNING_PIPELINE_RU.md.

В исходном ZIP нет третьего held-out split. Callback не использует train/validation как замену независимому test. Пока отдельный корпус и safety evaluator не добавлены, кандидат не сможет пройти все gates и быть опубликован.

## 9. Независимый held-out и LearningPipeline

Добавлены эксперименты HEL_LM_ZERO_01_BUILD_HELDOUT.py и HEL_LM_ZERO_01_EVALUATE.py. Builder создаёт отдельные RU/EN/ZH raw JSONL manifests, исключая все article IDs и normalized content hashes исходных 5000-article samples; prepare subcommand кодирует их существующим tokenizer. Baseline evaluator измеряет исходный checkpoint отдельно до обучения candidate.

В hel/learning_hel_lm_zero.py добавлены trusted trainer/evaluator callbacks. Они требуют SHA-256 token streams, tokenizer и raw JSONL manifests; проверяют статью за статьёй отсутствие пересечений train/held-out; обучают только в отдельной candidate папке и сравнивают candidate с тем же parent на одних и тех же evaluation windows. Safety gate fail-closed без отдельного safety_evaluator, привязанного к candidate SHA-256. Инструкция: HEL_LM_ZERO_LEARNING_PIPELINE_RU.md.

В исходном ZIP отсутствует независимый test split. Held-out builder ещё нужно запустить на локальной машине; до его запуска и реального baseline report модель не оценивается по независимому тесту, а candidate training не запускался.

## 10. Candidate-to-FamilyGraph promotion

The trusted HEL-LM-Zero LearningPipeline returns a validated AgentCatalog candidate, but it does not switch the active graph. A preparation helper, prepare_validated_hel_lm_zero_agent_binding, now checks all six agent gates, binds the candidate checkpoint as a model_executor on a deep copy of the parent graph, and registers the native executor. The caller then explicitly publishes the agent, adds its expert route using extend_graph_with_published_agent, registers/validates/publishes the new FamilyGraph revision, and separately validates/activates a new ServingGeneration. The active generation remains pinned until that last explicit transition. Details: HEL_LM_ZERO_LEARNING_PIPELINE_RU.md.

The helper validates the artifact path and checkpoint SHA-256 against the AgentCatalog candidate and leaves the original parent graph unmodified. It is only a preparation step; it does not publish an agent, graph revision or serving generation.

## 11. Следующий инженерный этап

1. Сохранить бинарные checkpoint и dataset как локальные входные артефакты и проверить SHA-256.
2. Продолжить HEL-LM-Zero на локальной CUDA-машине с отдельным validation tracking.
3. Подготовить независимую held-out оценку, не смешивая её с текущим validation split.
4. После фиксации baseline реализовать adapter собственной HEL-LM в действующий HEL ModelExecutor contract.
5. Затем связать реальный reasoner/critic/executor цикл с runtime recovery и RFS2 candidate/version flow.

Никакие training runs, тесты или GPU-задачи в рамках данного GitHub импорта не запускались.
