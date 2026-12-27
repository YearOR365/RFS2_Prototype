# Документация RFS2

## Архитектура
- [Карта архитектуры проекта](architecture/PROJECT_ARCHITECTURE_RU.md)
- [Архитектурная память RFS2/HEL](architecture/RFS2_ARCHITECTURE_MEMORY_RU.md)
- [Research Vision и roadmap P0–P12](architecture/RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md)
- [HEL + RFS2 — архитектура когнитивной системы](architecture/HEL_RFS2_COGNITIVE_SYSTEM_VISION_RU.md)
- [HEL Cognitive Core — архитектура starter](architecture/HEL_COGNITIVE_CORE_STARTER_ARCHITECTURE_RU.md)
- [HEL Cognitive Core — roadmap](architecture/HEL_COGNITIVE_CORE_STARTER_ROADMAP_RU.md)
- [HEL Cognitive Core — текущий статус](architecture/HEL_COGNITIVE_CORE_STARTER_STATUS_RU.md)
- [HEL Fractal Learning Engine 0.1 — целевой исследовательский прототип HEL](architecture/HEL_FRACTAL_LEARNING_ENGINE_RU.md)
- [HEL-LM-Zero — исторический нецелевой эксперимент](architecture/HEL_LM_ZERO_DESIGN_RU.md)
- [HEL-LM-Zero — подключение к HELRuntime](architecture/HEL_LM_ZERO_HEL_RUNTIME_BINDING_RU.md)
- [HEL-LM-Zero — LearningPipeline callbacks](architecture/HEL_LM_ZERO_LEARNING_PIPELINE_RU.md)
- [HEL-LM-Zero — импорт и контрольные суммы](architecture/HEL_LM_ZERO_IMPORT_MANIFEST_RU.md)

## Планирование
- [Master Roadmap](roadmap/RFS2_MASTER_ROADMAP_RU.md)
- [План разработки](roadmap/RFS2_DEVELOPMENT_PLAN_RU.md)
- [Fractal Core — модельные веса и вычисления](roadmap/RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md) — специализированная линия внутри общей RFS2-архитектуры

## Эксперименты и исходники
- [HEL Fractal Learning Engine 0.1 — прототип обучения](architecture/HEL_FRACTAL_LEARNING_ENGINE_RU.md) — рекурсивный байтовый граф, FractalGraphFlow и RFS2 checkpoint; экспериментальная целевая линия HEL.
- [HEL Fractal — модель](../experiments/HEL_FRACTAL_01_MODEL.py)
- [HEL Fractal — trainer](../experiments/HEL_FRACTAL_01_TRAIN.py)
- [HEL Fractal — сборщик данных без токенизатора](../experiments/HEL_FRACTAL_01_BUILD_DATA.py)
- [HEL Fractal — генерация](../experiments/HEL_FRACTAL_01_GENERATE.py)
- [HEL Fractal 0.1 — обучение, запуск и ограничения](architecture/HEL_FRACTAL_LEARNING_ENGINE_RU.md)
- [HEL-LM-Zero 0.1 — архивный эксперимент, не использовать как целевую модель](../experiments/HEL_LM_ZERO_01_README_RU.md)
- [HEL-LM-Zero — исходная модель](../experiments/HEL_LM_ZERO_01_MODEL.py)
- [HEL-LM-Zero — trainer](../experiments/HEL_LM_ZERO_01_TRAIN.py)
- [HEL-LM-Zero — подготовка корпуса](../experiments/HEL_LM_ZERO_01_PREPARE_DATA.py)
- [HEL-LM-Zero — построение независимого held-out набора](../experiments/HEL_LM_ZERO_01_BUILD_HELDOUT.py)
- [HEL-LM-Zero — baseline/held-out evaluator](../experiments/HEL_LM_ZERO_01_EVALUATE.py)
- [HEL-LM-Zero — LearningPipeline adapter](../hel/learning_hel_lm_zero.py)
- Cognitive Core starter source snapshot находится в hel/experimental_core_starter__* и экспортируется через hel.experimental_core_starter.

## Отчёты
- [W16.10 reports and audits](reports/w16_10/)

## Управление
- [Гигиена репозитория](governance/RFS2_REPOSITORY_HYGIENE_RU.md)
