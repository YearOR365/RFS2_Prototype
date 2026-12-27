# RFS2 — Recursive Fractal Storage 2

**RFS2** — второе поколение архитектуры рекурсивного фрактального хранения данных.

Репозиторий — единая интегрированная рабочая точка RFS2: ядро хранения и семейных графов, W15/W16 реализации, прототипы Runtime/Executor, HEL INT4/CUDA эксперименты, тестовые стенды, документация и первичные evidence-данные.

> Наличие исходника или отчёта не означает production-ready статус. Состояние каждого компонента и границы доказательств описаны в архитектурной карте и roadmap.

## Каноническая точка проекта

- **main** — единственная каноническая точка интеграции и продолжения разработки.
- Исторические ветки W15/W16/HEL сохранены для provenance; новые изменения направлять в main через проверяемую feature-ветку или PR.
- rfs2/unified-project — исходный merge snapshot, не параллельная основная ветка.

## Начать отсюда

0. [Рабочая памятка ИИ-ассистенту](docs/architecture/AI_ASSISTANT_PROJECT_MEMORY_RU.md) — контекст проекта, реальные границы реализации, правила анализа и приоритеты для будущих технических сессий.
1. [Архитектура проекта](docs/architecture/PROJECT_ARCHITECTURE_RU.md) — слои, фактические модули, текущие ограничения и целевая схема.
2. [Архитектурная память](docs/architecture/RFS2_ARCHITECTURE_MEMORY_RU.md) — канонические определения и решения.
3. [Research Vision и P0–P12](docs/architecture/RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md) — сквозная исследовательская концепция.
4. [Master Roadmap](docs/roadmap/RFS2_MASTER_ROADMAP_RU.md) и [Development Plan](docs/roadmap/RFS2_DEVELOPMENT_PLAN_RU.md) — статусы и очередность работ.
5. [Отчёты W16.10](docs/reports/w16_10/) — результаты, аудиты и evidence-ссылки.
6. [Правила репозитория](docs/governance/RFS2_REPOSITORY_HYGIENE_RU.md) — структура, ветки и evidence policy.
7. [Fractal Core — модельные веса и вычисления](docs/roadmap/RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md) — F0–F8 и интеграция с готовыми W15/W16-компонентами.

## Структура

```text
.
├── rfs2/                         # ядро: Archive, Family, Reader/Runtime, codecs, CUDA integrity
├── hel/                          # feature branch: HEL controller, model/tokenizer/modalities, KV, serving
├── experiments/
│   ├── w16_10_runtime_hardening/ # W16.10 prototypes, tests, runners, source pins
│   └── hel_int4_cuda_sm75/       # HEL INT4 CUDA prototype, benchmarks and tests
├── docs/
│   ├── architecture/             # architecture map, memory, vision
│   ├── roadmap/                  # master, development and fractal core plans
│   ├── reports/w16_10/           # stage reports and audits
│   └── governance/               # repository policy
├── outputs/
│   ├── w16_10_runtime_hardening/ # timestamped runs, logs, source traces
│   └── hel_int4_cuda_sm75/       # HEL profiling and inspection evidence
├── archives/                     # source bundles and historical snapshots
├── .github/workflows/            # targeted workflow definitions
├── README_RU.md
└── LICENSE
```

## Фактическое состояние

- В rfs2/ находится действующий Python namespace: archive primitives, Family, Reader/Runtime, W15/W16 modules и CUDA integrity component.
- W16.10-D/E/E1/E2/E3/F содержит исходники, тесты, runners, source pins и design prototypes; наличие кода не доказывает production multi-process serving.
- В базовой ветке main HEL сохраняется как экспериментальные workstreams. В feature-ветке feature/rfs2-family-compute-graph-2026-12-26 добавлены корневые hel/ и расширенные rfs2/ modules для Family Compute Graph, HELRuntime и serving integration; это process-local implementation baseline: HELRuntime использует manifest-committed checkpoints для согласованного сохранения семи catalog metadata files и проверяет восстановленные graph/agent/serving links и data-provider bindings; включён local-only Transformers causal-LM adapter для явно manifest-pinned safetensors artifacts, но конкретные обученные веса/tokenizer и production model stack deployment предоставляет отдельно.
- Тесты находятся внутри experimental workstreams. Единого корневого tests/ suite сейчас нет.
- Workflow definitions имеются, но commit без опубликованных workflow runs/status checks нельзя обозначать как CI PASS.
- Два исторических Windows download launchers и PowerShell runner пока используют анонимные raw/codeload URL; перед переводом репозитория в Private их нужно заменить на загрузку через GitHub API с пользовательским токеном/GitHub CLI. W16.10 source-intake workflow уже использует authenticated Contents API.

## HEL + RFS2 Family Compute — feature branch

В feature-ветке `feature/rfs2-family-compute-graph-2026-12-26` добавлен отдельный слой HEL/RFS2 поверх текущего archive/runtime ядра. Это **implementation baseline и интеграционные контракты**, а не заявление о production-ready нейронном backend-е или distributed serving.

- [RFS2 Family Data + Compute Graph](docs/architecture/RFS2_FAMILY_COMPUTATION_GRAPH_RU.md) — типизированный family graph, agent lifecycle, MoE routing и compute runtime.
- [Implementation Status](docs/architecture/RFS2_FAMILY_COMPUTATION_GRAPH_IMPLEMENTATION_STATUS_RU.md) — фактический состав модулей и оставшиеся integration gaps.
- [HEL Runtime Quickstart](docs/architecture/HEL_RUNTIME_QUICKSTART_RU.md) — единая сборка через `HELRuntime`, модельный контракт, token/context flow и serving activation.
- [HEL Runtime Integration](docs/architecture/HEL_RUNTIME_INTEGRATION_RU.md) — model executor, modalities, memory и KV-cache contracts.
- [HEL Serving Lifecycle](docs/architecture/HEL_SERVING_LIFECYCLE_RU.md) — generation pinning, drain и rollback.

Новая реализация разделяет Data Graph (`SPLIT/LEAF/XOR/REF` и data lineage) и Compute Graph (agents/experts/routers/executors). Реальные веса/нейронный backend, learned MoE, мультимодальные encoder/decoder модели, обучение/evaluation algorithms и distributed serving остаются подключаемыми или последующими слоями. В этой ветке тесты не добавлялись и не запускались.

## Охват RFS2 и форматы

Полная гипотеза включает веса моделей, токены, иерархический контекст, KV-cache/вычислительные состояния и операции над компактным представлением. В базовом W15/W16 core основной зрелый домен — модельные веса и Archive/Family/Reader/Runtime. В указанной HEL feature-ветке добавлены контракты token/context/KV references, model binding, MoE, agent lifecycle и in-process serving; реальные neural/multimodal backends, learned routing и distributed operations остаются следующими этапами.

- .rfs2 — single-model/archive container.
- .rfsrec — экспериментальный recursive matrix codec.
- .rfsrf — **RFS Recursive Family Graph**.
- **RFS2** — название архитектуры, а не расширение файла.

## Важные границы

- Сохранять первичные measurement sets, отрицательные результаты, traces и source pins; не удалять их только по словам test, trial, trace или датам.
- Архивы в archives/ — исторические snapshots/bundles, а не runtime imports.
- HEL experimental README ссылается на core/mistral/..., которых нет в текущем Git-дереве; его clean-checkout воспроизводимость пока не подтверждена.
- Полное описание слоёв и gaps: [PROJECT_ARCHITECTURE_RU.md](docs/architecture/PROJECT_ARCHITECTURE_RU.md).

## Безопасность и данные локального ПК

- Перед публикацией любого отчёта/trace удалять локальные имена пользователя и компьютера, абсолютные пути Windows/Linux, адреса электронной почты и дампы переменных окружения.
- Не добавлять в Git файлы .env, API tokens, private keys, SSH credentials, cloud credentials и локальные конфигурационные файлы.
- Результаты в outputs/ должны быть обезличены. Подробные сырые trace-файлы с hostname/profile path не публиковать; оставлять агрегированную безопасную сводку.
- Проверка репозитория выполняется workflow Security scan; он проверяет tracked-файлы и содержимое архивов и выводит только тип находки и путь, не само значение.
- Скрипты проекта могут скачивать исходники/пакеты из GitHub по HTTPS GET. В ходе статической проверки не обнаружено автоматической отправки локальных файлов/логов на внешний сервер.

Подробные правила: [Security policy](security/SECURITY_RU.md).
