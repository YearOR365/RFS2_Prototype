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
8. [HEL Fractal Text Core](docs/architecture/HEL_FRACTAL_TEXT_CORE_RU.md) — каноническая не-Transformer byte-level модель 0.3 с потоковым контекстом и проверяемой эволюцией кандидатов.

## Структура

```text
.
├── rfs2/                         # ядро: Archive, Family, Reader/Runtime, codecs, CUDA integrity
├── hel/                          # HEL Fractal byte model package (shared recursive composer)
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
- `hel/` содержит каноническую package-точку HEL Fractal Text 0.3: рекурсивный byte-level executor без Transformer/attention, потоковое дерево контекста и расширяемую ширину. Сопровождающие train/data/generation/evolution entrypoints расположены в `experiments/HEL_FRACTAL_01_*`.
- Для HEL Fractal Text реализованы streaming context, динамическое расширение width и изолированный candidate evolution с document-level validation/untouched-test для RU/EN/ZH. Это экспериментальная text-модель; автоматический semantic growth, F0 memory, independent Critic, мультимодальность и serving promotion не реализованы.
- Историческая HEL Ministral 3B / INT4 application line и HEL Fractal Text — разные executor lineages; их нельзя смешивать.
- Мультимодальные аудио/речь/изображения/видео, F0 semantic memory и real-time serving пока не реализованы.
- Тесты находятся внутри experimental workstreams. Единого корневого tests/ suite сейчас нет.
- Workflow definitions имеются, но commit без опубликованных workflow runs/status checks нельзя обозначать как CI PASS.
- Два исторических Windows download launchers и PowerShell runner пока используют анонимные raw/codeload URL; перед переводом репозитория в Private их нужно заменить на загрузку через GitHub API с пользовательским токеном/GitHub CLI. W16.10 source-intake workflow уже использует authenticated Contents API.

## Охват RFS2 и форматы

Полная гипотеза включает веса моделей, токены, иерархический контекст, KV-cache/вычислительные состояния и операции над компактным представлением. Текущая реализация сосредоточена прежде всего на модельных весах и Archive/Family/Reader/Runtime; остальные домены — исследовательские этапы.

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
