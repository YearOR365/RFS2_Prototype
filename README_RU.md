# RFS2 — Recursive Fractal Storage 2

**RFS2 — Recursive Fractal Storage 2** — второе поколение архитектуры рекурсивного фрактального хранения данных.

Репозиторий объединяет архитектуру RFS2, реализацию и эксперименты W15/W16, HEL Executor, CUDA/INT4 прототипы, тесты, отчёты и первичные evidence-данные. Наличие эксперимента в репозитории не означает, что он прошёл production acceptance: статус каждого направления фиксируется в отчётах и roadmap.

## Единая точка проекта

**`main` — каноническая интегрированная ветка и единственная основная точка продолжения разработки.**

Ветка `rfs2/unified-project` отмечает исходный интеграционный snapshot. Исторические ветки сохранены для происхождения и анализа этапов, но новые изменения следует вносить в `main`, если отдельный экспериментальный branch не нужен специально.

## Главные документы

Все основные документы находятся в `main`:

- [Research Vision and Roadmap](RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md) — сквозная концепция RFS2 и этапы P0–P12.
- [Architecture Memory](RFS2_ARCHITECTURE_MEMORY_RU.md) — канонические определения и архитектурные решения.
- [Master Roadmap](RFS2_MASTER_ROADMAP_RU.md) — текущие возможности, ограничения и состояние этапов.
- [Development Plan](RFS2_DEVELOPMENT_PLAN_RU.md) — единая последовательность дальнейшей реализации.
- [Repository Hygiene](RFS2_REPOSITORY_HYGIENE_RU.md) — правила веток, доказательных материалов и очистки.

## Структура проекта

- `rfs2/` — ядро хранения, Family Graph, Reader/Runtime, codecs и CUDA integrity components.
- `experiments/w16_10_runtime_hardening/` — W16.10-D/E/F прототипы, runners, tests и документы.
- `experiments/hel_int4_cuda_sm75/` — HEL CUDA/INT4 kernels, runtime integration, benchmarks и тесты.
- `integrity_comparison_*`, `model_init_*`, `phase_timing_*`, `repeat_*` — исходные наборы измерений, на которые ссылаются отчёты.
- Корневые ZIP/RAR и source snapshots — архивные пакеты и исторические исходники.

## Исследовательский статус

Полная архитектурная гипотеза RFS2 охватывает веса моделей, входящие данные и токены, иерархический контекст, KV-cache/вычислительные состояния и операции над компактным представлением. Текущие проверенные реализации сосредоточены прежде всего на модельных весах, Archive/Family/Reader/Runtime и HEL. Токены, контекст, KV-cache как общий storage domain и native operations on compressed representations остаются последующими исследовательскими этапами.

Lossless exact restoration и semantic/controlled-loss compression — разные контракты. Не заявлять обратимость там, где исходная информация была отброшена.

## Тестирование и evidence

Не удалять первичные наборы измерений без сверки со ссылками из отчётов. Неудачные прогоны тоже сохраняются, если они фиксируют важное ограничение или блокер. Последний доступный CUDA validation log E3 указывает на сбой сборки/самопроверки CUDA SHA-256 extension; успешная strict CUDA validation этим логом не подтверждается.

Перед изменением runtime/kernel проверять связанные tests, source pins, exactness/integrity contracts, memory bounds и поведение fail-closed. Использовать [Repository Hygiene](RFS2_REPOSITORY_HYGIENE_RU.md) для правил коммитов.
