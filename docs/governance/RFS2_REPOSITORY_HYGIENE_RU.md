# Гигиена и структура репозитория RFS2

**Дата аудита:** 2026-12-20 · **Каноническая ветка:** `main`

## 1. Структура

- `rfs2/` — действующий Python package; не перемещать модули косметически без миграции импортов и tests.
- `experiments/w16_10_runtime_hardening/` — W16.10 prototypes, tests, runners, source pins.
- `experiments/hel_int4_cuda_sm75/` — HEL INT4/CUDA prototype, kernels, benchmarks and tests.
- `docs/architecture/` — архитектура, память и research vision.
- `docs/roadmap/` — master roadmap и development plan.
- `docs/reports/w16_10/` — W16.10 отчёты и аудиты.
- `docs/governance/` — правила репозитория.
- `outputs/` — timestamped metrics, traces, logs and source audits; это evidence, не runtime-код.
- `archives/` — неизменённые ZIP/RAR bundles и исторические snapshots.
- `.github/workflows/` — targeted automation; workflow-файл сам по себе не означает успешный CI.

## 2. Канонические ветки

- `main` — единственная интеграционная ветка.
- `rfs2/unified-project` — исходный merge snapshot.
- `rfs2/master-roadmap` — историческая документационная линия.
- `rfs2/w16-10-*` и `hel/*` — provenance feature workstreams.
- `tmp/*` — временные refs; удалять только после проверки уникальных коммитов и внешних ссылок.

На момент аудита в GitHub было 15 веток. История и refs в ходе этой структурной правки не переписывались.

## 3. Evidence policy

Сохранять первичные JSON/CSV/trace, warmups, повторные trials, CUDA logs, source inventories, source pins, negative results и исходные архивы, если они нужны для объяснения/повторения этапа.

Перед удалением любого файла:
1. Сравнить Git blob SHA и содержимое.
2. Проверить ссылки в workflows, scripts, docs и source manifests.
3. Убедиться, что это не единственный baseline/source/evidence.
4. Сохранить канонический экземпляр и обновить ссылки.
5. Удалять отдельным понятным коммитом.

Одинаковые blobs в нескольких run directories могут сохранять самодостаточность snapshots. Git переиспользует одинаковый blob object; удаление повторных путей не обязательно даст ожидаемую экономию хранилища.

## 4. Правила новых материалов

- Production-кандидаты — в `rfs2/` или отдельном прикладном модуле после согласования API.
- Экспериментальные исходники и тесты — в `experiments/<workstream>/`.
- Общий корневой `tests/` вводить после закрепления package/build/test contract. Сейчас такого единого набора нет.
- Измерения и логи — в `outputs/<workstream>/...`; исходные bundles — в `archives/<category>/`.
- Все основные документы должны быть связаны из корневого README и `docs/README_RU.md`.

## 5. Безопасность

**Видимость репозитория на момент аудита: Public.** Организация папок не делает файлы приватными. Владелец должен переключить Visibility через Settings → Danger Zone → Change visibility → Private и проверить collaborators. Уже созданные публичные клоны/загрузки этим не отзываются.

**Private-readiness:** W16.10 source-intake workflow загружает архив через authenticated GitHub Contents API с `GH_TOKEN`. Два batch launchers и PowerShell runner пока используют анонимные raw/codeload URL; их требуется перевести на token-authenticated API/GitHub CLI до переключения репозитория в Private.

## 6. Защита приватных данных

- Не коммитить `.env`, credentials, access tokens, private keys, SSH/cloud credentials и локальные конфигурации.
- Не публиковать абсолютные пути к home/profile/workspace, имена ПК, usernames, email, сетевые адреса и полный вывод системного окружения.
- Логи/профили и trace-файлы нужно санитизировать до `git add`; raw trace, содержащие machine identity или пути, заменять агрегированной сводкой.
- Исходники следует проверять на операции загрузки/передачи: внешние GET для pinned source downloads допустимы; автоматические POST/PUT с локальными файлами требуют отдельного security review.
- Проверка `Security scan` сканирует tracked content и архивы, не выводя найденные значения в CI log.
- Удаление секрета из текущего дерева не очищает старые публичные commits, tags, forks, clones или downloads. При обнаружении реального credential его нужно немедленно отозвать/rotate, а историю репозитория отдельно очистить координированным rewrite всех refs.

## 7. Итог структурной правки

Документы, отчёты, архивы и outputs разложены по назначению. Исходники, тесты, workflows, source pins, уникальные evidence и исторические ветки сохранены. Удалены только две точные текстовые копии из корня; их идентичное содержимое осталось в W16.10 experiment directory.
