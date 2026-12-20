# Архивы RFS2

Здесь размещаются только проверенные, обезличенные source bundles и исторические snapshots. Каждый архив проходит сканирование вложенных файлов до публикации.

## Доступные архивы

- source-bundles/hel_runtime_sources.zip — HEL runtime source bundle.
- source-bundles/w16_10_d13_gpu_sources.zip — D13 GPU source bundle.

## Архивы, удалённые после проверки приватности

Следующие старые пакеты удалены из текущего дерева после выявления во вложениях локальных путей Windows, идентификаторов устройства и/или личных адресов:

- RFS2_W16_10_E3_SOURCE_BUNDLE_20261218_174439_362.zip — больше не требуется: E3 workflow получает шесть source-файлов напрямую из main через authenticated GitHub Contents API и проверяет каждый SHA-256 pin.
- RFS_AUDIT_PACKAGE_20261217_074642.zip — исторический audit package; текущие отчёты, исходники и выбранные evidence хранятся в docs/, experiments/, outputs/ и Git history.
- w16_10_d13_source_bundle.zip — D13 исходники уже представлены в experiments/w16_10_runtime_hardening/.
- RFS2_Prototype.rar — старый полный snapshot; актуальные исходники и история проекта хранятся в Git.

Удаление этих файлов из текущего дерева не переписывает старые commits/branches и не отзывает ранее скачанные копии. До отдельной очистки Git history ранее опубликованные версии архивов следует считать потенциально доступными.
