# W16.10-E2 — GPU-accelerated RFS2 production bridge

## Назначение

E2 добавляет к проверенному E1-мосту выбор ускоренного backend W16.6–W16.9. Все backends работают только с приватной Target-моделью. Опубликованный Base-модуль не передаётся в функции, которые изменяют параметры.

W16.5 остаётся независимым эталонным decoder/apply path. Перед публикацией E2 строит Target через W16.5 на CPU-копии Base, после чего сравнивает каждый байт параметров accelerated Candidate с эталоном. То же сравнение повторяется в publication verifier непосредственно перед Generation CAS.

## Источники и pins

15 исходных модулей E1 проходят существующую проверку `w16_10_e1_source_pins.json`. Четыре accelerator-модуля проверяются дополнительно по `w16_10_e2_source_pins.json`.

Ожидаемые SHA-256 для W16.6–W16.9 берутся из локального source trace от 2026-12-18 08:47 UTC. Старые версии W16.7/W16.9 из статического snapshot и RAR-архива не используются. One-click runner копирует эти четыре файла из локального исходного каталога проекта только после совпадения SHA-256.

## Backend modes

| Backend | Поведение | Integrity semantics |
|---|---|---|
| `w16_6_pinned` | Пinned host transfer, decode overlap, CPU XOR | Прямые Base/Target SHA checks внутри per-tensor apply |
| `w16_7_gpu_strict` | Adaptive tiled GPU XOR; W16.6 fallback для неподходящих leaf/layout | Target SHA-256 напрямую читается с GPU до commit; проверенный rollback при ошибке |
| `w16_8_gpu_provenance` | Двухслотовый pinned ring и resident GPU XOR | Без полного Target D2H readback. Footer + trusted Base token + SHA-256/CRC32 leaf checks + deterministic XOR. Это provenance chain, не прямой output hash |
| `w16_9_gpu_sha256` | W16.8 + CUDA chunk SHA-256 verification | Требует целевой Safetensors-файл, CUDA extension sources, NVCC и MSVC build tools. Если недоступен — fail closed |
| `w16_9_auto` | Пытается W16.9, иначе выбирает W16.7 strict | Причина fallback записывается в результат |

W16.8 не обещает обнаружение произвольной порчи VRAM после XOR: у этого режима нет прямой полной SHA-256-перечитки Target. E2 дополнительно сравнивает Candidate с независимым W16.5 oracle побайтно перед публикацией. Эталонные CPU bytes передаются на устройство Candidate ограниченными блоками; байты Candidate для этого сравнения не копируются обратно на CPU.

## Build and publication flow

1. Проверить E1 и E2 source pins.
2. Открыть `.rfsrf` отдельным Reader с проверкой footer.
3. Создать приватный Candidate и CPU Oracle из Base.
4. Применить Base → Target к Oracle через W16.5.
5. Выдать W16.7 trust tokens только после прямой проверки SHA-256 каждого resident Base parameter.
6. Выполнить выбранный W16.6/W16.7/W16.8/W16.9 backend над Candidate.
7. Сверить все Candidate parameters с W16.5 Oracle побайтно.
8. Убедиться, что Base guards и archive SHA остались неизменными.
9. Выполнить повторную oracle comparison в Generation CAS verifier и только затем публиковать Target.

Если любой этап падает, Candidate не публикуется; активной остаётся Base generation.

## Ограничения

- ServingGenerationRuntime и Generation CAS остаются process-local; E2 не заявляет multi-process atomic visibility.
- Default Candidate factory — `copy.deepcopy(Base)`, Oracle factory — отдельная копия, перемещаемая на CPU. На больших моделях это требует дополнительной RAM/VRAM. Можно передать `private_model_factory` и `reference_model_factory`; OOM должен останавливать build, а не разрешать in-place fallback.
- W16.7 CUDA path требует trusted Base token и чистый XOR/no-op-REF граф для GPU dispatch; прочие случаи переходят на W16.6 fallback.
- W16.8 требует verified archive footer и чистый XOR/no-op-REF путь для provenance apply.
- W16.9 extension availability зависит от CUDA Toolkit/NVCC и MSVC. Наличие PyTorch CUDA само по себе не доказывает возможность сборки extension.
- E2 source recovery runner не использует Git. Он копирует source files из локального проекта после проверки ожидаемого SHA-256 и работает в отдельной папке, не меняя исходный каталог.

## Tests

`test_w16_10_e2_gpu_accelerated_bridge.py` содержит 5 тестов:
- точное совпадение четырёх E2 source pins и 15 E1 pins;
- W16.6 CPU pipeline против W16.5 oracle;
- W16.7 CUDA strict GPU XOR против W16.5 oracle;
- W16.8 resident provenance path с проверкой нулевого Target D2H;
- детерминированный W16.9 auto fallback и strict fail-closed.

Два CPU-теста должны пройти всегда. Три CUDA-теста запускаются только при доступной CUDA; локальный runner требует CUDA и нулевое число skipped. Эти тесты ещё не считаются пройденными, пока не получен локальный log.

## Status

E2 implementation and tests are staged on branch `rfs2/w16-10-e2-gpu-accelerated-bridge`. E2 has not been locally executed on the GTX 1650 yet. No changes are made to `main`, D, E, or E1.
