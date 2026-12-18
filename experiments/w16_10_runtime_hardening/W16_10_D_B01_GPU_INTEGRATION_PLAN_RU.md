# W16.10-D-B01 — план GPU integration test

Статус документа: **GPU INTEGRATION PASS — GTX 1650 SM75**.

## Цель

Проверить уже применённый локально патч W16.7 на реальном CUDA-устройстве: несколько параметров находятся в GPU-памяти, W16.7 действительно выполняет tiled XOR, после Target-коммита второго параметра возникает контролируемая ошибка, а транзакционный wrapper восстанавливает параметры в Base через исходный проверенный W16.6 host-staged путь.

Это интеграционная проверка D-B-01, не тест производительности.

## Тестовый сценарий

Python-проба создаёт в памяти два CUDA-параметра uint8 размером по 2 MiB. Для каждого строится синтетический граф:

- Base root — SPLIT с двумя Base leaves;
- Target root — SPLIT с двумя XOR-узлами;
- каждый XOR ссылается на соответствующий Base leaf и Delta leaf;
- содержимое всех leaf заранее находится в cache синтетического Reader.

Применяются два независимых прохода:

1. **Target commit:** оба параметра проходят настоящий W16.7 tiled CUDA XOR. Проверяются количество GPU-параметров, число CUDA tiles, Target SHA-256 и Target trust tokens.
2. **Injected failure:** после успешного GPU-коммита второго Target-параметра внедряется исключение. D-B-01 должен выполнить rollback в порядке second → first через W16.6, проверить Base SHA-256 обоих параметров и восстановить Base trust tokens.

Размер каждого параметра 2 MiB, размер CUDA tile запрошен 1 MiB. Проба требует CUDA с compute capability не ниже 7.5.

## Критерии PASS

- W16.7/W16.6/W16.5/W16.8/W16.9 и оба локальных тестовых файла совпадают с ожидаемыми SHA-256.
- Успешный проход сообщает gpu_xor_tensor_count = 2, gpu_xor_kernel_count >= 4, состояние ACTIVE_TARGET.
- После fault оба параметра имеют точные Base bytes и Base SHA-256.
- rollback_order = ["second", "first"].
- Состояние модели — RESTORED_BASE, восстановлены оба trust tokens.
- Исключение содержит rfs2_transaction_status = "RESTORED_BASE".

## Ограничения доказательства

- Используется реальная CUDA-память и настоящие W16.7/W16.6 функции.
- Граф и Reader синтетические, полностью in-memory. Реальный .rfsrf не открывается; footer, файловые offsets и полный Reader→Decoder→Runtime путь этой пробой не проверяются.
- W16.9 custom CUDA chunk-hash overlay отдельно не запускается. Для прямой проверки Target SHA используется W16.7 tiled readback/hash путь.
- Не проверяются параллельные inference readers, конкурентные updater calls и атомарная публикация новой версии другим потокам.
- Исходники Runtime, чекпойнты и архивы не изменяются. Отчёт пишется в локальный каталог experiments/w16_10_runtime_hardening/reports/.
- main не изменяется; патч W16.7 остаётся локальным изменением пользователя.

## Запуск

Использовать RUN_W16_10_D_B01_GPU_INTEGRATION.bat из этой же папки. BAT загружает Python-пробу с commit-pinned URL и запускает её через W16 Python environment. Ненулевой exit code означает, что GPU integration не пройдена или не могла быть выполнена.

Подготовленные файлы:
- w16_10_db01_gpu_integration_probe.py
- RUN_W16_10_D_B01_GPU_INTEGRATION.bat


## Фактический результат пользователя

Отчёт: 2026-12-18T04:30:03.258061+00:00; exit code 0; overall status \`PASS_GPU_D_B01_TRANSACTION_INTEGRATION\`.

Среда: Python 3.11.9, PyTorch 2.5.1+cu121, CUDA 12.1, NVIDIA GeForce GTX 1650, compute capability 7.5, 4 GiB VRAM.

- Source SHA identity gate: все 7 источников совпали с pinned ожиданиями.
- Target commit: 2 CUDA tensors; 4 CUDA XOR kernels; tile 1 MiB; 4 MiB обработано; CPU fallback 0.
- Оба наблюдаемых Target SHA-256 совпали с эталонными; оба Target trust tokens валидны; состояние ACTIVE_TARGET.
- Fault injected после успешных GPU Target commits обоих параметров.
- Настоящий W16.6 reverse host-staged recovery завершил откат second → first.
- Оба Base SHA-256 совпали; Base bytes exact; восстановлены 2 trust tokens; состояние RESTORED_BASE.
- Исходное injected exception помечено rfs2_transaction_status = RESTORED_BASE.

Первый запуск завершился HARNESS_SETUP_ERROR из-за отсутствующего nonlocal offset. В harness внесено исправление; второй запуск завершился PASS. Первая ошибка не была дефектом Runtime.

## Ограничения и следующий рубеж

Этот результат подтверждает CUDA memory + W16.7 tiled XOR + W16.6 reverse recovery, но graph/Reader были synthetic in-memory. Реальный .rfsrf не открывался, W16.9 CUDA chunk-hash overlay и concurrent inference visibility не тестировались.

Следующая проверка должна использовать настоящий файл .rfsrf, созданный штатным RFSRecursiveFamilyWriter, открыть его штатным RFSRecursiveFamilyReader с проверкой footer/manifest, а затем провести Delta decode → GPU Target apply → injected fault → W16.6 reverse recovery. Это будет on-disk Reader/Decoder/Runtime integration, всё ещё без утверждения про concurrent-reader atomic visibility.
