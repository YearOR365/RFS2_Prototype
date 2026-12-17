# W16.10-D-B01 — план GPU integration test

Статус документа: **ПРОБА ПОДГОТОВЛЕНА — ЛОКАЛЬНОЕ GPU-ВЫПОЛНЕНИЕ ОЖИДАЕТСЯ**.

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
