# HEL Fractal Text — RSD starter run

Дата плана: 2027-01-02. Базовый код: текущий main на момент создания ветки
feature/hel-fractal-rsd-starter-2027-01-02.

## Задача

Подготовить обучаемый RFS2 checkpoint именно канонической HEL Fractal Text,
не заменяя её GRU/Transformer-моделью. Используется уже реализованная в main
конфигурация center_shared_signal=true, которая в ledger §§51–53 дала
согласованный paired-validation gain, но ещё не закрыла generation gate.

## Архитектура

- HELFractalModel, FractalComposer, рекурсивное дерево восьми битовых листьев.
- Единый shared ordered binary composer на всех уровнях.
- Scale residuals и node-local residuals сохранены.
- context_bytes=128, width=128, center_shared_signal=true.
- Multi-scale byte-continuation objective и FractalGraphFlow; Adam/AdamW,
  attention, Transformer, BPE и dense LM head не добавляются.
- Ожидается 23,425 trainable parameters в этой конфигурации.

## Данные и holdout

Источник: nevmenandr/RSD, immutable source commit
506c235531eaf8dc74303e36bed0f9448a509088. Закреплены 8 RU train works и
3 RU validation works с normalized document SHA-256 pins.

Тестовый набор из этой прежней RSD-разбивки не включён в новый пакет:
он уже использовался предыдущими исследовательскими запусками и не может
считаться untouched test повторно. Builder создаёт только train/validation;
нового test claim и независимого test результата нет. Для дальнейшего
официального candidate acceptance нужен новый независимый набор документов
и новый source-corpus identity.

## Эксперимент

CPU workflow обучает centered HEL Fractal Text с seed 20270102, batch 16,
FP32, FractalGraphFlow, целевым итоговым шагом 20,000; CI ограничивает
начальную release-обучающую стадию 6,000 шагами. Далее выполняются:
- проверка полного набора CPU tests;
- read-only diagnostics на 512 validation windows;
- strict UTF-8 generation probe;
- resume smoke на один шаг с проверкой RFS2 integrity;
- SHA-256 inventory release-архива.

Эти проверки не являются независимым test acceptance и не доказывают
семантическую компетентность. GTX 1650/CUDA runtime отдельно не тестируется
в данной среде.
