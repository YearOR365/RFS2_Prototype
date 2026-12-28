# HEL Fractal Dynamic Growth 0.2 — Multi-Process Executor

Статус: исследовательская реализация и архитектурная спецификация. Код не запускался на локальном компьютере пользователя; программные тесты и обучение не выполнялись. Фактическая скорость и полнота слияния должны быть подтверждены отдельным запуском.

## 1. Цель версии

DG 0.2 устраняет однопроцессный исполнитель DG 0.1, не создавая восемь независимых моделей HEL и не разрешая нескольким процессам одновременно изменять одну SQLite-базу.

Исполнитель использует до восьми CPU-процессов. Каждый процесс получает отдельный временный SQLite-шард, построенный на одном и том же исходном семантическом состоянии. После обработки источников единый reducer сводит результаты в одну каноническую базу HEL. Только канонический граф сохраняется в итоговый RFS2 checkpoint.

## 2. Топология исполнения

    Canonical HEL graph, epoch N-1
                  |
        compact semantic snapshot
                  |
       +----------+---------- ... ----------+
       |          |                         |
     Worker 0   Worker 1                 Worker 7
     shard DB   shard DB                 shard DB
     docs A     docs B                   docs H
       |          |                         |
       +----------+---------- ... ----------+
                  |
        Single canonical reducer
                  |
      +-----------+-----------+-----------+
      |                       |           |
    ID remap            evidence merge   batch weights
      |                       |           |
      +-----------+-----------+-----------+
                  |
         epoch-barrier graph growth
               /          \
        new senses    new composites
                  |
          canonical HEL graph N
                  |
       RFS2 .rfs2 + FamilyGraph sidecar

Worker shards не являются отдельными версиями HEL. Это временные исполнительные состояния одной эпохи. У каждого worker свой SQLite-файл; shared-write в общую БД отсутствует.

## 3. Что делает каждый worker

Worker получает набор целых source documents, а не случайные фрагменты текста. Это сохраняет provenance документа и не разрывает идентичность источника.

В каждый worker seed копируются только необходимые неизменяемые на протяжении эпохи данные:
- identity существующих surface, boundary, sense и composite domains;
- таблица surface index;
- активные senses и их признаки;
- известные recursive composites;
- текущие sparse relation weights;
- накопленные provisional sense candidates и список уже виденных источников.

Исторические document/paragraph/sentence context records в каждый seed не копируются. Worker создаёт evidence только для назначенных ему документов. Reducer переносит это evidence в единственную каноническую историю.

Workers собирают:
- наблюдения document/paragraph/sentence и точные byte offsets;
- surface и recursive-unit memberships;
- типизированные domain edges;
- pair observations с source_id и byte_start;
- provisional sense candidate occurrences;
- положительные и отрицательные события sparse relation learning.

## 4. Сведение глобальных ID и provenance

Integer domain IDs внутри worker shard не считаются глобальными. Reducer сопоставляет их по смысловой identity:
- surface: language + normalized form;
- boundary: language + boundary role;
- context: source_id + source_sha256 + kind + byte_start + byte_end;
- sense candidate: mapped surface/left/right domains + mapped context signature;
- pair candidate: ordered pair of mapped child-domain IDs.

Для контекстных записей parent references разрешаются сверху вниз: document → paragraph → sentence. Затем переносятся context members и edges. Повторные source/offset observations проходят через уникальные ключи исходной модели, поэтому повторная эпоха не дублирует уже зарегистрированные pair/sense occurrences.

Source SHA-256, source IDs, byte offsets и sentence payload сохраняются. Новые worker-local integer IDs не записываются напрямую в канонический граф.

## 5. Детерминированное обучение отношений

DG 0.1 обновлял sparse relation weights последовательно после каждого отдельного примера. Такой online-SGD зависел от порядка документов и не может корректно объединяться простым усреднением восьми финальных весов.

DG 0.2 использует deterministic shard mini-batch reduction. Во время параллельного наблюдения все workers читают одну и ту же замороженную ревизию relation weights и только накапливают для каждого ключа (domain, role, feature):
- positive_mass и negative_mass — с учётом rate_scale;
- positive_count и negative_count — исходное число наблюдений.

После завершения всех workers reducer применяет один batch-шаг для каждого ключа в каждом shard, в стабильном порядке shard_id от меньшего к большему:

    p = sigmoid(w)
    g = (P × (1 − p) − N × p) / M − λw
    M = positive_count + negative_count
    w_new = clip(w + ηg, −8, 8)

Здесь P и N — положительная и отрицательная масса событий, уже умноженная на rate_scale; M — общее число исходных положительных и отрицательных примеров без масштабирования; λ — L2 коэффициент; η — learning rate. Поэтому scale=0.5 действительно уменьшает вклад recursive-composite relations в средний градиент. После каждого shard-batch новое значение w используется следующим shard-batch того же отношения. Наблюдатели не видят эти изменения до следующей эпохи.

Это не побитово эквивалентно последовательному online-SGD DG 0.1. Это новая явно определённая mini-batch цель: она выполняет до восьми детерминированных batch-шагов на эпоху, не сериализуя обработку документов. Результат reducer не зависит от того, в каком порядке процессы завершились. Positive/negative counts продолжают хранить число исходных примеров.

## 6. Рост senses и recursive composites

Все workers начинают с одного замороженного снимка существующих senses и composite domains. В течение эпохи новые senses не публикуются внутри worker. Вместо этого workers собирают candidate evidence.

После сведения всех shard:
1. reducer объединяет candidate occurrences и множество source documents;
2. проверяет глобальные пороги support_count и source_count;
3. рождает новые sense domains;
4. переносит наблюдения в canonical context members;
5. после этого выполняется evidence-gated promotion новых ordered-pair composites.

Новые смыслы и композиции доступны следующим эпохам. Это снимает гонки между workers и не позволяет локальному порядку документов создавать несовместимые смыслы.

Recursive composition остаётся фрактально-рекурсивной:
- простые surface domains — базовые единицы;
- повторяющаяся упорядоченная пара может породить composite domain;
- composite хранит ссылки на левый и правый дочерние домены;
- известная композиция повторно применяется рекурсивно;
- depth определяется историей роста графа, а не фиксированным числом слоёв;
- контекст строится на dyadic shells 1, 2, 4, 8, ... пока существуют позиции в последовательности.

В DG 0.2 не вводятся общий embedding width, фиксированный vocabulary, BPE-словарь, фиксированный context window или заранее заданное число уровней.

## 7. Сохранение сути RFS2

DG 0.2 не меняет формат RFS2 и не приписывает ему новые операции.

- RFS2 Archive (.rfs2) хранит итоговый HEL logical graph как поддерживаемый U8 tensor payload с metadata и digest.
- FamilyGraph sidecar фиксирует revision, parent revision, typed data references, archive integrity и compute-node contract.
- HEL DG 0.2 Multi-Process Executor — приложение/исполнитель HEL, а не встроенная возможность старого RFS2 Reader.
- Worker SQLite shards — временные вычислительные артефакты, а не новый .rfsrf формат.
- RFSRF1 REF по-прежнему означает точное повторное использование идентичного leaf; он не используется как семантическая ссылка.
- Никакие DOMAIN_REF, TRANSFORM или native compact compute операции не объявляются реализованными.

Итоговый путь остаётся: HEL graph → поддерживаемый .rfs2 tensor payload → FamilyGraph revision/provenance. Архивирование, семейная версия, чтение и исполнение остаются разными обязанностями.

## 8. Контроль целостности и восстановление

Канонический graph не изменяется во время обработки worker shards. Сведение всех shards проходит в одной SQLite-транзакции. При ошибке сведения транзакция откатывается; последний опубликованный RFS2 checkpoint остаётся исходной точкой.

Checkpoint создаётся только после:
- успешного завершения всех workers;
- успешного global merge;
- применения batch relation updates;
- promotion senses и composites;
- фиксации номера завершённой эпохи.

Остановка до границы эпохи не создаёт новый checkpoint. Временная папка worker shards сохраняется при ошибке для диагностики, но автоматическое продолжение с середины worker-файла не заявляется. Надёжный путь продолжения — предыдущий завершённый RFS2 checkpoint.

Важно для перехода с DG 0.1: частичная domain_graph.sqlite3 незавершённой эпохи не является RFS2 checkpoint и не может быть передана в --resume. Если DG 0.1 остановлен до первого checkpoint, его частичную папку следует сохранить отдельно, а DG 0.2 запускать в новом output directory с epoch 1. Если DG 0.1 успел завершить эпоху и создать latest.rfs2, DG 0.2 может продолжить от этого архива через --resume; параметр --epochs задаёт общее целевое число эпох, а не количество дополнительных эпох.

## 9. Настройки и ограничения

По умолчанию используется 8 процессов; допустимый диапазон — 1–8. Число workers дополнительно ограничивается количеством документов в train corpus. Данные не отправляются на GPU: DG 0.2 — CPU/SQLite executor, поэтому GTX 1650 не участвует в этом этапе.

Ускорение не гарантируется как линейное: staging, storage throughput, размер графа, Python overhead и последовательное сведение могут ограничивать масштабирование. Цель реализации — реальная параллельная обработка документов с единым reducer, а не обещание 8×.

## 10. Что DG 0.2 пока не реализует

- полный концептуальный онтологический слой и cross-language concept alignment;
- генерацию свободного текста;
- развитое причинное, временное и абстрактное рассуждение;
- автоматический split/merge/prune всего domain graph;
- native executor registration в общем RFS2 ComputeGraphRuntime;
- semantic DOMAIN_REF в RFSRF;
- доказанное масштабирование на восемь ядер и подтверждённое улучшение качества.

DG 0.2 — ускоренный исполнитель текущей ранней графовой обучающей схемы HEL Dynamic Growth, а не завершённое когнитивное ядро.
