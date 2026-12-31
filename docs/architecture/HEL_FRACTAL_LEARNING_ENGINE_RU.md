# HEL Fractal Learning Engine 0.1 — прототип обучения

**Статус:** первый исполняемый исследовательский прототип; код добавлен в feature-ветку, обучение на пользовательской GTX 1650 ещё не выполнялось.  
**Назначение:** проверить обучаемость рекурсивного представления, в котором один композиционный оператор разделяется между узлами и масштабами, а отдельные узлы имеют собственные остатки.  
**Не является:** Transformer, BPE-языковой моделью, завершённым RFS2 Fractal Encoder/Decoder или доказательством интеллектуальных способностей.

## 1. Архитектурное решение

HEL Fractal 0.1 строится не как последовательность независимых плотных слоёв. Её вычислительное состояние — сбалансированное рекурсивное дерево:

1. Входной UTF-8 byte преобразуется в восемь упорядоченных двоичных листьев.
2. Общий FractalComposer объединяет пары листьев и формирует byte-node.
3. Тот же оператор объединяет byte-nodes в узлы контекста.
4. На каждом масштабе используется ссылка на один общий оператор, масштабная поправка и локальный остаток узла.
5. Кандидат следующего byte также строится тем же рекурсивным способом из двух базовых бинарных атомов.
6. Выход определяется сравнением состояния узла контекста с рекурсивно построенными byte-прототипами.

В модели отсутствуют:
- Transformer blocks;
- self-attention;
- BPE и фиксированный словарь токенов;
- обучаемые dense linear layers;
- Adam/AdamW и их моментные состояния.

Используются PyTorch autograd и categorical loss по 256 возможным значениям байта. Это учебный сигнал для эксперимента, а не утверждение, что вся модель является стандартной LLM.

## 2. Математика фрактального узла

Для упорядоченных дочерних состояний \(x_L\) и \(x_R\):

\[
z_i =
a_{L,i}\,\Pi_L(x_L)_i +
a_{R,i}\,\Pi_R(x_R)_i +
a_{C,i}\,\Pi_C(x_L \odot x_R)_i +
b_i + r_{s,i} + r_{n,i}
\]

\[
x_{\mathrm{parent}} = \tanh(z)
\]

Где:

- \(a_L,a_R,a_C,b\) — общие trainable параметры одного базового оператора;
- \(\Pi_L,\Pi_R,\Pi_C\) — фиксированные циклические перестановки каналов;
- \(r_s\) — residual конкретного масштаба;
- \(r_n\) — residual конкретного узла;
- \(\odot\) — покомпонентное произведение.

Один базовый оператор используется в битовом дереве каждого byte и в дереве контекста. Масштабные и узловые residuals позволяют локально адаптировать структуру, не создавая независимый оператор для каждого узла.

Это конечная самоподобная рекурсивная вычислительная структура. Математическая фрактальная размерность здесь не заявляется.

## 3. Фрактальное обучение

Оптимизатор называется **FractalGraphFlow** и не хранит Adam-подобные моменты или оценки дисперсии.

Для общих параметров:

\[
\theta_{t+1} = \theta_t - \eta \nabla_\theta L
\]

Для масштабных residuals:

\[
R_{s,t+1} =
R_{s,t} - \eta_r
\left(
\nabla_{R_s} L +
\lambda R_s +
\mu \Delta_s R_s
\right)
\]

Здесь \(\Delta_s\) — дискретный лапласиан по соседним уровням рекурсивной шкалы. Он связывает поправки соседних масштабов. Узловые residuals получают локальный градиент и штраф за избыточную энергию.

В целевой функции используются предсказания на всех рекурсивных масштабах: 1, 2, 4, 8, ..., 128 байт. Потери усредняются. Таким образом, модель учится продолжать текст не только из полного контекста, но и из каждого узла дерева.

## 4. Данные и отсутствие токенизатора

Вход — исходные UTF-8 bytes. Каждый byte — значение 0..255, разложенное на восемь бинарных листьев.

Новый BPE tokenizer не обучается и не используется. Старые BPE token streams и HEL-LM-Zero checkpoints не используются.

Data builder:
- читает отдельные UTF-8 .txt документы в raw/ru, raw/en, raw/zh;
- делит наборы на train/validation по целым файлам, без разделения частей одного документа между выборками;
- создаёт train_<lang>.u8 и val_<lang>.u8;
- записывает размеры, SHA-256 и список исходных файлов в metadata.

Для каждого языка требуется минимум два исходных .txt файла. Исходная структура соответствует прежнему корпусному layout data/raw/{ru,en,zh}, на который уже рассчитан исходный preparer.

## 5. Хранение модели

Каждый checkpoint — контейнер RFS2 2.0 с:
- tensor payloads обучаемых параметров;
- RFS2-FRACTAL-COMPUTE-GRAPH manifest в model metadata;
- узлами LEAF, DOMAIN_REF, TRANSFORM-семантикой и RESIDUAL-ссылками;
- train state, dataset manifest SHA-256 и split hashes;
- RNG state для продолжения обучения.

Точное уточнение: физические параметрические payloads первой версии записываются через существующий RFS2 Archive как отдельные tensor leaves. Новый универсальный .rfsrf DOMAIN_REF encoder для произвольных dense tensors здесь ещё не реализован. Фрактальность первой версии находится в нативной структуре обучаемой модели и её вычислении, а не в обещании, что любой массив уже сжимается фрактальным codec.

## 6. Установка и подготовка данных

Работать из корня репозитория. Подойдёт подготовленное Python 3.11 окружение с PyTorch и CUDA; дополнительные Python-пакеты сверх PyTorch/RFS2 не нужны.

PowerShell:

    $Repo = "$env:RFS2_REPO"
    if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
    $Python = Join-Path $Repo ".venv-hel311\Scripts\python.exe"
    Set-Location $Repo
    & $Python -m experiments.HEL_FRACTAL_01_BUILD_DATA --raw-dir "$Repo\experiments\hel_from_scratch_starter\data\raw" --out-dir "$Repo\experiments\hel_fractal_01\data" --val-fraction 0.05

Сборщик не перезаписывает готовые бинарные потоки без явного --overwrite. Он использует только raw .txt документы, не старые .bin и не tokenizer.json.

## 7. Запуск обучения с нуля

    $Repo = "$env:RFS2_REPO"
    if ([string]::IsNullOrWhiteSpace($Repo)) { throw "Set RFS2_REPO to the repository working directory." }
    $Python = Join-Path $Repo ".venv-hel311\Scripts\python.exe"
    Set-Location $Repo
    & $Python -u -m experiments.HEL_FRACTAL_01_TRAIN --config experiments\HEL_FRACTAL_01_GTX1650.json --data-dir experiments\hel_fractal_01\data --steps 20000 --output-dir experiments\hel_fractal_01\checkpoints 2>&1 | Tee-Object -FilePath experiments\hel_fractal_01\training.log

Профиль GTX 1650:
- context: 128 raw bytes;
- recursive width: 128;
- batch: 32;
- FP32;
- CUDA используется при доступности;
- raw byte streams переводятся в VRAM, если их суммарный размер для соответствующего split не превышает настроенный лимит 512 MiB; иначе используется CPU memory map и передача batch;
- evaluation/save: каждые 200 шагов.

Это стартовая конфигурация, не доказанный optimum. На GTX 1650 нет Tensor Cores; поэтому здесь не применяется FP16 как обязательное условие. При недостатке VRAM можно снизить batch до 16, не меняя архитектуру или контекст.

## 8. Продолжение обучения

Для продолжения используется именно latest.rfs2, а не best.rfs2, если требуется продолжить с последнего сохранённого шага:

    & $Python -u -m experiments.HEL_FRACTAL_01_TRAIN --config experiments\HEL_FRACTAL_01_GTX1650.json --data-dir experiments\hel_fractal_01\data --steps 40000 --resume experiments\hel_fractal_01\checkpoints\latest.rfs2 --output-dir experiments\hel_fractal_01\checkpoints 2>&1 | Tee-Object -FilePath experiments\hel_fractal_01\resume.log

--steps — конечный номер шага. При resume trainer требует совпадающий dataset metadata SHA-256 и совпадающую архитектуру. Случайные состояния CPU/CUDA восстанавливаются из RFS2 checkpoint. FractalGraphFlow не имеет моментного состояния, которое нужно отдельно восстанавливать.

## 9. Генерация

    & $Python -m experiments.HEL_FRACTAL_01_GENERATE --checkpoint experiments\hel_fractal_01\checkpoints\best.rfs2 --prompt "Начало текста" --max-new-bytes 128 --device auto

Параметр --max-new-bytes означает байты, не токены или символы. Многобайтовые UTF-8 символы при генерации могут временно отображаться как replacement characters до получения следующих байтов.

## 10. Известные ограничения и критерии следующего этапа

Этот прототип предназначен для первого исследования trainability, а не для заявления о готовом интеллектуальном помощнике.

Пока не реализованы:
1. автоматическое изменение топологии графа во время обучения (split/merge/rewrite);
2. поиск DOMAIN_REF-кандидатов между произвольными параметрическими блоками;
3. универсальный lossless/controlled-loss fractal encoder/decoder для произвольных весов;
4. native GPU kernels, выполняющие общие dense operators непосредственно над произвольными compressed weight expressions;
5. структурная память фактов, reasoning/critic и мультимодальность;
6. независимый acceptance corpus, не пересекающийся с train-документами на уровне происхождения.

Первая гипотеза, которую нужно проверить: может ли общий рекурсивный оператор с масштабными и локальными residuals обучаться на многоязычном корпусе, снижая multi-scale byte continuation loss.

Обязательные измерения:
- validation loss отдельно для RU/EN/ZH и для каждого масштаба;
- bytes/sec и wall-clock;
- peak VRAM/RAM;
- число уникальных параметров;
- энергия локальных и масштабных residuals;
- генерация на отложенных документах;
- сохранение/восстановление RFS2 checkpoint.

Снижение byte loss само по себе не доказывает понимание, reasoning или преимущество фрактальности. Нужны сравнимые экспериментальные baseline и независимые задачи. Тесты в рамках добавления прототипа не создавались и не запускались; GPU training в этой среде не выполнялся.
