# HEL Fractal 0.2: UTF-8-constrained roll-in и аудит output byte head

## Эксперимент

Источник данных — RSD, commit \`506c235531eaf8dc74303e36bed0f9448a509088\`. Split сделан по целым произведениям без пересечения документов:

- train: 8 произведений, 4,230,014 байт;
- validation: 3 произведения, 1,063,585 байт;
- test: 2 произведения, 429,894 байта.

Manifest SHA-256: \`5d1a47a06fb0b3c1dd6f58bca88858ace357616756a541860ae5fbfd7e4971c6\`.

Сравнивались два кандидата с одинаковыми начальными весами, seed, конфигурацией (context 128, width 128, 23,425 параметров), objective weights (teacher 0.25, root-focus 1.0, on-policy 1.0), 64-byte roll-in и 2,000 дополнительными шагами:

1. \`rootfocus64\`: обычный byte-level generated-suffix roll-in;
2. \`utf8rootfocus64\`: тот же процесс, но суффикс генерируется под UTF-8 DFA, и конец roll-in обязан совпадать с границей codepoint.

Для отбора использовалась только validation. Ranking метрика рассчитывается на общей unconstrained выборке: \`common_teacher_forcing_ce + 0.20 * common_unconstrained_on_policy_ce\`. Test split открывался только после выбора winner.

## Результаты validation

| Метрика | Обычный roll-in | UTF-8-constrained |
|---|---:|---:|
| Initial comparable score | 7.21481 | 7.21481 |
| Final comparable score | **6.30618** | 6.68403 |
| Общий teacher-forcing CE | **5.46207** | 5.69953 |
| Unconstrained on-policy CE | **4.22051** | 4.92252 |
| Внутренний on-policy CE | 4.22051 | **2.82894** |

UTF-8 вариант улучшил только внутреннюю метрику под DFA, но на общей unconstrained оценке оказался хуже на 5.99%. Поэтому его низкий constrained on-policy CE нельзя трактовать как лучшее предсказание обычных байтов: задача стала проще за счёт маскирования недопустимых классов и boundary-aligned sampling.

Обычный \`rootfocus64\` выбран по validation. На независимом test (384 окна из двух полностью отложенных произведений) он получил:

- teacher-forcing CE: 5.44505;
- root-focus CE: 4.15992;
- on-policy CE: 4.16020;
- comparable score: 6.27709.

Test не использовался при выборе кандидата.

## Генерация

Health filter не прошёл ни один вариант.

Для обоих:
- greedy generation: 1 уникальный codepoint, максимальная повторяющаяся серия — 96;
- raw sampled generation: 0% валидных UTF-8 продолжений;
- среднее число replacement characters на 192 байта raw sampling: 103.88 у обычного варианта и 155.50 у UTF-8-constrained.

DFA гарантирует корректную последовательность UTF-8 байтов только тогда, когда он включён в генератор; он не заставляет базовую модель научиться русским словам или смыслу. В частности, constrained sampling продолжает выдавать случайные/несвязные Unicode символы, а raw sampling остаётся невалидным.

## Диагностика output head

На 384 общих validation окнах top-1 предсказанием обоих кандидатов был байт \`208 = 0xD0\` в **384/384** случаев. Это ровно самый частый первый байт UTF-8 в корпусе, однако accuracy такой константной стратегии — лишь 30.21%.

Эмпирическая частота байтов в train даёт простой unigram baseline:

| Split | CE unigram, обученный на train |
|---|---:|
| Validation | 2.81340 |
| Test | 2.74391 |

У выбранной HEL-модели root-focus CE на test — 4.15992, то есть она проигрывает даже простой частотной модели на этом byte prediction измерении. Это более фундаментальная проблема, чем границы UTF-8.

Дополнительные признаки:
- mean predictive entropy обычного root head: 4.5815 nats (max для 256 классов — 5.5452);
- mean max probability: 0.0753;
- средняя попарная cosine similarity 256 byte prototypes: 0.6859;
- p99 попарной similarity: 0.9935;
- spectral effective rank не измеряется в этом прогоне отдельно, но геометрия прототипов остаётся заметно коррелированной.

На train byte 0xD0 занимает 30.90%, на validation — 30.72%, на test — 31.43%. Следовательно, константный \`0xD0\` argmax — не результат случайного перекоса одного split; модель выучила доминирующий unigram-класс, но не контекстное распределение следующих байтов.

## Вывод и следующий эксперимент

UTF-8-constrained roll-in отклонён как основной вариант: он ухудшил общую validation метрику и не улучшил генерацию.

Следующий приоритет — output byte distribution:
1. добавить в сравнительный benchmark статический train-unigram prior;
2. проверить инициализацию существующего \`byte_logit_bias\` значениями \`log P_train(byte)\`, сравнив с нулевой инициализацией;
3. измерять root CE, accuracy, calibration, KL и raw UTF-8 fraction на общих окнах;
4. не принимать вариант, пока CE хотя бы не приблизится к unigram baseline и генерация не пройдёт health filter.

Это диагностический исследовательский отчёт, а не утверждение о пригодности HEL для языковой генерации.
