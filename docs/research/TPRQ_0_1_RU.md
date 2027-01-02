# TPRQ 0.1 — экспериментальный предсказательный кодек остатков HEL

**Статус:** исследовательский прототип; не production codec и не новый стабильный on-disk формат RFS2.

## 1. Задача

HEL Fractal Text хранит часть обучаемых параметров как иерархии \`bit_node_residuals\` и \`context_node_residuals\`. TPRQ использует эту семантику. Он не применяет одну и ту же схему к произвольной матрице: сначала проверяет, можно ли представить дочерние остатки через их родителя и две составляющие sibling-pair.

Для пары дочерних векторов \(L,R\) определяются:

\[
M=(L+R)/2,\qquad D=(L-R)/2
\]

\(M\) — общая составляющая пары, \(D\) — контраст между левым и правым ребёнком. Для каждой составляющей строится отдельный поканальный affine predictor от уже восстановленного родителя \(P\):

\[
\hat M=a_M\odot P+b_M,\qquad
\hat D=a_D\odot P+b_D
\]

Квантованию подлежат только ошибки:

\[
E_M=M-\hat M,\qquad E_D=D-\hat D
\]

Восстановление:

\[
\tilde L=(\hat M+Q(E_M))+(\hat D+Q(E_D))
\]
\[
\tilde R=(\hat M+Q(E_M))-(\hat D+Q(E_D))
\]

Так как родитель сам может быть приближённо восстановлен, кодирование идёт сверху вниз: следующий уровень предсказывается от декодированного родителя, а не от недоступного исходного родителя.

## 2. Выбор представления

Для каждого уровня проверяются два варианта:

1. \`direct\`: независимое поканальное кодирование всего дочернего уровня.
2. \`predictive\`: affine prediction common/contrast + квантованные ошибки + необязательный прямой код для нечётнего последнего узла.

Кандидат \`predictive\` принимается только если одновременно:
- фактическая реконструкция всего уровня укладывается в \`max_relative_rmse\`;
- его оценочная полная стоимость меньше \`direct\`.

Иначе остаётся \`direct\`. Поэтому поиск предсказуемости не ухудшает размер относительно direct baseline внутри самого TPRQ encoder.

## 3. Остаточное кодирование

Прототип выбирает 2, 4 или 8 бит для каждого residual plane по абсолютному RMSE-бюджету, выраженному относительно RMS исходного уровня. Это ключевой момент: малая ошибка предсказания может получить 2 бита, даже если исходный уровень потребовал бы 8 бит.

- 2-bit plane использует трёхуровневый алфавит \(-1,0,+1\).
- 4-bit и 8-bit planes имеют escape-код для редких выбросов.
- Escape-значения записываются с исходной F32 точностью.
- Масштабы задаются отдельно по каналам.
- Если ни одна из битностей не укладывается в абсолютный error budget, plane хранится как F32.

Это нижний уровень остаточного кодирования, а не сущность нового метода: специфическая часть TPRQ — дерево-предсказание и преобразование sibling pair в common/contrast до квантования.

## 4. Область применения в HEL

\`encode_hel_state_dict()\` квантирует только:
- \`context_node_residuals.*\`
- \`bit_node_residuals.*\`

Все остальные параметры копируются без изменений. Это позволяет отдельно исследовать наиболее структурные группы и не смешивать эксперимент с изменением базового оператора HEL.

Модуль \`rfs2/tprq.py\` — NumPy-only reference encoder/decoder. \`experiments/hel_tprq_benchmark.py\`:
- \`--synthetic\` запускает воспроизводимый HEL-shaped synthetic benchmark и unstructured control;
- \`--checkpoint <file.rfs2>\` загружает настоящий HEL Fractal checkpoint, строит candidate в памяти, сравнивает first-step logits/KL и greedy bytes на одном prompt.

Пример реального checkpoint:

\`\`\`bash
python experiments/hel_tprq_benchmark.py --checkpoint path/to/best.rfs2 --max-relative-rmse 0.02 --prompt "Тест" --new-bytes 16 --report tprq-report.json
\`\`\`

Синтетический benchmark:

\`\`\`bash
python experiments/hel_tprq_benchmark.py --synthetic --max-relative-rmse 0.02 --report tprq-synthetic.json
\`\`\`

## 5. Что пока НЕ сделано

- Нет записи TPRQ как нового quantized parameter descriptor внутрь \`.rfs2\`.
- Нет модификации \`load_fractal_rfs2()\` или HEL model loader.
- Нет fused CPU/CUDA kernel и нет claim о более быстрой генерации.
- Нет обучения predictor-коэффициентов; сейчас они оцениваются аналитически на checkpoint.
- Нет валидации качества на документно-раздельных RU/EN/ZH наборах реального обученного HEL checkpoint.
- Синтетический benchmark намеренно создаёт parent/child correlation и доказывает механику, а не полезность на обученных весах.

Следующий gate — запуск \`--checkpoint\` на реальном обученном HEL checkpoint, сохранение report, затем проверка full validation/test windows. Только после этого следует проектировать archive descriptor и runtime integration.

## 6. Интерпретация результатов

Сравниваются:
- исходные F32 tensor bytes;
- estimated TPRQ payload bytes;
- direct adaptive-quantized baseline bytes;
- relative RMSE по уровням;
- число predictive/direct уровней;
- на real checkpoint — KL, logit RMSE и совпадение greedy byte IDs.

\`estimated_payload_bytes\` включает коды, scales, escape side tables, predictor arrays и небольшую allowance на descriptors; он исключает общий \`.rfs2\` header, manifest, index, chunk table и codec framing. Поэтому это оценка payload, а не размер готового архива.

TPRQ 0.1 — проверяемая экспериментальная гипотеза. Название и реализация не являются утверждением о мировой научной новизне; для такого утверждения отдельно требуется prior-art review.


## 7. Exact fallback для небольших групп

После TPRQ encode адаптер сравнивает полный payload группы с исходными F32 tensor bytes. Если predictive/direct representation с учётом predictor coefficients, scales, escape tables и descriptor allowance не меньше исходных F32 данных, группа сохраняется побитово без потерь. Поэтому служебные расходы не могут увеличить итоговый размер группы; такая группа отмечается в `exact_fallback_groups`.
