# TPRQ как параметрический слой HEL в RFS2

## Статус

Ветка исследования содержит экспериментальную интеграцию TPRQ 0.1 в HEL checkpoint. Базовый формат контейнера остаётся **RFS2 2.0**: новые magic/version/header flags не вводятся, RFS2Writer и RFS2Reader не форкаются.

Вариант хранения помечается в model.parameter_codec:

- обычные exact параметры HEL записываются как param.<state_dict_name> с dtype F32;
- квантованные context_node_residuals и bit_node_residuals записываются в один U8 tensor codec.tprq.payload;
- JSON descriptor задаёт layout planes, predictor coefficients, per-channel scales, packed codes, exact escape values и размеры;
- RNG tensors остаются самостоятельными state.rng.* U8 tensors.

Загрузка через hel.fractal_text.load_fractal_rfs2 сначала проверяет descriptor и RFS2 tensor hashes, затем декодирует TPRQ residual trees, сверяет имена и shapes с исполняемой моделью и передаёт восстановленные F32 tensors в обычный load_state_dict. Если parameter_codec отсутствует, используется прежний F32 loader без изменений.

## Конвертация

Команда для конвертации существующего F32 HEL checkpoint:

~~~powershell
python -m experiments.HEL_FRACTAL_02_TPRQ_RFS2 --source "input/model.rfs2" --output "output/model-tprq.rfs2" --max-relative-rmse 0.15 --report "output/tprq-archive-report.json"
~~~

Конвертер:
1. проверяет исходный архив через RFS2Reader.verify_all();
2. декодирует исходную модель и RNG;
3. кодирует только HEL residual trees; остальные параметры оставляет exact;
4. записывает новый RFS2 во временный файл;
5. проверяет весь архив, загружает его обратно через HEL loader, сверяет exact параметры, RNG и logits;
6. публикует конечный файл атомарной заменой только после успешной проверки.

Продолжение обучения возможно непосредственно из TPRQ RFS2 через HEL_FRACTAL_02_CONTINUE_TRAIN.py. При последующем сохранении обычный training writer записывает развёрнутые F32 tensors, то есть continuation не продолжает накапливать quantization error от шага к шагу.

## Результаты и ограничения

На реальном RSD HEL checkpoint TPRQ in-memory evaluation проверила RMSE budgets 2–30%. 15% — текущая консервативная рабочая точка: parameter payload 47,748 bytes вместо 94,724 F32 parameter bytes (1.984x); на 384 независимых test windows top-1 совпал в 100%, KL около 9.2e-9, relative logit RMSE около 2.97e-5, а greedy и raw-sampled generation совпали с F32 baseline на четырёх prompt.

Эти числа относятся к параметрическому payload in-memory codec, не к размеру готового RFS2 файла. Реальный размер контейнера публикуется отдельно отчётом HEL_FRACTAL_02_TPRQ_RFS2.py; в нём учитывается manifest, tensor index, chunking и DEFLATE.

TPRQ не улучшает языковую модель: оно сохраняет поведение источника в пределах выбранной ошибки. Если исходная модель коллапсирует в повторяющуюся «а», quantized archive сохранит тот же коллапс. Для генерации качества это не способ лечения.

## Совместимость и безопасность

- Старые F32 HEL checkpoints остаются валидны и загружаются прежним путём.
- Архив без известного parameter_codec не трактуется как TPRQ.
- TPRQ descriptor имеет явные codec/version tags; неизвестная версия отклоняется.
- Декодирование сверяет группу, число уровней, точные shapes и tensor inventory с живой моделью.
- Segments проверяются на границы, dtype, nbytes, overlap, gaps и trailing bytes.
- Exact параметр tensors и RNG state отдельно защищены контрольными суммами RFS2.
- Это экспериментальная модельная схема поверх RFS2 2.0, а не новый общий codec для произвольных RFS2 файлов.
