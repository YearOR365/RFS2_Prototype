# DialogSum-RU: следующий этап продолжения обучения HEL

## Источник

- Hugging Face: [d0rj/dialogsum-ru](https://huggingface.co/datasets/d0rj/dialogsum-ru)
- Лицензия в карточке русской копии Hugging Face: MIT.
- Лицензия оригинального проекта DialogSum: CC BY-NC-SA 4.0; авторы оригинала указывают, что права на диалоги принадлежат их создателям.
- Лицензионный конфликт: MIT-тег русской копии не устраняет автоматически ограничения upstream-набора. В HEL provenance фиксируются обе декларации, а для осторожного обращения принимается CC BY-NC-SA 4.0 до уточнения от правообладателей.
- Эта кампания предназначена только для некоммерческого внутреннего исследования. Не распространять исходный набор, производные датасеты или веса модели без отдельной проверки лицензионных условий; применимость share-alike к весам модели юридически не определена здесь.
- Формат: Parquet.
- Язык: русский; карточка указывает, что данные переведены с английского через Google Translate, поэтому возможны ошибки перевода.
- Официальные split: train — 12 460 диалогов, validation — 500, test — 1 500; всего 14 460.

Загрузчик проверяет SHA-256 каждого из трёх файлов, чтобы изменения удалённой ветки \`main\` не проходили незаметно.

## Как HEL использует записи

Каждый исходный диалог порождает две задачи с одним контекстом:

1. краткое резюме диалога;
2. формулировка основной темы одной фразой.

Полный официальный train содержит 24 920 целевых примеров до дедупликации. Отбор по размеру или случайная подвыборка не применяются.

## Разделение данных

- Все 12 460 официальных train-диалогов используются для обучения.
- Все 500 validation-диалогов сохраняют официальный validation-статус. Их ответы не попадают в training windows.
- Все 1 500 test-диалогов преобразуются в отдельный \`dialogsum_test_tasks.jsonl\` и не включаются в RFS2 training dataset. Этот файл нужен для будущей независимой оценки.

Для новых записей preparer уважает явное поле \`_hel_split\` и блокирует утечку одинакового prompt между train и validation.

## Сохранение предыдущего обучения

Перед созданием новой Dataset revision загрузчик читает последнюю Dataset revision RFS2 и реконструирует записи по сохранённым byte tokens, offsets, answer ranges, source indices и split IDs. Исходные prompts и ответы сохраняются побайтно; прежние source groups и train/validation назначения переносятся в новую составную Dataset revision.

DialogSum становится последним источником в source manifest. Существующая curriculum policy поэтому использует все его train windows как основной корпус и сохраняет source/length-stratified replay прежних источников. Веса модели, optimizer state и RNG не переинициализируются: переход делает Trainer через \`--resume --allow-dataset-transition\`.

Загрузчик проверяет latest RFS2 revision до скачивания и отказывается повторно импортировать DialogSum, если его provenance уже присутствует. Повторный запуск поверх уже объединённого набора не является новой кампанией: используй существующую revision, не загружай этот источник второй раз.

Автоматический batch-подбор включён профилем GTX 1650: `batch_size=0`, верхняя граница `auto_batch_max_size=128`. Trainer измеряет безопасные размеры батча на текущей модели и выбранной curriculum. **Не передавай `--batch-size`**, иначе явное значение CLI отключит авто-калибровку. Адаптивный рост использует измеренный профиль составного датасета и полную validation; `--max-growth-rounds 2` — верхний предел, а не обязательное число добавляемых блоков.

## Команды Windows

Из корня проекта:

\`\`\`powershell
$Python = ".\\.venv-hel311\\Scripts\\python.exe"

& $Python -m pip install pyarrow
# Запускать один раз, только если DialogSum ещё отсутствует в latest RFS2.
& $Python -u -m experiments.HEL_DOWNLOAD_DIALOGSUM_RU_RFS2

& $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 `
  --config ".\experiments\HEL_FRACTAL_INSTRUCT_GTX1650.json" `
  --resume `
  --allow-dataset-transition `
  --dataset-revision latest `
  --dataset-transition-epochs 1 `
  --dataset-transition-replay-ratio 0.25 `
  --growth-policy adaptive `
  --max-growth-rounds 2 `
  --growth-data-policy full-corpus `
  --device cuda
\`\`\`

Не удаляй существующие \`model_store\` или \`data_store\`: они нужны для продолжения той же Model Family и чтения предыдущей Dataset revision. Исходные Parquet и manifest сохраняются в \`datasets/raw/hel_dialogsum_ru\`.

## Границы интерпретации

DialogSum-RU — корпус для суммаризации и выделения темы диалога, а не универсальный русский чат-корпус. Переводная природа набора ограничивает выводы о качестве естественного русского языка. Teacher-forced validation сам по себе не доказывает свободную связность генерации; после обучения нужна отдельная оценка на сохранённом test-файле.
