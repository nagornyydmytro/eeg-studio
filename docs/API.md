# Локальный API

<!-- Создано scripts/gen_api_docs.py из кода. Не править вручную. -->

API служит только интерфейсу студии на этом же компьютере. Он не публичный и может меняться без предупреждения. Устройство в целом: [ARCHITECTURE.md](ARCHITECTURE.md).

## Общие правила

- Адрес `http://127.0.0.1:8765`; порт меняет переменная `EEG_STUDIO_PORT`. Из сети сервер недоступен.
- Каждому запросу к `/api` нужен заголовок `X-EEG-Token`. Ключ создаётся при запуске и вписан в страницу `/`. Без него ответ 403.
- `Host` и `Origin` должны быть нашими. Изменяющие запросы с телом принимаются только как `application/json`, до 64 МБ, с объявленной длиной.
- Ошибка: код 4xx и `{"detail": "текст"}`. Код 409: сейчас нельзя, например идёт запись. Код 428: сначала нужна подготовка опыта.
- «Поля» — ключи JSON, которые читает сам обработчик; часть вложенных полей проверяется глубже и здесь не видна. `?имя` — параметр адреса.
- Живые данные идут по WebSocket `/ws?token=…`, см. конец страницы. Клиент туда ничего не посылает.
- «Тело целиком»: обработчик передаёт весь JSON дальше, поля проверяются там.

## Состояние

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/state` | — | Полное состояние студии: источник, запись, опыт, модель, управление, участники |

## Профили

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/profiles` | — | Список участников |
| POST | `/api/profiles` | `name` | Создать участника |
| PATCH | `/api/profiles/{pid}` | `name` | Переименовать участника |
| DELETE | `/api/profiles/{pid}` | — | Удалить участника вместе с записями |
| POST | `/api/profiles/switch` | `id` | Выбрать участника |

## Источник

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| POST | `/api/source` | `kind`, `session_id`, `address`, `options`, `device` | Подключить источник: симулятор, плата, повтор записи или отключить |
| GET | `/api/devices` | — | Виды устройств, их возможности и состояние проверки |
| POST | `/api/devices/scan` | `device` | Найти устройства выбранного вида |
| POST | `/api/lsl/outlet` | `on` | Передавать сигнал другим программам через LSL |
| GET | `/api/ble/scan` | — | Найти платы рядом |
| POST | `/api/sim/param` | `key`, `value` | Параметр симулятора |
| POST | `/api/sim/disconnect` | `seconds` | Имитировать обрыв связи |
| POST | `/api/sim/artifact` | `kind` | Имитировать помеху |
| POST | `/api/pause` | `paused` | Остановить или продолжить показ сигнала |
| POST | `/api/filter` | тело целиком | Фильтр для показа; исходный сигнал не меняется |
| POST | `/api/positions` | `positions` | Позиции электродов на каналах |

## Запись

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| POST | `/api/record/start` | `diagnostic`, `title` | Начать запись |
| POST | `/api/record/stop` | — | Закончить запись |
| POST | `/api/events` | тело целиком | Событие от страницы с её временем |

## Neural Typing

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/typing` | — | Режимы раздела «Печать» |
| POST | `/api/typing/corpora` | `name`, `lang`, `text` | Добавить свой набор слов |
| DELETE | `/api/typing/corpora/{cid}` | — | Удалить свой набор слов |

## Управление (непрерывное слежение, песочница)

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/tracking` | — | Задачи плавного слежения |
| POST | `/api/tracking/start` | `mode` | Начать задачу слежения |
| POST | `/api/tracking/train` | `sessions`, `win_s`, `step_s`, `lag_s` | Обучить регрессор слежения |
| POST | `/api/tracking/apply` | `model_id` | Включить регрессор в проверочном режиме |
| GET | `/api/sandbox` | — | Состояние песочницы управления |
| POST | `/api/sandbox/reset` | — | Сбросить песочницу |
| GET | `/api/control/allowed/{study_id}` | — | Что разрешено применять для исследования |

## Изображения, поиск, геометрия

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/assets` | — | Изображения для опытов |
| POST | `/api/assets` | `spec`, `name`, `category`, `identity`, `data`, `license` | Добавить изображение с лицензией |
| DELETE | `/api/assets/{aid}` | — | Удалить изображение |
| GET | `/api/assets/{aid}/file` | — | Файл изображения |
| POST | `/api/assets/split` | `ids`, `mode`, `test_frac`, `seed` | Разделить изображения на обучение и проверку |
| POST | `/api/vision/run_assets` | `overrides`, `seed` | Начать показ набора изображений |
| POST | `/api/vision/retrieval` | `sessions`, `asset_for_class`, `mode`, `seed`, `n_perm`, `average_k`, `encoder_id` | Поиск показанного изображения по сигналу |
| POST | `/api/vision/single_vs_average` | `sessions`, `ks`, `n_perm` | Одиночные ответы против усреднённых |
| POST | `/api/vision/attributes` | `sessions`, `seed` | Предсказание признаков изображения |
| POST | `/api/vision/transfer` | `perception`, `imagery` | Перенос с просмотра на представление |
| GET | `/api/stimuli/check` | `?spec` | Проверить стимул: частота вспышек, движение, громкость |

## Звук

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/audio_stim/preview` | `?spec` | Предпрослушивание стимула: WAV с ограниченной громкостью и плавными краями |
| POST | `/api/audio_stim/trf` | `sessions`, `tmin`, `tmax` | Связь сигнала с огибающей звука (TRF) |

## Наборы, отчёты, копии

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/datasets` | — | Наборы записей |
| POST | `/api/datasets` | `name`, `sessions`, `split`, `notes` | Собрать набор с разделением на обучение и проверку |
| GET | `/api/datasets/{did}/verify` | — | Сверить записи набора с отпечатками |
| GET | `/api/reports` | — | Исследовательские отчёты |
| GET | `/api/reports/{rid}` | — | Один исследовательский отчёт |
| POST | `/api/reports` | `result`, `dataset_id`, `kind`, `title`, `params` | Сохранить исследовательский отчёт |
| GET | `/api/backups` | — | Резервные копии |
| POST | `/api/backups` | `label` | Сделать копию участника |
| POST | `/api/backups/verify` | `name` | Проверить копию |
| POST | `/api/backups/restore` | `name` | Восстановить копию как нового участника |

## Нейросети и долгие задачи

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/nets` | — | Нейросети и состояние дополнительного окружения |
| POST | `/api/jobs` | `kind`, `sessions`, `arch`, `epochs`, `seed`, `device`, `pretrain`, `ks`, `old`, `new` | Долгая задача в фоне: net_train \| net_benchmark \| few_shot \| continual |
| POST | `/api/jobs/{jid}/cancel` | — | Остановить долгую задачу |
| GET | `/api/jobs/{jid}` | — | Ход и итог долгой задачи |
| POST | `/api/typing/start` | `mode` | Начать сеанс печати |
| POST | `/api/typing/pause` | `on` | Пауза сеанса печати |
| POST | `/api/typing/finish` | `abort` | Закончить сеанс печати |
| POST | `/api/typing/answer` | `value`, `word` | Ответ участника на догадку |
| GET | `/api/typing/sessions` | — | Сеансы печати |
| POST | `/api/typing/train` | `sessions`, `task`, `params` | Обучить модель печати |
| GET | `/api/typing/checks/{mid}` | — | Проверки модели печати |
| POST | `/api/typing/decoders` | `sessions`, `win_s` | Только EEG, только текст и вместе на одних и тех же испытаниях |
| POST | `/api/typing/compare` | `by_mode`, `task`, `params` | Сравнить модели: сигнал, текст, вместе |
| POST | `/api/typing/transfer` | `model_id`, `sessions` | Перенос между режимами печати |
| GET | `/api/typing/apply` | — | Состояние применения модели печати |
| POST | `/api/typing/audio` | `data`, `mime` | Аудиофрагмент: принимается только пока идёт исследование «Чтение вслух» с включённым микрофоном |
| GET | `/api/time/ping` | — | Отметка времени сервера для сверки часов |
| POST | `/api/time/sync` | `client_epoch`, `time_origin_ms`, `observations` | Записать сверку часов страницы и сервера |
| POST | `/api/marker` | `label` | Поставить метку в запись |

## Голос

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/voice` | — | Состояние озвучки и список фраз |
| GET | `/api/voice/file/{key}` | — | Звуковой файл фразы |
| POST | `/api/voice/generate` | — | Озвучить недостающие фразы отдельной программой; только по кнопке |

## Участники

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/consent` | — | Текст согласия |
| POST | `/api/profiles/{pid}/consent` | `given` | Дать или отозвать согласие |
| POST | `/api/profiles/{pid}/archive` | `archived` | Убрать участника в архив или вернуть |
| GET | `/api/profiles/{pid}/summary` | — | Сколько данных у участника: видно до удаления и без переключения на него |
| GET | `/api/profiles/{pid}/card` | — | Сводка участника по готовым отчётам; сигнал записей не читается |
| GET | `/api/about` | — | Сведения о программе и плате |

## Полигон

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/playground` | — | Состояние полигона |
| POST | `/api/playground/start` | `source`, `scene` | Начать управление на полигоне |
| POST | `/api/playground/scene` | `scene` | Выбрать задачу полигона |
| POST | `/api/playground/mark` | `value` | Порог мышц вручную: доля пути от расслабления к сжатию |
| POST | `/api/playground/seen` | `k`, `perf_ms`, `sync` | Страница отрисовала обновление лампы: измерение задержки контура (HW-06a) |
| POST | `/api/playground/stop` | — | Остановить полигон |
| POST | `/api/playground/sim` | `act`, `on` | Имитировать действие для симулятора |

## Нейрофидбэк

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/nf/state` | `?montage` | Нейрофидбэк: подбор ритма, проверки, живой ход |
| POST | `/api/nf/demo` | `what` | Начать живую лампу от ритма: свой ритм или правило чужой программы |
| POST | `/api/nf/stop` | — | Остановить живую лампу |
| POST | `/api/nf/sim` | `on` | Управлять ритмом симулятора |

## Проверка платы

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/hw` | — | Проверка платы: ход, история, прогноз аккумулятора |
| POST | `/api/hw/start` | `confirm`, `pins`, `kind` | Начать проверку входов, A5P, связи или тест на 4 часа |
| POST | `/api/hw/act` | `do`, `pin` | Шаг мастера: повторить, пропустить, дальше |
| POST | `/api/hw/stop` | — | Остановить проверку платы и сохранить отчёт |
| GET | `/api/hw/reports/{rid}` | — | Отчёт проверки платы и его целостность |
| GET | `/api/hw/reports/{rid}/file` | — | Скачать отчёт проверки платы |

## Карточки и подготовка

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/guides` | — | Карточки опытов, схемы подключения, правила безопасности |
| GET | `/api/prep` | `?protocol` | Состояние подготовки опыта |
| POST | `/api/prep/confirm` | `protocol`, `montage`, `safety` | Подтвердить подключение и безопасность |
| GET | `/api/prep/signal` | — | Проверка сигнала перед опытом |
| GET | `/api/mi/state` | `?montage`, `?protocol` | Эксперимент с лампой: что уже сделано участником и какой этап следующий |
| POST | `/api/mi/stop` | — | Остановить свободное управление лампой |
| POST | `/api/board/connect` | — | Найти и подключить плату одним действием |

## Отчёты

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/results/{sid}` | — | Отчёт по записи |
| GET | `/api/results/{sid}/image` | — | Готовое изображение отчёта; если его ещё нет или отчёт изменился, оно рисуется сейчас |
| POST | `/api/results/{sid}/image` | — | Нарисовать отчёт заново |
| GET | `/api/results/{sid}/pdf` | — | Отчёт в PDF |
| GET | `/api/results/{sid}/csv` | `?part` | Показатели или испытания в CSV |

## Сравнение записей

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/compare` | `?people` | Записи, которые можно сравнить |
| POST | `/api/compare` | `items`, `people` | Сравнить записи |

## Дневник состояния

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/diary` | — | Дневник самочувствия |
| POST | `/api/diary` | `session`, `day` | Добавить запись в дневник |
| DELETE | `/api/diary/{eid}` | — | Удалить запись дневника |
| POST | `/api/results/{sid}/verify` | — | Воспроизводимость: расчёт заново из сырых данных должен дать тот же отпечаток |
| POST | `/api/results/{sid}/setup` | `montage`, `note` | Дописать схему подключения к старой записи |
| GET | `/api/history` | — | История участника: отчёты считаются для всех завершённых записей экспериментов, у которых их ещё нет |
| GET | `/api/people/compare` | `?protocol` | Сравнение участников по готовым отчётам |
| GET | `/api/history/export` | — | История результатов в CSV |

## Графики записей

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/viz/{sid}/info` | — | Графики записи: каналы, этапы, условия |
| GET | `/api/viz/{sid}/trace` | `?a`, `?b`, `?n`, `?lo`, `?hi`, `?env` | Сигнал участка, сжатый до ширины экрана |
| GET | `/api/viz/{sid}/tf` | `?a`, `?b`, `?ch`, `?n` | Спектрограмма участка |
| GET | `/api/viz/{sid}/spectra` | `?a`, `?b` | Спектры заданий или участка с 95 % интервалом |
| GET | `/api/viz/{sid}/quality` | — | Качество контакта по времени |
| GET | `/api/viz/{sid}/erds` | — | Ослабление и усиление ритмов по заданиям |
| GET | `/api/viz/{sid}/heart` | — | Удары и интервалы между ними |
| GET | `/api/viz/{sid}/erp` | — | Средний ответ на начало задания и ответ в каждом задании |
| GET | `/api/viz/{sid}/dist` | — | Мощность ритмов по заданиям и разница условий |
| GET | `/api/viz/{sid}/connect` | — | Связность каналов |
| GET | `/api/viz/{sid}/models` | — | Модели, которые подходят к записи |
| GET | `/api/viz/{sid}/classifier` | `?model` | Решения модели на записи |
| POST | `/api/viz/overlay` | `sessions` | Спектры нескольких записей вместе |

## Научная база

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/research/topics` | — | Темы исследований с выводами обзоров, повторяемостью и доступностью на плате |
| GET | `/api/research/datasets` | — | Реестр открытых наборов ЭЭГ и их совместимость с платой |
| GET | `/api/research/refs` | — | Проверенные научные источники |
| GET | `/api/research/sample/{sid}` | — | Место показателей отчёта в открытой исследовательской выборке или причина отказа |

## Прочее

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/demo` | — | Есть ли демонстрация и ход её подготовки |
| POST | `/api/demo/start` | — | Готовая демонстрация открывается сразу, иначе начинается подготовка |
| POST | `/api/demo/cancel` | — | Прервать подготовку демонстрации |
| POST | `/api/demo/exit` | `remove` | Выйти из демонстрации, по желанию удалить её |
| GET | `/api/firmware` | — | Мастер прошивки: плата на кабеле, ход работы, копии памяти |
| POST | `/api/firmware/fetch` | — | Скачать официальную программу платы и esptool, сверить контрольные суммы |
| POST | `/api/firmware/check` | — | Узнать программу на плате и сохранить копию памяти; плата не меняется |
| POST | `/api/firmware/stop` | — | Остановить скачивание или чтение; запись не прерывается |
| POST | `/api/firmware/write` | `confirm`, `target` | Записать официальную программу или копию этой же платы; нужны все подтверждения |
| GET | `/api/language` | — | Язык студии и список языков |
| POST | `/api/language` | `language` | Язык общий для всей студии |
| GET | `/api/language/missing` | — | Строки, для которых перевода не нашлось (для проверок перевода) |

## Эксперименты

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/experiments` | — | Каталог протоколов |

## Research Workbench

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/studies` | — | Каталог исследований |
| GET | `/api/studies/{sid}` | — | Одно исследование с его записями и моделями |
| POST | `/api/studies/custom/validate` | тело целиком | Проверить свой опыт до сохранения |
| POST | `/api/studies/{sid}/train` | `sessions`, `win_s`, `step_s` | Обучить модель исследования |
| POST | `/api/studies/{sid}/check` | `model_id`, `control_sessions`, `activate` | Проверка выбранной СОВМЕСТИМОЙ модели: сохранённая независимая оценка + (для образов) существующая проверка на контрольных записях |
| POST | `/api/studies/{sid}/run` | `realtime_check`, `model_id`, `overrides`, `record`, `seed`, `expect_digest` | Запуск эксперимента исследования; для слепой проверки образов нужна совместимая модель (выбирается явно) |
| POST | `/api/experiments/start` | `id`, `custom`, `overrides`, `record`, `seed`, `realtime_check`, `expect_digest` | Начать опыт |

## Мысленные образы

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/imagery/checks` | — | Слепые проверки образов |
| GET | `/api/ml/roadmap` | — | Доступные виды моделей |
| POST | `/api/models/{mid}/control` | `sessions` | Привязать модель к виртуальному управлению |
| GET | `/api/models/{mid}/control` | — | Привязки модели |
| POST | `/api/experiments/pause` | `paused` | Пауза опыта |
| POST | `/api/experiments/stop` | — | Остановить опыт |

## Записи

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/sessions` | — | Записи участника |
| GET | `/api/sessions/{sid}` | — | Паспорт и события записи |
| GET | `/api/sessions/{sid}/signal` | `?start`, `?duration`, `?buckets` | Отрезок сигнала |
| GET | `/api/sessions/{sid}/spectrogram` | `?channel`, `?max_cols` | Спектрограмма |
| GET | `/api/sessions/{sid}/bands` | — | Мощность диапазонов |
| DELETE | `/api/sessions/{sid}` | — | Удалить запись |
| POST | `/api/sessions/{sid}/recover` | — | Восстановить прерванную запись |
| GET | `/api/sessions/{sid}/export` | `?format` | Выгрузить запись |
| POST | `/api/import/file` | `path`, `title`, `license`, `source` | Импорт файла EDF, BDF, BrainVision, EEGLAB или XDF |
| POST | `/api/import/csv` | `fs`, `path`, `title`, `license`, `source`, `unit`, `columns` | Импорт таблицы: частота, единица, столбцы |
| POST | `/api/import/edf` | `path`, `title`, `license`, `source` | Импорт EDF с этого компьютера |
| POST | `/api/import/bids` | `path`, `title`, `license`, `source` | Импорт папки BIDS |
| POST | `/api/import/counts` | `path`, `fs`, `scale_uv_per_count`, `title`, `license`, `source` | Импорт сырых отсчётов |
| GET | `/api/import/moabb` | — | Доступен ли импорт MOABB |
| POST | `/api/import/moabb` | `path`, `title`, `license`, `source` | Импорт локальной выгрузки MOABB |
| POST | `/api/import` | `path`, `title`, `license`, `fs` | Импорт CSV (Chords) или NPZ |

## Replay

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| POST | `/api/replay` | `seek`, `paused`, `speed`, `loop` | Повтор записи: пауза, скорость, место |

## Обучение

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| POST | `/api/train` | `sessions`, `win_s`, `step_s` | Начать обучение модели |
| GET | `/api/train/state` | — | Ход обучения |
| GET | `/api/train/result` | — | Итог обучения |
| GET | `/api/models` | — | Модели участника |
| GET | `/api/models/{mid}` | — | Паспорт и оценка модели |
| POST | `/api/model/load` | `id` | Выбрать модель |

## Управление Windows

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/control/actions` | — | Реестр разрешённых действий |
| GET | `/api/control/state` | — | Состояние управления |
| POST | `/api/control/binding` | `class_id`, `action`, `params`, `threshold`, `debounce`, `cooldown_s` | Привязать действие к команде |
| DELETE | `/api/control/binding/{class_id}` | — | Убрать привязку |
| POST | `/api/control/mode` | `real_enabled`, `test_mode`, `confirm` | Режим управления; реальный закрыт проверками сервера |
| POST | `/api/control/kill` | — | Аварийная остановка |

## Обслуживание

| Метод | Путь | Поля и параметры | Что делает |
|---|---|---|---|
| GET | `/api/maintenance` | — | Состояние обслуживания |
| POST | `/api/maintenance/backup` | — | Копии всех участников сейчас (в том же порядке, что и ежедневные) |
| POST | `/api/maintenance/recovered/ack` | — | Скрыть сообщение о спасённой записи |
| GET | `/api/maintenance/diagnostics` | — | Диагностика без имён и сигнала |
| GET | `/api/maintenance/versions` | — | Доступные версии программы |
| POST | `/api/maintenance/version` | `ref`, `confirm` | Сменить версию: отдельная программа остановит студию, скопирует данные, переключит файлы и запустит снова |
| POST | `/api/maintenance/shutdown` | — | Закрыть студию |

## Поток `/ws`

После подключения приходит `hello` с полным состоянием. Дальше идут кадры двух видов.

- **Двоичный:** заголовок из четырёх `uint32` (номер первого отсчёта, число отсчётов, число каналов, 0) и `float32` по порядку «отсчёт, канал». Это сигнал после фильтра показа, а не исходный.
- **JSON** с полем `type`: `body`, `error`, `exp_advice`, `exp_autopause`, `exp_state`, `hello`, `hw`, `imagery_check_done`, `imagery_trial`, `language`, `link`, `marker`, `mi`, `nf`, `packet_loss`, `people`, `playground`, `positions`, `prediction`, `profile`, `quality`, `recording_failed`, `recording_saved`, `regression`, `replay_end`, `replay_pos`, `report_image`, `source`, `spectrum`, `stream`, `train`, `typing_state`.
