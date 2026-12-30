# EEG Studio v2 — исследовательская архитектура (P0/P1)

Реализовано в P1 (ПО, на симуляторе/FakeNpgBoard/тестах): §1–§5. Остальное — контракты на будущие этапы (помечено PLANNED).

## 1. Source / SampleBatch (`sources/base.py`)
`Source.pull() -> PullResult`. Старые поля `samples, lost, ended` сохранены; добавлено: `raw` (нативный dtype, пишется как есть),
`counters`, `counter_bits`, `host_mono_ns` (момент ПРИЁМА хостом), `epoch`, `connection_id`, `source_kind`, `gaps: [GapRecord(at, lost|None, certain, reason, epoch_changed)]`,
`duplicates`, `out_of_order`, `malformed`. `SourceInfo.raw_dtype` (NPG: uint16 счёты АЦП; симулятор: float32).
NPG: `CounterTracker` различает разрыв (известное число потерь), неоднозначность (пауза > 200 отсчётов по часам хоста, 8 бит не однозначны → новая эпоха, число потерь неизвестно), дубликаты, обратный ход, реконнект. Недостающие отсчёты НЕ подставляются. BLE wire protocol и UUID не менялись; `hardware_verified` не трогается.

## 2. Часы (`timing.py`)
Единая шкала записи — `time.monotonic_ns()` хоста; UTC — якорь в метаданных. Домены не смешиваются: host / browser (`performance.now`, `timeOrigin`, эпоха на загрузку страницы) / device (неизвестен). `ClockSync`: ping-pong по NTP-формуле, offset = медиана лучших по RTT, неопределённость = RTT/2 (граница сверяется тестом на известных синтетических часах), статусы ok/bad/stale/none, дрейф (ppm), ротация эпох. `SampleClock`: связь «время приёма ↔ индекс отсчёта» с неопределённостью и методом; вне окна/после разрыва — «неизвестно». Задержки BLE/АЦП/экрана не вводятся; rAF-подтверждение — программный прокси.

## 3. Хранилище v2 (`recfmt.py`, `storage.py`)
`chunks/cNNNNNN.bin` (little-endian, C-порядок (n, ch), неизменяемые) + `journal.jsonl` (события, разрывы, эпохи, sync, evaluator) + `commits.jsonl` (источник истины, строка = коммит с CRC32, sha256 куска, диапазон отсчётов, эпоха, водораздел журнала) + `manifest.json` (быстрый снимок) + `meta.json` (legacy-совместим). Порядок коммита: chunk fsync+replace → журнал fsync → строка коммита fsync → manifest atomic replace. Очередь ограничена (элементы и байты), переполнение = `WriterBackpressure`, запись прерывается явно. Чтение потоковое по кускам; `recover()` — отчёт, ничего не удаляет и не угадывает. Неподтверждённый хвост (≤ chunk_s данных + очередь) при сбое может быть потерян — нулевая потеря не обещается. Legacy `raw.npy/events.json/meta.json` читаются адаптером только на чтение (mmap), не конвертируются.
Сессия фиксирует `profile_id` и неизменяемый путь при старте; удаление активной записи отклоняется (`ACTIVE_DIRS`, API 409).

## 4. События (`events.py`)
Конверт v2: `run_id, profile_id (сервер), stream_epoch, event_id (идемпотентность), trial/phase, kind, provenance (observed|instructed|self_reported|system), label_domain, label_source, label_method, client{perf_ms, epoch, seq}, server_recv_mono_ns, client_time_on_server_ns ± uncertainty, sample_est ± uncertainty, timing=estimated|unknown`. Проверки: активная запись и run, чужой профиль/run (replay), тип/размер/частота, будущее время, дубликаты, порядок (помечается). События клавиатуры — только контракт: из сфокусированного поля студии, без текста, без глобального перехвата. Скрытая правда (target/seed) — `rec="evaluator"`, распознаватель получает только сигнал.

## 5. Разметка (приоритет владельца)
`label_source`: stimulus_displayed | physical_action | instructed_mental | user_confirmation | system. Заданное мысленное действие не выдаётся за содержимое мыслей. Подробно — `RESEARCH_PROTOCOLS.md`. Эксперименты пишут фазы как `provenance=instructed`; `render_ack` браузера (двойной rAF) пишется отдельной записью со ссылкой `ref_event_id`.

## 6. Состав этапов P2–P9 (на момент P0 — план; реализовано)
Dataset-манифесты и сплиты (P2/P7); stimulus-реестр и аудио-синхронизация, микрофон + faster-whisper (P3); локальный ML-реестр и worker (P7); output renderer (курсор, ползунок, текст, фигура) и безопасный интерфейс действий (P2/P4): рендереры проверки не вызывают Windows; реальные действия — только реестр `control/actions.py` с kill-switch и гейтами оборудования (без изменений).
