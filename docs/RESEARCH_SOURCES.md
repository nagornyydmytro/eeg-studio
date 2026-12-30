# Источники и лицензии (P0). Факты ≠ проверка. Модели/веса в P0/P1 НЕ скачивались.

Статус «unverified» = не открывалось в этой сессии (нет сетевой сверки); перед использованием проверить первоисточник.

| Источник | Что используется | Код / веса / данные: лицензия | Примечание |
|---|---|---|---|
| NPG Lite / Beast (Upside Down Labs), docs.upsidedownlabs.tech | 6 каналов, 500 Гц, 12 бит, BLE | docs: unknown | см. `sources/npg_lite.py`; единицы µV, усиление, задержка — НЕ указаны; совместимость с платой НЕ ПРОВЕРЕНА |
| Chords-Arduino-Firmware (NPG-LITE-BLE.ino) | формат пакета: 1 байт счётчика + 2 байта/канал, big-endian | GPL-3.0 (по заголовку npg_lite.py) | код не копировался |
| Brain2Qwerty v1, doi 10.1038/s41593-026-02303-2 | физическая печать; EEG CER ~65 %, MEG ~29 % | code/weights/data: unknown | v2 preprint — MEG, не 6-канальная EEG; не гарантия переноса |
| MIT low-density EEG, doi 10.1038/s41598-024-66228-1 | 8 каналов | unknown | не гарантирует перенос на 6 каналов |
| NeuralBench (NeuroAI) | идея бенчмарка | unknown | unverified |
| THINGS-EEG2 | зрительное восприятие, retrieval | data: unknown (проверить, обычно CC) | не скачивалось |
| Nieto et al., ds003626 (OpenNeuro) | внутренняя речь/воображение | data: unknown (OpenNeuro, проверить) | не скачивалось |
| OpenMIIR | музыкальное воображение | unknown | не скачивалось |
| MOABB | бенчмарки MI | BSD-3 (unverified) | не устанавливался |
| EEGNet; Braindecode | архитектуры | EEGNet: статья; Braindecode: BSD-3 (unverified) | P7 |
| LaBraM, BIOT, BENDR | предобученные модели | weights: unknown per repo | только после проверки лицензий и 6-канальной совместимости |
| MNE-BIDS / BIDS-EEG | экспорт | BSD-3 (unverified) | в P1 только контракт (`storage.bids_contract`) |
| Whisper / faster-whisper | локальная транскрипция (P3) | MIT (unverified) | веса не скачивались |

Сторонний код не копировался. Лицензии кода, весов и данных учитываются отдельно; «unknown» не трактуется как разрешено.
