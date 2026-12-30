"""P7: импорт публичных/внешних наборов EEG: файлы EDF, BDF, BrainVision, EEGLAB, XDF и таблицы (разбор — formats.py), BIDS-lite (папка с файлами + events.tsv),
сырые отсчёты (counts) со шкалой, адаптер MOABB (только если библиотека установлена; без автозагрузки).
Все импорты: source_kind=dataset, обязательна лицензия и происхождение, непрерывность помечена «неизвестна», события получают источник метки
`dataset_annotation` (не `instructed_mental`), чтобы открытые наборы не смешивались с личными записями. Файлы не отправляются наружу."""
from __future__ import annotations

import csv
import importlib.util
import re
import time
from pathlib import Path

import numpy as np

from . import storage
from .formats import MAX_BYTES, MAX_SIGNALS, ImportErrorEEG, read_any, read_csv, read_edf  # noqa: F401  (read_edf и write_edf — прежние имена для тестов и сценариев)
from .formats_out import write_edf  # noqa: F401

LICENSE_OK = {"cc0", "cc-by", "cc-by-sa", "cc-by-nc", "public-domain", "odc-by", "own", "other-documented"}
_UNIT_UV = {"uv": 1.0, "µv": 1.0, "μv": 1.0, "mv": 1e3, "v": 1e6}


def _need_license(license_: str, source: str) -> None:
    if (license_ or "").lower() not in LICENSE_OK:
        raise ImportErrorEEG("укажите лицензию набора: " + ", ".join(sorted(LICENSE_OK)))
    if not source or len(source) > 200:
        raise ImportErrorEEG("укажите происхождение набора (название/ссылка, до 200 знаков)")


# ---------------------------------------------------------------- сохранение
def _names(labels) -> list[str]:
    """Имена каналов из чужого файла: только простой текст."""
    return [re.sub(r"[^\w .+\-/]", "_", str(x))[:24] for x in labels]


def _save(raw: np.ndarray, fs: float, positions: list[str], title: str, license_: str, source: str, unit: str, events: list[dict], extra: dict, gaps=()) -> str:
    rec = storage.Recorder({"title": title, "source_kind": "dataset", "source_name": "Импорт: " + source, "fs": float(fs), "n_channels": int(raw.shape[1]), "unit": unit,
                            "simulated": False, "license": license_, "dataset_origin": source, "continuity": "recorded" if gaps else "unknown", "experiment": None, "positions": _names(positions),
                            "imported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra})
    at = 0
    for sample, lost in gaps:  # разрывы файла остаются разрывами: окна анализа их не пересекают
        rec.add(raw[at:sample].astype(np.float32))
        rec.record_gap(lost, lost is not None, "file_gap")
        at = sample
    rec.add(raw[at:].astype(np.float32))
    for e in events:
        rec.add_event({**e, "sample": min(int(e["sample"]), rec.n)})
    rec.close()
    return rec.id


def _events(rows, n: int) -> list[dict]:
    return [{"sample": s, "kind": "marker", "phase": "rest", "label": _text(t), "label_source": "dataset_annotation", "provenance": "imported", "duration_s": d} for s, d, t in rows if 0 <= s <= n]


def _text(t: str) -> str:
    """Метка из чужого файла: одна строка без управляющих знаков."""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", str(t)).strip()[:32]


def _store(d: dict, title: str, license_: str, source: str, extra: dict | None = None) -> str:
    return _save(d["data"], d["fs"], d["labels"], title, license_, source, d["unit"], _events(d["events"], len(d["data"])), {"format": d["format"], **(extra or {})}, d["gaps"])


def import_file(path: str, title: str, license_: str, source: str) -> str:
    """Один файл ЭЭГ известного вида: EDF, BDF, BrainVision (.vhdr), EEGLAB (.set), XDF."""
    _need_license(license_, source)
    return _store(read_any(path), title, license_, source)


import_edf = import_file


def import_csv(path: str, title: str, license_: str, source: str, fs: float | None = None, unit: str | None = None, columns: str = "") -> str:
    """Таблица с выбором частоты, единицы и столбцов."""
    _need_license(license_, source)
    return _store(read_csv(path, fs, unit, columns), title, license_, source)


def import_counts(path: str, fs: float, scale_uv_per_count: float | None, title: str, license_: str, source: str) -> str:
    """Запасной путь без единиц: сырые отсчёты. Без scale остаются отсчётами АЦП и не выдаются за мкВ."""
    _need_license(license_, source)
    p = _sized(path)
    if p.suffix.lower() == ".npz":
        z = np.load(p, allow_pickle=False)
        a = np.asarray(z["data"], np.float64)
    else:
        a = np.loadtxt(p, delimiter=",", dtype=np.float64, ndmin=2)
    if a.ndim != 2 or a.shape[0] < 10 or not np.isfinite(a).all() or not 1 <= a.shape[1] <= MAX_SIGNALS or not 1 <= fs <= 20000:
        raise ImportErrorEEG("ожидается числовая таблица (отсчёты × каналы) и частота 1–20000 Гц")
    unit = "отсчёты АЦП"
    if scale_uv_per_count:
        a, unit = a * float(scale_uv_per_count), "мкВ"
    return _save(a, fs, [f"Ch{i + 1}" for i in range(a.shape[1])], title, license_, source, unit, [], {"format": "counts", "scale_uv_per_count": scale_uv_per_count})


def _sized(path) -> Path:
    """Файл, который не займёт всю память: тот же предел, что у остальных форматов."""
    p = Path(path)
    if p.is_file() and p.stat().st_size > MAX_BYTES:
        raise ImportErrorEEG("файл слишком большой для импорта")
    return p


def _at(t: float, d: dict) -> int:
    """Секунды от начала файла -> номер отсчёта. В EDF+D и BDF+D известные разрывы время занимают, у остальных время идёт по сохранённым отсчётам."""
    s = int(round(t * d["fs"]))
    for sample, lost in d["gaps"] if d["format"] in ("edf", "bdf") else ():
        if s <= sample:
            break
        s = max(sample, s - (lost or 0))
    return s


def import_bids_lite(folder: str, title: str, license_: str, source: str) -> list[str]:
    """Папка с *_eeg.edf, .bdf, .vhdr или .set (+ *_events.tsv: onset, duration, trial_type). Каждый файл — отдельная сессия."""
    _need_license(license_, source)
    root = Path(folder)
    files = sorted(f for x in ("edf", "bdf", "vhdr", "set") for f in root.rglob(f"*_eeg.{x}"))
    if not files:
        raise ImportErrorEEG("в папке нет файлов *_eeg.edf, .bdf, .vhdr или .set")
    out = []
    for f in files:
        d = read_any(f)
        ev = []
        tsv = f.with_name(f.name[:-len("_eeg" + f.suffix)] + "_events.tsv")
        if tsv.exists():
            with open(tsv, encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    try:
                        dur = str(row.get("duration") or 0)
                        ev.append((_at(float(row["onset"]), d), 0.0 if dur == "n/a" else float(dur), str(row.get("trial_type") or "event")))
                    except (KeyError, ValueError, OverflowError):
                        continue
        d["events"] = ev or d["events"]
        out.append(_store(d, f"{title}: {f.stem}", license_, source, {"format": "bids-lite", "bids_file": f.name}))
    return out


def import_moabb_local(folder: str, title: str, license_: str, source: str) -> str:
    """Импорт локального экспорта MOABB: папка с data.npy (отсчёты × каналы) и meta.json (fs, channels, unit).
    Ничего не скачивает. Если meta.unit не задан, значения сохраняются как отсчёты, не как микровольты."""
    _need_license(license_, source)
    root = Path(folder)
    if (root / "epochs.npz").is_file():
        return _import_moabb_epochs(root, title, license_, source)
    meta_p, data_p = root / "meta.json", root / "data.npy"
    if not meta_p.is_file() or not data_p.is_file():
        raise ImportErrorEEG("нужны локальные meta.json и data.npy; автоматическая загрузка MOABB запрещена")
    import json
    meta = json.loads(meta_p.read_text("utf-8"))
    data = np.load(_sized(data_p), allow_pickle=False)
    if data.ndim != 2 or data.shape[0] < 1 or not 1 <= data.shape[1] <= MAX_SIGNALS or not np.isfinite(data).all():
        raise ImportErrorEEG("data.npy должен быть двумерным: отсчёты × каналы")
    fs = float(meta.get("fs") or 0)
    labels = list(meta.get("channels") or [f"Ch{i+1}" for i in range(data.shape[1])])
    unit = str(meta.get("unit") or "отсч.")
    if not 1 <= fs <= 20000 or len(labels) != data.shape[1]:
        raise ImportErrorEEG("meta.json: нужна частота 1–20000 Гц и по одному названию на каждый канал")
    return _save(data, fs, labels, title, license_, source or "MOABB local export", unit, [],
                 {"format": "moabb-local", "moabb_dataset": meta.get("dataset"), "downloaded_by_app": False})


def _import_moabb_epochs(root: Path, title: str, license_: str, source: str) -> str:
    """Экспорт MOABB paradigm.get_data (scripts/moabb_export.py): epochs.npz (X: n×каналы×время, y: метки, fs, channels, unit).
    Эпохи НЕ непрерывны: между эпохами записывается разрыв (окна обучения не пересекают границы), метки — dataset_annotation, не instructed_mental."""
    z = np.load(root / "epochs.npz", allow_pickle=False)
    X, y = np.asarray(z["X"], np.float64), np.asarray(_names(z["y"]))
    fs = float(z["fs"])
    chans = [str(c) for c in z["channels"]]
    unit = str(z["unit"]) if "unit" in z.files else "отсч."
    if X.ndim != 3 or len(X) == 0 or len(y) != len(X) or X.shape[1] != len(chans) or not np.isfinite(X).all() or not 1 <= fs <= 20000:
        raise ImportErrorEEG("epochs.npz: нужны X (эпохи, каналы, время), y той же длины, channels, fs; значения конечные")
    if unit.lower() in _UNIT_UV:
        X, unit = X * _UNIT_UV[unit.lower()], "мкВ"
    classes = sorted(set(y.tolist()))
    rec = storage.Recorder({"title": title, "source_kind": "dataset", "source_name": "Импорт: " + source, "fs": fs, "n_channels": len(chans), "unit": unit, "simulated": False,
                            "license": license_, "dataset_origin": source, "continuity": "epochs", "experiment": None, "positions": _names(chans),
                            "imported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "format": "moabb-epochs", "classes": classes, "downloaded_by_app": False})
    for i in range(len(X)):
        if i:
            rec.record_gap(None, False, "epoch_boundary")
        a = rec.n
        rec.add(X[i].T.astype(np.float32))
        base = {"phase": "cue", "trial": i, "class_id": str(y[i]), "label": str(y[i]), "label_source": "dataset_annotation", "provenance": "imported"}
        rec.add_event({**base, "kind": "segment_start", "sample": a})
        rec.add_event({**base, "kind": "segment_end", "sample": rec.n})
    rec.close()
    return rec.id


def moabb_status() -> dict:
    ok = importlib.util.find_spec("moabb") is not None
    return {"available": ok, "note": "MOABB установлен: загрузка наборов выполняется вручную владельцем (сеть, лицензии), приложение ничего не скачивает" if ok else
            "MOABB не установлен: используйте EDF/BIDS-lite или сырые отсчёты. Приложение ничего не скачивает само"}
