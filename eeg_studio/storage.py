"""Локальное хранение сессий: сырой сигнал всегда отдельно от обработки.

Новые записи — формат v2 (см. recfmt.py): неизменяемые куски, журнал событий/разрывов, лог коммитов.
Старые записи (raw.npy / events.json / meta.json) читаются только на чтение через совместимый адаптер,
на диске не конвертируются и не меняются.

Каталог сессии: data/profiles/<pid>/sessions/<id>/
"""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

from . import config, recfmt
from .i18n import tr, tr_all
from .recfmt import RecordingWriter, WriterBackpressure, WriterError  # noqa: F401  (реэкспорт)


class SessionBusy(RuntimeError):
    """Файлы записи открыты другим действием."""


def _dir(session_id: str) -> Path:
    if not session_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("некорректный id сессии")
    return config.SESSIONS_DIR / session_id


def new_writer(meta: dict, *, fs: float, n_channels: int, dtype="float32", threaded: bool = True,
               chunk_s: float = recfmt.DEFAULT_CHUNK_S, root: Path | None = None, **kw) -> RecordingWriter:
    """Новая запись в каталоге АКТИВНОГО профиля; путь и profile_id фиксируются при создании и далее не меняются.
    root — техническая запись проверки платы: лежит отдельно и ни к какому участнику не относится."""
    config.ensure_dirs()
    pid = config.ACTIVE_PROFILE_ID if root is None else None
    meta = {**meta, "profile_id": pid}
    return RecordingWriter(root or config.SESSIONS_DIR, recfmt.new_session_id(), meta, fs=fs, n_channels=n_channels,
                           dtype=dtype, threaded=threaded, chunk_s=chunk_s, profile_id=pid, **kw)


class Recorder(RecordingWriter):
    """Совместимый синхронный писатель (импорт, офлайн-синтез, тесты): float32, без фонового потока."""

    def __init__(self, meta: dict):
        fs = float(meta.get("fs", config.DEFAULT_FS))
        n_ch = int(meta.get("n_channels", config.N_CHANNELS))
        config.ensure_dirs()
        pid = config.ACTIVE_PROFILE_ID
        super().__init__(config.SESSIONS_DIR, recfmt.new_session_id(), {**meta, "profile_id": pid}, fs=fs, n_channels=n_ch,
                         dtype="float32", threaded=False, profile_id=pid)

    def add(self, block: np.ndarray, **kw) -> None:  # type: ignore[override]
        super().add(np.asarray(block, dtype=np.float32), **kw)


def open_session(session_id: str):
    d = _dir(session_id)
    if not (d / "meta.json").exists():
        raise FileNotFoundError(session_id)
    return recfmt.open_reader(d)


def list_sessions() -> list[dict]:
    config.ensure_dirs()
    out = []
    for p in sorted(config.SESSIONS_DIR.iterdir(), reverse=True):
        mp = p / "meta.json"
        if not mp.exists():
            continue
        try:
            m = recfmt.read_json(mp)
            if recfmt.is_v2(p):
                mf = p / recfmt.MANIFEST
                man = recfmt.read_json(mf) if mf.exists() else {}
                m["has_raw"] = (p / recfmt.COMMITS).exists()
                m["format"] = 2
                m["committed_samples"] = man.get("committed_samples", m.get("n_samples"))
                m["incomplete"] = m.get("status") not in ("done", "closed")
                if m["incomplete"] and str(p.resolve()) not in recfmt.ACTIVE_DIRS:
                    m["status_note"] = ("запись прервалась вместе с программой: сохранённая часть восстановлена" if m.get("status") == "recovered_incomplete"
                                        else "запись прервана: используйте восстановление (подтверждённая часть доступна)")
            else:
                m["has_raw"] = (p / "raw.npy").exists()
                m["format"] = 1
            out.append(m)
        except Exception:
            continue
    return out


def load_session(session_id: str, event_kinds=None) -> tuple[dict, np.ndarray, list[dict]]:
    """Совместимый загрузчик: (meta, raw float32 (n, ch), events). Для больших записей используйте open_session().read()."""
    r = open_session(session_id)
    raw = r.read()
    if raw.dtype != np.float32:
        raw = raw.astype(np.float32)  # счёты АЦП до 65535 точно представимы в float32; файлы на диске не меняются
    meta = dict(r.meta)
    if r.format == 2:
        meta["n_samples"] = r.n_samples
        if r.notes:  # используется только валидная часть записи; причины сохраняются для отчёта обучения
            meta["integrity_notes"] = list(r.notes)
    return meta, raw, r.events(event_kinds)


def load_gaps(session_id: str) -> tuple[list[dict], bool]:
    """(разрывы, известны_ли_разрывы). Для legacy-записей разрывы неизвестны."""
    r = open_session(session_id)
    return r.gaps(), bool(r.gaps_known)


def segment_bounds(session_id: str) -> list[int]:
    """Индексы отсчётов, перед которыми поток не непрерывен (разрыв/пауза/эпоха). legacy: пусто (и НЕ значит «нет разрывов»)."""
    return open_session(session_id).segment_bounds()


def delete_session(session_id: str) -> None:
    d = _dir(session_id)
    if str(d.resolve()) in recfmt.ACTIVE_DIRS:
        raise PermissionError("запись ещё идёт")
    if not d.exists():
        return
    trash = config.PROFILE_DIR / ".trash" / f"{session_id}-{uuid.uuid4().hex[:6]}"
    trash.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(d, trash)  # целиком или никак: пока файл записи открыт расчётом, Windows не даёт переименовать папку
    except OSError as e:
        raise SessionBusy("запись сейчас используется: дождитесь окончания расчёта и повторите") from e
    shutil.rmtree(trash, ignore_errors=True)  # остаток уберёт следующий запуск (maintenance.clean_trash)


def recover_session(session_id: str) -> dict:
    d = _dir(session_id)
    if str(d.resolve()) in recfmt.ACTIVE_DIRS:
        raise PermissionError("запись ещё идёт")
    if not recfmt.is_v2(d):
        raise ValueError("восстановление применимо только к записям формата v2")
    return recfmt.recover(d)


def export_csv(session_id: str) -> str:
    """Экспорт в CSV (счётчик + каналы + метки), потоково; возвращает путь. Формат прежний."""
    r = open_session(session_id)
    d = _dir(session_id)
    path = d / "export.csv"
    ch = r.n_channels
    ev_at: dict[int, list[str]] = {}
    for e in r.events():
        ev_at.setdefault(int(e["sample"]), []).append(tr(str(e.get("label", ""))))
    with path.open("w", encoding="utf-8", newline="") as f:
        u = str(r.meta.get("unit") or "")  # единица в имени столбца: сами значения в микровольты не пересчитываются
        u = "_ADC_counts" if "АЦП" in u else "_uV_synthetic" if r.meta.get("simulated") else "_uV" if u in ("мкВ", "µV") else "_units_unknown"
        f.write("Counter," + ",".join(f"Channel{i + 1}{u}" for i in range(ch)) + ",Marker\n")
        for a, blk in r.iter_blocks(20_000):
            for j in range(blk.shape[0]):
                i = a + j
                m = "|".join(ev_at.get(i, []))
                if m.lstrip("\t ")[:1] in ("=", "+", "-", "@") and len(m) > 1:  # Excel не должен считать подпись формулой
                    m = "'" + m
                if any(c in m for c in ',"\r\n'):  # запятая в подписи не должна добавлять столбец
                    m = '"' + m.replace('"', '""') + '"'
                f.write(f"{i}," + ",".join(f"{v:.4f}" for v in blk[j]) + f",{m}\n")
    return str(path)


def export_native(session_id: str) -> str:
    """Нативный экспорт: raw.npy (dtype сессии, потоково) + events.json + gaps.json + meta.json + README. Без пересчёта единиц."""
    r = open_session(session_id)
    out = _dir(session_id) / "export_native"
    out.mkdir(exist_ok=True)
    mm = np.lib.format.open_memmap(out / "raw.npy", mode="w+", dtype=np.dtype(r.dtype_name), shape=(r.n_samples, r.n_channels))
    for a, blk in r.iter_blocks(50_000):
        mm[a:a + blk.shape[0]] = blk
    mm.flush()
    del mm
    (out / "events.json").write_text(json.dumps(r.events(), ensure_ascii=False), "utf-8")
    (out / "gaps.json").write_text(json.dumps({"gaps_known": r.gaps_known, "gaps": r.gaps(), "epochs": r.records("epoch")},
                                              ensure_ascii=False), "utf-8")
    meta = {**r.meta, "export_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "raw_dtype": r.dtype_name,
            "bids_contract": tr_all(bids_contract(r.meta, r.dtype_name))}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    (out / "README.txt").write_text(tr("raw.npy: исходные значения источника без фильтров (dtype см. meta.json); единицы см. meta.unit. "
                                    "Отсчёты АЦП не являются мкВ. gaps.json: фактические позиции разрывов (sample = перед этим отсчётом).\n"), "utf-8")
    return str(out)


def bids_contract(meta: dict, dtype_name: str) -> dict:
    """Контракт соответствия BIDS-EEG (только описание; файлов BIDS не создаётся). Счёты АЦП не выдаются за вольты."""
    unit = str(meta.get("unit", ""))
    is_volt = unit.strip().lower() in ("µv", "мкв", "uv", "µv (синтетика)", "мкв (синтетика)") and not meta.get("simulated")
    return {
        "bids_version_target": "1.9", "status": "contract_only_not_exported", "datatype": "eeg",
        "channels_tsv": {"name": meta.get("positions"), "type": "EEG", "units": "µV" if is_volt else "n/a",
                         "sampling_frequency": meta.get("fs"), "note": "единицы указаны источником файла" if is_volt else "единицы n/a: " + (unit or "не указаны") + "; коэффициент в мкВ неизвестен"},
        "eeg_json": {"SamplingFrequency": meta.get("fs"), "EEGReference": "unknown", "EEGChannelCount": meta.get("n_channels"),
                     "SoftwareFilters": "n/a (raw)", "RawDType": dtype_name, "HardwareFilters": "unknown"},
        "events_tsv": {"onset": "sample/fs, секунды от начала записи", "duration": "n/a", "trial_type": "label",
                       "sample": "индекс отсчёта"},
        "synthetic": bool(meta.get("simulated")),
    }
