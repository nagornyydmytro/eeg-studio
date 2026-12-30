"""Replay записанной сессии и импорт внешних данных (CSV формата Chords, NPZ)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .. import storage
from .base import GapRecord, PullResult, Source, SourceInfo


class ReplaySource(Source):
    def __init__(self, session_id: str, speed: float = 1.0):
        self.reader = storage.open_session(session_id)  # потоковое чтение: сессия целиком в память не загружается
        meta, events = self.reader.meta, self.reader.events()
        self.session_id = session_id
        self.meta, self.events = meta, events
        self.n_total = int(self.reader.n_samples)
        self.info = SourceInfo(
            kind="replay", name=f"Replay · {session_id}", fs=float(meta["fs"]), n_channels=self.reader.n_channels,
            unit=meta.get("unit", ""), simulated=bool(meta.get("simulated", False)),
            hardware_verified=False, adc_max=meta.get("adc_max"),
            note=f"Источник записи: {meta.get('source_kind', '?')}",
        )
        # Разрывы и смены эпох исходной записи воспроизводятся (а при повторной записи — сохраняются): непрерывность
        # не должна «появляться» из реплея. Legacy-запись: разрывы НЕ фиксировались -> непрерывность неизвестна.
        self.gaps_known = bool(getattr(self.reader, "gaps_known", False))
        self._gap_pts = sorted(((int(g["sample"]), g.get("lost"), bool(g.get("certain", False)), str(g.get("reason", "gap")))
                                for g in self.reader.gaps()), key=lambda x: x[0])
        self._epoch_pts = sorted({int(e["sample"]) for e in self.reader.records("epoch") if e.get("sample")} |
                                 {int(g["sample"]) for g in self.reader.gaps() if g.get("epoch_changed")})
        self.epoch = 0
        self._seeked = False
        self.speed = speed
        self.pos = 0
        self._t_last = 0.0
        self._running = False
        self.paused = False
        self.loop = False

    async def start(self) -> None:
        self._running = True
        self._t_last = time.perf_counter()

    async def stop(self) -> None:
        self._running = False

    def seek(self, fraction: float) -> None:
        self.pos = int(np.clip(fraction, 0, 1) * self.n_total)
        self._seeked = True  # перемотка — разрыв воспроизведения: следующий пакет начинает новую эпоху

    @property
    def duration(self) -> float:
        return self.n_total / self.info.fs

    @property
    def position_s(self) -> float:
        return self.pos / self.info.fs

    def pull(self) -> PullResult:
        now = time.perf_counter()
        if not self._running or self.paused:
            self._t_last = now
            return PullResult(np.zeros((0, self.info.n_channels)))
        n = int((now - self._t_last) * self.info.fs * self.speed)
        if n <= 0:
            return PullResult(np.zeros((0, self.info.n_channels)))
        self._t_last += n / (self.info.fs * self.speed)
        end = min(self.n_total, self.pos + min(n, int(self.info.fs * 4)))  # ограниченный блок
        nxt = [e for e in self._epoch_pts if self.pos < e < end]
        if nxt:
            end = nxt[0]  # блок не пересекает смену эпохи исходной записи
        gaps: list[GapRecord] = []
        if self._seeked:
            self.epoch += 1
            gaps.append(GapRecord(at=0, lost=None, certain=False, reason="replay_seek", epoch_changed=True))
            self._seeked = False
        elif self.pos in self._epoch_pts and self.pos > 0:
            self.epoch += 1
        for sample, lost, certain, reason in self._gap_pts:
            if self.pos <= sample < end:
                gaps.append(GapRecord(at=sample - self.pos, lost=lost, certain=certain, reason=f"replay:{reason}",
                                      epoch_changed=sample in self._epoch_pts))
        chunk = self.reader.read(self.pos, end).astype(np.float64)
        self.pos = end
        ended = self.pos >= self.n_total
        if ended and self.loop:
            self.pos, ended = 0, False
            self._seeked = True  # цикл: возврат к началу — разрыв
        return PullResult(chunk, ended=ended, epoch=self.epoch, gaps=gaps, source_kind="replay",
                          host_mono_ns=time.monotonic_ns())

    def events_between(self, a: int, b: int) -> list[dict]:
        return [e for e in self.events if a <= e["sample"] < b]


CSV_UNITS = {"_ADC_counts": "отсч. АЦП", "_uV_synthetic": "мкВ (синтетика)", "_uV": "мкВ"}


def import_csv_session(path: str | Path, fs: float, title: str, license_note: str = "", unit: str | None = None) -> str:
    """Импорт CSV формата Chords (Counter, Channel1..N) или простого CSV числовых столбцов.

    Создаёт сессию с source_kind="dataset" (не смешивается с симуляцией и личными записями).
    """
    p = Path(path)
    rows = np.genfromtxt(p, delimiter=",", names=True, dtype=float, invalid_raise=False)
    names = list(rows.dtype.names or [])
    ch_cols = [n for n in names if n.lower().startswith("channel")] or [n for n in names if n.lower() not in ("counter", "marker")]
    raw = np.column_stack([rows[n] for n in ch_cols]).astype(np.float32)
    if unit is None:  # единица берётся из имён столбцов нашей же выгрузки; у чужого файла она неизвестна и не угадывается
        unit = next((v for k, v in CSV_UNITS.items() if all(n.endswith(k) for n in ch_cols)), "единицы не указаны")
    return _save_import(raw, fs, title, license_note, unit, [])


def import_npz_session(path: str | Path, title: str, license_note: str = "") -> str:
    """NPZ: data (n, ch), fs, опционально events (JSON-строка) и unit."""
    z = np.load(path, allow_pickle=False)
    raw = np.asarray(z["data"], dtype=np.float32)
    fs = float(z["fs"])
    events = json.loads(str(z["events"])) if "events" in z.files else []
    unit = str(z["unit"]) if "unit" in z.files else "единицы не указаны"
    return _save_import(raw, fs, title, license_note, unit, events)


def _save_import(raw: np.ndarray, fs: float, title: str, license_note: str, unit: str, events: list[dict]) -> str:
    rec = storage.Recorder({
        "title": title, "source_kind": "dataset", "source_name": "Импорт", "fs": fs,
        "n_channels": int(raw.shape[1]), "unit": unit, "simulated": False, "license": license_note,
        "continuity": "unknown",  # импорт: разрывы и паузы источника неизвестны, непрерывность не доказана
        "experiment": None, "positions": [f"Ch{i + 1}" for i in range(raw.shape[1])],
    })
    rec.add(raw)
    for e in events:
        rec.add_event({**e, "sample": min(int(e.get("sample", 0)), rec.n)})
    rec.close()
    return rec.id
