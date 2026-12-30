"""BrainFlow: OpenBCI Cyton и Ganglion, Muse и другие платы через одну необязательную библиотеку (brainflow, MIT).

Микровольты, частота и имена электродов — из описания платы в BrainFlow. Проверено только на виртуальной плате BrainFlow и на воспроизведении файла.
Потери: у плат из COUNTER_256 счётчик пакетов однозначен и потеря считается точно; у остальных разрыв виден по времени приёма (больше GAP_S)."""
from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path

import numpy as np

from .base import GapRecord, PullResult, Source, SourceInfo
from .devices import FS_RANGE, MAX_CHANNELS, DeviceError, DeviceSpec, need, register
from .npg_lite import CounterTracker

SYNTHETIC, PLAYBACK, CYTON = -1, -3, 0
GAP_S = 0.5
COUNTER_256 = (SYNTHETIC, CYTON)  # счётчик 0…255, плюс один на отсчёт
RING = 45000
# номер платы в BrainFlow и подпись; остальные платы библиотеки доступны из своего адаптера (docs/HARDWARE_ADAPTERS.md)
CHOICES = [[SYNTHETIC, "Виртуальная плата BrainFlow (синтетика)"], [PLAYBACK, "Файл, записанный BrainFlow"], [CYTON, "OpenBCI Cyton, 8 каналов"], [2, "OpenBCI Cyton + Daisy, 16 каналов"],
           [1, "OpenBCI Ganglion (USB-адаптер)"], [46, "OpenBCI Ganglion (Bluetooth компьютера)"], [38, "Muse 2"], [39, "Muse S"], [41, "Muse 2016"], [7, "BrainBit"], [8, "Unicorn"], [17, "FreeEEG32"]]


class BrainFlowSource(Source):
    def __init__(self, board: int, *, port: str = "", mac: str = "", serial: str = "", file: str = "", master: int | None = None):
        self.board_id = board
        self._par = {"serial_port": port, "mac_address": mac, "serial_number": serial, "file": file}
        self.master = master
        if board == PLAYBACK and (not file or master is None):
            raise DeviceError("Для воспроизведения укажите файл и плату, которой он записан.")
        if file and not Path(file).is_file():
            raise DeviceError("Файл не найден.")
        self.info = SourceInfo(kind="dataset" if board == PLAYBACK else "brainflow", name="BrainFlow", fs=250.0, n_channels=1, unit="мкВ",
                               simulated=board == SYNTHETIC or board == PLAYBACK and master == SYNTHETIC)
        self.channel_names: list[str] = []
        self.connection_id = uuid.uuid4().hex[:8]
        self.error: str | None = None
        self.battery_percent: int | None = None
        self.epoch = 0
        self._board = None
        self._tracker = CounterTracker()
        self._last: float | None = None

    @property
    def connected(self) -> bool:
        return self._board is not None

    def _connect(self) -> None:
        B = need("brainflow.board_shim", "brainflow")
        what = self.master if self.board_id == PLAYBACK else self.board_id
        try:
            d = B.BoardShim.get_board_descr(what)
        except Exception as e:
            raise DeviceError("Эта версия BrainFlow не знает такой платы.") from e
        self._eeg, fs = list(d.get("eeg_channels") or []), float(d.get("sampling_rate") or 0)
        if not 1 <= len(self._eeg) <= MAX_CHANNELS or not FS_RANGE[0] <= fs <= FS_RANGE[1]:
            raise DeviceError(f"Плата не подходит: каналов ЭЭГ {len(self._eeg)}, частота {fs:g} Гц.")
        self._ts, self._pkg, self._bat = d["timestamp_channel"], d.get("package_num_channel"), d.get("battery_channel")
        p = B.BrainFlowInputParams()
        for k, v in self._par.items():
            setattr(p, k, v)
        if self.board_id == PLAYBACK:
            p.master_board = self.master
        B.BoardShim.disable_board_logger()
        b = B.BoardShim(self.board_id, p)
        try:
            b.prepare_session()
            b.start_stream(RING)
        except Exception as e:
            try:
                b.release_session()
            except Exception:
                pass
            raise DeviceError(f"BrainFlow не подключился к плате: {str(e)[:120]}") from e
        names = [s.strip() for s in str(d.get("eeg_names") or "").split(",")]
        self.channel_names = names if len(names) == len(self._eeg) else []
        i = self.info
        i.name, i.fs, i.n_channels = f"BrainFlow: {d.get('name', what)}" + (" (файл)" if self.board_id == PLAYBACK else ""), fs, len(self._eeg)
        i.note = ("Виртуальная плата BrainFlow, сигнал искусственный." if self.board_id == SYNTHETIC else "Воспроизведение файла BrainFlow." if self.board_id == PLAYBACK
                  else "С настоящей платой этого вида студия не проверялась. Микровольты рассчитывает BrainFlow.")
        self._board = b

    async def start(self) -> None:
        await asyncio.to_thread(self._connect)

    async def stop(self) -> None:
        b, self._board = self._board, None

        def close():
            for f in (b.stop_stream, b.release_session):
                try:
                    f()
                except Exception:
                    pass
        if b is not None:
            await asyncio.to_thread(close)

    def pull(self) -> PullResult:
        base = dict(connection_id=self.connection_id, source_kind="brainflow", host_mono_ns=time.monotonic_ns())
        d = None
        if self._board is not None:
            try:
                d = self._board.get_board_data()
            except Exception as e:
                self.error = str(e)[:200]
        if d is None or not d.shape[1]:
            return PullResult(np.zeros((0, self.info.n_channels)), epoch=self.epoch, **base)
        t, x, gaps, dup, ooo = d[self._ts], d[self._eeg].T.astype(np.float64), [], 0, 0
        if self.board_id in COUNTER_256 and self._pkg is not None:
            r = self._tracker.analyse(d[self._pkg])
            keep = np.array(r["keep"], bool)
            t, x, dup, ooo = t[keep], x[keep], r["dup"], r["ooo"]
            gaps = [GapRecord(at=p, lost=lost, certain=sure, reason=why) for p, lost, sure, why, _ in r["gaps"]]
        if not len(t):
            return PullResult(np.zeros((0, self.info.n_channels)), epoch=self.epoch, duplicates=dup, out_of_order=ooo, **base)
        if self._bat is not None and np.isfinite(b := d[self._bat][-1]) and 0 <= b <= 100:
            self.battery_percent = int(b)
        cuts = np.flatnonzero(np.abs(np.diff(np.r_[t[0] if self._last is None else self._last, t])) > GAP_S)
        self._last = float(t[-1])
        if len(cuts):  # пауза длиннее круга счётчика: число потерь неизвестно
            self.epoch += 1
            hit = {int(k) for k in cuts}
            gaps = sorted([g for g in gaps if g.at not in hit] + [GapRecord(at=k, lost=None, certain=False, reason="timestamp_gap", epoch_changed=True) for k in hit], key=lambda g: g.at)
        return PullResult(x, lost=sum(g.lost or 0 for g in gaps if g.certain), gaps=gaps, epoch=self.epoch, duplicates=dup, out_of_order=ooo, **base)


def _when(*boards: int) -> dict:
    return {"option": "board", "values": [str(b) for b in boards]}


def _make(o: dict) -> BrainFlowSource:
    return BrainFlowSource(int(o["board"]), port=o.get("port", ""), mac=o.get("mac", ""), serial=o.get("serial", ""), file=o.get("file", ""), master=int(o["master"]) if "master" in o else None)


SPEC = register(DeviceSpec(
    id="brainflow", name="OpenBCI, Muse и другие (BrainFlow)", transport="brainflow", channels=None, rates=(), unit="мкВ", uv_per_unit=1.0,
    software="виртуальная плата и воспроизведение файла BrainFlow", capabilities=("battery",), library="brainflow", package="brainflow",
    options=({"id": "board", "title": "Плата", "choices": CHOICES}, {"id": "port", "title": "Порт", "optional": True, "when": _when(0, 2, 1, 17)},
             {"id": "mac", "title": "Адрес Bluetooth", "optional": True, "when": _when(1, 46), "auto": True},
             {"id": "serial", "title": "Серийный номер", "optional": True, "when": _when(38, 39, 41, 7, 8), "auto": True}, {"id": "file", "title": "Файл BrainFlow", "optional": True, "when": _when(PLAYBACK)},
             {"id": "master", "title": "Чем записан файл", "optional": True, "when": _when(PLAYBACK), "choices": [c for c in CHOICES if c[0] != PLAYBACK]}),
    source="https://github.com/brainflow-dev/brainflow", licence="MIT"), _make)
