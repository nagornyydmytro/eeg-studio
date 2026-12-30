"""Lab Streaming Layer: чужой поток как источник (LslSource) и наш поток для других программ (LslOutlet). Нужна необязательная библиотека pylsl.

Время в LSL — часы отправителя. Разрыв виден только по меткам времени: скачок больше GAP_S считается разрывом с неизвестным числом потерь.
Короче — неотличим от неравномерной отправки и в запись как разрыв не попадает.
Проверено петлёй на этом же компьютере; с настоящими усилителями через LSL студия не проверялась."""
from __future__ import annotations

import asyncio
import os
import time
import uuid

import numpy as np

from .base import GapRecord, PullResult, Source, SourceInfo
from .devices import FS_RANGE, MAX_CHANNELS, DeviceError, DeviceSpec, need, register

GAP_S = 0.5
MAX_PULL = 4096
UNIT_UV = {"microvolts": 1.0, "microvolt": 1.0, "uv": 1.0, "µv": 1.0, "μv": 1.0, "millivolts": 1e3, "millivolt": 1e3, "mv": 1e3, "volts": 1e6, "volt": 1e6, "v": 1e6}
OWN = f"eeg-studio-{os.getpid()}-"


def _lib():
    return need("pylsl", "pylsl")


def _labels(info, n: int) -> list[str]:
    try:
        v = info.get_channel_labels()
    except Exception:
        v = None
    return [str(x or "")[:24] for x in v] if v and len(v) == n else [""] * n


def _unit(info, n: int) -> tuple[str, float]:
    """(единица, множитель). Перевод в микровольты — только если отправитель назвал вольты у всех каналов."""
    try:
        v = [str(x or "").strip().lower() for x in info.get_channel_units() or []]
    except Exception:
        v = []
    if len(v) == n and set(v) <= set(UNIT_UV) and len({UNIT_UV[x] for x in v}) == 1:
        return "мкВ", UNIT_UV[v[0]]
    if len(v) == n and len(set(v)) == 1 and v[0]:
        return f"единицы отправителя: {v[0][:24]}", 1.0
    return "единицы не указаны", 1.0


def usable(info) -> str:
    """Пустая строка, если поток годится; иначе причина."""
    n, fs = int(info.channel_count()), float(info.nominal_srate())
    if str(info.source_id()).startswith(OWN):
        return "это поток самой студии"
    if info.channel_format() == 3 or not FS_RANGE[0] <= fs <= FS_RANGE[1]:  # 3 — строки (cf_string)
        return f"нужен числовой поток с постоянной частотой {FS_RANGE[0]:g}–{FS_RANGE[1]:g} Гц"
    return "" if 1 <= n <= MAX_CHANNELS else f"каналов {n}, студия принимает до {MAX_CHANNELS}"


class LslSource(Source):
    def __init__(self, uid: str):
        self.uid = uid
        self.info = SourceInfo(kind="lsl", name="Поток LSL", fs=250.0, n_channels=1, unit="единицы не указаны", simulated=False)
        self.channel_names: list[str] = []
        self.connection_id = uuid.uuid4().hex[:8]
        self.error: str | None = None
        self.epoch = 0
        self._inlet = None
        self._last: float | None = None
        self._scale = 1.0

    @property
    def connected(self) -> bool:
        return self._inlet is not None

    def _connect(self) -> None:
        L = _lib()
        found = next((s for s in L.resolve_streams(wait_time=1.5) if s.uid() == self.uid), None)
        if found is None:
            raise DeviceError("Поток LSL исчез из сети. Повторите поиск.")
        if (why := usable(found)):
            raise DeviceError(f"Поток «{found.name()}» не подходит: {why}.")
        inlet = L.StreamInlet(found, max_buflen=60, recover=True)
        try:
            full = inlet.info(timeout=5.0)
            inlet.open_stream(timeout=5.0)
        except Exception as e:
            inlet.close_stream()
            raise DeviceError(f"Поток «{found.name()}» не отвечает.") from e
        n = int(full.channel_count())
        self.channel_names = _labels(full, n)
        unit, self._scale = _unit(full, n)
        i = self.info
        i.name, i.fs, i.n_channels, i.unit = f"LSL: {str(full.name())[:60]}", float(full.nominal_srate()), n, unit
        i.simulated = full.desc().child_value("eeg_studio_simulated") == "1"
        i.note = "Поток другой программы. Чем он получен, студия проверить не может."
        self._inlet = inlet

    async def start(self) -> None:
        await asyncio.to_thread(self._connect)

    async def stop(self) -> None:
        inlet, self._inlet = self._inlet, None
        if inlet is not None:
            await asyncio.to_thread(inlet.close_stream)

    def pull(self) -> PullResult:
        n = self.info.n_channels
        out = dict(epoch=self.epoch, connection_id=self.connection_id, source_kind="lsl", host_mono_ns=time.monotonic_ns())
        x, ts = ([], []) if self._inlet is None else self._inlet.pull_chunk(timeout=0.0, max_samples=MAX_PULL)
        if not len(ts):
            return PullResult(np.zeros((0, n)), **out)
        x, t = np.asarray(x, np.float64).reshape(len(ts), n) * self._scale, np.asarray(ts, float)
        dt = np.diff(np.r_[t[0] if self._last is None else self._last, t])
        cuts = np.flatnonzero(np.abs(dt) > GAP_S)
        self._last = float(t[-1])
        self.epoch += bool(len(cuts))
        out["epoch"] = self.epoch
        return PullResult(x, gaps=[GapRecord(at=int(k), lost=None, certain=False, reason="timestamp_gap", epoch_changed=True) for k in cuts], **out)


async def scan() -> list[dict]:
    L = _lib()
    out = []
    for s in await asyncio.to_thread(L.resolve_streams, 1.5):
        why = usable(s)
        t = f"{s.name()} ({s.hostname()}): каналов {s.channel_count()}, {s.nominal_srate():g} Гц"
        out.append({"title": t, "options": {"uid": s.uid()}, **({"why": why} if why else {})})
    return out


class LslOutlet:
    """Необработанный сигнал текущего источника для других программ. Выключен, пока его не включат: LSL виден всей локальной сети.
    Метки заданий не передаются: в слепых проверках они раскрыли бы ответ."""

    def __init__(self):
        self.on, self._out, self._key = False, None, None

    def enable(self, on: bool) -> None:
        if on:
            _lib()
        self.on = on
        if not on:
            self._out = self._key = None

    def push(self, info: SourceInfo, names: list[str], raw: np.ndarray) -> None:
        if not self.on or not len(raw):
            return
        key = (info.name, info.fs, info.n_channels, info.unit, info.simulated, tuple(names))
        if key != self._key:
            self._out, self._key = None, key  # прежний поток закрывается до открытия нового
            self._out = self._open(info, names)
        self._out.push_chunk(np.ascontiguousarray(raw, np.float32))

    @staticmethod
    def _open(info: SourceInfo, names: list[str]):
        L = _lib()
        s = L.StreamInfo("EEG Studio", "EEG", info.n_channels, info.fs, "float32", OWN + uuid.uuid4().hex[:8])
        d = s.desc()
        d.append_child_value("eeg_studio_simulated", "1" if info.simulated else "0")
        d.append_child_value("source", info.name)
        ch = d.append_child("channels")
        u = "microvolts" if info.unit == "мкВ" or info.simulated else "ADC counts" if "АЦП" in info.unit else "unknown"
        for k in range(info.n_channels):
            c = ch.append_child("channel")
            for a, b in (("label", names[k] if k < len(names) else f"Ch{k + 1}"), ("unit", u), ("type", "EEG")):
                c.append_child_value(a, b)
        return L.StreamOutlet(s)


SPEC = register(DeviceSpec(
    id="lsl", name="Поток Lab Streaming Layer", transport="lsl", channels=None, rates=(), unit="сообщает отправитель", software="петля LSL на этом же компьютере",
    library="pylsl", package="pylsl", options=({"id": "uid", "title": "Поток"},), source="https://github.com/labstreaminglayer/pylsl", licence="MIT (pylsl, liblsl)"),
    lambda o: LslSource(o["uid"]), scan)
