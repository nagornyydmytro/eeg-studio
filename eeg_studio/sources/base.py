"""Единый интерфейс источника сигналов."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SourceInfo:
    kind: str  # simulator | npg | serial | lsl | brainflow | replay | dataset
    name: str
    fs: float
    n_channels: int
    unit: str  # "µV (синтетика)" | "отсч. АЦП" ...
    simulated: bool  # True: синтетика, реальные действия Windows запрещены
    hardware_verified: bool = False  # проверено ли на реальном железе
    adc_max: float | None = None
    note: str = ""
    raw_dtype: str = "float32"  # нативный dtype сырых значений, сохраняемый в записи без преобразований
    counter_dtype: str | None = None  # dtype сырого счётчика пакетов (сохраняется в записи рядом с отсчётами), если он есть
    device_id: str = ""  # устройство из реестра sources/devices.py; пусто — симулятор или запись

    def as_dict(self) -> dict:
        return {
            "kind": self.kind, "name": self.name, "fs": self.fs, "n_channels": self.n_channels,
            "unit": self.unit, "simulated": self.simulated, "hardware_verified": self.hardware_verified,
            "adc_max": self.adc_max, "note": self.note, "raw_dtype": self.raw_dtype, "counter_dtype": self.counter_dtype,
            "device_id": self.device_id,
        }


@dataclass
class GapRecord:
    """Разрыв потока ПЕРЕД отсчётом `at` пакета. lost=None и certain=False: число потерянных отсчётов неизвестно."""
    at: int
    lost: int | None
    certain: bool
    reason: str  # counter_gap | ambiguous_counter | reconnect | counter_reset | simulated_disconnect | packet_loss
    epoch_changed: bool = False


@dataclass
class PullResult:
    """Пакет данных источника. Первые три поля — прежний контракт; остальные обратно совместимо расширяют его.

    Единицы времени: host_mono_ns — time.monotonic_ns() хоста в момент ПРИЁМА (callback BLE / вызова pull), это не
    аппаратные часы платы и не момент оцифровки; задержка BLE/АЦП не известна и не компенсируется.
    """
    samples: np.ndarray  # (n, ch) сырые значения в единицах источника (float64 для обработки)
    lost: int = 0  # потерянные отсчёты (по счётчику пакетов), только достоверно известные
    ended: bool = False  # источник закончился (replay)
    raw: np.ndarray | None = None  # те же значения в нативном dtype (для записи); None -> записывается samples как float32
    counters: np.ndarray | None = None  # сырые счётчики пакетов (n,), если есть у источника
    counter_bits: int | None = None
    host_mono_ns: int | None = None  # приём последнего пакета пакета-батча
    recv_perf_ns: tuple[int, int] | None = None  # приём первого и последнего пакета батча по точному счётчику perf_counter (только для измерения задержки)
    epoch: int = 0  # эпоха потока: растёт при неоднозначном разрыве/реконнекте/сбросе счётчика
    connection_id: str | None = None
    source_kind: str | None = None
    gaps: list[GapRecord] = field(default_factory=list)
    duplicates: int = 0
    out_of_order: int = 0
    malformed: int = 0
    stream_first: int | None = None  # индекс первого принятого отсчёта в потоке подключения (без потерянных)


class Source(ABC):
    info: SourceInfo

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def stop(self) -> None: ...

    @abstractmethod
    def pull(self) -> PullResult:
        """Вернуть всё, что накоплено с прошлого вызова (может быть пусто)."""

    @property
    def connected(self) -> bool:
        return True

    def drain_events(self) -> list[dict]:
        """Диагностические события источника (реконнект, malformed и т.д.), накопленные с прошлого вызова."""
        return []

    def set_task(self, label: str | None) -> None:  # используется только симулятором
        pass
