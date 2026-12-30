"""Реестр устройств: описание (DeviceSpec), поиск и создание источника. Устройство добавляется одним вызовом register().

Свой адаптер кладётся в `eeg_studio/sources/community/<имя>.py` внутри репозитория: файл описывает DeviceSpec и вызывает register().
Код из сети не загружается, пакеты сами не ставятся. Как написать адаптер — docs/HARDWARE_ADAPTERS.md.

Статус проверки состоит из двух независимых частей:
  * software — чем проверена программа: синтетический поток, файл, петля на этом же компьютере;
  * physical — работала ли с этой студией настоящая плата: confirmed | not_verified. Допуска к реальному управлению это не даёт,
    за него отвечает отдельный флаг SourceInfo.hardware_verified."""
from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import re
from dataclasses import asdict, dataclass, field
from typing import Awaitable, Callable

from .base import Source

TRANSPORTS = ("ble", "serial", "lsl", "brainflow", "file", "other")
CAPABILITIES = ("battery", "impedance", "switches", "markers")
MAX_CHANNELS = 64  # больше не помещается ни на экран, ни в поток к странице
MAX_FLOW = 40_000.0  # каналы × частота: больше живой график и буферы не успевают
FS_RANGE = (100.0, 4000.0)  # живой поток: ниже 100 Гц не построить фильтры студии


class DeviceError(RuntimeError):
    """Понятная человеку причина, почему устройство не подключается."""


class MissingLibrary(DeviceError):
    pass


@dataclass(frozen=True)
class DeviceSpec:
    id: str
    name: str
    transport: str
    channels: int | None  # None — число сообщает само устройство
    rates: tuple[float, ...]  # пусто — частоту сообщает само устройство
    unit: str  # единица значений: «отсч. АЦП», «мкВ» или «сообщает устройство»
    software: str  # чем проверена программная часть
    physical: str = "not_verified"  # confirmed | not_verified
    physical_note: str = ""
    uv_per_unit: float | None = None  # None — перевод в микровольты неизвестен, и студия его не придумывает
    channel_names: tuple[str, ...] = ()
    reference: str = "неизвестно"
    capabilities: tuple[str, ...] = ()
    library: str | None = None  # модуль Python, без которого адаптер не работает
    package: str | None = None  # имя пакета в requirements-hardware.txt
    options: tuple[dict, ...] = ()  # поля формы: {"id", "title", "choices"?: [[значение, подпись]], "optional"?: bool,
    # "when"?: {"option", "values"} — поле нужно только при таком выборе, "auto"?: bool — тогда его можно оставить пустым}
    source: str = ""  # откуда взят протокол
    licence: str = ""

    def __post_init__(self):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,40}", self.id):
            raise ValueError(f"id устройства: латиница, цифры и дефис, получено {self.id!r}")
        if self.transport not in TRANSPORTS or self.physical not in ("confirmed", "not_verified") or set(self.capabilities) - set(CAPABILITIES):
            raise ValueError(f"{self.id}: неизвестный транспорт, статус или возможность")
        if self.channels is not None and not 1 <= self.channels <= MAX_CHANNELS or any(not FS_RANGE[0] <= r <= FS_RANGE[1] for r in self.rates):
            raise ValueError(f"{self.id}: каналов 1–{MAX_CHANNELS}, частота {FS_RANGE[0]:g}–{FS_RANGE[1]:g} Гц")
        if self.channel_names and self.channels is not None and len(self.channel_names) != self.channels:
            raise ValueError(f"{self.id}: имён каналов {len(self.channel_names)}, каналов {self.channels}")

    @property
    def available(self) -> bool:
        if not self.library:
            return True
        try:
            return importlib.util.find_spec(self.library) is not None
        except (ImportError, ValueError):
            return False

    def as_dict(self) -> dict:
        return {**asdict(self), "available": self.available, "missing": "" if self.available else missing_text(self)}


@dataclass
class Device:
    spec: DeviceSpec
    make: Callable[[dict], Source]  # параметры формы -> источник (ещё не запущенный)
    scan: Callable[[], Awaitable[list[dict]]] | None = None  # -> [{"title", "options"}]


@dataclass
class _Registry:
    devices: dict[str, Device] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    loaded: bool = False


REG = _Registry()
BUILTIN = ("npg_lite", "chords_serial", "lsl", "brainflow_src")


def missing_text(spec: DeviceSpec) -> str:
    return f"Нужна необязательная библиотека {spec.package or spec.library}: она указана в requirements-hardware.txt."


def need(module: str, package: str):
    """Необязательная библиотека: загружается при первом обращении; если её нет, причина понятна."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise MissingLibrary(f"Нужна необязательная библиотека {package}: она указана в requirements-hardware.txt.") from e
    except (OSError, RuntimeError) as e:  # пакет стоит, но его системная часть не загрузилась
        raise MissingLibrary(f"Библиотека {package} установлена, но не загружается: {e}") from e


def register(spec: DeviceSpec, make: Callable[[dict], Source], scan=None) -> DeviceSpec:
    old = REG.devices.get(spec.id)
    if old is not None and old.spec != spec:
        raise ValueError(f"устройство {spec.id} уже есть в реестре")
    REG.devices[spec.id] = Device(spec, make, scan)
    return spec


def load() -> dict[str, Device]:
    """Встроенные адаптеры и файлы папки community. Испорченный файл не мешает остальным: причина видна в списке устройств."""
    if not REG.loaded:
        REG.loaded = True
        from . import community
        names = [f"{__package__}.{m}" for m in BUILTIN] + [f"{community.__name__}.{m.name}" for m in pkgutil.iter_modules(community.__path__) if not m.name.startswith("_")]
        for n in names:
            try:
                importlib.import_module(n)
            except Exception as e:
                if n.startswith(community.__name__):
                    REG.errors[n.rsplit(".", 1)[-1]] = f"{type(e).__name__}: {e}"
                else:
                    raise
    return REG.devices


def get(device_id: str) -> Device:
    d = load().get(device_id)
    if d is None:
        raise KeyError(device_id)
    return d


def listing() -> dict:
    return {"devices": [d.spec.as_dict() | {"can_scan": d.scan is not None} for d in load().values()], "errors": dict(REG.errors)}


def make(device_id: str, options: dict | None) -> Source:
    """Источник по описанию. Лишние и слишком длинные параметры отклоняются: они приходят из формы."""
    d = get(device_id)
    if not d.spec.available:
        raise MissingLibrary(missing_text(d.spec))
    opt, known = {}, {o["id"]: o for o in d.spec.options}
    for k, v in (options or {}).items():
        if k not in known:
            raise DeviceError(f"неизвестный параметр {k}")
        if v is None or str(v).strip() == "":
            continue
        opt[k] = str(v).strip()
        if len(opt[k]) > 400:
            raise DeviceError(f"{known[k]['title']}: слишком длинное значение")
        if known[k].get("choices") and opt[k] not in {str(c[0]) for c in known[k]["choices"]}:
            raise DeviceError(f"{known[k]['title']}: нет такого варианта")
    if (miss := [o["title"] for o in d.spec.options if not o.get("optional") and o["id"] not in opt]):
        raise DeviceError("Укажите: " + ", ".join(miss) + ".")
    src = d.make(opt)
    src.info.device_id = device_id
    return src


async def scan(device_id: str) -> list[dict]:
    d = get(device_id)
    if not d.spec.available:
        raise MissingLibrary(missing_text(d.spec))
    return await d.scan() if d.scan else []


def physical(info) -> str | None:
    """Работала ли с этой студией настоящая плата такого вида. None — источник не устройство (симулятор, запись)."""
    d = load().get(getattr(info, "device_id", "") or "")
    return None if d is None or info.simulated or info.kind == "dataset" else d.spec.physical
