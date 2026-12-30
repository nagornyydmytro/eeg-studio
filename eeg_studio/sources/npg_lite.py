"""Адаптер NPG Lite (Upside Down Labs) по BLE.

Источники фактов (официальные, сверены 14.12.2026):
  - Chords-Arduino-Firmware / NPG-LITE-BLE.ino (GPL-3.0)
  - docs.upsidedownlabs.tech (NPG Lite, Beast Pack / VibZ+)
  - Chords-Web / chords-python (эталон визуализации; при первом подключении сверять с ним)
Ничего не выдумано; неизвестное помечено.

  Имя устройства:   "NPG-Lite-6CH:XX:XX" (Beast / VibZ+) или "NPG-Lite-3CH:XX:XX" (префикс "NPG")
  Service UUID:     4fafc201-1fb5-459e-8fcc-c5c9c331914b
  Data char:        beb5483e-36e1-4688-b7f5-ea07361b26a8   (Notify)
  Control char:     0000ff01-0000-1000-8000-00805f9b34fb   (Read/Write/Notify)  команды "START", "STOP", "WHORU"
  Battery char:     f633d0ec-46b4-43c1-a39f-1ca06d0602e1   (Read/Notify), один байт — процент
  Частота:          500 Гц на канал; 12-битный АЦП ESP32-C6; 10 отсчётов в одном уведомлении
  Отсчёт:           1 байт счётчика + по 2 байта на канал, big-endian (старший первыми)
                    3 канала: 7 байт/отсчёт, 70 байт/уведомление; 6 каналов: 13 байт, 130 байт.
  Beast / VibZ+:    6 BioAmp-каналов; Common Negative — переключатель на Playmate (не пайка);
                    питание USB-C или LiPo; электроды на теле — только от аккумулятора (без USB/зарядки).

НЕ УКАЗАНО в источниках (не используется как факт): физические единицы (мкВ) для каналов BioAmp,
коэффициент усиления GAIN_PIN в терминах мкВ/бит, задержка BLE от АЦП до уведомления.
Значения отдаются как сырые отсчёты АЦП (0…4095). Прошивку автоматически не меняем.

Приём, счётчик и переподключение проверены на реальной плате 23.12.2026. Аппаратная приёмка не завершена:
hardware_verified остаётся False до решения архитектора.
"""
from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import deque

import numpy as np

from .base import GapRecord, PullResult, Source, SourceInfo
from .devices import DeviceSpec, register

SERVICE_UUID = "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
DATA_CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"
CONTROL_CHAR_UUID = "0000ff01-0000-1000-8000-00805f9b34fb"
BATTERY_CHAR_UUID = "f633d0ec-46b4-43c1-a39f-1ca06d0602e1"
NAME_PREFIX = "NPG"
FS = 500.0
ADC_BITS = 12
ADC_MAX = float((1 << ADC_BITS) - 1)
MAX_QUEUE_PACKETS = 4096  # ~ 4096 пакетов BLE (десятки секунд) — предел накопления между вызовами pull()
MAX_EVENTS = 1000  # служебных событий между вызовами drain_events()
BLOCK_COUNT = 10


def channels_from_name(name: str | None) -> int | None:
    if not name:
        return None
    n = name.upper()
    if "6CH" in n:
        return 6
    if "3CH" in n:
        return 3
    return None


def parse_notification(data: bytes, n_channels: int) -> tuple[np.ndarray, np.ndarray]:
    """Разобрать одно уведомление в (counters[n], samples[n, ch]) по документированному формату.

    Бросает ValueError, если длина не кратна длине отсчёта.
    """
    sample_len = 1 + 2 * n_channels
    if len(data) == 0 or len(data) % sample_len != 0:
        raise ValueError(f"длина пакета {len(data)} не кратна {sample_len} (каналов: {n_channels})")
    n = len(data) // sample_len
    arr = np.frombuffer(data, dtype=np.uint8).reshape(n, sample_len)
    counters = arr[:, 0].astype(np.int64)
    hi = arr[:, 1::2].astype(np.int64)
    lo = arr[:, 2::2].astype(np.int64)
    samples = (hi << 8) | lo
    return counters, samples.astype(np.float64)


def encode_notification(counters: list[int], samples: np.ndarray) -> bytes:
    """Собрать пакет в документированном формате (для тестов и эмуляции платы)."""
    out = bytearray()
    for c, row in zip(counters, samples):
        out.append(int(c) & 0xFF)
        for v in row:
            v = int(v) & 0xFFFF
            out.append((v >> 8) & 0xFF)
            out.append(v & 0xFF)
    return bytes(out)


class CounterTracker:
    """Разбор 8-битного счётчика пакетов (+1 на отсчёт, по модулю 256; допущение из комментария прошивки «1 counter»).

    8 бит однозначны только при потере < 256 отсчётов (~0.5 с при 500 Гц). Поэтому:
      * пауза/тишина дольше AMBIGUOUS_AFTER отсчётов по часам хоста -> разрыв «неопределённый» (число потерь неизвестно)
        и НОВАЯ эпоха потока, даже если счётчик выглядит непрерывным;
      * несовпадение «счётчик vs время хоста» более INCONSISTENT -> то же самое;
      * повтор/обратный ход счётчика (дубликат, out-of-order) отбрасывается и считается, а не добавляется в сигнал.
    Время хоста — момент приёма уведомления (monotonic), а не аппаратные часы; его точность ограничена BLE-буферизацией.
    Недостающие отсчёты не подставляются.
    """
    MOD = 256
    AMBIGUOUS_AFTER = 200  # отсчётов (0.4 с при 500 Гц)
    INCONSISTENT = 100  # допустимое расхождение «потеряно по счётчику» и «прошло по часам хоста», отсчётов
    BEHIND = 224  # d >= BEHIND: счётчик «позади» последнего (дубликат/перестановка), а не потеря 223+ отсчётов

    def __init__(self, fs: float = FS) -> None:
        self.fs = fs
        self.last: int | None = None
        self.last_ns: int | None = None
        self.epoch = 0
        self.recent: deque[int] = deque(maxlen=32)
        self.duplicates = 0
        self.out_of_order = 0

    def reset(self) -> None:
        """Реконнект: следующий отсчёт начинает новую эпоху, число пропущенных за время отключения неизвестно."""
        self.last = None
        self.last_ns = None
        self.recent.clear()
        self.epoch += 1

    def analyse(self, counters: np.ndarray, host_ns: int | None = None) -> dict:
        """-> {keep: list[bool], gaps: [(pos_among_kept, lost|None, certain, reason, epoch_changed)], dup, ooo}"""
        n = len(counters)
        keep = [True] * n
        gaps: list[tuple] = []
        dup = ooo = 0
        pos_kept = 0
        pending_reset = self.last is None and self.epoch > 0  # после reset(): первый отсчёт = новая эпоха, потери неизвестны
        for i, c in enumerate(int(x) for x in counters):
            e = None
            if i == 0 and host_ns is not None and self.last_ns is not None:
                e = (host_ns - self.last_ns) * self.fs / 1e9  # прошло отсчётов по часам хоста
            if self.last is None:
                if pending_reset:
                    gaps.append((pos_kept, None, False, "reconnect", True))
                    pending_reset = False
            else:
                d = (c - self.last) % self.MOD
                if e is not None and e > self.AMBIGUOUS_AFTER:
                    self.epoch += 1
                    self.recent.clear()
                    gaps.append((pos_kept, None, False, "ambiguous_counter", True))
                elif d == 1:
                    pass
                elif d == 0 or d >= self.BEHIND:
                    if c in self.recent:
                        dup += 1
                    else:
                        ooo += 1
                    keep[i] = False
                    continue
                else:
                    lost = d - 1
                    if e is not None and abs(e - (lost + n)) > self.INCONSISTENT:
                        self.epoch += 1
                        self.recent.clear()
                        gaps.append((pos_kept, None, False, "counter_inconsistent", True))
                    else:
                        gaps.append((pos_kept, lost, True, "counter_gap", False))
            self.last = c
            if host_ns is not None:
                self.last_ns = host_ns
            self.recent.append(c)
            pos_kept += 1
        self.duplicates += dup
        self.out_of_order += ooo
        return {"keep": keep, "gaps": gaps, "dup": dup, "ooo": ooo}

    def update(self, counters: np.ndarray, host_ns: int | None = None) -> int:
        """Совместимый интерфейс: число достоверно потерянных отсчётов."""
        res = self.analyse(counters, host_ns)
        return int(sum(g[1] or 0 for g in res["gaps"] if g[2]))


LAG_WINDOW_S = 10.0
LAG_BACK_S = 0.2  # меньше половины наименьшей незаметной потери (256 отсчётов = 0,512 с)
HOLD_S = 0.4


class NpgLiteSource(Source):
    """BLE-источник. Подключение требует физической платы (не проверено без неё)."""

    _seen: dict[str, str] = {}  # адрес -> имя из последних поисков: имя задаёт число каналов

    def __init__(self, address: str | None = None):
        self.info = SourceInfo(
            kind="npg", name="NPG Lite Beast (BLE)", fs=FS, n_channels=6, unit="отсч. АЦП (12 бит)",
            simulated=False, hardware_verified=False, adc_max=ADC_MAX, raw_dtype="uint16", counter_dtype="uint8", device_id="npg-lite-beast",
            note="Единицы (мкВ) и усиление в документации не указаны. Приём пакетов проверен на плате 23.12.2026; аппаратная приёмка не завершена, совместимость полностью не проверена.",
        )
        self.address = address
        self._queue: deque[dict] = deque()  # ограничена MAX_QUEUE_PACKETS: при переполнении пакет НЕ принимается и считается
        self.queue_overflow = 0
        self._overflow_seen = 0
        self._tracker = CounterTracker()
        self._lags: deque[tuple[int, float]] = deque()  # (время приёма, опоздание потока относительно числа отсчётов) за последние LAG_WINDOW_S
        self._received = 0
        self._held: list[dict] = []  # пакеты после тишины, про которые ещё неясно: потеря это или задержка компьютера
        self.connection_id: str = uuid.uuid4().hex[:8]
        self.malformed = 0
        self._malformed_seen = 0
        self._events: deque[dict] = deque(maxlen=MAX_EVENTS)
        self.events_dropped = 0
        self._lock = threading.RLock()
        self._client = None
        self._link = 0  # номер соединения
        self._connected = False
        self.battery_percent: int | None = None
        self.device_name: str | None = None
        self.error: str | None = None

    @property
    def connected(self) -> bool:
        return self._connected

    @staticmethod
    async def scan(timeout: float = 6.0) -> list[dict]:
        from bleak import BleakScanner

        found = await BleakScanner.discover(timeout=timeout)
        out = []
        for d in found:
            if (d.name or "").upper().startswith(NAME_PREFIX):
                out.append({"name": d.name, "address": d.address})
                NpgLiteSource._seen[d.address] = d.name
        return out

    def _on_data(self, _sender, data: bytearray, host_ns: int | None = None) -> None:
        host_ns = time.monotonic_ns() if host_ns is None else host_ns
        try:
            counters, samples = parse_notification(bytes(data), self.info.n_channels)
        except ValueError as e:
            self.error = str(e)
            with self._lock:
                self.malformed += 1
                self._push_event({"kind": "malformed_packet", "host_mono_ns": host_ns, "len": len(data)})
            return
        with self._lock:
            if len(self._queue) >= MAX_QUEUE_PACKETS:
                # хост не успевает забирать пакеты: новые пакеты отбрасываются ЯВНО (счётчик + событие); следующий принятый
                # пакет даст разрыв по счётчику (или неоднозначность), поэтому «непрерывности» в записи не появится
                self.queue_overflow += 1
                self._push_event({"kind": "host_queue_overflow", "host_mono_ns": host_ns, "dropped_total": self.queue_overflow})
                return
            prev = self._tracker.last
            res = self._tracker.analyse(counters, host_ns)
            keep = np.array(res["keep"], dtype=bool)
            if not keep.any():
                self._queue.append({"n": 0, "dup": res["dup"], "ooo": res["ooo"], "epoch": self._tracker.epoch, "host_ns": host_ns})
                return
            self._queue.append({
                "raw": samples[keep].astype(np.uint16), "counters": counters[keep], "host_ns": host_ns, "perf_ns": time.perf_counter_ns(), "n": int(keep.sum()),
                "gaps": res["gaps"], "dup": res["dup"], "ooo": res["ooo"], "epoch": self._tracker.epoch,
                "epoch_changed": any(g[4] for g in res["gaps"]),
            })
            self._explain_silence(self._queue[-1], prev)

    def _explain_silence(self, ent: dict, prev: int | None) -> None:
        """Тишина дольше 0,4 с при непрерывном счётчике: потеряно кратное 256 отсчётов (≥0,51 с) или просто задержался компьютер.
        Различает сам поток: после задержки накопленные пакеты приходят разом и опоздание возвращается к прежнему, после потери — нет.
        Пока это неясно (до HOLD_S), пакет ждёт в очереди; не прояснилось — остаётся неопределённый разрыв."""
        self._received += ent["n"] + sum(g[1] or 0 for g in ent["gaps"] if g[2])
        now, lag = ent["host_ns"], ent["host_ns"] / 1e9 - self._received / FS
        breaks = [g for g in ent["gaps"] if g[4]]
        if breaks:
            known = self._held[0]["base"] if self._held else min((v for _, v in self._lags), default=None)
            whole = self._held or (self._lags and self._lags[-1][0] - self._lags[0][0] > 1e9)
            if [g[3] for g in breaks] == ["ambiguous_counter"] and prev is not None and (int(ent["counters"][0]) - prev) % 256 == 1 and whole:
                ent.update(base=known, until=now + int(HOLD_S * 1e9))
                self._held.append(ent)
            else:
                self._held, self._received = [], 0
                self._lags.clear()
                return
        if self._held:
            if lag <= self._held[0]["base"] + LAG_BACK_S:  # поток догнал: потерь не было
                for h in self._held:
                    h["gaps"] = [g for g in h["gaps"] if g[3] != "ambiguous_counter"]
                    h.pop("until")
                    i = next((k for k, e in enumerate(self._queue) if e is h), None)
                    for e in list(self._queue)[i or 0:]:
                        e["epoch"] -= 1
                    self._tracker.epoch -= 1
                self._held = []
            return
        self._lags.append((now, lag))
        while now - self._lags[0][0] > LAG_WINDOW_S * 1e9:
            self._lags.popleft()

    def _give_up(self) -> None:
        """Опоздание не исчезло: разрыв подтверждён, отсчёт опоздания начинается заново."""
        for h in self._held:
            h.pop("until", None)
        self._held, self._received = [], 0
        self._lags.clear()

    def _on_disconnect(self, _client) -> None:
        self._connected = False
        with self._lock:
            self._give_up()
            self._tracker.reset()  # данные после реконнекта — новая эпоха, число потерянных отсчётов неизвестно
            self._push_event({"kind": "ble_disconnect", "host_mono_ns": time.monotonic_ns()})

    def _take_malformed(self) -> int:
        with self._lock:
            d, self._malformed_seen = self.malformed - self._malformed_seen, self.malformed
        return d

    def _push_event(self, ev: dict) -> None:
        """Служебные события ограничены (MAX_EVENTS): при переполнении самое старое вытесняется, потеря считается и сообщается."""
        if len(self._events) >= MAX_EVENTS:
            self.events_dropped += 1
        self._events.append(ev)

    def drain_events(self) -> list[dict]:
        with self._lock:
            ev = list(self._events)
            self._events.clear()
            if self.events_dropped:
                ev.append({"kind": "diag_events_dropped", "count": self.events_dropped, "host_mono_ns": time.monotonic_ns()})
                self.events_dropped = 0
        return ev

    def _on_battery(self, _sender, data: bytearray) -> None:
        if data:
            self.battery_percent = int(data[0])

    async def start(self) -> None:
        from bleak import BleakClient, BleakScanner

        addr = self.address
        devices = await self.scan()
        if addr is None:
            if not devices:
                raise RuntimeError("Устройство NPG не найдено по BLE. Включите питание от батареи и Bluetooth.")
            addr = devices[0]["address"]
            self.device_name = devices[0]["name"]
        elif not self.device_name:
            self.device_name = self._seen.get(addr)
        n_ch = channels_from_name(self.device_name)
        if not n_ch:  # не угадываем: неверное число каналов делает все пакеты нечитаемыми или перемешивает каналы
            raise RuntimeError(f"Не удалось определить число каналов по имени платы ({self.device_name or 'имя не получено'}). Повторите поиск.")
        self.connection_id = uuid.uuid4().hex[:8]
        self._link = link = self._link + 1  # запоздалые пакеты и сообщение об обрыве прежнего соединения в новое не попадают
        mine = lambda fn: lambda *a: fn(*a) if self._link == link else None  # noqa: E731
        self._client = BleakClient(addr, disconnected_callback=mine(self._on_disconnect))
        await self._client.connect()
        self.info.n_channels = n_ch
        self.info.device_id = "npg-lite-beast" if n_ch == 6 else "npg-lite-3ch"
        await self._client.start_notify(DATA_CHAR_UUID, mine(self._on_data))
        try:
            await self._client.start_notify(BATTERY_CHAR_UUID, self._on_battery)
            self.battery_percent = int((await self._client.read_gatt_char(BATTERY_CHAR_UUID))[0])
        except Exception:
            pass
        await self._client.write_gatt_char(CONTROL_CHAR_UUID, b"START", response=True)
        self._connected = True

    async def reconnect(self) -> None:
        """Повторное подключение к ТОЙ ЖЕ плате. Счётчик начинает новую эпоху, поэтому разрыв остаётся видимым в записи."""
        n = self.info.n_channels
        self.address = self.address or (self._client.address if self._client is not None else None)
        if self._client is not None:
            await self.stop()
        with self._lock:
            if self._tracker.last is not None:
                self._tracker.reset()
        await self.start()
        if self.info.n_channels != n:
            await self.stop()
            raise RuntimeError("подключилась плата с другим числом каналов")

    async def stop(self) -> None:
        c = self._client
        self._connected = False
        if c is None:
            return
        try:
            if c.is_connected:
                await asyncio.wait_for(c.write_gatt_char(CONTROL_CHAR_UUID, b"STOP", response=True), 5)
        except Exception:
            pass
        try:  # отключаемся и при неудачном STOP: удерживаемая плата не видна в поиске
            await asyncio.wait_for(c.disconnect(), 10)
        except Exception:
            pass
        self._client = None
        self._link += 1

    def pull(self) -> PullResult:
        """Всё накопленное одной эпохи потока (если эпоха сменилась — остаток отдаётся следующим вызовом)."""
        nch = self.info.n_channels
        with self._lock:
            if not self._queue:
                return PullResult(np.zeros((0, nch)), epoch=self._tracker.epoch, connection_id=self.connection_id, source_kind="npg",
                                  malformed=self._take_malformed())
            if self._held and time.monotonic_ns() > self._held[0]["until"]:
                self._give_up()
            if "until" in self._queue[0]:
                return PullResult(np.zeros((0, nch)), epoch=self._queue[0]["epoch"] - 1, connection_id=self.connection_id, source_kind="npg",
                                  malformed=self._take_malformed())
            first_epoch = self._queue[0]["epoch"]
            take: list[dict] = []
            while self._queue and "until" not in self._queue[0] and (not take or self._queue[0]["epoch"] == first_epoch):
                take.append(self._queue.popleft())
        raws, ctrs, gaps = [], [], []
        off = lost = dup = ooo = 0
        for ent in take:
            dup += ent.get("dup", 0)
            ooo += ent.get("ooo", 0)
            if not ent["n"]:
                continue
            for pos, lo, certain, reason, ech in ent["gaps"]:
                gaps.append(GapRecord(at=off + pos, lost=lo, certain=certain, reason=reason, epoch_changed=ech))
                if certain and lo:
                    lost += lo
            raws.append(ent["raw"])
            ctrs.append(ent["counters"])
            off += ent["n"]
        host_ns = take[-1]["host_ns"]
        if not raws:
            return PullResult(np.zeros((0, nch)), epoch=first_epoch, duplicates=dup, out_of_order=ooo, host_mono_ns=host_ns,
                              connection_id=self.connection_id, source_kind="npg")
        raw, got = np.vstack(raws), [t["perf_ns"] for t in take if t["n"]]
        return PullResult(raw.astype(np.float64), lost=lost, raw=raw, counters=np.concatenate(ctrs), counter_bits=8,
                          host_mono_ns=host_ns, recv_perf_ns=(got[0], got[-1]), epoch=first_epoch, connection_id=self.connection_id, source_kind="npg",
                          gaps=gaps, duplicates=dup, out_of_order=ooo, malformed=self._take_malformed())


class FakeNpgBoard:
    """Эмулятор платы для тестов: формирует пакеты строго по документированному формату."""

    def __init__(self, n_channels: int = 6, seed: int = 1):
        self.n_channels = n_channels
        self.counter = 0
        self.rng = np.random.default_rng(seed)

    def next_notification(self, drop: int = 0) -> bytes:
        self.counter = (self.counter + drop) % 256
        cs, rows = [], []
        for _ in range(BLOCK_COUNT):
            cs.append(self.counter)
            self.counter = (self.counter + 1) % 256
            rows.append(self.rng.integers(1800, 2300, size=self.n_channels))
        return encode_notification(cs, np.array(rows))


async def _scan(n_channels: int) -> list[dict]:
    return [{"title": d["name"], "options": {"address": d["address"]}} for d in await NpgLiteSource.scan(5.0) if channels_from_name(d["name"]) == n_channels]


def _spec(id_: str, name: str, n: int, **kw) -> None:
    register(DeviceSpec(id=id_, name=name, transport="ble", channels=n, rates=(FS,), unit="отсч. АЦП (12 бит)", reference="REF и минус (CN или AxN) задаются подключением",
                        capabilities=("battery",), options=({"id": "address", "title": "Адрес Bluetooth", "optional": True},),
                        source="https://github.com/upsidedownlabs/Chords-Arduino-Firmware", licence="GPL-3.0 (прошивка), код студии свой", **kw),
             lambda o: NpgLiteSource(o.get("address")), lambda: _scan(n))


_spec("npg-lite-beast", "NPG Lite Beast, 6 каналов (Bluetooth)", 6, software="эмулятор пакетов прошивки", physical="confirmed",
      physical_note="Приём, счётчик и переподключение проверены на плате 23.12.2026. Аппаратная приёмка не завершена.")
_spec("npg-lite-3ch", "NPG Lite, 3 канала (Bluetooth)", 3, software="эмулятор пакетов прошивки; формат тот же, каналов три")
