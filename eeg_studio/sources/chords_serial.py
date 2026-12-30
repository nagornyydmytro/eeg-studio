"""Платы Upside Down Labs и Arduino с прошивкой Chords по USB (последовательный порт).

Формат пакета сверен 27.12.2026 с исходным кодом производителя (код не копировался, реализация своя):
  - прошивки: github.com/upsidedownlabs/Chords-Arduino-Firmware, коммит 8562ae8 (GPL-3.0), NPG-LITE-Serial.ino и другие папки;
  - клиент: github.com/upsidedownlabs/Chords-Python, коммит c2b8b03, chordspy/chords_serial.py (MIT).

  Пакет (один отсчёт):  0xC7 0x7C | счётчик, 1 байт | каналы по 2 байта, старший первым | 0x01
  Команды:              "WHORU\\n" -> имя платы, "START\\n", "STOP\\n", "STATUS\\n"
  Скорость порта:       230400, у AVR (Uno, Nano, Mega) 115200

Число каналов и частота берутся из прошивки. Расхождение источников: для STM32G4 прошивка задаёт 250 Гц, клиент — 500; верим прошивке.
Разрядность STM32G4 в прошивке не задана, поэтому предел АЦП для неё неизвестен. Микровольты не указаны нигде: значения остаются отсчётами.
С настоящими платами модуль не проверялся: только с виртуальным потоком байтов."""
from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import deque

import numpy as np

from .base import GapRecord, PullResult, Source, SourceInfo
from .devices import DeviceError, DeviceSpec, need, register
from .npg_lite import CounterTracker

SYNC, END = b"\xc7\x7c", 0x01
HEADER = 3
AVR = 115200
FAST = 230400
# имя из ответа WHORU: (каналов, частота, разрядность АЦП | None)
BOARDS: dict[str, tuple[int, float, int | None]] = {
    "NPG-LITE-3CH": (3, 500.0, 12), "NPG-LITE-6CH": (6, 500.0, 12), "NPG-LITE": (3, 500.0, 12),  # последняя — прежние прошивки
    "UNO-R3": (6, 250.0, 10), "GENUINO-UNO": (6, 250.0, 10), "UNO-CLONE": (6, 250.0, 10), "NANO-CLASSIC": (8, 250.0, 10), "NANO-CLONE": (8, 250.0, 10),
    "MEGA-2560-R3": (16, 250.0, 10), "MEGA-2560-CLONE": (16, 250.0, 10), "UNO-R4": (6, 500.0, 14), "RPI-PICO-RP2040": (3, 500.0, 12),
    "GIGA-R1": (6, 500.0, 16), "STM32F4-BLACK-PILL": (8, 500.0, 12), "STM32G4-CORE-BOARD": (16, 250.0, None), "ESP32-S3": (16, 250.0, 12),
}
MAX_QUEUE = 4096
ASK_TIMES, ASK_S = 5, 1.0  # Arduino перезапускается при открытии порта и пару секунд молчит


class ChordsParser:
    """Поток байтов -> (счётчики, отсчёты). Мусор между пакетами пропускается, каждый его участок считается один раз."""

    def __init__(self, n_channels: int):
        self.n, self.size = n_channels, HEADER + 2 * n_channels + 1
        self.buf = bytearray()
        self.malformed = 0
        self._lost_sync = False

    def feed(self, data: bytes) -> tuple[np.ndarray, np.ndarray]:
        self.buf += data
        out, i, b = [], 0, self.buf
        while True:
            j = b.find(SYNC, i)
            if j < 0:
                j = len(b) - (1 if b[-1:] == SYNC[:1] else 0)  # первый байт метки мог прийти один
                self._skip(j > i)
                i = max(i, j)
                break
            self._skip(j > i)
            i = j
            if len(b) - i < self.size:
                break
            if b[i + self.size - 1] != END:
                self._skip(True)
                i += 1
                continue
            self._lost_sync = False
            out.append(bytes(b[i + 2:i + self.size - 1]))
            i += self.size
        del b[:i]
        if not out:
            return np.zeros(0, np.int64), np.zeros((0, self.n), np.uint16)
        a = np.frombuffer(b"".join(out), np.uint8).reshape(len(out), -1)
        return a[:, 0].astype(np.int64), a[:, 1:].reshape(len(out), self.n, 2).copy().view(">u2")[:, :, 0].astype(np.uint16)

    def _skip(self, bad: bool) -> None:
        if bad and not self._lost_sync:
            self.malformed += 1
            self._lost_sync = True


def encode_packet(counter: int, values) -> bytes:
    """Пакет документированного формата (тесты и виртуальная плата)."""
    return SYNC + bytes([counter & 0xFF]) + np.asarray(values, ">u2").tobytes() + bytes([END])


def _open(port: str, baud: int):
    serial = need("serial", "pyserial")
    try:
        p = serial.Serial(port, baudrate=baud, timeout=0.05, write_timeout=1)
    except (OSError, ValueError) as e:  # SerialException — наследник OSError
        raise DeviceError(f"Порт {port} не открывается: он занят другой программой или плата отключена.") from e
    if hasattr(p, "set_buffer_size"):
        p.set_buffer_size(rx_size=1 << 16)
    return p


class ChordsSerialSource(Source):
    def __init__(self, port: str, opener=None):
        self.port, self._opener = port, opener or _open
        self.info = SourceInfo(kind="serial", name="Плата с прошивкой Chords (USB)", fs=500.0, n_channels=6, unit="отсч. АЦП", simulated=False,
                               note="С настоящей платой эта студия не проверялась. Единицы (мкВ) производитель не указывает.", raw_dtype="uint16", counter_dtype="uint8")
        self.board: str | None = None
        self.connection_id = uuid.uuid4().hex[:8]
        self.error: str | None = None
        self.malformed = self.queue_overflow = self._bad_seen = 0
        self._parser, self._tracker = ChordsParser(self.info.n_channels), CounterTracker()
        self._queue: deque[dict] = deque()
        self._lock = threading.Lock()
        self._ser = self._thread = None
        self._run = False
        self._events: deque[dict] = deque(maxlen=1000)

    @property
    def connected(self) -> bool:
        return bool(self._run and self._thread and self._thread.is_alive())

    def _ask(self, baud: int) -> str | None:
        """Имя платы на этой скорости или None. Плата могла остаться включённой: сначала поток останавливается."""
        self._ser = s = self._opener(self.port, baud)
        for _ in range(ASK_TIMES):
            s.write(b"STOP\n")
            time.sleep(0.05)
            s.reset_input_buffer()
            s.write(b"WHORU\n")
            end, got = time.monotonic() + ASK_S, b""
            while time.monotonic() < end:
                got = (got + s.read(256))[-4096:]
                for line in got.split(b"\n")[:-1]:
                    if (name := line.strip().decode("ascii", "replace")) in BOARDS:
                        return name
        s.close()
        self._ser = None
        return None

    def _connect(self) -> None:
        try:
            self.board = self._ask(FAST) or self._ask(AVR)
        except OSError as e:
            self._close()
            raise DeviceError(f"Порт {self.port} перестал отвечать.") from e
        if self.board is None:
            raise DeviceError(f"Плата на порту {self.port} не назвала себя. Нужна прошивка Chords; студия прошивку не меняет.")
        n, fs, bits = BOARDS[self.board]
        i = self.info
        i.name, i.n_channels, i.fs, i.adc_max = f"{self.board} (USB)", n, fs, float((1 << bits) - 1) if bits else None
        i.unit = f"отсч. АЦП ({bits} бит)" if bits else "отсч. АЦП"
        if not self.board.startswith("NPG"):
            i.unit += f", {self.board}"  # отсчёты разных плат не сравниваются и не смешиваются в одной модели
        self._parser, self._tracker = ChordsParser(n), CounterTracker(fs)
        self._ser.reset_input_buffer()
        self._ser.write(b"START\n")
        self._run = True
        self._thread = threading.Thread(target=self._read, name="chords-serial", daemon=True)
        self._thread.start()

    async def start(self) -> None:
        await asyncio.to_thread(self._connect)

    def _read(self) -> None:
        try:
            while self._run:
                if (data := self._ser.read(max(1, min(self._ser.in_waiting, 65536)))):
                    self.on_bytes(data)
        except (OSError, TypeError, AttributeError) as e:  # кабель отсоединён; закрытый порт pyserial отвечает TypeError
            if self._run:
                self.error = f"Связь по USB прервалась ({type(e).__name__})."
                self._events.append({"kind": "serial_disconnect", "host_mono_ns": time.monotonic_ns()})
        self._run = False

    def on_bytes(self, data: bytes, host_ns: int | None = None) -> None:
        host_ns = time.monotonic_ns() if host_ns is None else host_ns
        c, x = self._parser.feed(data)
        self.malformed = self._parser.malformed
        if not len(c):
            return
        with self._lock:
            if len(self._queue) >= MAX_QUEUE:
                self.queue_overflow += 1  # пакет не принят явно; следующий принятый даст разрыв по счётчику
                if self.queue_overflow == 1:
                    self._events.append({"kind": "host_queue_overflow", "host_mono_ns": host_ns, "dropped_total": 1})
                return
            r = self._tracker.analyse(c, host_ns)
            keep = np.array(r["keep"], bool)
            self._queue.append({"x": x[keep], "c": c[keep], "gaps": r["gaps"], "dup": r["dup"], "ooo": r["ooo"], "epoch": self._tracker.epoch, "ns": host_ns, "pns": time.perf_counter_ns()})

    def pull(self) -> PullResult:
        with self._lock:
            take = []
            while self._queue and (not take or self._queue[0]["epoch"] == take[0]["epoch"]):
                take.append(self._queue.popleft())
        bad, self._bad_seen = self.malformed - self._bad_seen, self.malformed
        base = {"connection_id": self.connection_id, "source_kind": "serial", "malformed": bad}
        if not take:
            return PullResult(np.zeros((0, self.info.n_channels)), epoch=self._tracker.epoch, **base)
        gaps, off = [], 0
        for t in take:
            gaps += [GapRecord(at=off + p, lost=lost, certain=sure, reason=why, epoch_changed=ep) for p, lost, sure, why, ep in t["gaps"]]
            off += len(t["c"])
        raw = np.vstack([t["x"] for t in take])
        return PullResult(raw.astype(np.float64), lost=sum(g.lost or 0 for g in gaps if g.certain), raw=raw, counters=np.concatenate([t["c"] for t in take]), counter_bits=8,
                          host_mono_ns=take[-1]["ns"], recv_perf_ns=(take[0]["pns"], take[-1]["pns"]), epoch=take[0]["epoch"], gaps=gaps,
                          duplicates=sum(t["dup"] for t in take), out_of_order=sum(t["ooo"] for t in take), **base)

    def drain_events(self) -> list[dict]:
        out = []
        while self._events:
            out.append(self._events.popleft())
        return out

    def _close(self) -> None:
        self._run = False
        t, s = self._thread, self._ser
        if s is not None:
            try:
                s.write(b"STOP\n")
            except Exception:
                pass
        if t is not None and t is not threading.current_thread():
            t.join(2)
        if s is not None:
            try:
                s.close()
            except Exception:
                pass
        self._ser = self._thread = None

    async def stop(self) -> None:
        await asyncio.to_thread(self._close)


async def scan() -> list[dict]:
    need("serial", "pyserial")
    ports = need("serial.tools.list_ports", "pyserial")
    found = await asyncio.to_thread(lambda: list(ports.comports()))
    return [{"title": f"{p.device}: {p.description}", "options": {"port": p.device}} for p in found if p.vid is not None]  # только USB: порты Bluetooth не трогаем


SPEC = register(DeviceSpec(
    id="chords-serial", name="Платы Upside Down Labs и Arduino с прошивкой Chords (USB)", transport="serial", channels=None, rates=(250.0, 500.0), unit="отсч. АЦП",
    software="виртуальный поток байтов по формату прошивки", reference="задаётся подключением электродов", library="serial", package="pyserial",
    options=({"id": "port", "title": "Порт"},), source="https://github.com/upsidedownlabs/Chords-Arduino-Firmware", licence="GPL-3.0 (прошивка), код студии свой"),
    lambda o: ChordsSerialSource(o["port"]), scan)
