"""Адаптеры устройств: реестр, Chords по USB, LSL и BrainFlow на заменителях библиотек, прежнее поведение Beast. Настоящих плат тесты не касаются."""
import asyncio
import importlib.machinery
import sys
import time
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import analysis, prep, storage
from eeg_studio.experiments import library_bio
from eeg_studio.sources import brainflow_src as BF, chords_serial as CS, devices, lsl, npg_lite as N
from eeg_studio.sources.base import PullResult, Source, SourceInfo

H = {"X-EEG-Token": "TESTTOKEN"}


@pytest.fixture
def client():
    from eeg_studio.app import create_app

    with TestClient(create_app(port=8765, kill_switch=False, token="TESTTOKEN"), base_url="http://127.0.0.1:8765", headers=H) as c:
        yield c


def _stub(monkeypatch, name, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    m.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, m)
    return m


# ---------------------------------------------------------------- реестр
def test_registry_lists_devices_with_two_separate_statuses():
    d = {x["id"]: x for x in devices.listing()["devices"]}
    assert {"npg-lite-beast", "npg-lite-3ch", "chords-serial", "lsl", "brainflow"} <= set(d)
    assert [k for k, x in d.items() if x["physical"] == "confirmed"] == ["npg-lite-beast"]  # другие платы к студии не подключались
    assert all(x["software"] and x["source"] and x["licence"] for x in d.values())
    assert d["npg-lite-beast"]["channels"] == 6 and d["npg-lite-beast"]["rates"] == (500.0,) and d["npg-lite-beast"]["uv_per_unit"] is None


@pytest.mark.parametrize("bad", [{"id": "Bad Id"}, {"transport": "telepathy"}, {"physical": "maybe"}, {"channels": 0}, {"channels": 500}, {"rates": (1.0,)}, {"channel_names": ("C3",)}, {"capabilities": ("magic",)}])
def test_spec_is_validated(bad):
    base = dict(id="x-1", name="X", transport="other", channels=2, rates=(250.0,), unit="мкВ", software="нет")
    devices.DeviceSpec(**base)
    with pytest.raises(ValueError):
        devices.DeviceSpec(**{**base, **bad})


def test_community_folder_and_broken_adapter(tmp_path, monkeypatch):
    from eeg_studio.sources import community
    (tmp_path / "good_board.py").write_text("from eeg_studio.sources.devices import DeviceSpec, register\n"
                                            "register(DeviceSpec(id='good-board', name='G', transport='other', channels=1, rates=(250.0,), unit='мкВ', software='нет'), lambda o: None)\n", "utf-8")
    (tmp_path / "broken_board.py").write_text("1/0\n", "utf-8")
    monkeypatch.setattr(community, "__path__", [str(tmp_path)])
    monkeypatch.setattr(devices, "REG", devices._Registry(devices=dict(devices.load())))
    r = devices.listing()
    assert "good-board" in {x["id"] for x in r["devices"]} and "ZeroDivisionError" in r["errors"]["broken_board"]
    for m in ("good_board", "broken_board"):
        sys.modules.pop(f"{community.__name__}.{m}", None)


def test_missing_library_is_explained_and_options_are_checked(monkeypatch):
    real = devices.importlib.util.find_spec
    monkeypatch.setattr(devices.importlib.util, "find_spec", lambda n, *a: None if n in ("pylsl", "brainflow", "serial") else real(n, *a))
    for k in ("lsl", "brainflow", "chords-serial"):
        with pytest.raises(devices.MissingLibrary, match="requirements-hardware.txt"):
            devices.make(k, {})
        with pytest.raises(devices.MissingLibrary):
            asyncio.run(devices.scan(k))
    with pytest.raises(devices.MissingLibrary, match="нет_такой"):
        devices.need("no_such_module_xyz", "нет_такой")
    with pytest.raises(devices.DeviceError, match="неизвестный параметр"):
        devices.make("npg-lite-beast", {"cmd": "x"})
    with pytest.raises(devices.DeviceError, match="слишком длинное"):
        devices.make("npg-lite-beast", {"address": "x" * 500})


def test_api_lists_devices_and_refuses_without_library(client, monkeypatch):
    real = devices.importlib.util.find_spec
    monkeypatch.setattr(devices.importlib.util, "find_spec", lambda n, *a: None if n in ("pylsl", "brainflow", "serial") else real(n, *a))
    d = client.get("/api/devices").json()
    assert d["current"] == "" and d["lsl_out"] is False and next(x for x in d["devices"] if x["id"] == "lsl")["missing"]
    r = client.post("/api/source", json={"kind": "device", "device": "lsl", "options": {"uid": "1"}})
    assert r.status_code == 409 and "pylsl" in r.json()["detail"]
    assert client.post("/api/source", json={"kind": "device", "device": "nope"}).status_code == 404
    assert client.post("/api/devices/scan", json={"device": "nope"}).status_code == 404
    assert client.get("/api/state").json()["source"]["kind"] == "simulator"  # неудача источник не меняет


# ---------------------------------------------------------------- Beast без изменений
def test_beast_is_unchanged():
    s = N.NpgLiteSource()
    i = s.info
    assert (i.kind, i.fs, i.n_channels, i.unit, i.adc_max, i.raw_dtype, i.counter_dtype) == ("npg", 500.0, 6, "отсч. АЦП (12 бит)", 4095.0, "uint16", "uint8")
    assert i.hardware_verified is False and i.device_id == "npg-lite-beast" and devices.physical(i) == "confirmed"
    b, ns = N.FakeNpgBoard(), 10 ** 9
    for k in range(5):
        s._on_data(None, b.next_notification(drop=3 if k == 2 else 0), ns + k * 20_000_000)
    r = s.pull()
    assert r.raw.shape == (50, 6) and r.raw.dtype == np.uint16 and r.lost == 3 and [g.reason for g in r.gaps] == ["counter_gap"]


def test_three_channel_board_uses_the_same_packets():
    s = N.NpgLiteSource()
    s.info.n_channels = 3
    s._on_data(None, N.FakeNpgBoard(3).next_notification(), 10 ** 9)
    assert s.pull().raw.shape == (10, 3) and s.malformed == 0


# ---------------------------------------------------------------- Chords
def test_chords_packet_matches_firmware_bytes():
    assert CS.encode_packet(5, [0x0102, 0x0FFF, 0]) == bytes([0xC7, 0x7C, 5, 1, 2, 0x0F, 0xFF, 0, 0, 1])
    assert all(1 <= n <= 16 and fs in (250.0, 500.0) for n, fs, _ in CS.BOARDS.values())


def test_chords_parser_any_chunking_and_garbage():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4096, (300, 6)).astype(np.uint16)
    x[10] = 0xC77C  # значения, похожие на начало пакета
    data = b"NPG-LITE-6CH\r\n" + b"".join(CS.encode_packet(i, r) for i, r in enumerate(x))
    for step in (1, 7, 16, 5000):
        p = CS.ChordsParser(6)
        got = [p.feed(data[a:a + step]) for a in range(0, len(data), step)]
        assert np.array_equal(np.vstack([g[1] for g in got]), x) and list(np.concatenate([g[0] for g in got])) == [i % 256 for i in range(300)] and p.malformed == 1
    p = CS.ChordsParser(6)
    size = len(CS.encode_packet(0, x[0]))
    c, y = p.feed(data[14:14 + size * 20 + 5] + data[14 + size * 21:])  # из потока выпала часть пакета
    assert len(c) in (298, 299) and p.malformed == 1
    p = CS.ChordsParser(3)
    p.feed(rng.integers(0, 256, 200_000).astype(np.uint8).tobytes())
    assert len(p.buf) < 64  # мусор не копится


class FakeSerial:
    """Виртуальная плата на последовательном порте: отвечает на команды прошивки и шлёт пакеты."""

    def __init__(self, name="UNO-R4", n=6, baud=CS.FAST, dies_after=None):
        self.name, self.n, self.baud, self.dies = name, n, baud, dies_after
        self.out, self.run, self.k, self.closed, self.cmds = bytearray(), False, 0, False, []

    def open(self, _port, baud):
        self.now = baud
        return self

    def write(self, b):
        self.cmds.append(b)
        if self.now != self.baud:
            return
        if b == b"WHORU\n":
            self.out += self.name.encode() + b"\r\n"
        self.run = {b"START\n": True, b"STOP\n": False}.get(b, self.run)

    def reset_input_buffer(self):
        self.out.clear()

    @property
    def in_waiting(self):
        return len(self.out)

    def read(self, n):
        if self.dies and self.k > self.dies:
            raise OSError("кабель")
        if self.run:
            for _ in range(5):
                self.out += CS.encode_packet(self.k, [self.k % 1000] * self.n)
                self.k += 1
        time.sleep(0.002)
        b = bytes(self.out[:n])
        del self.out[:n]
        return b

    def close(self):
        self.closed = True


def _collect(src, n, limit=5.0):
    out, end = [], time.monotonic() + limit
    while sum(len(r.samples) for r in out) < n and time.monotonic() < end:
        out.append(src.pull())
        time.sleep(0.01)
    return out


@pytest.mark.parametrize("name,n,baud,fs", [("UNO-R4", 6, CS.FAST, 500.0), ("MEGA-2560-R3", 16, CS.AVR, 250.0)])
def test_chords_source_identifies_board_and_streams(monkeypatch, name, n, baud, fs):
    monkeypatch.setattr(CS, "ASK_S", 0.03)
    f = FakeSerial(name, n, baud)
    s = CS.ChordsSerialSource("COM9", opener=f.open)
    asyncio.run(s.start())
    rs = _collect(s, 200)
    asyncio.run(s.stop())
    x = np.vstack([r.raw for r in rs if r.raw is not None])
    assert (s.info.fs, s.info.n_channels) == (fs, n) and name in s.info.unit and x.dtype == np.uint16 and x.shape[1] == n
    assert np.array_equal(x[:, 0], np.arange(len(x)) % 1000) and sum(r.lost for r in rs) == 0
    assert f.closed and f.cmds[-1] == b"STOP\n" and not s.connected


def test_chords_unknown_board_and_pulled_cable(monkeypatch):
    monkeypatch.setattr(CS, "ASK_S", 0.01)
    f = FakeSerial("SOMETHING")
    with pytest.raises(devices.DeviceError, match="не назвала себя"):
        asyncio.run(CS.ChordsSerialSource("COM9", opener=f.open).start())
    assert f.closed
    monkeypatch.setattr(CS, "ASK_S", 0.05)
    s = CS.ChordsSerialSource("COM9", opener=FakeSerial(dies_after=50).open)
    asyncio.run(s.start())
    _collect(s, 40)
    end = time.monotonic() + 3
    while s.connected and time.monotonic() < end:
        time.sleep(0.01)
    assert not s.connected and s.error and [e["kind"] for e in s.drain_events()] == ["serial_disconnect"]
    asyncio.run(s.stop())


def test_usb_board_needs_laptop_on_battery():
    assert prep.serial_power_problems({"on_ac": True}) and prep.serial_power_problems({"on_ac": False}) == []


# ---------------------------------------------------------------- LSL (заменитель pylsl)
class FakeDesc:
    def __init__(self):
        self.v, self.kids = {}, []

    def append_child_value(self, k, v):
        self.v[k] = v

    def append_child(self, _n):
        self.kids.append(FakeDesc())
        return self.kids[-1]

    def child_value(self, k):
        return self.v.get(k, "")


class FakeInfo:
    def __init__(self, name, type_, n, fs, fmt="float32", source_id="amp", labels=None, units=None):
        self._ = (name, type_, n, fs, fmt, source_id)
        self.labels, self.units, self.d = labels, units, FakeDesc()

    name = lambda s: s._[0]
    channel_count = lambda s: s._[2]
    nominal_srate = lambda s: s._[3]
    channel_format = lambda s: 3 if s._[4] == "string" else 1
    source_id = lambda s: s._[5]
    uid = lambda s: "uid-" + s._[0]
    hostname = lambda s: "pc"
    desc = lambda s: s.d
    get_channel_labels = lambda s: s.labels
    get_channel_units = lambda s: s.units


@pytest.fixture
def fake_lsl(monkeypatch):
    net = types.SimpleNamespace(streams=[], data=[], sent=[], opened=0)

    class Inlet:
        def __init__(self, info, **_kw):
            self.i = info

        def info(self, timeout=0):
            return self.i

        def open_stream(self, timeout=0):
            pass

        def close_stream(self):
            pass

        def pull_chunk(self, timeout=0.0, max_samples=0):
            return net.data.pop(0) if net.data else ([], [])

    class Outlet:
        def __init__(self, info):
            net.opened += 1
            net.info = info

        def push_chunk(self, x):
            net.sent.append(np.array(x))
    _stub(monkeypatch, "pylsl", resolve_streams=lambda wait_time=1.0: list(net.streams), StreamInlet=Inlet, StreamOutlet=Outlet, StreamInfo=FakeInfo)
    return net


def test_lsl_inlet_scales_named_units_and_marks_gaps(fake_lsl):
    fake_lsl.streams = [FakeInfo("Amp", "EEG", 2, 250, labels=["C3", "C4"], units=["millivolts"] * 2), FakeInfo("Marks", "Markers", 1, 0, "string"), FakeInfo("Mine", "EEG", 2, 250, source_id=lsl.OWN + "1")]
    found = asyncio.run(devices.scan("lsl"))
    assert ["why" in f for f in found] == [False, True, True]
    s = devices.make("lsl", found[0]["options"])
    asyncio.run(s.start())
    assert s.info.unit == "мкВ" and s.channel_names == ["C3", "C4"] and s.info.fs == 250 and s.info.device_id == "lsl" and not s.info.simulated
    fake_lsl.data = [([[1, 2], [3, 4]], [10.0, 10.004]), ([[5, 6], [7, 8]], [10.008, 12.0])]
    a, b, c = s.pull(), s.pull(), s.pull()
    assert np.array_equal(a.samples, [[1000, 2000], [3000, 4000]]) and not a.gaps and a.epoch == 0
    assert [(g.at, g.lost, g.certain) for g in b.gaps] == [(1, None, False)] and b.epoch == 1 and c.samples.shape == (0, 2)


@pytest.mark.parametrize("units,unit", [(None, "единицы не указаны"), (["adc counts"] * 2, "единицы отправителя: adc counts"), (["uV", "volts"], "единицы не указаны")])
def test_lsl_unknown_units_are_not_called_microvolts(fake_lsl, units, unit):
    fake_lsl.streams = [FakeInfo("Amp", "EEG", 2, 250, units=units)]
    s = lsl.LslSource("uid-Amp")
    asyncio.run(s.start())
    assert s.info.unit == unit
    with pytest.raises(devices.DeviceError, match="исчез"):
        asyncio.run(lsl.LslSource("uid-none").start())


def test_lsl_outlet_is_off_by_default_and_honest_about_units(fake_lsl):
    o, info = lsl.LslOutlet(), SourceInfo("npg", "Плата", 500.0, 2, "отсч. АЦП (12 бит)", False)
    o.push(info, ["C3", "C4"], np.ones((3, 2)))
    assert fake_lsl.opened == 0
    o.enable(True)
    o.push(info, ["C3", "C4"], np.ones((3, 2)))
    o.push(info, ["C3", "C4"], np.ones((3, 2)))
    assert fake_lsl.opened == 1 and len(fake_lsl.sent) == 2 and fake_lsl.sent[0].dtype == np.float32
    ch = fake_lsl.info.d.kids[0].kids
    assert [c.v["label"] for c in ch] == ["C3", "C4"] and ch[0].v["unit"] == "ADC counts" and fake_lsl.info.d.v["eeg_studio_simulated"] == "0"
    o.push(info, ["C3", "Cz"], np.ones((3, 2)))
    assert fake_lsl.opened == 2  # сменились электроды: прежнее описание потока было бы ложью


def test_lsl_outlet_failure_does_not_stop_the_stream(client, fake_lsl, monkeypatch):
    assert client.post("/api/lsl/outlet", json={"on": "yes"}).status_code == 400
    assert client.post("/api/lsl/outlet", json={"on": True}).json() == {"on": True}
    hub, end = client.app.state.hub, time.monotonic() + 5
    while not fake_lsl.sent and time.monotonic() < end:
        time.sleep(0.02)
    assert fake_lsl.sent and fake_lsl.sent[0].shape[1] == 6 and fake_lsl.info.d.v["eeg_studio_simulated"] == "1"
    monkeypatch.setattr(hub.lsl_out, "push", lambda *a: 1 / 0)
    while hub.lsl_out.on and time.monotonic() < end:
        time.sleep(0.02)
    n = hub.total
    time.sleep(0.3)
    assert not hub.lsl_out.on and hub.total > n


# ---------------------------------------------------------------- BrainFlow (заменитель библиотеки)
@pytest.fixture
def fake_bf(monkeypatch):
    box = types.SimpleNamespace(data=[], fail=False, released=0)

    class Shim:
        def __init__(self, bid, params):
            self.bid, box.params = bid, params

        @staticmethod
        def get_board_descr(b):
            if b == 17:
                return {"name": "Slow", "sampling_rate": 25, "eeg_channels": [1], "timestamp_channel": 0}
            return {"name": "Cyton", "sampling_rate": 250, "eeg_channels": [1, 2], "eeg_names": "C3,C4", "timestamp_channel": 3, "package_num_channel": 0, "battery_channel": 4}

        disable_board_logger = staticmethod(lambda: None)

        def prepare_session(self):
            if box.fail:
                raise RuntimeError("BOARD_NOT_READY")

        start_stream = stop_stream = lambda self, *a: None

        def release_session(self):
            box.released += 1

        def get_board_data(self):
            return box.data.pop(0) if box.data else np.zeros((5, 0))
    _stub(monkeypatch, "brainflow")
    _stub(monkeypatch, "brainflow.board_shim", BoardShim=Shim, BrainFlowInputParams=lambda: types.SimpleNamespace())
    return box


def _bf(pk, t):
    pk = np.asarray(pk, float)
    return np.stack([pk, pk * 10, -pk, np.asarray(t, float), np.full(len(pk), 77.0)])


def test_brainflow_counts_losses_and_long_pause(fake_bf):
    s = devices.make("brainflow", {"board": "0", "port": "COM5"})
    asyncio.run(s.start())
    assert s.info.kind == "brainflow" and not s.info.simulated and s.info.unit == "мкВ" and s.channel_names == ["C3", "C4"] and fake_bf.params.serial_port == "COM5"
    fake_bf.data = [_bf([254, 255, 0, 1], [1, 1.004, 1.008, 1.012]), _bf([4, 5], [1.024, 1.028]), _bf([5, 6, 60], [1.028, 1.032, 3.0])]
    a, b, c = s.pull(), s.pull(), s.pull()
    assert a.lost == 0 and not a.gaps and np.array_equal(a.samples[:, 0], [2540, 2550, 0, 10]) and s.battery_percent == 77
    assert b.lost == 2 and b.gaps[0].certain
    assert c.duplicates == 1 and len(c.samples) == 2 and [(g.at, g.lost, g.epoch_changed) for g in c.gaps] == [(1, None, True)] and c.epoch == 1
    asyncio.run(s.stop())
    assert fake_bf.released == 1 and not s.connected


def test_brainflow_kinds_and_errors(fake_bf, tmp_path):
    assert devices.make("brainflow", {"board": "-1"}).info.simulated
    f = tmp_path / "a.csv"
    f.write_text("0", "utf-8")
    p = devices.make("brainflow", {"board": "-3", "file": str(f), "master": "0"}).info
    assert p.kind == "dataset" and not p.simulated and devices.physical(p) is None
    for o in ({"board": "-3"}, {"board": "-3", "file": str(tmp_path / "no"), "master": "0"}, {"board": "999"}, {}):
        with pytest.raises(devices.DeviceError):
            devices.make("brainflow", o)
    with pytest.raises(devices.DeviceError, match="не подходит"):
        asyncio.run(devices.make("brainflow", {"board": "17"}).start())
    fake_bf.fail = True
    with pytest.raises(devices.DeviceError, match="BOARD_NOT_READY"):
        asyncio.run(devices.make("brainflow", {"board": "0"}).start())


# ---------------------------------------------------------------- чужое устройство в студии
class OtherDevice(Source):
    def __init__(self, fs=250.0, names=("Fp1", "C4", "X1", "C3"), n=4, simulated=False):
        self.info = SourceInfo("lsl", "Чужой усилитель", fs, n, "мкВ", simulated, device_id="lsl")
        self.channel_names, self.t = list(names), None

    async def start(self):
        self.t = time.monotonic()

    async def stop(self):
        self.t = None

    def pull(self):
        now = time.monotonic()
        n = int((now - self.t) * self.info.fs) if self.t else 0
        if n:
            self.t += n / self.info.fs
        return PullResult(np.random.default_rng(n).normal(0, 20, (n, self.info.n_channels)), host_mono_ns=time.monotonic_ns())


def _connect(client, src):
    client.portal.call(client.app.state.hub.set_source, src)
    hub, end = client.app.state.hub, time.monotonic() + 5
    while not hub.live and time.monotonic() < end:
        time.sleep(0.02)
    return hub


def test_other_device_needs_preparation_like_a_board(client):
    own = client.get("/api/state").json()["positions"]
    hub = _connect(client, OtherDevice())
    assert hub.on_board and not hub.on_npg and hub.positions == ["Fp1", "C4", "Ch3", "C3"]
    r = client.post("/api/record/start", json={"title": "t"})
    assert r.status_code == 428  # согласие и безопасность обязательны для любого живого устройства
    pid = client.get("/api/profiles").json()["active"]
    client.post(f"/api/profiles/{pid}/consent", json={"given": True})
    safe = {s["id"]: True for s in client.get("/api/guides").json()["safety"]}
    assert client.post("/api/prep/confirm", json={"protocol": "alpha_eyes", "montage": "eeg1_c3"}).status_code in (400, 403)
    assert hub.power_problems() == []  # правило про USB платы NPG к чужому усилителю не относится
    with pytest.raises(ValueError, match="нет каналов Cz"):
        hub.confirm_prep("mi_lr", None, safe)  # схеме на шесть электродов у этого усилителя не хватает мест
    m = hub.confirm_prep(library_bio.MI_SCREEN.id, "eeg2_c3_c4", safe)
    assert [hub.positions[c] for c in m["channels"]] == m["names"]  # канал найден по имени, а не по порядку
    client.portal.call(hub.use_simulator)
    assert hub.positions == own  # электроды участника вернулись


def test_other_device_recording_says_what_it_is(client):
    hub = _connect(client, OtherDevice(simulated=True))
    assert not hub.on_board
    rec = client.portal.call(lambda: _start(hub))
    time.sleep(0.4)
    client.portal.call(lambda: _stop(hub))
    m = storage.open_session(rec).meta
    assert m["source_kind"] == "simulator" and m["device"] == {"id": "lsl", "physical": None} and m["fs"] == 250 and m["n_channels"] == 4


async def _start(hub):
    return hub.start_recording("t").id


async def _stop(hub):
    hub.stop_recording()


def test_unsuitable_device_is_refused_and_source_stays(client):
    for src in (OtherDevice(fs=50.0), OtherDevice(n=64, fs=2000.0)):
        with pytest.raises(devices.DeviceError):
            client.portal.call(client.app.state.hub.set_source, src)
    assert client.get("/api/state").json()["source"]["kind"] == "simulator"


def test_real_control_stays_closed_for_other_devices(client):
    _connect(client, OtherDevice())
    r = client.post("/api/control/mode", json={"real_enabled": True, "confirm": "ВКЛЮЧИТЬ"})
    assert r.status_code == 409 and "физической платой" in r.json()["detail"]


def test_quality_text_for_other_device_has_no_npg_sockets():
    from eeg_studio.experiments import guides
    m = guides.MONTAGES["eeg1_c3"]
    x = np.zeros((2500, 4))
    r = prep.signal_check(x, 250, None, m, live=True, lost=0, battery=None, simulated=False, calibrated=False)
    text = str(r["channels"]) + str(r["action"]) + str(prep.signal_check(x, 250, None, m, live=False, lost=0, battery=None, simulated=False, calibrated=False))
    assert not r["ready"] and "A0P" not in text and "Выключите плату" not in text
    assert "A0P" in str(prep.signal_check(x, 500, 4095, m, live=True, lost=0, battery=None, simulated=False)["channels"])  # для Beast текст прежний


def test_counts_of_different_boards_have_different_units():
    unit = lambda **m: analysis.unit_name({"source_kind": "device", **m})
    assert unit(unit="отсч. АЦП (12 бит)") == "отсчёты АЦП" and unit(unit="отсч. АЦП (10 бит), UNO-R3", device={"id": "chords-serial"}) == "отсчёты UNO-R3"
