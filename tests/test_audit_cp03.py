"""Регрессии независимого аудита CP-03: сбойный старт, молчащая плата, обрыв в эксперименте, проверка входных данных."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio.app import create_app
from eeg_studio.hub import Hub
from eeg_studio.sources.npg_lite import NpgLiteSource


@pytest.fixture
def api():
    app = create_app(port=8765, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        hub = app.state.hub
        c.headers["X-EEG-Token"] = "TESTTOKEN"
        t0 = time.monotonic()
        while not (hub.live and hub.total) and time.monotonic() - t0 < 20:
            time.sleep(0.05)
        yield hub, c


def wait(cond, s=20.0):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < s:
        time.sleep(0.05)
    return cond()


class SilentBoard(NpgLiteSource):
    """Плата подключилась, но пакетов нет."""

    async def start(self):
        self._connected = True

    async def stop(self):
        self._connected = False


def test_failed_start_does_not_block_next_experiment(api):
    hub, c = api
    hub.source.disconnect_for(3)
    assert wait(lambda: not hub.live)
    assert c.post("/api/experiments/start", json={"id": "mi_lr", "record": True}).status_code == 409
    assert hub.runner is None
    assert wait(lambda: hub.live)
    assert c.post("/api/experiments/start", json={"id": "mi_lr", "record": True}).status_code == 200
    c.post("/api/experiments/stop", json={})


def test_record_without_stream_is_readable_409(api):
    hub, c = api
    hub.source.disconnect_for(5)
    assert wait(lambda: not hub.live)
    r = c.post("/api/record/start", json={})
    assert r.status_code == 409 and "живого потока" in r.json()["detail"]


async def test_silent_board_is_not_live_and_diagnostics_are_published():
    hub = Hub(kill_switch=False)
    src = SilentBoard()
    sent = []

    async def cap(m):
        sent.append(m)
    hub.broadcast = cap
    await hub.set_source(src)
    assert hub.live is False  # подключение без единого отсчёта — не живой поток
    src._on_data(None, bytearray(b"\x00" * 7))
    await hub._tick()
    st = [m for m in sent if isinstance(m, dict) and m.get("type") == "stream"]
    assert st and st[-1]["live"] is False and st[-1]["malformed"] == 1 and st[-1]["source_error"]
    await hub.shutdown()


def test_link_loss_pauses_experiment_until_user_continues(api):
    hub, c = api
    assert c.post("/api/experiments/start", json={"id": "mi_lr", "record": True}).status_code == 200
    hub.source.disconnect_for(3)
    assert wait(lambda: hub.runner.paused)
    e = hub.runner.elapsed
    time.sleep(0.4)
    assert hub.runner.elapsed == e
    assert c.post("/api/experiments/pause", json={"paused": False}).status_code == 409  # без сигнала продолжать нельзя
    assert wait(lambda: hub.live)
    assert hub.runner.paused  # само не продолжается: участник мог отвлечься
    assert c.post("/api/experiments/pause", json={"paused": False}).status_code == 200
    c.post("/api/experiments/stop", json={})


@pytest.mark.parametrize("kw", [{"band_lo": 50, "band_hi": 45}, {"band_lo": -1}, {"band_lo": 400}, {"notch_hz": -5}, {"band_hi": "nan"}, {"band_hi": "abc"}])
def test_invalid_filter_is_rejected_without_changing_state(api, kw):
    hub, c = api
    before = hub.filter_cfg.as_dict()
    assert c.post("/api/filter", json=kw).status_code == 400
    assert hub.filter_cfg.as_dict() == before
    assert c.post("/api/source", json={"kind": "simulator"}).status_code == 200


@pytest.mark.parametrize("pos", [["C3", "Cz", "C4"], ["C3", "C3", "Cz", "C4", "O1", "O2"], []])
def test_montage_must_match_stream(api, pos):
    hub, c = api
    before = list(hub.positions)
    assert c.post("/api/positions", json={"positions": pos}).status_code == 400
    assert hub.positions == before


# ---------- аудит CP-03: удержание платы ----------
class _Bleak:
    """Поддельный клиент bleak: STOP может завершиться ошибкой."""
    log: list = []

    def __init__(self, addr, disconnected_callback=None):
        self.is_connected = False

    async def connect(self):
        self.is_connected = True
        _Bleak.log.append("connect")

    async def disconnect(self):
        self.is_connected = False
        _Bleak.log.append("disconnect")

    async def start_notify(self, *a):
        pass

    async def read_gatt_char(self, *a):
        return bytearray([77])

    async def write_gatt_char(self, _u, data, response=True):
        _Bleak.log.append(bytes(data).decode())
        if data == b"STOP":
            raise OSError("gatt")


@pytest.fixture
def fake_ble(monkeypatch):
    import types
    _Bleak.log = []

    class Scan:
        @staticmethod
        async def discover(timeout=0):
            return [] if _Bleak.log.count("connect") > _Bleak.log.count("disconnect") else [types.SimpleNamespace(name="NPG-LITE-6CH:1", address="a")]
    monkeypatch.setitem(__import__("sys").modules, "bleak", types.SimpleNamespace(BleakClient=_Bleak, BleakScanner=Scan))
    monkeypatch.setattr(NpgLiteSource, "_seen", {})


async def test_failed_stop_still_releases_board(fake_ble):
    s = NpgLiteSource("a")
    await s.start()
    await s.stop()
    assert _Bleak.log[-1] == "disconnect"


async def test_reconnect_releases_held_board_and_parallel_connects_are_serialized(fake_ble):
    import asyncio
    hub = Hub(kill_switch=False)
    await hub.set_source(NpgLiteSource("a"))
    await hub.set_source(NpgLiteSource("a"))
    await asyncio.gather(hub.set_source(NpgLiteSource("a")), hub.set_source(NpgLiteSource("a")))
    assert hub.source.connected and _Bleak.log.count("connect") - _Bleak.log.count("disconnect") == 1 and _Bleak.log[-1] == "START"
    await hub.shutdown()


async def test_unknown_channel_count_is_refused(fake_ble):
    s = NpgLiteSource("other")
    with pytest.raises(RuntimeError, match="число каналов"):
        await s.start()
    assert "connect" not in _Bleak.log
