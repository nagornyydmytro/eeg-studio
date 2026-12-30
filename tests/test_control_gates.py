"""CP-02: API-уровень блокировок реального управления (только mock; реальные команды Windows невозможны).
Порядок гейтов в /api/control/mode: подтверждение -> симулятор -> не-плата -> hardware_verified -> синтетическая модель -> validated/device -> practical_ready -> живой сигнал -> аварийная клавиша."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from eeg_studio.app import create_app
from eeg_studio.sources.base import SourceInfo

PORT = 8799
H = {"X-EEG-Token": "TESTTOKEN"}
ON = {"real_enabled": True, "confirm": "ВКЛЮЧИТЬ"}


@pytest.fixture()
def env():
    app = create_app(port=PORT, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as c:
        hub = app.state.hub
        try:
            yield c, hub
        finally:
            hub.source = None  # подменённый источник не должен попасть в остановку сервера
            hub.clf = None


def _info(**kw):
    base = dict(kind="npg", name="npg", fs=500.0, n_channels=6, unit="отсч. АЦП", simulated=False, hardware_verified=True)
    base.update(kw)
    return SourceInfo(**base)


def _arrange(hub, monkeypatch, info=None, meta=None, label="личная", live=True, emergency=True):
    hub.source = SimpleNamespace(info=info or _info())
    m = {"source_kind": "device", "validated": True, "practical_ready": True}
    m.update(meta or {})
    hub.clf = SimpleNamespace(label=label, meta=m)
    monkeypatch.setattr(type(hub), "live", property(lambda self: live), raising=False)
    hub.mapper.emergency_ok = lambda: emergency


@pytest.mark.parametrize("kw,needle", [
    (dict(info=_info(hardware_verified=False)), "не подтверждена"),
    (dict(label="СИНТЕТИКА"), "синтетике"),
    (dict(meta={"validated": False}), "не прошла проверку"),
    (dict(meta={"source_kind": "open"}), "не прошла проверку"),
    (dict(meta={"practical_ready": False}), "практическому"),
    (dict(live=False), "живого сигнала"),
    (dict(emergency=False), "аварийная клавиша"),
    (dict(info=_info(kind="replay")), "replay"),
])
def test_each_gate_blocks_enabling_real_control(env, monkeypatch, kw, needle):
    c, hub = env
    _arrange(hub, monkeypatch, **kw)
    r = c.post("/api/control/mode", headers=H, json=ON)
    assert r.status_code == 409 and needle in r.json()["detail"], r.text
    assert hub.mapper.real_enabled is False


def test_all_gates_open_on_mock_enables_but_never_touches_windows(env, monkeypatch):
    c, hub = env
    _arrange(hub, monkeypatch)
    hub.mapper.backend_factory = lambda: pytest.fail("реальный бэкенд Windows не должен создаваться")
    r = c.post("/api/control/mode", headers=H, json=ON)
    assert r.status_code == 200 and hub.mapper.real_enabled is True


def test_kill_endpoint_disables_real_and_sandbox(env, monkeypatch):
    c, hub = env
    _arrange(hub, monkeypatch)
    assert c.post("/api/control/mode", headers=H, json=ON).status_code == 200
    r = c.post("/api/control/kill", headers=H)
    assert r.status_code == 200 and r.json()["real_enabled"] is False and hub.mapper.kill_reason
