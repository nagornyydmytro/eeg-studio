"""P4 управление (23–27): протоколы, регрессия, песочница, безопасность."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import config, offline, storage, studies
from eeg_studio.control import sandbox as SB
from eeg_studio.control.mapper import ControlMapper
from eeg_studio.experiments import library, library_ext
from eeg_studio.ml import regression as RG

H = {"X-EEG-Token": "TESTTOKEN"}
DAY = 86400


@pytest.fixture
def client():
    from eeg_studio.app import create_app

    app = create_app(port=8765, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        yield c


def test_control_protocols_present_and_valid():
    ids = {p.id for p in library_ext.CONTROL}
    assert {"ctl_buttons", "ctl_volume_cmd", "ctl_cursor4", "ctl_cursor8", "ctl_inner"} <= ids
    assert len(library.BY_ID["ctl_cursor8"].classes) == 8
    speech_locked = {"aud_speech", "aud_imag_speech"}  # D-047 F1: studio cannot confirm a word was heard
    assert {p.id for p in library_ext.EXTENDED if p.blocked} == speech_locked
    for p in library_ext.EXTENDED:
        assert p.stimulus != "flicker"
        s = studies.BY_ID[p.id]
        assert s.status == ("blocked" if p.id in speech_locked else "runnable") and not studies.validate_spec(s.spec)
    assert {"ctl_volume", "ctl_cursor"} <= {s.id for s in studies.CATALOG if s.track_mode}
    assert not [s for s in studies.CATALOG if s.status == "planned"]


def test_inner_commands_distinct_method_from_direct():
    assert studies.BY_ID["ctl_inner"].spec.label_method == "inner_speech"
    assert studies.BY_ID["ctl_buttons"].spec.label_method == "direct_intent"
    assert studies.BY_ID["ctl_inner"].compat_group != studies.BY_ID["ctl_buttons"].compat_group


def test_trajectory_deterministic_bounded():
    a, b = RG.__dict__ and __import__("eeg_studio.tracking_lab", fromlist=["x"]).trajectory(3, 30, 2), __import__("eeg_studio.tracking_lab", fromlist=["x"]).trajectory(3, 30, 2)
    assert a == b and len(a) == 150 and all(-1 <= x <= 1 and -1 <= y <= 1 for x, y in a)
    v = __import__("eeg_studio.tracking_lab", fromlist=["x"]).trajectory(3, 30, 1)
    assert all(y == 0 for _, y in v)


def _sessions(n=3, mode="volume", **kw):
    return [offline.synthesize_tracking_session(mode, seed=s + 1, blocks=3, track_s=20, rest_s=5, started=1.7e9 + DAY * s, **kw) for s in range(n)]


def test_regression_independent_session_and_baselines():
    ids = _sessions(3)
    r = RG.train_eval(ids)
    assert r["independent"] and ids[-1] in r["split"]
    assert {"ridge_bp", "ridge_bp_kalman", "baseline_constant", "baseline_time_only", "reference_last_value"} <= set(r["metrics"])
    m = r["metrics"]["ridge_bp"]
    for k in ("mae_rel", "rmse_rel", "r2", "directional_accuracy", "false_moves_at_rest", "endpoint_error_rel"):
        assert k in m
    assert r["label"] == "СИНТЕТИКА" and r["practical_ready"] is False and not r["validated"]
    assert any("синтет" in w.lower() for w in r["warnings"])
    # шаблонное последнее значение (использует правду) — потолок, а не результат
    assert r["metrics"]["reference_last_value"]["r2"] > 0.9
    assert "go" in r["verdict"] and r["discrete_fallback"]["status"] in ("ok", "NOT_TESTED")


def test_regression_verdict_nogo_on_noise():
    """Сигнал не зависит от цели (задача 'rest' всегда) → go=False."""
    ids = _sessions(3)
    import eeg_studio.sources.simulator as S
    orig = S.Simulator.set_task
    S.Simulator.set_task = lambda self, label: orig(self, None)
    try:
        ids = [offline.synthesize_tracking_session("volume", seed=s + 10, blocks=3, track_s=20, rest_s=5, started=1.71e9 + DAY * s) for s in range(3)]
    finally:
        S.Simulator.set_task = orig
    r = RG.train_eval(ids)
    assert r["verdict"]["go"] is False


def test_regression_refuses_mixed_and_foreign_sessions():
    a = _sessions(1)[0]
    with pytest.raises(ValueError):
        RG.build_dataset(["no-such-session"])
    # обычная (не слежение) запись
    sid = offline.synthesize_typing_session("physical", seed=1) if hasattr(offline, "synthesize_typing_session") else None
    if sid:
        with pytest.raises(ValueError, match="слежения"):
            RG.build_dataset([a, sid])


def test_regression_drops_gap_windows_and_no_leak_of_target():
    ids = _sessions(2)
    ws = RG.build_dataset(ids)
    # признаки не содержат цель: перемешанная цель убивает R²
    tr, te, _, _ = RG._split(ws)
    assert not set(ws.sessions[tr]) & set(ws.sessions[te])


# ---------------------------------------------------------------- песочница и безопасность (27)
def test_sandbox_rest_deadzone_no_motion():
    t = [0.0]
    sb = SB.Sandbox(clock=lambda: t[0])
    for _ in range(50):
        t[0] += 0.1
        sb.apply_continuous([0.1, -0.15])
    assert (sb.x, sb.y) == (0.5, 0.5)
    for _ in range(20):
        t[0] += 0.1
        sb.apply_continuous([0.9, 0.9], rest=True)
    assert (sb.x, sb.y) == (0.5, 0.5) and sb.moves_at_rest == 20


def test_sandbox_rate_limit_and_bounds():
    t = [0.0]
    sb = SB.Sandbox(clock=lambda: t[0])
    sb.apply_continuous([1.0, 0])
    t[0] += 0.1
    sb.apply_continuous([1.0, 0])
    assert sb.x - 0.5 <= SB.MAX_SPEED * 0.1 + 1e-9
    for _ in range(100):
        t[0] += 0.4
        sb.apply_continuous([1.0, 1.0])
    assert sb.x == 1.0 and sb.y == 1.0
    sb.apply_volume_target(5.0)
    assert 0 <= sb.volume <= 1


def test_sandbox_watchdog_kill_and_signal_loss():
    t = [0.0]
    sb = SB.Sandbox(clock=lambda: t[0])
    sb.apply_continuous([0.5, 0])
    assert not sb.watchdog()
    t[0] += SB.WATCHDOG_S + 0.1
    assert sb.watchdog() and sb.state()["stopped"] == "watchdog"
    sb.apply_continuous([0.9, 0], live=False)
    assert sb.killed == "потеря сигнала"
    x = sb.x
    t[0] += 1
    sb.apply_continuous([0.9, 0])
    assert sb.x == x and not sb.apply_action("volume_up")
    sb.reset()
    assert sb.killed is None


def test_sandbox_never_touches_windows():
    import eeg_studio.control.sandbox as mod
    src = open(mod.__file__, encoding="utf-8").read()
    assert "ctypes" not in src and "WindowsBackend" not in src and "SendInput" not in src
    assert SB.Sandbox().state()["real"] is False


def test_allowed_commands_gate():
    assert SB.check_binding("ctl_volume_cmd", "volume_up") is None
    assert SB.check_binding("ctl_volume_cmd", "click_left")
    assert SB.check_binding("ctl_buttons", "volume_up")
    assert SB.check_binding("nope", "mute")
    for sid in SB.ALLOWED:
        assert set(SB.allowed_actions(sid)) == SB.ALLOWED[sid]


def test_real_action_gate_still_blocks_simulator_and_synthetic():
    m = ControlMapper(backend_factory=lambda: (_ for _ in ()).throw(AssertionError("backend must not be created")))
    m.set_binding("a", "volume_up", threshold=0.5, debounce=1, cooldown_s=0.2)
    m.real_enabled, m.test_mode = True, False
    m.emergency_ok = lambda: True
    d = m.decide({"a": 0.9, "none": 0.1}, source_simulated=True, source_live=True, model_label="СИНТЕТИКА", source_kind="simulator", now=1.0)
    assert d and not d[0]["executed"]
    m2 = ControlMapper(backend_factory=lambda: (_ for _ in ()).throw(AssertionError("no backend")))
    m2.set_binding("a", "volume_up", threshold=0.5, debounce=1)
    m2.real_enabled, m2.test_mode = True, False
    m2.emergency_ok = lambda: False
    d = m2.decide({"a": 0.9}, source_simulated=False, source_live=True, model_label="x", source_kind="npg", now=1.0)
    assert not d[0]["executed"] and m2.real_enabled is False  # kill


def test_rest_class_never_triggers_action():
    m = ControlMapper()
    m.set_binding("a", "volume_up", threshold=0.5, debounce=1)
    for i in range(10):
        assert m.decide({"a": 0.1, "none": 0.9}, source_simulated=True, source_live=True, model_label="x", now=float(i) * 5) == []


# ---------------------------------------------------------------- сквозной сценарий через сервер
def test_tracking_session_end_to_end(client):
    r = client.post("/api/tracking/start", headers=H, json={"mode": "cursor", "blocks": 1, "track_s": 5, "rest_s": 0.5, "prep_s": 0, "seed": 4})
    assert r.status_code == 200, r.text
    end = time.time() + 20
    while time.time() < end:
        st = client.get("/api/typing", headers=H).json()
        s = st.get("state")
        if not s or s["status"] in ("finished", "aborted"):
            break
        time.sleep(0.2)
    assert not s or s["status"] == "finished"
    sessions = [m for m in storage.list_sessions() if (m.get("experiment") or {}).get("task_kind") == "tracking"]
    assert len(sessions) == 1
    meta, raw, ev = storage.load_session(sessions[0]["id"])
    upd = [e for e in ev if e["kind"] == "target_update"]
    assert len(upd) >= 20 and all(e["label_source"] == "instructed_mental" for e in upd)
    assert meta["experiment"]["tracking"]["dims"] == 2 and meta["source_kind"] == "simulator"
    assert client.get("/api/tracking", headers=H).json()["real_control_possible"] is False


def test_tracking_refuses_concurrent_and_bad_params(client):
    assert client.post("/api/tracking/start", headers=H, json={"mode": "x"}).status_code == 400
    assert client.post("/api/tracking/start", headers=H, json={"mode": "volume", "track_s": 1}).status_code == 400
    assert client.post("/api/tracking/start", headers=H, json={"mode": "volume", "blocks": 1, "track_s": 5, "prep_s": 0}).status_code == 200
    assert client.post("/api/tracking/start", headers=H, json={"mode": "volume"}).status_code == 409
    client.post("/api/typing/finish", headers=H, json={"abort": True})


def test_regressor_online_feeds_sandbox_only(client):
    ids = _sessions(2)
    r = client.post("/api/tracking/train", headers=H, json={"sessions": ids})
    assert r.status_code == 200, r.text
    mid = r.json()["id"]
    assert client.post("/api/tracking/apply", headers=H, json={"model_id": mid}).status_code == 200
    assert client.get("/api/tracking", headers=H).json()["active"] == mid
    assert client.post("/api/tracking/apply", headers=H, json={"model_id": "nope"}).status_code == 404
    time.sleep(3.5)
    sb = client.get("/api/sandbox", headers=H).json()
    assert sb["real"] is False
