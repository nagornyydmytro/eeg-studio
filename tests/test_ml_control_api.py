import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import storage
from eeg_studio.app import create_app
from eeg_studio.control.actions import DryBackend, validate_action
from eeg_studio.control.mapper import ControlMapper
from eeg_studio.ml import train as T
from eeg_studio.ml.dataset import build_windows
from eeg_studio.offline import synthesize_session

FAST = {"trials_per_class": 8, "cue_s": 4.0, "rest_s": 4.5, "rest_jitter": 0.3, "prep_s": 1.0}


@pytest.fixture()
def two_sessions():
    a = synthesize_session("mi_lr", seed=1, overrides=FAST)
    b = synthesize_session("mi_lr", seed=2, overrides=FAST)
    return a, b


def test_windows_group_by_trial_no_overlap_leak(two_sessions):
    ws = build_windows(list(two_sessions))
    assert set(ws.class_names) == {"left", "right", "none"}
    assert ws.source_kind == "simulator"
    # окна одного испытания никогда не делятся между группами: group = session:trial (отдых и подсказка вместе)
    assert all(g.count(":") == 1 for g in ws.groups)
    # отдых и подсказка одного испытания лежат в одной группе
    by_group = {}
    for g, c in zip(ws.groups, ws.y):
        by_group.setdefault(g, set()).add(c)
    assert any("none" in v and len(v) == 2 for v in by_group.values())
    assert len(set(ws.sessions)) == 2


def test_cannot_mix_simulator_and_real(two_sessions):
    real = storage.Recorder({"title": "r", "source_kind": "device", "fs": 500.0, "n_channels": 6, "unit": "x", "positions": ["C3", "Cz", "C4", "Pz", "O1", "O2"]})
    real.add(np.zeros((1000, 6)))
    real.close()
    with pytest.raises(ValueError, match="смешивать"):
        build_windows([two_sessions[0], real.id])


def test_training_independent_session_and_checks(two_sessions):
    res = T.train(list(two_sessions), only_candidates=["bp_lda", "csp_lda"])
    assert "независимый сеанс" in res["data"]["split"]
    # тестовые окна — только из последней сессии, обучающие — из первой (нет перекрытия сеансов)
    assert res["test"]["balanced_accuracy"] > 0.6  # синтетика с известным эффектом
    assert res["label"] == "СИНТЕТИКА"
    assert any("синтет" in w.lower() for w in res["warnings"])
    assert set(res["test"]["classes"]) == {"left", "right", "none"}
    assert res["test"]["latency_ms"] >= 2000
    assert "emg_probe" in res["checks"] and "shuffled_labels" in res["checks"]
    # на синтетике классы различимы уже в первых 1.5 с: проба = 1.0 обязана вызвать предупреждение
    assert res["checks"]["early_window_probe"] is not None
    if res["checks"]["early_window_probe"] > 0.9:
        assert any("первых 1.5 с" in f for f in res["checks"]["flags"])
    assert res["validated"] is False and any("device" in n for n in res["validation_notes"])
    # перемешанные метки около нуля с сохранённым покоем (нет утечки)
    assert res["checks"]["shuffled_labels"] < res["checks"]["shuffled_labels_chance"] + 0.2


def test_single_session_warns_limited_independence(two_sessions):
    res = T.train([two_sessions[0]], only_candidates=["bp_lda"])
    assert "хвост" in res["data"]["split"]
    assert any("Один сеанс" in w for w in res["warnings"])


# ---------- управление ----------
def _mapper_with_binding(**kw):
    m = ControlMapper(backend_factory=DryBackend)
    m.set_binding("left", "click_left", threshold=0.7, debounce=2, cooldown_s=1.0)
    return m


def decide(m, proba, t, sim=False, live=True, label="device", kind="npg", hw=True, validated=True, mkind="device"):
    return m.decide(proba, source_simulated=sim, source_live=live, model_label=label, now=t, source_kind=kind,
                    hardware_verified=hw, model_validated=validated, model_source_kind=mkind)


def test_none_class_never_fires():
    m = _mapper_with_binding(); m.test_mode = False; m.enable_real(True)
    for t in range(10):
        assert decide(m, {"none": 0.95, "left": 0.05}, t) == []
    assert m.dry.calls == []


def test_debounce_cooldown_and_rearm():
    m = _mapper_with_binding()
    P = {"left": 0.9, "none": 0.1}
    assert decide(m, P, 0) == []  # 1-е предсказание: debounce
    d = decide(m, P, 0.3)
    assert len(d) == 1 and d[0]["executed"] is False  # тестовый режим: только намерение
    assert decide(m, P, 5.0) == []  # не перевооружён: повтор подавлен, хотя cooldown прошёл
    decide(m, {"none": 0.9, "left": 0.1}, 5.5)
    decide(m, P, 6.0)
    assert len(decide(m, P, 6.3)) == 1  # после возврата в «нет команды» снова срабатывает
    assert len(m.dry.calls) == 2


def test_low_confidence_ignored():
    m = _mapper_with_binding()
    for t in range(5):
        assert decide(m, {"left": 0.55, "none": 0.45}, t) == []


def test_real_control_blocked_for_simulator_and_synthetic_model():
    be = DryBackend()
    m = ControlMapper(backend_factory=lambda: be)
    m.set_binding("left", "click_left", debounce=1, cooldown_s=0.2)
    m.test_mode = False; m.enable_real(True); m.emergency_ok = lambda: True
    d = decide(m, {"left": 0.95, "none": 0.05}, 0, sim=True)
    assert d[0]["executed"] is False and "симулятор" in d[0]["reason"]
    m._armed["left"] = True
    d = decide(m, {"left": 0.95, "none": 0.05}, 5, sim=False, label="СИНТЕТИКА")
    assert d[0]["executed"] is False and "синтетике" in d[0]["reason"]
    assert be.calls == []


def test_real_execution_only_when_everything_allows_and_signal_loss_kills():
    be = DryBackend()
    m = ControlMapper(backend_factory=lambda: be)
    m.set_binding("left", "click_left", debounce=1, cooldown_s=0.2)
    m.test_mode = False; m.enable_real(True)
    m.emergency_ok = lambda: True
    d = decide(m, {"left": 0.95, "none": 0.05}, 0, sim=False, live=True, label="device")
    assert d[0]["executed"] is True and be.calls == [("click_left", {})]
    m._armed["left"] = True
    d = decide(m, {"left": 0.95, "none": 0.05}, 5, sim=False, live=False, label="device")
    assert d[0]["executed"] is False and m.real_enabled is False  # потеря сигнала выключила управление


def test_real_control_blocked_when_emergency_hotkey_unavailable():
    be = DryBackend()
    m = ControlMapper(backend_factory=lambda: be)  # emergency_ok по умолчанию False
    m.set_binding("left", "click_left", debounce=1, cooldown_s=0.2)
    m.test_mode = False; m.enable_real(True)
    d = decide(m, {"left": 0.95, "none": 0.05}, 0, sim=False, live=True, label="device")
    assert d[0]["executed"] is False and "аварийная" in d[0]["reason"]
    assert m.real_enabled is False and be.calls == []


def _armed_mapper():
    be = DryBackend()
    m = ControlMapper(backend_factory=lambda: be)
    m.set_binding("left", "click_left", debounce=1, cooldown_s=0.2)
    m.test_mode = False; m.enable_real(True); m.emergency_ok = lambda: True
    return m, be


def test_replay_of_real_recording_never_executes():
    m, be = _armed_mapper()
    # replay несинтетической записи: simulated=False, но источник не физическая плата
    d = decide(m, {"left": 0.95, "none": 0.05}, 0, sim=False, kind="replay", hw=True, validated=True)
    assert d[0]["executed"] is False and "replay" in d[0]["reason"] and be.calls == []
    m._armed["left"] = True
    d = decide(m, {"left": 0.95, "none": 0.05}, 5, sim=False, kind="dataset")
    assert d[0]["executed"] is False and be.calls == []


def test_real_execution_requires_verified_board_and_validated_personal_model():
    m, be = _armed_mapper()
    d = decide(m, {"left": 0.95, "none": 0.05}, 0, hw=False)
    assert d[0]["executed"] is False and "не подтверждена" in d[0]["reason"]
    m._armed["left"] = True
    d = decide(m, {"left": 0.95, "none": 0.05}, 5, validated=False)
    assert d[0]["executed"] is False and "не обучена и не проверена" in d[0]["reason"]
    m._armed["left"] = True
    d = decide(m, {"left": 0.95, "none": 0.05}, 10, mkind="dataset")
    assert d[0]["executed"] is False and be.calls == []
    m._armed["left"] = True
    d = decide(m, {"left": 0.95, "none": 0.05}, 15)
    assert d[0]["executed"] is True and be.calls == [("click_left", {})]


async def test_hub_config_changes_kill_real_control_and_block_stale_buffer():
    from eeg_studio.hub import Hub
    hub = Hub(kill_switch=False)
    await hub.use_simulator()
    for what, act in [("пауза", lambda: hub.set_paused(True)),
                      ("фильтры", lambda: hub.set_filter(notch_hz=60.0)),
                      ("электроды", lambda: hub.set_positions(["C3", "Cz", "C4", "Pz", "O1", "Oz"])),
                      ("модель", lambda: hub.load_model(None))]:
        hub.mapper.real_enabled = True
        act()
        assert hub.mapper.real_enabled is False, what
        assert hub._fresh == 0, what  # окно нужно накопить заново
        hub.paused = False
    hub.mapper.real_enabled = True
    await hub.set_source(__import__("eeg_studio.sources.simulator", fromlist=["Simulator"]).Simulator(hub.positions))
    assert hub.mapper.real_enabled is False
    await hub.shutdown()


async def test_classification_skipped_while_paused_or_window_not_refilled(two_sessions):
    from eeg_studio.hub import Hub
    res = T.train(list(two_sessions), only_candidates=["bp_lda"])
    hub = Hub(kill_switch=False)
    await hub.use_simulator()
    hub.load_model(res["id"])
    sent = []

    async def cap(msg):
        sent.append(msg)
    hub.broadcast = cap
    # окно ещё не накоплено после загрузки модели: предсказаний нет
    await hub._classify()
    assert not [m for m in sent if isinstance(m, dict) and m.get("type") == "prediction"]
    hub._fresh = 10 ** 6
    hub.last_data = float("inf")  # поток живой: подключение само по себе живым потоком не считается
    hub.flt_buf = np.zeros((int(hub.clf.win), 6))
    hub.paused = True
    await hub._classify()
    assert not [m for m in sent if isinstance(m, dict) and m.get("type") == "prediction"]  # пауза: устаревший буфер не используется
    hub.paused = False
    await hub._classify()
    assert [m for m in sent if isinstance(m, dict) and m.get("type") == "prediction"]
    await hub.shutdown()


def test_replay_end_event_is_edge_triggered():
    import asyncio
    from eeg_studio.hub import Hub
    from eeg_studio.sources.replay import ReplaySource

    async def run():
        sid = synthesize_session("mi_lr", seed=3, overrides={**FAST, "trials_per_class": 1})
        hub = Hub(kill_switch=False)
        await hub.use_simulator()
        sent = []
        async def cap(msg):
            sent.append(msg)
        hub.broadcast = cap
        src = ReplaySource(sid)
        await hub.set_source(src)
        src.seek(0.999); src.speed = 8
        for _ in range(60):
            await hub._tick()
            await asyncio.sleep(0.02)
        await hub.shutdown()
        return sum(1 for m in sent if isinstance(m, dict) and m.get("type") == "replay_end")

    assert asyncio.run(run()) == 1


def test_dataset_rejects_mismatched_electrodes_units_and_rate():
    base = {"title": "x", "source_kind": "device", "fs": 500.0, "n_channels": 2, "unit": "отсч. АЦП", "positions": ["C3", "C4"]}

    def make(**over):
        r = storage.Recorder({**base, **over})
        r.mark("cue", "segment_start", phase="cue", trial=0, class_id="left")
        r.add(np.random.default_rng(0).normal(size=(2000, 2)))
        r.mark("cue", "segment_end", phase="cue", trial=0)
        r.add(np.random.default_rng(1).normal(size=(500, 2)))
        r.close()
        return r.id

    a = make()
    for over, word in [({"positions": ["C4", "C3"]}, "электродов"), ({"unit": "мкВ"}, "единицы"), ({"fs": 250.0}, "частота")]:
        b = make(**over)
        with pytest.raises(ValueError, match=word):
            build_windows([a, b])


def test_artifacts_are_marked_even_when_not_rejected():
    sid = synthesize_session("mi_lr", seed=5, overrides=FAST, blink_rate=1.5)
    keep = build_windows([sid], reject_artifacts=False)
    drop = build_windows([sid], reject_artifacts=True)
    assert keep.artifact.any(), "артефакты должны размечаться и при reject_artifacts=False"
    assert keep.dropped_artifacts == 0 and drop.dropped_artifacts > 0
    assert len(keep.y) == len(drop.y) + drop.dropped_artifacts


def test_action_validation_blocks_arbitrary_and_dangerous():
    with pytest.raises(ValueError):
        validate_action("shell", {"cmd": "calc"})
    with pytest.raises(ValueError):
        validate_action("click_left", {"cmd": "calc"})
    with pytest.raises(ValueError):
        validate_action("key", {"key": "delete", "modifiers": ["ctrl", "alt"]})
    with pytest.raises(ValueError):
        validate_action("key", {"key": "f4", "modifiers": ["alt"]})
    assert validate_action("key", {"key": "c", "modifiers": ["ctrl"]}) == {"key": "c", "modifiers": ["ctrl"]}
    m = ControlMapper(backend_factory=DryBackend)
    with pytest.raises(ValueError):
        m.set_binding("none", "click_left")


def test_real_control_default_off():
    m = ControlMapper()
    assert m.real_enabled is False and m.test_mode is True


# ---------- безопасность API ----------
PORT = 8765
HDR = {"Host": f"127.0.0.1:{PORT}"}


@pytest.fixture()
def client():
    app = create_app(port=PORT, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as c:
        yield c


def test_api_requires_token(client):
    assert client.get("/api/state").status_code == 403
    assert client.get("/api/state", headers={"X-EEG-Token": "wrong"}).status_code == 403
    assert client.get("/api/state", headers={"X-EEG-Token": "TESTTOKEN"}).status_code == 200


def test_host_and_origin_checks(client):
    ok = {"X-EEG-Token": "TESTTOKEN"}
    assert client.get("/api/state", headers={**ok, "Host": "evil.example:8765"}).status_code == 403  # DNS rebinding
    assert client.get("/api/state", headers={**ok, "Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/state", headers={**ok, "Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get("/api/state", headers={**ok, "Origin": f"http://127.0.0.1:{PORT}"}).status_code == 200


def test_cross_site_only_allowed_for_top_level_page(client):
    assert client.get("/", headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"}).status_code == 200
    assert client.get("/", headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "cors"}).status_code == 403
    assert client.get("/api/state", headers={"X-EEG-Token": "TESTTOKEN", "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"}).status_code == 403


def test_post_requires_json_and_token(client):
    h = {"X-EEG-Token": "TESTTOKEN"}
    r = client.post("/api/control/kill", content="x=1", headers={**h, "Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code == 403
    assert client.post("/api/control/kill", headers={"Content-Type": "application/json"}, json={}).status_code == 403


def test_websocket_requires_token_and_origin(client):
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers=HDR):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws?token=TESTTOKEN", headers={**HDR, "Origin": "https://evil.example"}):
            pass
    with client.websocket_connect("/ws?token=TESTTOKEN", headers=HDR) as ws:
        assert ws.receive_json()["type"] == "hello"


def test_index_embeds_token_and_blocks_foreign_host(client):
    r = client.get("/")
    assert r.status_code == 200 and "TESTTOKEN" in r.text and "__TOKEN__" not in r.text
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 403


def test_real_control_cannot_be_enabled_with_simulator(client):
    h = {"X-EEG-Token": "TESTTOKEN"}
    r = client.post("/api/control/mode", headers=h, json={"real_enabled": True, "confirm": "ВКЛЮЧИТЬ"})
    assert r.status_code == 409
    st = client.get("/api/control/state", headers=h).json()
    assert st["real_enabled"] is False and st["test_mode"] is True


def test_real_control_refused_for_replay_of_non_synthetic_recording(client):
    h = {"X-EEG-Token": "TESTTOKEN"}
    rec = storage.Recorder({"title": "личная", "source_kind": "device", "fs": 500.0, "n_channels": 6, "unit": "отсч. АЦП",
                            "positions": ["C3", "Cz", "C4", "Pz", "O1", "O2"], "simulated": False})
    rec.add(np.random.default_rng(0).normal(size=(5000, 6)))
    rec.close()
    assert client.post("/api/source", headers=h, json={"kind": "replay", "session_id": rec.id}).status_code == 200
    st = client.get("/api/state", headers=h).json()
    assert st["source"]["kind"] == "replay" and st["source"]["simulated"] is False  # не синтетика, но и не плата
    r = client.post("/api/control/mode", headers=h, json={"real_enabled": True, "confirm": "ВКЛЮЧИТЬ"})
    assert r.status_code == 409 and "replay" in r.json()["detail"]
    ctl = client.get("/api/control/state", headers=h).json()
    assert ctl["real_enabled"] is False and ctl["test_mode"] is True


def test_blocked_experiment_cannot_start(client):
    h = {"X-EEG-Token": "TESTTOKEN"}
    assert client.post("/api/experiments/start", headers=h, json={"id": "ssvep"}).status_code == 403


async def test_active_model_incompatible_with_stream_blocks_prediction_and_real_control(two_sessions):
    """Модель, несовместимая с потоком по частоте, порядку электродов, единицам или фильтрам, не даёт предсказаний
    и немедленно выключает реальное управление."""
    from eeg_studio.hub import Hub
    res = T.train(list(two_sessions), only_candidates=["bp_lda"])
    hub = Hub(kill_switch=False)
    await hub.use_simulator()
    hub.load_model(res["id"])
    assert hub.model_mismatch() is None  # исходно модель совместима с потоком
    sent = []

    async def cap(msg):
        sent.append(msg)
    hub.broadcast = cap

    def preds():
        return [m for m in sent if isinstance(m, dict) and m.get("type") == "prediction"]

    async def attempt():
        hub._fresh = 10 ** 6
        hub.last_data = float("inf")  # поток живой: подключение само по себе живым потоком не считается
        hub.flt_buf = np.zeros((int(hub.clf.win), hub.source.info.n_channels))
        hub.last_proba = None
        hub.mapper.real_enabled = True
        n = len(preds())
        await hub._classify()
        return len(preds()) - n

    assert await attempt() == 1  # совместимая модель предсказывает
    hub.mapper.real_enabled = False

    orig = dict(hub.clf.meta)
    cases = {
        "частота": lambda: hub.clf.meta.update(fs=250.0),
        "порядок электродов": lambda: hub.clf.meta.update(positions=list(reversed(orig["positions"]))),
        "число электродов": lambda: hub.clf.meta.update(positions=orig["positions"][:-1]),
        "единицы": lambda: hub.clf.meta.update(unit="отсч. АЦП (12 бит)"),
        "фильтры": lambda: hub.clf.meta.update(filter={**orig["filter"], "notch_hz": 60.0}),
    }
    for what, mutate in cases.items():
        hub.clf.meta.clear(); hub.clf.meta.update(orig)
        mutate()
        assert hub.model_mismatch(), what
        assert await attempt() == 0, what
        assert hub.last_proba is None, what
        assert hub.mapper.real_enabled is False, what  # реальное управление выключено
    # смена фильтра в потоке делает совместимую модель несовместимой
    hub.clf.meta.clear(); hub.clf.meta.update(orig)
    hub.set_filter(band_hi=30.0)
    assert "фильтр" in hub.model_mismatch()
    await hub.shutdown()


def test_active_recording_cannot_be_deleted(client):
    """Удаление каталога идущей записи ломало сохранение (FileNotFoundError, 500): теперь 409."""
    h = {"X-EEG-Token": "TESTTOKEN"}
    rid = client.post("/api/record/start", headers=h, json={}).json()["id"]
    assert client.delete(f"/api/sessions/{rid}", headers=h).status_code in (409, 415)
    r = client.request("DELETE", f"/api/sessions/{rid}", headers={**h, "Content-Type": "application/json"})
    assert r.status_code == 409
    assert client.post("/api/record/stop", headers=h, json={}).status_code == 200
    r = client.request("DELETE", f"/api/sessions/{rid}", headers={**h, "Content-Type": "application/json"})
    assert r.status_code == 200
