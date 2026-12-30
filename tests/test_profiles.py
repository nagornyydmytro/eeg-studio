"""Изоляция локальных пользовательских профилей."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from eeg_studio import config, profiles, storage
from eeg_studio.app import create_app
from eeg_studio.offline import synthesize_session


PORT = 8765


def _client(kill=False):
    app = create_app(port=PORT, kill_switch=kill, token="test-token")
    return TestClient(app, base_url=f"http://127.0.0.1:{PORT}"), app


def _hdr():
    return {
        "X-EEG-Token": "test-token",
        "Content-Type": "application/json",
        "Origin": f"http://127.0.0.1:{PORT}",
        "Host": f"127.0.0.1:{PORT}",
    }


def test_default_profile_created(isolated_data):
    assert (isolated_data / "profiles.json").exists()
    idx = json.loads((isolated_data / "profiles.json").read_text("utf-8"))
    assert idx["active_id"] == "default"
    assert (isolated_data / "profiles" / "default" / "sessions").is_dir()
    assert config.SESSIONS_DIR == isolated_data / "profiles" / "default" / "sessions"


def test_legacy_migration_preserves_sessions(tmp_path, monkeypatch):
    from eeg_studio import config as cfg
    d = tmp_path / "legacy"
    monkeypatch.setattr(cfg, "DATA_DIR", d)
    monkeypatch.setattr(cfg, "PROFILES_DIR", d / "profiles")
    monkeypatch.setattr(cfg, "PROFILES_INDEX", d / "profiles.json")
    # старая раскладка
    sess = d / "sessions" / "oldsession1"
    sess.mkdir(parents=True)
    (sess / "meta.json").write_text(json.dumps({"id": "oldsession1", "title": "legacy"}), "utf-8")
    (d / "models").mkdir()
    (d / "settings.json").write_text(json.dumps({"positions": ["C3", "Cz", "C4", "Pz", "O1", "O2"]}), "utf-8")
    assert profiles.migrate_legacy_if_needed() is True
    profiles.ensure_default()
    assert not (d / "sessions").exists()
    assert (d / "profiles" / "default" / "sessions" / "oldsession1" / "meta.json").exists()
    assert (d / "profiles" / "default" / "settings.json").exists()
    metas = storage.list_sessions()
    assert any(m["id"] == "oldsession1" for m in metas)


def test_sessions_isolated_between_profiles():
    c, app = _client()
    hub = app.state.hub
    with c:
        # запись в default
        a = synthesize_session("mi_lr", seed=1, overrides={"trials_per_class": 2, "cue_s": 2, "rest_s": 2, "prep_s": 0.5, "rest_jitter": 0})
        r = c.post("/api/profiles", headers=_hdr(), json={"name": "Алиса"})
        assert r.status_code == 200
        pid = r.json()["profile"]["id"]
        # в default есть сессия
        assert any(s["id"] == a for s in c.get("/api/sessions", headers=_hdr()).json()["sessions"])
        sw = c.post("/api/profiles/switch", headers=_hdr(), json={"id": pid})
        assert sw.status_code == 200
        assert c.get("/api/sessions", headers=_hdr()).json()["sessions"] == []
        b = synthesize_session("mi_lr", seed=2, overrides={"trials_per_class": 2, "cue_s": 2, "rest_s": 2, "prep_s": 0.5, "rest_jitter": 0})
        ids = [s["id"] for s in c.get("/api/sessions", headers=_hdr()).json()["sessions"]]
        assert b in ids and a not in ids
        # обратно — только a
        c.post("/api/profiles/switch", headers=_hdr(), json={"id": "default"})
        ids = [s["id"] for s in c.get("/api/sessions", headers=_hdr()).json()["sessions"]]
        assert a in ids and b not in ids


def test_cannot_switch_while_recording():
    c, app = _client()
    with c:
        hub = app.state.hub
        p = c.post("/api/profiles", headers=_hdr(), json={"name": "Боб"}).json()["profile"]
        hub.start_recording("t")
        r = c.post("/api/profiles/switch", headers=_hdr(), json={"id": p["id"]})
        assert r.status_code == 409
        assert "записи" in r.json()["detail"]
        hub.stop_recording()


def test_switch_clears_model_and_real_control():
    c, app = _client()
    hub = app.state.hub
    with c:
        # обучение + загрузка модели в default
        a = synthesize_session("mi_lr", seed=3, overrides={"trials_per_class": 6, "cue_s": 3, "rest_s": 3, "prep_s": 0.5, "rest_jitter": 0})
        b = synthesize_session("mi_lr", seed=4, overrides={"trials_per_class": 6, "cue_s": 3, "rest_s": 3, "prep_s": 0.5, "rest_jitter": 0})
        from eeg_studio.ml import train as T
        res = T.train([a, b], only_candidates=["bp_lda"])
        hub.load_model(res["id"])
        hub.mapper.set_binding("left", "click_left")
        hub.mapper.real_enabled = True  # форсируем флаг (на симуляторе API бы отказал)
        hub.save_settings()
        p = c.post("/api/profiles", headers=_hdr(), json={"name": "Второй"}).json()["profile"]
        r = c.post("/api/profiles/switch", headers=_hdr(), json={"id": p["id"]})
        assert r.status_code == 200
        assert hub.clf is None
        assert hub.mapper.real_enabled is False
        assert hub.mapper.bindings == {}
        st = r.json()
        assert st["model"] is None
        assert st["control"]["real_enabled"] is False


def test_bindings_persist_per_profile():
    c, app = _client()
    hub = app.state.hub
    with c:
        hub.mapper.set_binding("left", "click_left", threshold=0.8)
        hub.save_settings()
        p = c.post("/api/profiles", headers=_hdr(), json={"name": "Свой"}).json()["profile"]
        c.post("/api/profiles/switch", headers=_hdr(), json={"id": p["id"]})
        assert hub.mapper.bindings == {}
        hub.mapper.set_binding("right", "click_right")
        hub.save_settings()
        c.post("/api/profiles/switch", headers=_hdr(), json={"id": "default"})
        assert "left" in hub.mapper.bindings
        assert "right" not in hub.mapper.bindings


def test_train_rejects_foreign_session_id(isolated_data):
    """Сессия из другого профиля не должна попасть в обучение даже при подставном id."""
    profiles.create_profile("Чужой")
    # сессия в default
    a = synthesize_session("mi_lr", seed=5, overrides={"trials_per_class": 2, "cue_s": 2, "rest_s": 2, "prep_s": 0.5, "rest_jitter": 0})
    # переключаемся — сессии default не видно
    other = [p for p in profiles.list_profiles() if p["name"] == "Чужой"][0]
    profiles.set_active(other["id"])
    from eeg_studio.ml import train as T
    with pytest.raises(ValueError, match="активному профилю"):
        T.train([a], only_candidates=["bp_lda"])


def test_rename_and_delete_guards():
    c, _ = _client()
    with c:
        p = c.post("/api/profiles", headers=_hdr(), json={"name": "Временный"}).json()["profile"]
        r = c.patch(f"/api/profiles/{p['id']}", headers=_hdr(), json={"name": "Переименован"})
        assert r.status_code == 200 and r.json()["profile"]["name"] == "Переименован"
        # нельзя удалить активный
        bad = c.delete("/api/profiles/default", headers=_hdr())
        assert bad.status_code == 409
        ok = c.delete(f"/api/profiles/{p['id']}", headers=_hdr())
        assert ok.status_code == 200
        assert all(x["id"] != p["id"] for x in ok.json()["profiles"])


def test_active_persists_across_hub_restarts(isolated_data):
    p = profiles.create_profile("Сохранённый")
    profiles.set_active(p["id"])
    assert profiles.active_id() == p["id"]
    # новый вызов ensure_default читает индекс
    profiles.ensure_default()
    assert config.ACTIVE_PROFILE_ID == p["id"]
    assert config.SESSIONS_DIR == isolated_data / "profiles" / p["id"] / "sessions"


def test_create_profile_does_not_change_active_paths(isolated_data):
    before_id = config.ACTIVE_PROFILE_ID
    before_sess = config.SESSIONS_DIR
    before_models = config.MODELS_DIR
    p = profiles.create_profile("Без переключения путей")
    assert config.ACTIVE_PROFILE_ID == before_id
    assert config.SESSIONS_DIR == before_sess
    assert config.MODELS_DIR == before_models
    assert (isolated_data / "profiles" / p["id"] / "sessions").is_dir()
    assert (isolated_data / "profiles" / p["id"] / "models").is_dir()


def test_filters_isolated_and_buffers_cleared_on_switch():
    c, app = _client()
    hub = app.state.hub
    with c:
        hub.set_paused(True)
        hub.set_filter(band_lo=3.0, band_hi=35.0, notch_hz=60.0)
        assert hub.filter_cfg.band_lo == 3.0
        import numpy as np
        hub.raw_buf = np.ones((500, 6))
        hub.flt_buf = np.ones((500, 6))
        hub.total = 500
        p = c.post("/api/profiles", headers=_hdr(), json={"name": "Фильтры"}).json()["profile"]
        r = c.post("/api/profiles/switch", headers=_hdr(), json={"id": p["id"]})
        assert r.status_code == 200
        hub.set_paused(True)
        assert hub.filter_cfg.band_lo == 1.0  # дефолт нового профиля
        assert hub.raw_buf.shape[0] == 0 and hub.flt_buf.shape[0] == 0 and hub.total == 0
        hub.set_filter(band_lo=5.0, band_hi=30.0)
        c.post("/api/profiles/switch", headers=_hdr(), json={"id": "default"})
        hub.set_paused(True)
        assert hub.filter_cfg.band_lo == 3.0
        assert hub.filter_cfg.band_hi == 35.0
        assert hub.filter_cfg.notch_hz == 60.0


def test_api_blocks_foreign_session_and_model():
    c, app = _client()
    hub = app.state.hub
    with c:
        fast = {"trials_per_class": 6, "cue_s": 3.0, "rest_s": 3.0, "prep_s": 0.5, "rest_jitter": 0}
        a = synthesize_session("mi_lr", seed=7, overrides=fast)
        b = synthesize_session("mi_lr", seed=8, overrides=fast)
        from eeg_studio.ml import train as T
        res = T.train([a, b], only_candidates=["bp_lda"])
        mid = res["id"]
        assert c.get(f"/api/sessions/{a}", headers=_hdr()).status_code == 200
        assert c.get(f"/api/models/{mid}", headers=_hdr()).status_code == 200
        p = c.post("/api/profiles", headers=_hdr(), json={"name": "Изоляция API"}).json()["profile"]
        c.post("/api/profiles/switch", headers=_hdr(), json={"id": p["id"]})
        assert c.get(f"/api/sessions/{a}", headers=_hdr()).status_code == 404
        assert c.get(f"/api/sessions/{a}/signal", headers=_hdr()).status_code == 404
        assert c.get(f"/api/sessions/{a}/export", headers=_hdr()).status_code == 404
        assert c.delete(f"/api/sessions/{a}", headers=_hdr()).status_code == 404
        assert c.get(f"/api/models/{mid}", headers=_hdr()).status_code == 404
        assert c.post("/api/model/load", headers=_hdr(), json={"id": mid}).status_code == 404
        assert c.post("/api/source", headers=_hdr(), json={"kind": "replay", "session_id": a}).status_code == 404


def test_switch_disconnects_physical_board():
    """При kind=npg смена профиля уводит на симулятор — повторное подключение платы обязательно."""
    from eeg_studio.sources.base import PullResult, Source, SourceInfo
    import numpy as np

    class FakeNpg(Source):
        def __init__(self):
            self.info = SourceInfo(kind="npg", name="Fake NPG", fs=500.0, n_channels=6, unit="ADC",
                                   simulated=False, hardware_verified=False)
            self.stopped = False

        async def start(self):
            pass

        async def stop(self):
            self.stopped = True

        def pull(self):
            return PullResult(samples=np.zeros((0, 6), np.float32), lost=0)

    c, app = _client()
    hub = app.state.hub
    with c:
        fake = FakeNpg()
        hub.source = fake  # имитация подключённой платы без BLE
        assert hub.source.info.kind == "npg"
        p = c.post("/api/profiles", headers=_hdr(), json={"name": "Плата"}).json()["profile"]
        r = c.post("/api/profiles/switch", headers=_hdr(), json={"id": p["id"]})
        assert r.status_code == 200
        assert hub.source.info.kind == "simulator"
        assert fake.stopped is True
        hub.set_paused(True)
        assert hub.total == 0 or hub.raw_buf.shape[0] < 50


def test_people_list_carries_a_growing_revision():
    """По номеру страница отличает опоздавший старый ответ от нового."""
    from fastapi.testclient import TestClient

    from eeg_studio.app import create_app
    app = create_app(port=8765, kill_switch=False, token="T")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        h = {"X-EEG-Token": "T"}
        a = c.get("/api/state", headers=h).json()["people_rev"]
        r = c.post("/api/profiles", json={"name": "Анна"}, headers=h).json()
        b = c.post(f"/api/profiles/{r['profile']['id']}/consent", json={"given": True}, headers=h).json()["people_rev"]
        assert a < r["people_rev"] < b == c.get("/api/state", headers=h).json()["people_rev"] == c.get("/api/profiles", headers=h).json()["people_rev"]
