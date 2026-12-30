"""Регрессии аудита безопасности CP-03: копии, модели, имена каналов, частота показа, фоновые расчёты и смена профиля."""
import hashlib
import json
import pickle
import time
import zipfile

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import backup as BK, config, importers as IM, storage
from eeg_studio.app import create_app
from eeg_studio.experiments.engine import check_overrides
from eeg_studio.ml import trust


@pytest.fixture
def api():
    app = create_app(port=8765, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        hub = app.state.hub
        c.headers["X-EEG-Token"] = "TESTTOKEN"
        c.headers["Content-Type"] = "application/json"
        t0 = time.monotonic()
        while not (hub.live and hub.total) and time.monotonic() - t0 < 20:
            time.sleep(0.05)
        yield hub, c


def archive(files: dict, manifest: dict | None = None):
    man = {"format": 1, "profile_id": "x", "files": {k: {"sha256": hashlib.sha256(v).hexdigest(), "size": len(v)} for k, v in (files if manifest is None else manifest).items()}}
    with zipfile.ZipFile(BK.backups_dir() / "evil.zip", "w") as z:
        for k, v in files.items():
            z.writestr("data/" + k, v)
        z.writestr("manifest.json", json.dumps(man))


@pytest.mark.parametrize("rel", ["/rooted.txt", "../up.txt", "C:other.txt", "a/../../b.txt", "C:/x.txt", "a:b"])
def test_restore_rejects_paths_outside_profile_and_leaves_no_profile(rel):
    before = {p.name for p in config.PROFILES_DIR.iterdir()}
    archive({rel: b"x"})
    with pytest.raises(BK.BackupError):
        BK.restore("evil.zip")
    assert {p.name for p in config.PROFILES_DIR.iterdir()} == before


def test_restore_rejects_files_missing_from_manifest():
    archive({"a.txt": b"1", "models/m/model.joblib": b"2"}, manifest={"a.txt": b"1"})
    with pytest.raises(BK.BackupError):
        BK.restore("evil.zip")


class Payload:
    def __reduce__(self):
        return (open, ("pwned.txt", "w"))


def test_foreign_model_is_not_unpickled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    archive({"models/m/model.joblib": pickle.dumps(Payload())})
    pid = BK.restore("evil.zip")["profile_id"]
    with pytest.raises(trust.UntrustedModel):
        trust.load(config.PROFILES_DIR / pid / "models" / "m" / "model.joblib")
    assert not (tmp_path / "pwned.txt").exists()


def test_own_model_survives_backup_and_models_before_registry_are_kept():
    old = config.MODELS_DIR / "old"
    old.mkdir(parents=True)
    joblib.dump({"v": 1}, old / "model.joblib")
    assert trust.load(old / "model.joblib") == {"v": 1}
    new = config.MODELS_DIR / "new"
    new.mkdir()
    trust.save({"v": 2}, new / "model.joblib")
    pid = BK.restore(BK.create()["name"])["profile_id"]
    assert trust.load(config.PROFILES_DIR / pid / "models" / "new" / "model.joblib") == {"v": 2}


def test_imported_channel_names_are_plain_text(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"fs": 100, "channels": ["Ch<img src=x onerror=alert(1)>", "C3"]}))
    np.save(tmp_path / "data.npy", np.random.default_rng(0).normal(size=(500, 2)))
    pos = storage.open_session(IM.import_moabb_local(str(tmp_path), "t", "own", "x")).meta["positions"]
    assert not set("<>\"'=()") & set("".join(pos)) and pos[1] == "C3"


def test_no_inline_script_and_no_markup_as_channel(api):
    hub, c = api
    csp = c.get("/").headers["content-security-policy"]
    assert "script-src 'self';" in csp
    assert c.post("/api/positions", json={"positions": ["Ch<b>", "C3", "Cz", "C4", "O1", "O2"]}).status_code == 400


@pytest.mark.parametrize("t", [{"cue": 0.02, "rest": 0.02}, {"cue": float("nan")}, {"rest": -1}])
def test_typing_cannot_flicker(api, t):
    hub, c = api
    r = c.post("/api/typing/start", content=json.dumps({"mode": "silent", "lang": "en", "source": "words", "n_items": 4, "vocab_size": 4, "timings": t}))
    assert r.status_code == 400 and hub.recorder is None


@pytest.mark.parametrize("o", [{"cue_s": float("nan")}, {"rest_s": float("inf")}, {"trials_per_class": 10**9}, {"prep_s": -1}, {"show_s": "x"}])
def test_bad_overrides_do_not_start_experiment(api, o):
    with pytest.raises(ValueError):
        check_overrides(o)
    hub, c = api
    assert c.post("/api/experiments/start", content=json.dumps({"id": "mi_lr", "overrides": o})).status_code == 400
    assert hub.runner is None and hub.recorder is None and c.get("/api/state").status_code == 200


def test_profile_switch_waits_for_background_work(api):
    hub, c = api
    pid = c.post("/api/profiles", json={"name": "B"}).json()["profile"]["id"]
    done = hub.background_begin()
    assert c.post("/api/profiles/switch", json={"id": pid}).status_code == 409
    done()
    assert c.post("/api/profiles/switch", json={"id": pid}).status_code == 200


def test_source_cannot_change_during_experiment(api):
    hub, c = api
    assert c.post("/api/experiments/start", json={"id": "mi_lr"}).status_code == 200
    assert c.post("/api/source", json={"kind": "simulator"}).status_code == 409
    assert hub.recorder is not None
    c.post("/api/experiments/stop", json={})
