"""Голосовые подсказки: окна обучения пропускают озвучку; флаг сохраняется в паспорте записи и не меняет данные без флага."""
from eeg_studio import offline
from eeg_studio.ml import dataset as ds


def _n(vc):
    ov = {"trials_per_class": 4, "cue_s": 4.0, "rest_s": 2.5, "rest_jitter": 0.0}
    if vc:
        ov["voice_cues"] = True
    sid = offline.synthesize_session("mi_lr", seed=7, overrides=ov)
    ws = ds.build_windows([sid])
    return sid, len(ws.y), ws


def test_voice_cue_flag_skips_audio_onset_in_windows():
    _, n0, _ = _n(False)
    sid1, n1, _ = _n(True)
    assert n1 < n0  # окна начинаются позже озвучки
    from eeg_studio import storage
    assert storage.open_session(sid1).meta["experiment"]["overrides"]["voice_cues"] is True


def test_server_accepts_voice_cues_override(tmp_path):
    from fastapi.testclient import TestClient
    from eeg_studio.app import create_app
    H = {"X-EEG-Token": "T"}
    with TestClient(create_app(port=8765, kill_switch=False, token="T"), base_url="http://127.0.0.1:8765") as c:
        r = c.post("/api/experiments/start", headers=H, json={"id": "eyes_oc", "overrides": {"voice_cues": True, "trials_per_class": 1}, "record": True})
        assert r.status_code == 200, r.text
        c.post("/api/experiments/stop", headers=H, json={})


def test_voice_cue_skip_applies_to_every_window_path(monkeypatch):
    """Единственный источник окон классов — dataset.build_windows; регрессия слежения учитывает флаг сама; других чтений сегментов нет."""
    import pathlib
    import re
    root = pathlib.Path(ds.__file__).parent
    for f in root.glob("*.py"):
        if f.name == "dataset.py":
            continue
        assert "scan_segments" not in f.read_text(encoding="utf-8"), f.name   # обход build_windows сделал бы флаг бесполезным
    assert re.search(r"VOICE_CUE_SKIP_S", (root / "regression.py").read_text(encoding="utf-8"))
    from eeg_studio import tracking_lab as TK
    from eeg_studio.ml import regression as RG
    real = TK.make_stamp

    def n_windows(vc):
        monkeypatch.setattr(TK, "make_stamp", lambda *a, **k: {**real(*a, **k), **({"overrides": {"voice_cues": True}} if vc else {})})
        sid = offline.synthesize_tracking_session("volume", seed=3, blocks=2, track_s=20, rest_s=5)
        return len(RG.build_dataset([sid]).Y)
    assert n_windows(True) < n_windows(False)

