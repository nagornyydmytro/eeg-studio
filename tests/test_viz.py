"""Расчёты экранов просмотра: известный сигнал — известный ответ. Все данные синтетические."""
from __future__ import annotations

import json
import struct
import sys

import numpy as np
import pytest

from eeg_studio import analysis as A
from eeg_studio import config, profiles, storage, viz

sys.path.insert(0, str(config.ROOT / "scripts"))
import viz_demo as D  # noqa: E402

FS = 500


@pytest.fixture(autouse=True)
def _fresh():
    profiles.ensure_default()
    viz.forget()
    yield
    viz.forget()


def rec(x, names, cues=(), pid="mi_lr", gaps=()):
    return D.save(pid, "т", np.asarray(x, float), names, list(cues), gaps=gaps)


def test_trace_keeps_a_single_sample_spike_at_any_zoom_and_does_not_depend_on_pieces(monkeypatch):
    n = 300 * FS
    x = np.zeros((n, 2))
    x[200 * FS + 7, 1] = 500
    s = rec(x, ["C3", "C4"])
    q = viz.trace(s, 0, 300, 100, None, None)
    k = int(np.argmax(q["max"][1]))
    assert q["max"].shape == (2, 100) and q["max"][1].max() == 500 and k == 66 and q["max"][0].max() == 0
    rng = np.random.default_rng(0)
    s = rec(D.pink(rng, n, 1), ["C3"])
    a = viz.trace(s, 10, 290, 333, 1.0, 45.0)
    monkeypatch.setattr(viz, "PIECE_S", 17.0)
    viz.forget()
    b = viz.trace(s, 10, 290, 333, 1.0, 45.0)
    assert np.abs(a["max"] - b["max"]).max() < 0.05 * a["max"].std() + 0.05


def test_tf_finds_the_tone_and_leaves_a_hole_at_the_gap():
    t = np.arange(40 * FS) / FS
    s = rec((10 * np.sin(2 * np.pi * 10 * t) * (t > 20))[:, None], ["O1"], gaps=(30.0,))
    q = viz.tf(s, 0, 40)
    i = int(np.argmin(abs(q["t"] - 25)))
    assert q["f"][int(np.argmax(q["P"][0, :, i]))] == 10
    assert abs(q["bands"][0, q["names"].index("alpha"), i] - 10 * np.log10(50)) < 0.3  # мощность синуса амплитуды 10 равна 50
    assert np.isnan(q["P"][0, :, int(np.argmin(abs(q["t"] - 30)))]).all() and np.isfinite(q["P"][0, 0, i])


def test_spectra_interval_covers_known_difference():
    s = D.eyes(3, 4.0)  # альфа закрытых глаз мощнее вчетверо: 6 дБ без фона
    q = viz.spectra(s)
    assert q["unit"] == "windows" and {r["key"] for r in q["rows"]} == {"eyes_open", "eyes_closed"}
    r = {z["key"]: z for z in q["rows"]}
    k = int(np.argmin(abs(q["f"] - 10)))
    d = r["eyes_closed"]["mean"][0, k] - r["eyes_open"]["mean"][0, k]
    assert 3.5 < d < 6.5 and r["eyes_closed"]["lo"][0, k] > r["eyes_open"]["hi"][0, k]
    far = int(np.argmin(abs(q["f"] - 30)))
    assert abs(r["eyes_closed"]["mean"][0, far] - r["eyes_open"]["mean"][0, far]) < 1.2
    assert q["asym"] == []  # один электрод: пары нет
    p = viz.spectra(s, (30.0, 60.0))
    assert [z["key"] for z in p["rows"]] == ["in", "out"]


def test_interval_needs_three_values():
    assert np.isnan(viz.ci(np.ones((2, 1)))[1]).all()
    m, lo, hi = viz.ci(np.array([[1.0], [2.0], [3.0]]))
    assert m[0] == 2 and abs(hi[0] - m[0] - 2.4841) < 1e-3  # t(0,975; 2)·1/√3


def test_erds_shows_the_built_in_drop_on_the_right_side_only():
    s = D.hands(1, 14, drop=0.5, dirty=False)  # амплитуда вдвое меньше: мощность ритма −75 %, вместе с фоном слабее
    q = viz.erds(s)
    assert q["baseline"] == [-1.5, -0.5] and [c["key"] for c in q["conds"]] == ["left", "right"]
    t, C = q["t"], q["curves"]
    act, n = (t > 1) & (t < 3.5), q["names"].index
    mu = lambda k, ch: C[k, n(ch), 0, 0][act].mean()
    assert mu(0, "C4") < -45 and mu(1, "C3") < -45 and abs(mu(0, "C3")) < 25 and abs(mu(1, "C4")) < 25
    assert (C[1, n("C3"), 0, 2][act] < 0).mean() > 0.9  # верхняя граница интервала ниже нуля
    f = list(q["f"]).index(11)
    assert q["maps"][1, n("C3"), f][act].mean() < -45
    assert abs(C[..., 0, :][..., (t > -1.5) & (t < -0.5)].mean(axis=-1)).max() < 3  # сам базовый уровень — ноль
    assert q["sig"][1, n("C3"), f][act].mean() > 0.5 and q["sig"][0, n("C3")][:, act].mean() < 0.1


def test_erds_without_rest_uses_common_level_and_refuses_few_trials():
    cues = [("cue", "left" if i % 2 else "right", "", 4 + i * 4, 8 + i * 4) for i in range(24)]
    x = D.pink(np.random.default_rng(1), 110 * FS, 1)
    assert viz.erds(rec(x, ["C3"], cues))["baseline"] is None
    with pytest.raises(viz.Error, match="не меньше"):
        viz.erds(rec(x, ["C3"], cues[:6]))


def test_heart_finds_every_beat_and_marks_a_missing_one():
    s = D.heart(sec=60)
    q = viz.heart(s)
    assert 57 <= len(q["t"]) <= 62 and abs(q["bpm"] - 60) < 1.5 and q["good"] == 1.0
    x = storage.load_session(s)[1][:, 0].astype(float)
    i = int(q["t"][20] * FS)
    x[i - 60:i + 60] = 2048
    z = viz.rpeaks(x, FS)
    assert not np.all(z["ok"]) and np.asarray(z["rr"])[~np.asarray(z["ok"], bool)].max() > 1.8
    with pytest.raises(viz.Error):
        viz.heart(D.muscle())


def test_envelope_equals_rms():
    y = np.random.default_rng(0).normal(0, 3, (20000, 1))
    assert abs(np.median(viz.envelope(y, FS, 1.0)) - 3) < 0.1
    s = D.muscle()
    r = viz.trace(s, 0, 20, 400, 20.0, 200.0, True)
    t = np.linspace(0, 20, 400)
    v = r["max"][0]
    assert viz.rec(s).kind == "emg" and v[(t > 3) & (t < 5)].mean() > 4 * v[(t > 8) & (t < 11)].mean()


def test_quality_names_lost_contact_without_resistance():
    s = D.hands(3)
    q = viz.quality(s)
    o2 = q["channels"][5]
    assert any(z["state"] == "flat" and z["a"] <= 120 <= z["b"] for z in o2["spans"]) and q["channels"][4]["lost_pct"] < o2["lost_pct"]
    assert "сопротивл" not in json.dumps(q, ensure_ascii=False).lower()


def test_roc_and_chance_limit():
    r = viz.roc([.9, .8, .7, .1], [True, False, True, False])
    assert r["auc"] == .75 and r["fpr"][0] == r["tpr"][0] == 0 and r["fpr"][-1] == r["tpr"][-1] == 1
    assert viz.roc([1, 1, 1, 1], [True, False, True, False])["auc"] == .5
    assert viz.chance_limit(40, 2) == 25 / 40  # P(X > 25) < 5 % при 40 подбрасываниях
    d = viz.decisions([{"cls": "a", "p": {"a": .7, "b": .3}}, {"cls": "b", "p": {"a": .6, "b": .4}}], ["a", "b"])
    assert d["confusion"] == [[1, 0], [1, 0]] and d["balanced"] == .5 and d["roc"] is None  # двух заданий для ROC мало


def test_info_pairs_and_foreign_recording():
    from fastapi.testclient import TestClient

    from eeg_studio.app import create_app
    s = D.hands(2, 10, dirty=False)
    i = viz.info(s)
    assert i["pairs"] == [("C3", "C4"), ("O1", "O2")] and i["simulated"] and {c["key"] for c in i["conds"]} == {"left", "right", "rest"} and i["conds"][-1]["key"] == "rest"
    hdr = {"X-EEG-Token": "t"}
    with TestClient(create_app(port=8765, kill_switch=False, token="t"), base_url="http://127.0.0.1:8765") as c:
        raw = c.get(f"/api/viz/{s}/trace?a=0&b=10&n=200&lo=1&hi=45", headers=hdr).content
        n = struct.unpack("<I", raw[:4])[0]
        h = json.loads(raw[4:4 + n])
        assert (n + 4) % 4 == 0 and h["a"] == [[6, 200], [6, 200]] and len(raw) == 4 + n + 6 * 200 * 2 * 4
        for u in ("info", "quality", "erds", "spectra", "tf?a=0&b=20", "models"):
            assert c.get(f"/api/viz/{s}/{u}", headers=hdr).status_code == 200, u
        assert c.get(f"/api/viz/{s}/heart", headers=hdr).status_code == 409
        assert c.get(f"/api/viz/{s}/trace?lo=50&hi=10", headers=hdr).status_code == 400
        assert c.get(f"/api/viz/{s}/info").status_code in (401, 403)
        two = D.hands(4, 8, dirty=False)
        o = c.post("/api/viz/overlay", json={"sessions": [s, two]}, headers=hdr)
        assert o.status_code == 200
        other = profiles.create_profile("Другой")["id"]
        profiles.set_active(other)
        assert c.get(f"/api/viz/{s}/info", headers=hdr).status_code == 404
        profiles.set_active("default")
        assert c.delete(f"/api/sessions/{s}", headers=hdr).status_code == 200
        assert c.get(f"/api/viz/{s}/info", headers=hdr).status_code == 404


def test_reports_keep_their_digest_after_viewing():
    s = D.eyes(7, 3.0)
    a = A.analyse(s)
    viz.spectra(s), viz.tf(s, 0, 60), viz.quality(s)
    assert A.analyse(s, True, save=False)["digest"] == a["digest"]
