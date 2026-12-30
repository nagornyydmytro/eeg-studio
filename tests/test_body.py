"""Мышцы, сердце и глаза: известный ответ находится, пустой сигнал не даёт находок, негодный сигнал не даёт вывода; живые показатели."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

from eeg_studio import analysis as A
from eeg_studio import body_live, config, research
from eeg_studio import body_methods as B
from eeg_studio.experiments import library
from tests.test_neuro import shape_ok

FS = 500.0
S = lambda v: int(round(v * FS))


def run(pid: str, y: np.ndarray, segs: list, adc: float | None = 4095.0, version: int = 2, breaks=(), **exp) -> dict:
    """Методика на готовом сигнале одного канала; segs: (класс, начало с, конец с[, фаза, номер])."""
    p = library.BY_ID[pid]
    d = {"fs": FS, "x": np.clip(2048 + y, 0, 4095)[:, None], "names": ["Ch1"], "breaks": list(breaks), "adc": adc, "exp": {"id": pid, **exp}, "meta": {"unit": "отсчёты АЦП", "source_kind": "device"}, "setup": None,
         "labels": {c.id: c.label for c in p.classes}, "paradigm": "cued", "version": version,
         "segs": [{"phase": (s[3:4] or ("cue",))[0], "trial": s[4] if len(s) > 4 else i, "cls": s[0], "a": S(s[1]), "b": S(s[2])} for i, s in enumerate(segs)]}
    try:
        r = A._FN[p.method](d)
    except A.AnalysisError as e:
        r = {"metrics": {}, "notes": [], "verdict": (B.NO, "", str(e))}
    r["metrics"] = {k: A._r(v) for k, v in r["metrics"].items()}
    if version == 2 and "stats" in r:
        shape_ok(r)
        assert r["epochs"]["total"] >= r["epochs"]["clean"]
    assert set(r["metrics"]) <= set(A.METRICS)
    text = " ".join([*r["verdict"][1:], *r["notes"]]).lower()
    assert not re.search(r"диагноз|болезн|аритми|патолог|в норме|выше нормы|ниже нормы|стресс", text), text
    return r


level = lambda r: r["verdict"][0]
row = lambda r, k: next(s for s in r["stats"] if s["id"] == k)


# ---------- сердце ----------
def heart(sec: float, rr, rng, amp=250.0, noise=4.0, upside=1):
    """Удары с заданными интервалами: rr(t) секунд."""
    y, t, at = rng.normal(0, noise, S(sec)), 0.6, []
    w = np.arange(-0.3, 0.5, 1 / FS)
    qrs = np.exp(-(w / 0.012) ** 2) - 0.25 * np.exp(-((w - 0.03) / 0.012) ** 2) + 0.2 * np.exp(-((w - 0.25) / 0.05) ** 2)
    while t < sec - 0.6:
        k = S(t)
        # дробная часть момента удара сохраняется сдвигом формы
        y[k - 150:k - 150 + len(w)] += upside * amp * np.interp(w - (t - k / FS), w, qrs)
        at.append(t)
        t += rr(t)
    return y, np.array(at)


def test_pulse_with_interval_and_beat_shape():
    rng = np.random.default_rng(1)
    for up in (1, -1):  # перевёрнутый зубец
        y, at = heart(120, lambda t: 60 / 72 + rng.normal(0, 0.02), rng, upside=up)
        r = run("ecg_rest", y, [("ecg", 0, 120)])
        hr = 60 / np.diff(at).mean()
        s = row(r, "hr_bpm")
        assert level(r) == "described" and s["value"] == pytest.approx(hr, abs=0.2) and s["ci"][0] < hr < s["ci"][1] and s["ci"][1] - s["ci"][0] < 2
        assert np.abs(np.array(r["figures"][0]["series"][0]["y"])).max() > 150


@pytest.mark.parametrize("kind", ["noise", "flat", "rail", "cuts", "clicks"])
def test_no_pulse_from_a_bad_signal(kind):
    rng = np.random.default_rng(2)
    y, at = heart(120, lambda t: 0.8 + rng.normal(0, 0.02), rng)
    br = []
    if kind == "noise":
        y = rng.normal(0, 30, len(y))
    elif kind == "flat":
        y[S(40):S(100)] = 0
    elif kind == "rail":
        y[S(40):S(100)] = 9999
    elif kind == "cuts":
        br = [S(v) for v in np.arange(2, 118, 2)]
    else:  # ровный темп, но у щелчков нет общей формы
        y = rng.normal(0, 4, len(y))
        for t in np.arange(1, 118, 0.8):
            y[S(t):S(t) + 30] += 250 * np.convolve(rng.normal(0, 1, 30), np.ones(4) / 2, "same")
    for pid in ("ecg_rest", "ecg_hrv"):
        r = run(pid, y, [("ecg", 0, 120)], breaks=br)
        assert level(r) == B.NO and not r["metrics"], (kind, r["verdict"])


def test_variability_and_its_spectrum():
    rng = np.random.default_rng(3)
    y, at = heart(360, lambda t: 0.9 + 0.04 * np.sin(2 * np.pi * 0.25 * t) + 0.03 * np.sin(2 * np.pi * 0.09 * t), rng)
    r = run("ecg_hrv", y, [("ecg", 0, 360)])
    rr = 1000 * np.diff(at)
    m = r["metrics"]
    assert level(r) == "described" and m["rmssd"] == pytest.approx(np.sqrt(np.mean(np.diff(rr) ** 2)), rel=0.03) and m["sdnn"] == pytest.approx(rr.std(ddof=1), rel=0.03)
    assert m["pnn50"] == pytest.approx(100 * np.mean(np.abs(np.diff(rr)) > 50), abs=3)
    # мощность синуса амплитуды A равна A²/2; линейная интерполяция немного ослабляет быструю волну
    assert m["hrv_hf"] == pytest.approx(40 ** 2 / 2, rel=0.3) and m["hrv_lf"] == pytest.approx(30 ** 2 / 2, rel=0.15)
    assert all(row(r, k)["ci"][0] < m[k] < row(r, k)["ci"][1] for k in ("rmssd", "sdnn", "hr_bpm"))
    f = r["figures"][1]
    x, p = np.array(f["x"]), np.array(f["series"][0]["y"])
    assert x[(x > 0.15)][np.argmax(p[x > 0.15])] == pytest.approx(0.25, abs=0.02)
    short = run("ecg_hrv", y[:S(200)], [("ecg", 0, 200)])  # меньше пяти минут: только пульс
    assert level(short) == "weak" and "hr_bpm" in short["metrics"] and not {"rmssd", "sdnn", "hrv_hf"} & set(short["metrics"])


def test_pulse_interval_coverage():
    """95 % интервал среднего накрывает истинный пульс примерно в 95 % записей, хотя соседние интервалы зависимы."""
    hit = 0
    for k in range(200):
        rng, v = np.random.default_rng(k), [0.0]
        for _ in range(149):
            v.append(0.6 * v[-1] + rng.normal(0, 0.02))
        lo, hi = B._boot(0.85 + np.array(v), np.mean, 10, 400)
        hit += lo <= 0.85 <= hi
    assert 0.86 <= hit / 200 <= 0.99, hit


# ---------- мышцы ----------
def muscle(level_: list[float], sec: float, rng, lo=20, hi=200):
    from scipy import signal
    n = S(sec)
    z = signal.sosfiltfilt(signal.butter(4, [lo, hi], "bandpass", fs=FS, output="sos"), rng.normal(0, 1, n * len(level_)))
    return rng.normal(0, 2, len(z)) + np.repeat(level_, n) * z / z.std()


GRIP = [("grip" if i % 2 == 0 else "relax", 4 * i, 4 * i + 4) for i in range(16)]


def test_grip_three_outcomes():
    rng = np.random.default_rng(4)
    r = run("emg_grip", muscle([40, 8] * 8, 4, rng), GRIP)
    s = row(r, "emg_ratio")
    assert level(r) == "clear" and s["ci"][0] < 40 / 8.2 < s["ci"][1] + 0.2 and s["p"] < 0.02 and 90 < r["metrics"]["emg_mdf"] < 130
    env = {q["label"]: np.mean(q["y"][5:]) for q in r["figures"][0]["series"]}
    assert env["Сжатие" if "Сжатие" in env else list(env)[0]] > 4
    assert level(run("emg_grip", muscle([8] * 16, 4, rng), GRIP)) == "absent"
    assert level(run("emg_grip", muscle([12, 8] * 8, 4, rng), GRIP)) == "weak"  # отличие есть, но небольшое
    wire = run("emg_grip", muscle([40, 5] * 8, 4, rng, 6, 24), GRIP)
    assert level(wire) == "weak" and "провод" in wire["verdict"][1]
    assert level(run("emg_grip", muscle([40, 8] * 4, 4, rng), GRIP[:8])) == B.NO  # четырёх пар мало
    dead = muscle([40, 8] * 8, 4, rng)
    dead[S(10):S(50)] = 0
    assert level(run("emg_grip", dead, GRIP)) == B.NO


def test_effort_three_outcomes():
    rng, cyc = np.random.default_rng(5), [(c, 6 * i, 6 * i + 6) for i, c in enumerate(["effort_max", "effort_half", "relax"] * 4)]
    r = run("emg_effort", muscle([100, 50, 3] * 4, 6, rng), cyc)
    assert level(r) == "clear" and row(r, "effort_half")["ci"][0] < 50 < row(r, "effort_half")["ci"][1] + 1 and r["metrics"]["effort_seen"] > 15
    r = run("emg_effort", muscle([5] * 12, 6, rng), cyc)
    assert level(r) == "absent" and "effort_half" not in r["metrics"]
    assert level(run("emg_effort", muscle([60, 60, 5] * 4, 6, rng), cyc)) == "weak"
    assert level(run("emg_effort", muscle([100, 50, 3] * 2, 6, rng), cyc[:6])) == B.NO


def tired(rng, fall: float, force: float = 1.0, sec: int = 60):
    """Удержание: верхняя граница спектра снижается на долю fall, сила — до доли force."""
    from scipy import signal
    out = []
    for k in range(sec):
        hi = 180 * (1 - fall * k / sec)
        z = signal.sosfiltfilt(signal.butter(2, [30, hi], "bandpass", fs=FS, output="sos"), rng.normal(0, 1, S(3)))[S(1):S(2)]
        out.append(60 * (1 + (force - 1) * k / sec) * z / z.std())
    return np.concatenate(out)


def test_fatigue_outcomes():
    rng, rest = np.random.default_rng(6), lambda: rng.normal(0, 3, S(20))
    seg = [("hold", 20, 80), ("", 0, 20, "prep", -1), ("hold", 100, 160), ("", 80, 100, "rest", 1)]
    go = lambda *a: run("emg_fatigue", np.concatenate([rest(), tired(rng, *a[0]), rest(), tired(rng, *a[1])]), seg)
    r = go((0.4,), (0.4,))
    assert level(r) == "clear" and all(row(r, f"mdf_{i}")["value"] < -10 and row(r, f"mdf_{i}")["ci"][1] < 0 for i in (1, 2)) and len(r["figures"][0]["series"]) == 4
    assert level(go((0.0,), (0.0,))) == "absent"
    assert level(go((0.4,), (0.0,))) == "weak"
    r = go((0.4, 0.65), (0.4, 0.65))
    assert level(r) == "weak" and "силой" in r["verdict"][1]
    assert level(go((0.4, 0.2), (0.4, 0.2))) == B.NO
    assert level(run("emg_fatigue", rng.normal(0, 3, S(160)), seg)) == B.NO


# ---------- глаза ----------
def gaze(rng, size: float, n: int = 12, noise: float = 5.0):
    cls = [str(c) for _ in range(n) for c in rng.permutation(["eye_left", "eye_right"])]
    y, seg = rng.normal(0, noise, S(4.5 * len(cls) + 4)), []
    for i, c in enumerate(cls):
        a = 2 + 4.5 * i
        seg.append((c, a, a + 2))
        y[S(a + 0.4):S(a + 1.6)] += (1 if c == "eye_left" else -1) * size * np.minimum(1, np.minimum(np.arange(S(1.2)), np.arange(S(1.2))[::-1]) / 30)
    return y, seg


def test_gaze_three_outcomes():
    rng = np.random.default_rng(7)
    r = run("eog_h", *gaze(rng, 100))
    s = row(r, "eog_correct")
    assert level(r) == "clear" and s["value"] == 100 and s["ci"][0] > 80 and s["p"] < 1e-4 and abs(s["effect"]["value"]) == 1
    w = {q["label"]: np.array(q["y"]) for q in r["figures"][0]["series"]}
    assert len(w) == 2 and np.prod([v[np.argmax(np.abs(v))] for v in w.values()]) < 0
    assert level(run("eog_h", *gaze(rng, 0))) == "absent"
    assert level(run("eog_h", *gaze(rng, 100, n=5))) == B.NO
    y, seg = gaze(rng, 100)
    y[S(30):S(90)] = 9999
    assert level(run("eog_h", y, seg)) == B.NO


def lids(rng, answer: float, spare: float = 0.0, n: int = 20):
    y, seg = rng.normal(0, 5, S(4 * n + 4)), []
    put = lambda t: y.__setitem__(slice(S(t), S(t) + 150), y[S(t):S(t) + 150] + 200 * np.hanning(150))
    for i in range(n):
        a = 1 + 4 * i
        seg += [("blink", a, a + 1.5, "cue", i), ("", a + 1.5, a + 4, "rest", i)]
        if rng.random() < answer:
            put(a + rng.uniform(0.35, 0.8))
        if rng.random() < spare:
            put(a + rng.uniform(0.2, 3.6))
    return y, seg


def test_blinks_three_outcomes():
    rng = np.random.default_rng(8)
    r = run("blink", *lids(rng, 1))
    assert level(r) == "clear" and row(r, "blink_over")["ci"][0] > 5 and r["metrics"]["blink_hit"] == 100 and r["metrics"]["blink_ms"] == pytest.approx(150, abs=25)  # ширина окна Ханна на половине высоты
    assert level(run("blink", *lids(rng, 0))) == "absent"
    assert level(run("blink", *lids(rng, 0, 0.5))) == "absent"  # моргает, но не по команде
    assert level(run("blink", *lids(rng, 1, n=7))) == B.NO


# ---------- ложные находки ----------
def test_nominal_false_positives():
    n, bad = 120, dict.fromkeys(("grip", "gaze", "blink", "hold"), 0)
    for k in range(n):
        rng = np.random.default_rng(1000 + k)
        bad["grip"] += level(run("emg_grip", muscle([8] * 16, 4, rng), GRIP)) != "absent"
        bad["gaze"] += level(run("eog_h", *gaze(rng, 0))) != "absent"
        bad["blink"] += level(run("blink", *lids(rng, 0, 0.4))) != "absent"
        if k < 40:
            t = np.arange(60)
            bad["hold"] += B.M.trend(110 + rng.normal(0, 5, 60), t)["p"] < 0.05
    # при доле 0,05 больше тринадцати из 120 (шести из 40) бывает реже одного раза из ста
    assert max(bad["grip"], bad["gaze"], bad["blink"]) <= 13 and bad["hold"] <= 6, bad


# ---------- прежняя версия, пояснения, источники ----------
def test_first_version_is_reproducible():
    rng = np.random.default_rng(9)
    y = muscle([40, 8] * 8, 4, rng)
    old, new = run("emg_grip", y, GRIP, version=1), run("emg_grip", y, GRIP)
    assert "stats" not in old and old["metrics"]["emg_ratio"] == new["metrics"]["emg_ratio"]
    for k in B.OLD:
        assert A.METHODS[k] == 2 and set(A.params_of(k, 1)) < set(A.params_of(k)) and all(A.params_of(k)[a] == v for a, v in A.params_of(k, 1).items())


def test_explanations_do_not_change_old_spectral_reports():
    from tests.test_personal_lab import eyes, synth
    x, segs = eyes(9, cycles=8, sec=10)
    sid = synth({"id": "eyes_oc", "paradigm": "cued"}, x, segs)
    r = A.analyse(sid)
    s = r["stats"][0]
    assert r["version"] == 2 and s["id"] == "alpha_ratio" and s["value"] == pytest.approx(r["metrics"]["alpha_ratio"], rel=0.01) and s["p"] < 0.05
    bare = {k: v for k, v in r.items() if k not in ("stats", "figures")}
    assert A.fingerprint(bare) == A.fingerprint(r) and r["digest"] == A.analyse(sid, force=True)["digest"]


def test_personal_peak_interval_and_band_comparison():
    from tests.test_neuro import take
    from tests.test_personal_lab import synth
    rng = np.random.default_rng(10)
    n = S(120)
    t = np.arange(n) / FS
    x = np.cumsum(rng.normal(0, 1, n)) * 0.2 + rng.normal(0, 3, n) + 8 * np.sin(2 * np.pi * 10.3 * t + np.cumsum(rng.normal(0, 0.03, n)))
    s = A.analyse(synth({"id": "alpha_peak", "paradigm": "cued"}, x[:, None], [("eyes_closed", 0, n)]))["stats"][0]
    assert s["ci"][0] <= 10.3 <= s["ci"][1] and s["ci"][1] - s["ci"][0] < 1
    d = take("load_react", rng, reps=1)  # форма записи та же; условия берутся свои
    assert d["segs"]
    k, segs, y = S(8), [], rng.normal(0, 5, (S(8) * 24, 1))
    for i in range(24):
        c = ("arith_task", "rest")[i % 2]
        segs.append((c, i * k, (i + 1) * k))
        y[i * k:(i + 1) * k, 0] += (4 if c == "rest" else 2) * np.sin(2 * np.pi * 10 * np.arange(k) / FS)
    st = {q["id"]: q for q in A.analyse(synth({"id": "arith", "paradigm": "cued"}, y, segs))["stats"]}
    assert st["bd_alpha"]["value"] < -50 and st["bd_alpha"]["p"] < 0.01 and st["bd_theta"]["p"] > 0.05


def test_sources_are_verified_and_used():
    r = json.loads((research.DIR / "refs_body.json").read_text("utf-8"))
    used = {k for p in library.BY_ID.values() if p.method in B.OLD for k in p.refs}
    assert used == set(r) and all(v["doi"] and v["verified"] for v in r.values())
    doc = (config.ROOT / "docs" / "BODY_METHODS.md").read_text("utf-8")
    assert not [k for k in r if k not in doc]


def test_report_text_has_one_interval_per_number():
    from eeg_studio import report_image, report_stats
    r = run("emg_grip", muscle([40, 8] * 8, 4, np.random.default_rng(13)), GRIP)
    r = {**r, "method": "emg", "simulated": True, "source_kind": "simulator", "protocol": "emg_grip"}
    assert list(report_stats.intervals(r)["emg_ratio"][:2]) == row(r, "emg_ratio")["ci"]
    assert sum("интервал от" in t for t in report_image.effect(r)) == 1
    r["stats"] = [{**r["stats"][0], "ci": None, "test": None, "effect": {"name": "r", "value": 0.5}}, {**r["stats"][0], "value": None}]
    t = [q for q in report_image.effect(r) if q.startswith("Сжатие против")]
    assert len(t) == 1 and "None" not in t[0] and ", r 0,5" in t[0]


# ---------- живые показатели ----------
def test_live_values():
    rng = np.random.default_rng(11)
    y, at = heart(25, lambda t: 0.75, rng)
    r = body_live.live("ecg", 2048 + y, FS, 4095)
    assert r["ok"] and r["bpm"] == pytest.approx(80, abs=0.5) and r["rr_ms"] == pytest.approx(750, abs=5)
    assert not body_live.live("ecg", 2048 + rng.normal(0, 20, S(25)), FS, 4095)["ok"]
    a, b = (body_live.live("emg", 2048 + muscle([8, v], 2, rng), FS, 4095) for v in (8, 40))
    assert b["level"] > 3 * a["level"] and 80 < b["mdf"] < 140 and len(b["env"]) == 40
    y, _ = lids(rng, 1, n=2)
    assert body_live.live("eog", 2048 + y[:S(8)], FS, 4095)["moves"] == 2
    for x, why in ((np.zeros(S(1)), "собираю"), (np.full(S(20), 7.0), "молчит"), (np.r_[rng.normal(2048, 5, S(18)), np.full(S(2), 4095) - rng.integers(0, 2, S(2))], "предел")):
        q = body_live.live("ecg", x, FS, 4095)
        assert not q["ok"] and why in q["why"] and "bpm" not in q
    json.dumps([a, b, r], allow_nan=False)


def test_live_message_follows_the_protocol(monkeypatch):
    from types import SimpleNamespace as O
    from eeg_studio.hub import Hub
    monkeypatch.setattr(Hub, "live", property(lambda self: True))
    h = Hub(kill_switch=False)
    rng = np.random.default_rng(12)
    h.source = O(info=O(fs=FS, adc_max=4095, n_channels=2))
    y, _ = heart(20, lambda t: 0.8, rng)
    h.raw_buf = 2048 + np.c_[y, rng.normal(0, 5, len(y))]
    h._fresh = len(y)
    assert h._body_msg() is None
    h.runner = O(p=library.BY_ID["ecg_rest"], finished=False, aborted=False)
    m = h._body_msg()
    assert m["type"] == "body" and m["kind"] == "ecg" and m["bpm"] == pytest.approx(75, abs=1)
    h._fresh = S(3)  # только что был разрыв
    assert not h._body_msg()["ok"]
    h.runner = O(p=library.BY_ID["rest"], finished=False, aborted=False)
    assert h._body_msg() is None
    monkeypatch.setattr(h, "prep_montage", lambda: O(signal="emg", channels=[1]))
    h._fresh = len(y)
    assert h._body_msg()["kind"] == "emg" and h._body_msg()["channel"] == 1


# ---------- отбраковка в методике bands ----------
def _rhythm_blocks(rng, gain: float, blinks: bool = False, every: int = 2, n: int = 24):
    """Счёт против отдыха: во втором условии мощность альфы больше в gain раз, фон одинаков."""
    from scipy import signal
    k = S(8)
    z = signal.sosfiltfilt(signal.butter(3, [9, 11.5], "bandpass", fs=FS, output="sos"), rng.normal(0, 1, k * n))
    y, segs = rng.normal(0, 3, k * n) + np.cumsum(rng.normal(0, 0.4, k * n)) * 0.2, []
    for i in range(n):
        c = "rest" if i % every == every - 1 else "arith_task"
        y[i * k:(i + 1) * k] += (np.sqrt(gain) if c == "rest" else 1) * 12 * z[i * k:(i + 1) * k] / z.std()
        if blinks and i % 3 == 0:
            y[i * k + S(3):i * k + S(3) + 150] += 600 * np.hanning(150)
        segs.append((c, i * k, (i + 1) * k))
    return y[:, None], segs


@pytest.mark.parametrize("gain, every", [(2.5, 4), (6.0, 4), (20.0, 2)])
def test_strong_rhythm_is_not_rejected_as_artifact_in_bands(gain, every):
    from tests.test_personal_lab import synth
    x, segs = _rhythm_blocks(np.random.default_rng(14), gain, every=every)
    sid = synth({"id": "arith", "paradigm": "cued"}, x, segs)
    r = A.analyse(sid)
    assert r["verdict"]["level"] == "described" and all(t["kept"] >= 0.85 * t["total"] for t in r["table"]), [(t["cls"], t["kept"], t["total"]) for t in r["table"]]
    old = A.analyse(sid, version=1)  # прежний отчёт воспроизводится вместе со своим изъяном
    assert old["version"] == 1 and "threshold" not in old["params"] and A.fingerprint(old) == A.fingerprint(A.analyse(sid, True, save=False, version=1))
    if gain > 2.5:
        assert min(t["kept"] / t["total"] for t in old["table"]) < 0.5



def test_time_frequency_view_keeps_trials_with_a_strong_rhythm():
    from eeg_studio import viz
    from tests.test_personal_lab import synth
    x, segs = _rhythm_blocks(np.random.default_rng(16), 20.0, every=4, n=48)
    segs = [({"arith_task": "load_low", "rest": "load_high"}[c], i, j) for c, i, j in segs]  # отдых в этом виде — база, а не условие
    r = viz.erds(synth({"id": "load", "paradigm": "cued"}, x, segs))
    assert len(r["conds"]) == 2 and all(c["n"] >= 0.8 * c["total"] for c in r["conds"]), r["conds"]


def test_bands_still_reject_blinks():
    from tests.test_personal_lab import synth
    x, segs = _rhythm_blocks(np.random.default_rng(15), 2.5, blinks=True)
    r = A.analyse(synth({"id": "arith", "paradigm": "cued"}, x, segs))
    assert r["epochs"]["reasons"].get("моргание или движение", 0) >= 8 and all(t["kept"] >= 0.7 * t["total"] for t in r["table"])
