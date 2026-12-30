"""Опыты library_neuro и методики neuro_methods: известный эффект находится, пустые данные не дают ложных выводов, короткие данные не дают никаких."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest
from scipy import signal

from eeg_studio import analysis as A
from eeg_studio import neuro_methods as N
from eeg_studio import offline, research, stimuli, storage, voice
from eeg_studio.experiments import engine, guides, library_neuro
from tests.test_personal_lab import synth

FS = 250.0
BY = {p.id: p for p in library_neuro.PROTOCOLS}


def noise(n: int, ch: int, rng, beta: float = 1.0) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / FS)
    f[0] = f[1]
    x = np.fft.irfft(np.fft.rfft(rng.normal(size=(n, ch)), axis=0) * np.maximum(f, 0.5)[:, None] ** (-beta / 2), n, axis=0)
    return 20 * x / x.std()


def rhythm(n: int, band: tuple, rng, ch: int = 1) -> np.ndarray:
    """Узкополосный шум единичного размаха: как настоящий ритм, амплитуда плавает."""
    y = signal.sosfiltfilt(signal.butter(3, band, "bandpass", fs=FS, output="sos"), rng.normal(size=(n, ch)), axis=0)
    return y / y.std()


def take(pid: str, rng, effect=None, reps: int | None = None, cue: float | None = None, names: list[str] | None = None, on: float = 0.0, base: float = 10.0) -> dict:
    """Запись в том виде, в каком её получает методика. effect: {класс: {электрод: {(полоса): множитель мощности}}}; функция времени — для движения."""
    p = BY[pid]
    names, cue, reps = names or list(p.positions), cue or p.cue_s, reps or p.trials_per_class
    ids = [c.id for c in p.classes]
    order = ids * reps if p.order == "fixed" else [c for _ in range(reps) for c in rng.permutation(ids)]
    gap = 0 if p.continuous else 1.0
    segs, t = [], 2.0
    for i, c in enumerate(order):
        t += gap
        segs.append({"phase": "cue", "trial": i, "cls": c, "a": int(t * FS), "b": int((t + cue) * FS), **({"on": int((t + on) * FS), "heard": True} if p.continuous else {})})
        t += cue
    n = int((t + 2) * FS)
    x = 2000 + noise(n, len(names), rng)
    for band in ((4, 8), (8, 13), (15, 30)):
        g = np.ones((n, len(names)))
        for s in segs:
            for ch, bands in ((effect or {}).get(s["cls"]) or {}).items():
                k = bands.get(band)
                if k is not None and ch in names:
                    tt = (np.arange(s["a"], s["b"]) - s.get("on", s["a"])) / FS
                    g[s["a"]:s["b"], names.index(ch)] = np.sqrt(k(tt) if callable(k) else k)
        x += base * g * rhythm(n, band, rng, len(names))
    return {"fs": FS, "x": x, "names": names, "segs": segs, "breaks": [], "adc": 4095.0, "exp": {"id": pid}, "labels": {c.id: c.label for c in p.classes}}


def pc(v: float) -> float:
    return 1 + v / 100


def row(r: dict, k: str) -> dict:
    return next(s for s in r["stats"] if s["id"] == k)


def shape_ok(r: dict) -> None:
    """Договор отчёта: виды рисунков, размеры, числа без nan."""
    json.dumps(r, allow_nan=False)
    for s in r["stats"]:
        assert {"id", "label", "value", "unit", "ci", "effect", "p", "n", "test"} <= set(s)
        assert s["ci"] is None or s["ci"][0] <= s["value"] <= s["ci"][1], s
        assert s["p"] is None or 0 < s["p"] <= 1
    for f in r["figures"]:
        assert f["kind"] in ("line", "bars", "points", "heatmap", "topo", "matrix") and f["title"]
        if f["kind"] in ("heatmap", "matrix"):
            assert len(f["z"]) == len(f["y"]) and all(len(z) == len(f["x"]) for z in f["z"])
        elif f["kind"] == "topo":
            assert f["values"]
        else:
            assert f["series"] and all(len(s["y"]) == len(f["x"]) for s in f["series"])


# ---------- каталог ----------
# короче, чем в жизни, но с тем же порядком и расчётом
SHORT = {"rest_profile": (10, 16), "alpha_react": (8, 8), "faa": (3, 40), "quiet_rest": (1, 380), "load_react": (10, 12), "calm_focus": (9, 12), "breath_pace": (8, 25), "recall_mood": (10, 12), "sound_rating": (8, 4.2),
         "mu_mirror": (12, 6), "move_beta": (15, 4)}


def record(pid: str) -> str:
    """Укороченная запись условного участника со схемой подключения: каналы вне схемы в отчёт не входят."""
    p, (reps, cue) = BY[pid], SHORT[pid]
    pos = (p.positions + [s for s in ("T7", "T8", "Fpz", "F7") if s not in p.positions])[:6]
    m = guides.montages_for(p)[0]
    from eeg_studio import profiles, studies
    profiles.ensure_default()
    stamp = studies.experiment_stamp
    try:
        studies.experiment_stamp = lambda q, o=None: {**stamp(q, o), "setup": m.stamp()}
        return offline.synthesize_session(pid, 3, {"trials_per_class": reps, "cue_s": cue, "prep_s": 1.0}, pos, blink_rate=0.03)
    finally:
        studies.experiment_stamp = stamp


@pytest.mark.parametrize("pid", list(BY))
def test_protocol_runs_on_the_simulator_and_reports(pid):
    p, sid = BY[pid], record(pid)
    r = A.analyse(sid)
    shape_ok(r)
    assert r["method"] == p.method and r["channels"] == p.positions and r["main"] == N.MAIN[p.method] and r["digest"] == A.analyse(sid, force=True)["digest"]
    want = {"faa": ("described", "weak"), "recall_mood": ("absent",), "sound_rating": ("absent",), "quiet_rest": ("absent",)}.get(pid, ("clear",))
    assert r["verdict"]["level"] in want, (r["verdict"], r["epochs"])
    assert not [n for n in r["notes"] if "55–95" in n]  # сильная альфа не выдаётся за мышцы
    for t in (r["verdict"]["title"], r["verdict"]["text"], *r["notes"]):
        assert not re.search(r"диагноз|болезн|депресс|патолог|ниже нормы|выше нормы|повышен|понижен", t.lower()), t


def test_minimum_of_pairs_can_reach_significance():
    for k, q in N.PARAMS.items():
        if q.get("correction") == "holm":
            assert len(q["primary"]) * 2 / 2 ** q["min_pairs"] < q["alpha"], k
    for p in BY.values():
        assert p.trials_per_class >= N.PARAMS[p.method].get("min_pairs", 0) + (2 if "min_pairs" in N.PARAMS[p.method] else 0), p.id  # запас на помехи


def test_every_protocol_is_described_and_safe():
    for p in BY.values():
        assert p.refs and research.of(p.refs) and p.method in N.FN and p.method in N.PARAMS and p.method in N.REPORTS and N.MAIN[p.method] in N.METRICS
        assert len(p.positions) <= 6 and not p.blocked and p.card and all(p.card[k] for k in ("what", "why", "limits", "conduct", "expect"))
        assert engine.expected_s(p) < 13 * 60 and (p.stimulus == "audio" or voice.cueable(p))
        for c in p.classes:
            if c.glyph:
                s = stimuli.validate(c.glyph)
                if s.audio:
                    assert stimuli.audio_safe(stimuli.render_audio(c.glyph))["safe"]
                else:
                    assert stimuli.flash_safe(stimuli.visual_luminance_track(c.glyph), 30)["safe"]
    for bad in ("hand:move=grasp;s=0.5", "hand:move=wave", "breath:in=2;out=2", "breath:in=6;out=20"):
        with pytest.raises(stimuli.StimulusError):
            stimuli.validate(bad)
    assert BY["breath_pace"].classes[1].glyph == "breath:in=4;out=6"  # шесть дыханий в минуту


def test_only_relative_metrics_may_be_compared():
    assert all(research.comparable(k, A.METRICS) == v[2] for k, v in N.METRICS.items())
    assert not any(re.search(r"АЦП|мкВ", v[1]) for v in N.METRICS.values() if v[2])  # мощность в отсчётах зависит от контакта
    assert not research.comparable("abs_open", A.METRICS) and not research.comparable("нет такого", A.METRICS)
    assert all(v.get("verified") and (v.get("doi") or v.get("pmid")) for v in research.refs().values())


# ---------- известный эффект ----------
def test_eyes_effect_is_measured_and_background_is_separate():
    rng = np.random.default_rng(1)
    d = take("alpha_react", rng, {"eyes_closed": dict.fromkeys(("O1", "Oz", "O2"), {(8, 13): 4.0})})
    r = N._alpha_react(d)
    shape_ok(r)
    assert r["verdict"][0] == "clear" and row(r, "np_alpha")["ci"][0] > 100 and 9 < r["metrics"]["np_iaf"] < 12.5
    flat = take("alpha_react", rng, base=0.0)  # только фон, и он при закрытых глазах весь вдвое сильнее: ритма нет
    for s in flat["segs"]:
        if s["cls"] == "eyes_closed":
            flat["x"][s["a"]:s["b"]] = 2000 + 1.45 * (flat["x"][s["a"]:s["b"]] - 2000)
    r = N._alpha_react(flat)
    assert r["verdict"][0] == "weak" and "фон" in r["verdict"][2] and "np_iaf" in r["metrics"] and r["metrics"]["np_iaf"] is None


def test_rest_profile_slope_and_links():
    rng = np.random.default_rng(2)
    d = take("rest_profile", rng, base=4.0)
    w = [noise(len(d["x"]), 5, rng, b) for b in (0.8, 1.6)]  # наклон фона разный
    lag, src = int(0.02 * FS), 14 * rhythm(len(d["x"]), (8, 13), rng)[:, 0]
    y = np.zeros_like(d["x"])
    for s in d["segs"]:
        y[s["a"]:s["b"]] = w[s["cls"] == "eyes_closed"][s["a"]:s["b"]]
    y[:, 0] += src
    y[:, 3] += np.roll(src, lag)  # F3 → P4 с задержкой 20 мс
    d["x"] = 2000 + y
    r = N._rest_profile(d)
    shape_ok(r)
    assert row(r, "np_exp")["value"] == pytest.approx(0.8, abs=0.2) and row(r, "np_exp")["p"] < 0.05 and r["metrics"]["np_exp_closed"] == pytest.approx(1.6, abs=0.25)
    assert len([f for f in r["figures"] if f["kind"] == "matrix"]) == 2 and all("F3–P4" in n for n in r["notes"] if "выше случайной у пар" in n) and any("F3–P4" in n for n in r["notes"])


def test_asymmetry_value_halves_and_length():
    rng = np.random.default_rng(3)
    more = {c: {"F4": {(8, 13): 2.0}} for c in ("eyes_open", "eyes_closed")}
    r = N._asymmetry(take("faa", rng, more, cue=40, base=25.0))
    shape_ok(r)
    assert r["verdict"][0] == "described" and row(r, "fa_front")["value"] == pytest.approx(np.log(2), abs=0.15) and abs(row(r, "fa_back")["value"]) < 0.1 and r["metrics"]["fa_gap"] < 0.12
    assert any("настроении" in n and "не говорит" in n for n in r["notes"])
    d = take("faa", rng, cue=40, base=25.0)
    half = d["segs"][4]["a"]
    d["x"][half:, 1] += 40 * rhythm(len(d["x"]) - half, (8, 13), rng)[:, 0]  # контакт изменился посреди записи
    assert N._asymmetry(d)["verdict"][0] == "weak"
    s = N._asymmetry(take("faa", rng, more, cue=12))
    assert s["verdict"][0] == "insufficient" and "fa_front" not in s["metrics"] and not s["stats"]


def test_quiet_rest_trend():
    rng = np.random.default_rng(4)
    d = take("quiet_rest", rng, {"quiet": dict.fromkeys(("Pz", "Oz"), {(8, 13): lambda t: 4 * np.exp(-t / 300)})})
    r = N._quiet(d)
    shape_ok(r)
    assert r["verdict"][0] == "clear" and "растёт" in r["verdict"][1] and row(r, "qr_alpha")["value"] < 0 and 0.35 < r["metrics"]["qr_dfa"] < 1.4
    d["segs"][0]["b"] = d["segs"][0]["a"] + int(200 * FS)
    assert N._quiet(d)["verdict"][0] == "insufficient"


@pytest.mark.parametrize("pid,fn,effect,key,sign", [
    ("load_react", N._workload, {"ld_calc": {"Fz": {(4, 8): 2.2}, "F3": {(4, 8): 2.2}, "F4": {(4, 8): 2.2}}}, "wl_theta", 1),
    ("calm_focus", N._calm_focus, {"cf_calm": {"Pz": {(8, 13): 2.2}, "Oz": {(8, 13): 2.2}}}, "cf_alpha", 1),
    ("breath_pace", N._breath, {"br_slow": {"Pz": {(8, 13): 2.2}, "Oz": {(8, 13): 2.2}}}, "br_alpha", 1),
    ("recall_mood", N._recall_mood, {"rm_nice": {"F4": {(8, 13): 0.4}}}, "rm_asym", -1)])
def test_state_differences_are_found_where_they_are(pid, fn, effect, key, sign):
    r = fn(take(pid, np.random.default_rng(5), effect, base=20.0))
    shape_ok(r)
    s = row(r, key)
    assert r["verdict"][0] == "clear" and s["value"] * sign > 0 and s["p"] < 0.05 and s["ci"][0] * s["ci"][1] > 0


def test_muscle_change_lowers_the_verdict():
    rng = np.random.default_rng(6)
    d = take("load_react", rng, {"ld_calc": {"Fz": {(4, 8): 3.0}, "F3": {(4, 8): 3.0}, "F4": {(4, 8): 3.0}}}, base=20.0)
    hf = rhythm(len(d["x"]), (50, 100), rng, 5)
    for s in d["segs"]:
        d["x"][s["a"]:s["b"]] += (3.0 if s["cls"] == "ld_calc" else 2.4) * hf[s["a"]:s["b"]]
    r = N._workload(d)
    assert r["verdict"][0] == "weak" and any("55–95" in n for n in r["notes"])


def test_mu_is_separated_from_occipital_alpha():
    c, o = ("C3", "Cz", "C4"), ("Pz", "Oz")
    drop = lambda sites, k: dict.fromkeys(sites, {(8, 13): k})
    real = {"mm_own": drop(c, 0.2), "mm_watch": drop(c, 0.45), "mm_imagine": drop(c, 0.45)}
    r = N._mu_mirror(take("mu_mirror", np.random.default_rng(7), real, base=20.0))
    shape_ok(r)
    assert r["verdict"][0] == "clear" and row(r, "mm_own")["value"] < row(r, "mm_watch")["value"] < 0
    fake = {"mm_own": drop(c, 0.2), "mm_watch": drop(c + o, 0.4), "mm_dot": drop(c + o, 0.4), "mm_imagine": drop(c + o, 0.6)}  # внимание к движению на экране: слабеет вся альфа
    r = N._mu_mirror(take("mu_mirror", np.random.default_rng(8), fake, base=20.0))
    assert r["verdict"][0] == "weak" and "затылочная" in r["verdict"][1]
    r = N._mu_mirror(take("mu_mirror", np.random.default_rng(9), {"mm_own": {"C3": {(8, 13): 0.15}, "C4": {(8, 13): 0.6}}}, base=20.0))
    assert r["verdict"][0] == "described" and row(r, "mm_side")["value"] < 0 and row(r, "mm_side")["p"] < 0.05


def test_movement_stages_and_map():
    go = lambda t: np.where(t < 1.1, 0.3, np.where(t < 3.3, 2.5, 1.0))
    eff = {"mv_ready": {"C3": {(15, 30): 0.5}}, "mv_go": {"C3": {(15, 30): go}, "C4": {(15, 30): lambda t: np.where(t < 1.1, 0.8, 1.0)}}}
    r = N._move_beta(take("move_beta", np.random.default_rng(10), eff, cue=5.0, on=0.8, base=20.0))
    shape_ok(r)
    assert r["verdict"][0] == "clear" and row(r, "mv_ready")["value"] < 0 and row(r, "mv_move")["value"] < row(r, "mv_side")["value"] / 2 < 0 < row(r, "mv_after")["value"]
    f = next(q for q in r["figures"] if q["kind"] == "heatmap")
    z, x, y = np.array(f["z"], float), np.array(f["x"]), np.array(f["y"])
    b = (y >= 17) & (y <= 28)
    assert z[b][:, (x > 0.2) & (x < 0.8)].mean() < -30 and z[b][:, (x > 1.6) & (x < 2.8)].mean() > 50


# ---------- звук и оценки ----------
def _sounds(rng, link: float, per_sound: bool = False) -> dict:
    d = take("sound_rating", rng, base=15.0)
    ans = {}
    for s in d["segs"]:
        v = {"sr_low": 0.8, "sr_high": -0.8, "sr_tune": 0.8, "sr_rough": -0.8}[s["cls"]] if per_sound else 0.0
        z = float(np.clip(np.round(v + rng.normal(0, 0.8)), -1, 1))
        ans[s["trial"]] = {1: "yes", 0: "unsure", -1: "no"}[int(z)]
        d["x"][s["a"]:s["b"]] += link * (z + 1) * rhythm(s["b"] - s["a"], (8, 13), rng) if link else 0
    return {**d, "answers": ans}


def test_sound_ratings():
    r = N._sound_rating(_sounds(np.random.default_rng(11), 12.0))
    shape_ok(r)
    assert r["verdict"][0] == "clear" and r["metrics"]["sr_rho"] > 0.4 and r["metrics"]["sr_answers"] == 40 and sum(t["n"] for t in r["ratings"]) == 40
    d = _sounds(np.random.default_rng(12), 0.0, True)
    for s in d["segs"]:
        if s["cls"] in ("sr_low", "sr_tune"):  # альфу меняет сам звук, а не оценка
            d["x"][s["a"]:s["b"]] += 30 * rhythm(s["b"] - s["a"], (8, 13), np.random.default_rng(s["a"]))
    assert N._sound_rating(d)["verdict"][0] == "weak"
    d["answers"] = {t: "yes" for t in range(40)}
    assert N._sound_rating(d)["verdict"][0] == "described" and N._sound_rating({**d, "answers": {1: "yes"}})["verdict"][0] == "insufficient"


def test_answer_belongs_to_the_sound_before_it():
    x = np.random.default_rng(13).normal(0, 5, (int(40 * A.config.DEFAULT_FS), 1))
    fs = A.config.DEFAULT_FS
    segs = [("sr_low", int((2 + 10 * i) * fs), int((6 + 10 * i) * fs)) for i in range(3)]
    sid = synth({"id": "sound_rating", "paradigm": "cued"}, x, segs)
    rec = storage.open_session(sid)
    assert A._load(sid)["answers"] == {}
    real = type(rec).events
    try:
        type(rec).events = lambda self, kinds=None: [{"kind": "user_confirm", "phase": "rest", "trial": 2, "payload": {"value": "no"}}] if kinds == ["user_confirm"] else real(self, kinds)
        assert A._load(sid)["answers"] == {1: "no"}  # отдых номер 2 идёт сразу после задания номер 1
    finally:
        type(rec).events = real


# ---------- ложные находки и нехватка данных ----------
NULL = {  # методика, длина этапа, повторы, сколько раз; вывод — любой, кроме «не найдено»
    "alpha_react": (N._alpha_react, 10.5, 9), "load_react": (N._workload, 12, 9), "calm_focus": (N._calm_focus, 12, 9), "breath_pace": (N._breath, 23, 8), "recall_mood": (N._recall_mood, 12.5, 9),
    "mu_mirror": (N._mu_mirror, 7.5, 10), "move_beta": (N._move_beta, 4, 17), "quiet_rest": (N._quiet, 450, 1)}


@pytest.mark.parametrize("pid", list(NULL))
def test_null_data_gives_nominal_false_positives(pid):
    fn, cue, reps = NULL[pid]
    n, hit, none = 40, 0, 0
    for k in range(n):
        d = take(pid, np.random.default_rng(100 + k), cue=cue, reps=reps, names=BY[pid].positions[:1] + BY[pid].positions[-1:])
        q = N.PARAMS[BY[pid].method]
        r = fn(d)
        if r["verdict"][0] == "insufficient":  # помехи съели пары: вывода нет, в счёт не идёт
            none += 1
            continue
        hit += any(s["p"] is not None and s["p"] < q["alpha"] for s in r["stats"][:len(q["primary"])])
    assert none <= n // 5 and hit <= 6, (none, hit)  # при истинной доле 0,05 больше шести из сорока бывает примерно раз из семидесяти


def test_null_ratings():
    hit = sum(N._sound_rating(_sounds(np.random.default_rng(300 + k), 0.0, True))["verdict"][0] == "clear" for k in range(40))
    assert hit <= 6


@pytest.mark.parametrize("pid", [p for p in BY if p != "quiet_rest"])
def test_too_little_data_gives_no_conclusion(pid):
    p = BY[pid]
    r = N.FN[p.method](take(pid, np.random.default_rng(14), {c.id: {s: {(8, 13): 1.0 + 5 * (i > 0)} for s in p.positions} for i, c in enumerate(p.classes)}, reps=2))
    assert r["verdict"][0] == "insufficient"
