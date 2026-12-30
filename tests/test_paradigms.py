"""Пары состояний лампы, подбор состояния, продолжение прерванного обучения и новые опыты с мышцами, сердцем и личным пиком.

Сигналы синтетические: проверяется расчёт и правила допуска, а не работа на человеке."""
import json

import numpy as np
import pytest
from scipy import signal

from eeg_studio import analysis as A
from eeg_studio import mi_lab, storage
from eeg_studio import mi_switch as M
from eeg_studio.experiments import engine, guides, library, library_bio
from tests.test_mi_lamp import winks
from tests.test_personal_lab import synth

FS = 500.0
BY = {p.id: p for p in library_bio.CATALOG}


def brain(seed, plan, names, effect, s=5.5):
    """Фон, мю и бета, тета на Fz; effect[класс] = {(канал, ритм): множитель амплитуды}. Возвращает сигнал и разметку заданий подряд."""
    r = np.random.default_rng(seed)
    n = int((len(plan) * s + 4) * FS)
    segs = [(c, int((2 + i * s) * FS), int((2 + (i + 1) * s) * FS)) for i, c in enumerate(plan)]

    def band(lo, hi):
        v = signal.sosfilt(signal.butter(2, [lo, hi], "bandpass", fs=FS, output="sos"), r.normal(size=n))
        return v / v.std()
    x = []
    for ch in names:
        gain = {k: np.ones(n) for k in ("theta", "mu", "beta")}
        for c, a, b in segs:
            for (e, k), g in effect.get(c, {}).items():
                if e == ch:
                    gain[k][a + 250:b] = g
        x.append(2000 + 4 * band(1, 3.5) + 4 * band(4, 8) * gain["theta"] + 8 * band(8.5, 12.5) * gain["mu"] + 4 * band(15, 25) * gain["beta"] + 3 * r.normal(size=n))
        if ch.startswith("Fp"):
            x[-1] = x[-1] + winks(n, seed, 20.0)
    return np.stack(x, 1), segs


EFFECT = {
    "mi_lamp_lr": {"mi_right": {("C3", "mu"): .5, ("C3", "beta"): .7}, "mi_left": {("C4", "mu"): .5, ("C4", "beta"): .7}},
    "mi_lamp_feet": {"mi_feet": {("Cz", "mu"): .5, ("Cz", "beta"): .6}},
    "calc_lamp": {"calc": {("Fz", "theta"): 1.7, ("Pz", "mu"): .5}},
}


def stage(pid, seed, name, effect=None, n=20, **mi):
    p = BY[pid]
    m = guides.montages_for(p)[0]
    x, segs = brain(seed, [c for _ in range(n) for c in (p.pair.off, p.pair.on)], m.names, EFFECT[pid] if effect is None else effect)
    from dataclasses import asdict
    e = {"stage": name, "params": {**M.STAGES[name], "trials_per_class": mi.pop("of", n)}, "pair": asdict(p.pair), **mi}
    return synth({"id": pid, "title": p.title, "paradigm": "cued", "setup": m.stamp(), "mi": json.loads(json.dumps(e))}, x, segs)


@pytest.mark.parametrize("pid", list(EFFECT))
def test_new_pair_goes_from_training_to_an_honest_check(pid):
    p = BY[pid]
    m = guides.montages_for(p)[0].id
    assert mi_lab.state(m, "simulator", pid)["next"] == "train"
    stage(pid, 1, "train")
    s = mi_lab.state(m, "simulator", pid)
    assert s["next"] == "test" and [x["id"] for x in s["path"]][0] == "test"
    assert mi_lab.state(guides.montages_for(BY["mi_lamp"])[0].id, "simulator")["next"] == "train"  # у прежней лампы от этого ничего не появилось
    e = mi_lab.start(m, "simulator", pid)
    sid = stage(pid, 2, **{**{k: v for k, v in e.items() if k in ("model", "attempt", "alpha", "rule")}, "name": "test"})
    r = A.analyse(sid)
    assert r["method"] == "mi_pair" and r["mi"]["passed"], r["verdict"]
    assert {x["cls"] for x in r["scores"]} == {p.pair.on, p.pair.off} and r["pair"]["kind"] == p.pair.kind
    if p.pair.kind == "cognitive":
        assert "представление движения" in " ".join(r["notes"]) and "двигательной" in " ".join(r["notes"])
    ok = mi_lab.allowed(m, "simulator")
    assert ok["protocol"] == pid and "why" in mi_lab.allowed(m, "device")  # синтетика не открывает управление с платы
    chance = A.analyse(stage(pid, 3, **{**{k: v for k, v in e.items() if k in ("model", "attempt", "alpha", "rule")}, "name": "test", "effect": {}}))
    assert not chance["mi"]["passed"]


def test_opposite_pattern_is_not_accepted():
    """Модель различает, но ритм меняется не так, как ожидает пара: лампа закрыта."""
    wrong = {"calc": {("Fz", "theta"): .5, ("Pz", "mu"): 1.8}}
    stage("calc_lamp", 1, "train", wrong)
    e = mi_lab.start("eeg3_fz_pz_fpz", "simulator", "calc_lamp")
    r = A.analyse(stage("calc_lamp", 2, "test", wrong, model=e["model"], attempt=1, alpha=e["alpha"]))
    assert not r["mi"]["passed"] and r["mi"]["reason"] == "pattern"


def test_recordings_of_different_pairs_never_mix():
    x, segs = brain(1, ["mi_rest", "mi_right"] * 10, ["C3", "C4"], {})
    d = {"x": x, "fs": FS, "breaks": [], "names": ["C3", "C4"], "segs": [{"phase": "cue", "trial": i, "cls": c, "a": a, "b": b} for i, (c, a, b) in enumerate(segs)], "meta": {"id": "a"}}
    with pytest.raises(ValueError):
        M.fit([d, M.canon({**d, "segs": [{**s, "cls": {"mi_rest": "mi_left"}.get(s["cls"], s["cls"])} for s in d["segs"]]}, library_bio.LR)])


def test_interrupted_training_continues_and_interrupted_check_does_not():
    pid, m = "mi_lamp_feet", "eeg2_cz_fpz"
    a = stage(pid, 1, "train", n=8, of=20)
    s = mi_lab.state(m, "simulator", pid)
    assert s["next"] == "train" and (k := min(s["resume"]["have"].values())) in (6, 7) and s["resume"]["trials_per_class"] == (n := 20 - k)  # первое задание каждого вида уходит на настройку уровня, ещё одно может забрать моргание
    assert s["path"][0]["tasks"] == 2 * n and "continues" not in mi_lab.start(m, "simulator", pid, True)  # можно и заново
    e = mi_lab.start(m, "simulator", pid)
    assert e["continues"] == [a] and e["params"]["trials_per_class"] == n
    b = stage(pid, 2, "train", n=n, continues=e["continues"])
    s = mi_lab.state(m, "simulator", pid)
    assert s["next"] == "test" and s["train_sessions"] == [a, b] and s["n_train"] == 1
    e = mi_lab.start(m, "simulator", pid)
    k = dict(model=e["model"], attempt=1, alpha=e["alpha"], rule=e["rule"])
    stage(pid, 3, "test", n=M.USED_AFTER // 2 - 1, of=20, **k)  # показано меньше границы: попытка цела
    s = mi_lab.state(m, "simulator", pid)
    assert s["next"] == "test" and s["attempt"] == 1 and s["resume"] is None
    r = A.analyse(stage(pid, 4, "test", n=M.USED_AFTER // 2, of=20, **k))
    s = mi_lab.state(m, "simulator", pid)
    assert r["mi"]["used"] and not r["mi"]["passed"] and s["attempt"] == 2 and s["alpha"] == M.alpha_for(2) and "Продолжить её нельзя" in s["why"]
    assert mi_lab.start(m, "simulator", pid)["params"]["trials_per_class"] == 20  # новая проверка — целиком


def test_failed_checks_of_other_pairs_make_the_next_check_stricter():
    stage("mi_lamp_feet", 1, "train")
    e = mi_lab.start("eeg2_cz_fpz", "simulator", "mi_lamp_feet")
    # шум иногда проходит случайно, порог это и допускает: на 120 записях шума прошли 2 (1,7 %) при номинале 2,5 %; здесь нужна именно неудачная проверка
    r = A.analyse(stage("mi_lamp_feet", 1000, "test", {}, model=e["model"], attempt=1, alpha=e["alpha"], rule=e["rule"]))
    assert not r["mi"]["passed"]
    stage("calc_lamp", 1, "train")
    assert mi_lab.state("eeg3_fz_pz_fpz", "simulator", "calc_lamp")["attempt"] == 2


# ---------- подбор ----------
def screen(seed, effect):
    p = BY["mi_screen"]
    order = [s.class_id for s in engine.Runner(p, lambda e: None, seed=seed).segments if s.phase == "cue"]
    m = guides.montages_for(p)[0]
    x, segs = brain(seed, order, m.names, effect)
    return order, A.analyse(synth({"id": p.id, "paradigm": "cued", "setup": m.stamp()}, x, segs))


def test_screening_recommends_but_never_opens_the_lamp():
    order, r = screen(1, {"calc": {("Fz", "theta"): 1.8, ("Pz", "mu"): .4}})
    k = len(set(order))
    blocks = [tuple(order[i:i + k]) for i in range(0, len(order), k)]
    assert k == 5 and len(blocks) == 12 and all(len(set(b)) == 5 for b in blocks) and len(set(blocks)) > 6  # порядок случайный, повторения распределены поровну
    assert r["verdict"]["level"] == "clear" and r["recommend"] == "calc_lamp" and "mi" not in r
    assert [q["pair"] for q in r["pairs"] if q.get("ok")] == ["calc"] and all(q["p_holm"] >= q["p"] for q in r["pairs"])
    from eeg_studio import advice
    assert advice.next_step(r)["protocol"] == "calc_lamp"
    assert "why" in mi_lab.allowed("eeg5_c3_cz_c4_fz_pz", "simulator")


def test_screening_of_noise_finds_nothing():
    assert sum(screen(s, {})[1]["verdict"]["level"] == "clear" for s in range(10, 16)) <= 1


def test_holm_is_never_softer_than_raw_p():
    assert A.holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])


# ---------- мышцы, сердце, личный пик ----------
def emg(levels, sec, hi=None):
    r, x, segs, t = np.random.default_rng(0), [], [], 0
    for c, v in levels:
        n = int(sec * FS)
        x.append(v * r.normal(size=n) + 3 * r.normal(size=n))
        segs.append((c, t, t + n))
        t += n
    return np.concatenate(x)[:, None], segs


def test_effort_is_a_share_of_own_maximum():
    x, s = emg([("effort_max", 100), ("effort_half", 50), ("relax", 0)] * 4, 6)
    r = A.analyse(synth({"id": "emg_effort", "paradigm": "cued"}, x, s))
    assert abs(r["metrics"]["effort_half"] - 50) < 5 and r["metrics"]["effort_cv"] < 10 and r["verdict"]["level"] == "clear"


def test_fatigue_needs_a_held_effort():
    def rec_(fade):
        r, n = np.random.default_rng(1), int(60 * FS)
        w = np.linspace(0, 1, n)
        lo, hi = (signal.sosfilt(signal.butter(3, b, "bandpass", fs=FS, output="sos"), r.normal(size=n)) for b in ([25, 60], [90, 180]))
        y = 60 * (lo * w + hi * (1 - w)) * (1 - fade * w)
        q = r.normal(size=int(10 * FS))
        x = np.concatenate([q, y, q, y])[:, None]
        k = len(q)
        return A.analyse(synth({"id": "emg_fatigue", "paradigm": "cued"}, x, [("hold", k, k + n), ("hold", 2 * k + n, 2 * k + 2 * n)]))
    a, b = rec_(0), rec_(.9)
    assert a["metrics"]["mdf_slope"] < -10 and "снижалась" in a["verdict"]["title"]
    assert b["verdict"]["level"] == "insufficient" and "утомлении" in b["verdict"]["text"]


def heart(sec, drop=0.0, seed=0):
    r = np.random.default_rng(seed)
    t, at = .5, []
    while t < sec - 1:
        at.append(t)
        t += .9 + .04 * np.sin(2 * np.pi * .1 * t) + r.normal(0, .015)
    at = np.array(at)
    n, x = int(sec * FS), None
    x = 4 * r.normal(size=n)
    for q in at[r.random(len(at)) >= drop]:
        k = np.arange(int((q - .06) * FS), int((q + .06) * FS))
        x[k] += 400 * np.exp(-((k / FS - q) / .012) ** 2)
    rr = np.diff(at) * 1000
    return A.analyse(synth({"id": "ecg_hrv", "paradigm": "cued"}, x[:, None], [("ecg", 0, n)])), rr


def test_hrv_only_from_five_clean_minutes():
    r, rr = heart(360)
    assert abs(r["metrics"]["rmssd"] - np.sqrt(np.mean(np.diff(rr) ** 2))) < 2 and abs(r["metrics"]["sdnn"] - rr.std(ddof=1)) < 2
    short, _ = heart(200)
    dirty, _ = heart(360, drop=.06)
    for q in (short, dirty):
        assert q["metrics"]["hr_bpm"] > 50 and "rmssd" not in q["metrics"] and "не посчитаны" in q["verdict"]["text"]


def test_alpha_peak_must_repeat_in_both_halves():
    n = int(120 * FS)
    t, r = np.arange(n) / FS, np.random.default_rng(0)
    bg = signal.lfilter([1], [1, -.95], r.normal(0, 3, n))
    run = lambda x: A.analyse(synth({"id": "alpha_peak", "paradigm": "cued"}, x[:, None], [("eyes_closed", 0, n)]))
    f = 9.6 + .3 * np.sin(2 * np.pi * .05 * t)
    a = run(bg + 14 * np.sin(2 * np.pi * np.cumsum(f) / FS))
    assert abs(a["metrics"]["iaf_peak"] - 9.6) < .35 and a["verdict"]["level"] == "clear"
    assert run(bg)["metrics"].get("iaf_peak") is None


def test_stopped_recordings_get_a_plain_answer():
    """Остановлено сразу: понятная причина, а не ошибка программы."""
    for p in library_bio.ADDED:
        m = guides.montages_for(p)[0]
        sid = synth({"id": p.id, "paradigm": "cued", "setup": m.stamp()}, np.random.default_rng(0).normal(0, 9, (1500, len(m.names))), [(p.classes[0].id, 200, 1400)])
        try:
            assert A.analyse(sid)["verdict"]["level"] in ("insufficient", "weak", "absent"), p.id
        except A.AnalysisError as e:
            assert str(e)


def test_every_new_spoken_text_is_in_the_voice_list_and_easy_to_read_aloud():
    """Всё, что звучит в новых опытах и на полигоне, известно заранее: иначе фраза останется без записи."""
    import re
    from eeg_studio import playground, voice
    said = {(x["kind"], x["text"]): x["say"] for x in voice.phrases()}
    need = [k for p in library_bio.ADDED for k in [("instruction", p.instruction), *(("cue", c.cue) for c in p.classes)]]
    pg = [*(i for v in playground.SOURCES.values() for i in v["protocols"]), "blink", *(p.id for p in mi_lab.lamps())]
    for kind, text in [*need, *(("cue", c.cue) for i in pg for c in BY[i].classes)]:
        assert (kind, text) in said, text
        assert not re.search(r"[0-9A-Za-z«»×%/]", said[kind, text]), text
        assert len(text) <= (34 if kind == "cue" else 280), text


def test_failed_check_on_another_montage_counts_too():
    """Лампу открывает любая схема электродов, поэтому смена схемы не возвращает первую попытку."""
    ms = [("eeg2_c3_fpz", "mi_lamp"), ("eeg3_c3_c4_fpz", "mi_lamp"), ("eeg2_cz_fpz", "mi_lamp_feet")]
    stage("mi_lamp_feet", 1, "train")
    e = mi_lab.start("eeg2_cz_fpz", "simulator", "mi_lamp_feet")
    sid = stage("mi_lamp_feet", 1000, "test", {}, model=e["model"], attempt=1, alpha=e["alpha"], rule=e["rule"])
    assert not A.analyse(sid)["mi"]["passed"]
    assert [mi_lab.state(m, "simulator", p)["attempt"] for m, p in ms] == [2] * len(ms)
    storage.delete_session(sid)
    assert [mi_lab.state(m, "simulator", p)["attempt"] for m, p in ms] == [2] * len(ms)


def _hand(seed, effect, names):
    x, segs = brain(seed, ["mi_rest", "mi_right"] * 20, names, {"mi_right": effect})
    return {"x": x, "fs": FS, "breaks": [], "names": names, "segs": [{"phase": "cue", "trial": i, "cls": c, "a": a, "b": b} for i, (c, a, b) in enumerate(segs)], "meta": {"id": str(seed)}}


def test_alpha_over_the_whole_head_is_not_accepted_as_movement():
    """Глаза прикрываются или открываются: альфа меняется и над центром, и на лбу. Настоящее изменение только над C3 проверку проходит."""
    names, a = ["C3", "Fpz"], M.alpha_for(1)
    both, own = {("C3", "mu"): .7, ("Fpz", "mu"): .7}, {("C3", "mu"): .5, ("C3", "beta"): .7}
    m = M.fit([_hand(1, both, names)])
    for s in (2, 3, 4):
        r = M.evaluate(_hand(s, both, names), m, a, M.GUARD_P)
        assert not r["passed"] and r["reason"] == "eyes" and M.evaluate(_hand(s, both, names), m, a)["reason"] == "eyes"
    m = M.fit([_hand(1, own, names)])
    assert sum(M.evaluate(_hand(s, own, names), m, a, M.GUARD_P)["passed"] for s in range(2, 12)) >= 8
    assert M.evaluate(_hand(2, both, ["C3", "C4"]), M.fit([_hand(1, both, ["C3", "C4"])]), a, M.GUARD_P)["eyes"] is None  # без лобного электрода проверить нечем


def _lamp(pid, montage, seed, name, effect, day, **mi):
    from dataclasses import asdict
    p, m = BY[pid], guides.MONTAGES[montage]
    x, segs = brain(seed, [c for _ in range(20) for c in (p.pair.off, p.pair.on)], m.names, {p.pair.on: effect})
    e = {"stage": name, "params": {**M.STAGES[name], "trials_per_class": 20}, "pair": asdict(p.pair), **mi}
    sid = synth({"id": pid, "title": p.title, "paradigm": "cued", "setup": m.stamp(), "mi": json.loads(json.dumps(e))}, x, segs)
    f = storage.open_session(sid).dir / "meta.json"
    f.write_text(json.dumps({**json.loads(f.read_text("utf-8")), "started": 1.7e9 + day * 86400}), "utf-8")
    return sid


def test_lamp_without_an_eye_electrode_never_starts():
    """Без лобного электрода закрытые глаза не отличить от мысли: этапы закрыты, а прежняя запись не открывает лампу и источник «Воображение»."""
    own = {("C3", "mu"): .5, ("C3", "beta"): .7}
    _lamp("mi_lamp", "eeg1_c3", 1, "train", own, 1)
    for m, pid in (("eeg1_c3", "mi_lamp"), ("eeg2_c3_c4", "mi_lamp_lr"), ("eeg1_cz", "mi_lamp_feet"), ("eeg2_fz_pz", "calc_lamp"), (None, "mi_lamp"), ("чужая", "mi_lamp")):
        assert mi_lab.state(m, "simulator", pid)["closed"]
        with pytest.raises(ValueError, match="на лбу"):
            mi_lab.start(m, "simulator", pid)
    m = mi_lab.model([r["id"] for r in storage.list_sessions()])
    sid = _lamp("mi_lamp", "eeg1_c3", 2, "test", own, 2, model=m, attempt=1, alpha=M.alpha_for(1), rule={"used_after": 10, "eyes": M.GUARD_P})
    r = A.analyse(sid)
    assert not r["mi"]["passed"] and r["mi"]["reason"] == "unseen" and "не подтверждено" in r["verdict"]["text"] and r["verdict"]["level"] == "weak"
    assert "why" in mi_lab.allowed("eeg1_c3", "simulator")


@pytest.mark.parametrize("kind", ["нули", "постоянный уровень", "шум входа", "сеть 50 Гц"])
def test_silent_forehead_electrode_does_not_count_as_eye_control(kind):
    """Лобный электрод отвалился: закрытых глаз он не покажет. Проверка недействительна, точность не называется, попытка цела."""
    own = {("C3", "mu"): .5, ("C3", "beta"): .7}
    d = _hand(2, own, ["C3", "Fpz"])
    n = len(d["x"])
    m = M.fit([_hand(1, own, ["C3", "Fpz"])])
    assert M.evaluate(d, m, M.alpha_for(1), M.GUARD_P)["eeg"]["p"] < .01
    d["x"][:, 1] = {"нули": 0 * np.arange(n), "постоянный уровень": np.full(n, 1290.), "шум входа": 1290 + np.random.default_rng(0).normal(0, 4, n), "сеть 50 Гц": 1290 + 300 * np.sin(2 * np.pi * 50 * np.arange(n) / FS)}[kind]
    r = M.evaluate(d, m, M.alpha_for(1), M.GUARD_P)
    assert r["reason"] == "blind" and not r["passed"] and "eeg" not in r and "scores" not in r


def test_blinks_only_in_one_task_mean_closed_eyes():
    own = {("C3", "mu"): .5, ("C3", "beta"): .7}
    names = ["C3", "Fpz"]
    d, m = _hand(2, own, names), M.fit([_hand(1, own, names)])
    d["x"][:, 1] -= winks(len(d["x"]), 2, 20.0)
    for s in d["segs"]:  # в «воображении» морганий нет вовсе, фон лба обычный
        if s["cls"] != "mi_right":
            d["x"][s["a"] + 200:s["a"] + 350, 1] += 150 * np.hanning(150)
    r = M.evaluate(d, m, M.alpha_for(1), M.GUARD_P)
    assert r["blink_p"] < M.BLINK_P and not r["passed"]


def test_equal_change_on_both_sides_is_not_a_left_right_command():
    """Обе стороны меняются одинаково: рисунок «правая против левой» не признаётся, даже если знак разницы случайно подошёл."""
    p, names = BY["mi_lamp_lr"].pair, ["C3", "C4", "Fpz"]
    both = {(c, b): .6 for c in ("C3", "C4") for b in ("mu", "beta")}
    got = 0
    for s in range(20):
        x, segs = brain(s, ["mi_left", "mi_right"] * 20, names, {"mi_right": both})
        d = M.canon({"x": x, "fs": FS, "breaks": [], "names": names, "segs": [{"phase": "cue", "trial": i, "cls": c, "a": a, "b": b} for i, (c, a, b) in enumerate(segs)], "meta": {"id": str(s)}}, p)
        got += M.pattern_p([t for t in M.trials(d)["trials"] if t["v"]], names, p) <= M.ALPHA
    assert got <= 4  # номинал 5 %, прежнее правило по знаку признавало три четверти


def test_deleting_a_check_before_its_report_keeps_the_attempt():
    stage("mi_lamp_feet", 1, "train")
    m = guides.montages_for(BY["mi_lamp_feet"])[0].id
    e = mi_lab.start(m, "simulator", "mi_lamp_feet")
    sid = stage("mi_lamp_feet", 1000, "test", {}, model=e["model"], attempt=1, alpha=e["alpha"], rule=e["rule"])
    from fastapi.testclient import TestClient

    from eeg_studio.app import create_app
    app = create_app(port=8765, kill_switch=False, token="T")  # отчёта ещё нет: запись удаляют сразу после остановки
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        assert c.delete(f"/api/sessions/{sid}", headers={"X-EEG-Token": "T"}).status_code == 200
    assert mi_lab.state(m, "simulator", "mi_lamp_feet")["attempt"] == 2


def test_counting_lamp_checks_the_forehead_too():
    names, a, pair = ["Fz", "Pz", "Fpz"], M.alpha_for(1), BY["calc_lamp"].pair

    def d(seed, eff):
        x, segs = brain(seed, ["mi_rest", "calc"] * 20, names, {"calc": eff})
        return {"x": x, "fs": FS, "breaks": [], "names": names, "segs": [{"phase": "cue", "trial": i, "cls": c, "a": s, "b": b} for i, (c, s, b) in enumerate(segs)], "pair": pair, "meta": {"id": str(seed)}}
    eyes = {("Pz", "mu"): .5, ("Fpz", "mu"): .5}
    assert M.evaluate(M.canon(d(2, eyes), pair), M.fit([M.canon(d(1, eyes), pair)]), a, M.GUARD_P)["reason"] == "eyes"
