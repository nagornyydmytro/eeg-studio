"""«Лампа воображения»: разделение обучения и проверки, помехи, отказ при случайном результате, порядок этапов."""
import json

import numpy as np
import pytest

from eeg_studio import analysis as A
from eeg_studio import config, mi_lab, storage
from eeg_studio import mi_switch as M
from eeg_studio.experiments import guides, library
from test_personal_lab import _client, _hdr

FS = 500.0


def winks(n, seed, every=9.0):
    """Обычные моргания в случайные моменты, от заданий не зависят. Свой генератор: остальной сигнал записи от них не меняется."""
    r, y, t = np.random.default_rng([seed, 77]), np.zeros(n), 3.0
    while t < n / FS - 1:
        a = int(t * FS)
        y[a:a + 150] += 150 * np.hanning(150)
        t += r.uniform(.6, 1.4) * every
    return y


def rec(seed, erd=0.6, muscle=0.0, names=("C3", "Fpz"), per_class=20):
    """Шум 1/f, мю и бета; при воображении ритмы слабеют на долю erd, muscle — напряжение мышц в тех же заданиях."""
    from scipy import signal
    r = np.random.default_rng(seed)
    segs, t = [], 40.0
    for i in range(per_class):
        for c in r.permutation([M.MOVE, M.REST]):
            t += 2 + r.uniform(-.5, .5)
            segs.append({"phase": "cue", "trial": len(segs), "cls": str(c), "a": int(t * FS), "b": int((t + 6.5) * FS)})
            t += 6.5
    n = int((t + 2) * FS)
    mv = np.zeros(n)
    for s in segs:
        if s["cls"] == M.MOVE:
            mv[s["a"] + 250:s["b"]] = 1

    def band(lo, hi):
        v = signal.sosfilt(signal.butter(2, [lo, hi], "bandpass", fs=FS, output="sos"), r.normal(size=n))
        return v / v.std()
    x = np.stack([2000 + 5 * band(1, 6) + (8 * band(9, 12.5) + 4 * band(16, 24)) * (np.sqrt(1 - erd * mv) if k.startswith("C") else 1) + 3 * r.normal(size=n) + muscle * mv * r.normal(size=n)
                  for k in names], axis=1)
    for c, k in enumerate(names):
        if k.startswith("Fp"):
            x[:, c] += winks(n, seed)
    return {"x": x, "fs": FS, "breaks": [], "names": list(names), "segs": segs, "meta": {"id": f"s{seed}"}}


def save(d, stage, **mi):
    """Та же запись на диске, как её сохраняет студия."""
    kind = mi.pop("kind", "simulator")
    m = {**guides.MI_C3F.stamp()}
    exp = {"id": "mi_lamp", "title": "Лампа", "paradigm": "cued", "setup": m, "mi": {"stage": stage, "params": M.STAGES[stage], **mi}}
    r = storage.Recorder({"title": "Лампа", "source_kind": kind, "fs": FS, "n_channels": len(d["names"]), "simulated": kind == "simulator", "positions": list(d["names"]), "experiment": exp})
    r.add(d["x"].astype(np.float32))
    for s in d["segs"]:
        for kind, at in (("segment_start", s["a"]), ("segment_end", s["b"])):
            r.add_event({"kind": kind, "phase": "cue", "trial": s["trial"], "class_id": s["cls"], "label": "", "sample": at})
    r.close()
    return r.id


def test_model_uses_only_motor_rhythms():
    d = rec(1, names=("C3", "Fpz"))
    m = M.fit([d])
    assert len(m["coef"]) == len(M.BANDS) and max(hi for _, hi in M.BANDS.values()) <= 30 and min(lo for lo, _ in M.BANDS.values()) >= 8
    w = M.window(d["x"][5000:6000], FS)
    d2 = d["x"][5000:6000].copy()
    d2[:, 1] += 500 * np.sin(np.arange(1000) / 9)  # что угодно на лбу не меняет решения
    v, v2 = (M._vec(M.window(q, FS), [0])[:4] for q in (d["x"][5000:6000], d2))
    assert np.allclose(v, v2) and np.isfinite(w["eeg"]).all()


def test_real_effect_passes_and_chance_does_not():
    m = M.fit([rec(1)])
    e = M.evaluate(rec(2), m, M.alpha_for(1), M.GUARD_P)
    assert e["passed"] and e["eeg"]["correct"] >= 28 and any(x["change"] < -20 for x in e["erd"])
    got = [M.evaluate(rec(100 + s, 0), M.fit([rec(200 + s, 0)]), M.alpha_for(1), M.GUARD_P) for s in range(6)]
    assert sum(g["passed"] for g in got) <= 1


def test_muscle_tension_is_not_accepted_as_imagery():
    """Напряжение руки или лица во время воображения: лампа не открывается, даже если ритм тоже меняется."""
    for erd in (0.0, 0.6):
        e = M.evaluate(rec(4, erd, muscle=2.0), M.fit([rec(3, erd, muscle=2.0)]), M.alpha_for(1), M.GUARD_P)
        assert not e["passed"], e["reason"]
    assert e["reason"] == "artifact"


def test_evaluation_does_not_learn_from_the_test_record():
    m = M.fit([rec(1)])
    before = json.dumps(m, sort_keys=True)
    d = rec(2)
    a = M.evaluate(d, m, 0.025, M.GUARD_P)
    for s in d["segs"]:  # метки проверки влияют только на подсчёт ошибок, не на решения модели
        s["cls"] = {M.MOVE: M.REST, M.REST: M.MOVE}[s["cls"]]
    b = M.evaluate(d, m, 0.025, M.GUARD_P)
    assert [s["score"] for s in a["scores"]] == [s["score"] for s in b["scores"]] and not b["passed"]
    assert json.dumps(m, sort_keys=True) == before
    cut = d["segs"][20]["a"]  # будущее записи не влияет на прошлые решения
    d3 = {**d, "x": np.vstack([d["x"][:cut], np.resize(rec(7)["x"], d["x"][cut:].shape)])}
    c = M.evaluate(d3, m, 0.025, M.GUARD_P)
    past = lambda r: [s["score"] for s in r["scores"] if s["trial"] < 20]
    assert past(c) == past(b)


def test_repeated_attempts_get_stricter_and_failed_test_goes_to_training():
    assert sum(M.alpha_for(k) for k in range(1, 1000)) < M.ALPHA
    r = lambda i, stage, **k: {"session": f"s{i}", "started": i, "mi": {"stage": stage, "complete": True, "usable": True, **k}}
    assert M.plan([])["next"] == "train"
    assert M.plan([r(1, "train")], 10)["next"] == "test"
    p = M.plan([r(1, "train"), r(2, "test", passed=False, reason="chance")], 10)
    assert p["next"] == "test" and p["attempt"] == 2 and p["alpha"] < M.alpha_for(1) and p["train_sessions"] == ["s1", "s2"]
    assert M.plan([r(1, "train"), r(2, "test", passed=False, reason="few")], 10)["attempt"] == 1
    ok = [r(1, "train"), r(2, "test", passed=True)]
    assert M.plan(ok, 10)["next"] == "control" and M.plan(ok, 10 + M.FRESH_S)["next"] == "test"
    assert M.plan([{"session": "x", "started": 1, "mi": {"stage": "train", "complete": False, "usable": True}}])["next"] == "train"


def test_lamp_needs_sustained_intent_and_ignores_artifacts():
    d = rec(1)
    m, t = M.fit([d]), rec(2)
    lv = M.Live(m)
    n, st = int(M.WIN_S * FS), int(M.STEP_S * FS)
    lamp, was = [], False
    for i in range(0, len(t["x"]) - n, st):
        s = lv.step(t["x"][i:i + n], i / FS)
        if s["lamp"] != was:
            was = s["lamp"]
            lamp.append((i + n, was))
    r = M.control_result(t["segs"], lamp, FS)
    assert r["stat"]["hit"] >= 0.7 and r["stat"]["false"] <= 0.4 and r["stat"]["p"] < 0.01
    lv.lamp = True
    for k in range(4):
        s = lv.step(t["x"][:n] + 600 * np.pad(np.hanning(150), (400, n - 550))[:, None], 1000 + k)
        assert s["state"] == "artifact"
    assert not s["lamp"] and not lv.interrupt()["lamp"]


def test_reports_and_stage_order_on_saved_records():
    c, _ = _client()
    with c:
        q = lambda: c.get("/api/mi/state?montage=eeg2_c3_fpz", headers=_hdr()).json()
        assert q()["next"] == "train"
        a = save(rec(1), "train")
        r = A.analyse(a)
        assert r["method"] == "mi" and r["mi"]["usable"] and r["metrics"]["mi_cv"] > 70 and r["metrics"]["mi_correct"] is None
        s = q()
        assert s["next"] == "test" and s["cv"] > 0.7
        assert c.get("/api/mi/state?montage=eeg3_c3_c4_fpz", headers=_hdr()).json()["next"] == "train"  # другая схема — другие записи
        st = mi_lab.start("eeg2_c3_fpz", "simulator")
        assert st["stage"] == "test" and st["model"]["sessions"] == [a]
        b = save(rec(2), "test", **{k: st[k] for k in ("model", "attempt", "alpha", "rule")})
        r = A.analyse(b)
        assert r["verdict"]["level"] == "clear" and r["mi"]["passed"] and r["metrics"]["erd_mu"] < 0
        assert q()["next"] == "control" and mi_lab.start("eeg2_c3_fpz", "simulator")["model"]["digest"] == st["model"]["digest"]
        assert c.post(f"/api/results/{b}/verify", json={}, headers=_hdr()).json()["same"]
        assert mi_lab.state("eeg2_c3_fpz", "device")["next"] == "train"  # синтетика не открывает лампу для платы


def test_failed_check_keeps_the_lamp_closed():
    c, _ = _client()
    with c:
        a = save(rec(1), "train")
        st = mi_lab.start("eeg2_c3_fpz", "simulator")
        r = A.analyse(save(rec(5, 0), "test", **{k: st[k] for k in ("model", "attempt", "alpha", "rule")}))
        assert r["verdict"]["level"] == "absent" and "не включается" in r["verdict"]["text"]
        s = mi_lab.state("eeg2_c3_fpz", "simulator")
        assert s["next"] != "control" and s["attempt"] == 2 and a in s["train_sessions"]


def test_start_requires_wiring_and_ignores_client_parameters():
    import time
    c, _ = _client()
    with c:
        hub = c.app.state.hub
        t = time.time()
        while not hub.live and time.time() - t < 10:
            time.sleep(0.05)
        body = {"id": "mi_lamp", "overrides": {"trials_per_class": 1, "cue_s": 1}, "record": True}
        assert c.post("/api/experiments/start", headers=_hdr(), json=body).status_code == 428
        assert c.post("/api/prep/confirm", headers=_hdr(), json={"protocol": "mi_lamp", "montage": "eeg2_c3_fpz", "safety": {}}).status_code == 200
        r = c.post("/api/experiments/start", headers=_hdr(), json=body).json()
        assert r["mi_stage"] == "train" and r["n_trials"] == 40 and r["mi_stage"] != "control"
        assert hub.mi is None  # на обучении лампы нет
        c.post("/api/experiments/stop", headers=_hdr(), json={})


def test_card_is_minimal_and_honest():
    p = library.BY_ID["mi_lamp"]
    g = guides.guide(p)
    m = g["montages"][0]
    assert m["n_electrodes"] == 4 and {e["pin"]: e["site"] for e in m["electrodes"]} == {"A0P": "C3", "A1P": "Fpz", "CN": "earL", "REF": "earR"}
    assert m["switches"] == {"1": "CN", "2": "CN"} and "Ten20" in m["electrodes"][0]["kind"] and "гелевый" in m["electrodes"][1]["kind"]
    assert all(any(n.startswith("Fp") for n in x.names) for q in library.BY_ID.values() if getattr(q, "staged", False) for x in guides.montages_for(q))  # без контроля глаз лампы нет
    assert any("не измеряет движение руки" in x for x in g["limits"]) and p.classes[0].task == "control"
    assert config.POSITIONS_10_20["C3"]


# ---------- записи с платы: пустой вход, голос, настоящее движение ----------
def _noise(seed=0, n=190000):
    """Собственный шум платы: около четырёх отсчётов, без медленных волн."""
    return 1290 + np.random.default_rng(seed).normal(0, 4, (n, 1))


def test_empty_input_is_reported_and_never_trains_a_model():
    c, _ = _client()
    with c:
        d = rec(1)
        a = save({**d, "x": np.repeat(_noise(n=len(d["x"])), 2, axis=1)}, "train", kind="device")
        r = A.analyse(a)
        assert r["verdict"]["title"] == A.EMPTY_TITLE and not r["mi"]["usable"] and "Дело не в участнике" in r["verdict"]["text"]
        s = mi_lab.state("eeg2_c3_fpz", "device")
        assert s["next"] == "train" and s["n_train"] == 0 and s["train_sessions"] == []
        assert A.analyse(a, save=False, force=True, version=1)["mi"]["usable"]  # прежняя методика воспроизводится
        assert A.analyse(save(d, "train", kind="device"))["mi"]["usable"]
        assert c.post("/api/train", json={"sessions": [a]}, headers=_hdr()).status_code == 409  # общая вкладка обучения такие записи не берёт


def test_signal_check_blocks_empty_input_until_the_body_answers():
    from eeg_studio import prep
    kw = dict(live=True, lost=0, battery=80, simulated=False)
    x = np.repeat(_noise(n=3000), 6, axis=1)
    r = prep.signal_check(x, FS, 4095, guides.MI_C3, **kw)
    assert not r["ready"] and "стисните зубы" in r["channels"][0]["text"]
    jaw = x.copy()
    jaw[1500:2300] += np.random.default_rng(1).normal(0, 60, (800, 1))
    assert prep.signal_check(jaw, FS, 4095, guides.MI_C3, **kw)["ready"]
    assert not prep.signal_check(x, FS, 4095, guides.MI_C3, **kw)["ready"]  # электрод сняли после удачной проверки: прежний ответ не засчитывается
    tap = x.copy()
    tap[1500:1510] += 800  # щелчок провода контакт не доказывает
    assert not prep.signal_check(tap, FS, 4095, guides.MI_C3, **kw)["ready"]
    assert prep.signal_check(rec(1, names=("C3",))["x"].repeat(6, axis=1)[:3000], FS, 4095, guides.MI_C3, **kw)["ready"]


def test_every_change_of_state_is_spoken_and_action_time_is_equal():
    import random

    from eeg_studio import voice
    from eeg_studio.experiments.engine import build_timeline
    for pid, act in (("mi_lamp", "Представляйте сжатие правой кисти"), ("hand_real", "Сжимайте правую кисть")):
        p = library.BY_ID[pid]
        lead = {p.classes[0].id: 1.2, p.classes[1].id: 2.4}
        s = build_timeline(p, random.Random(1), {"lead": lead, "rest_jitter": 0})
        cue = [x for x in s if x.phase == "cue"]
        assert [x.phase for x in s] == ["prep"] + ["cue"] * 40 + ["done"]  # немого отдыха между командами нет
        assert [x.cue for x in cue[:4]] == ["Расслабьтесь", act] * 2
        assert {round(x.dur - lead[x.class_id], 6) for x in cue} == {p.cue_s}
        assert set(voice.stamp(p)["cue_ends"]) == set(lead) and voice.extended(p, voice.stamp(p)) == {}


def test_action_starts_when_the_command_really_ends():
    exp = {"voice": {"cue_ends": {"mi_rest": 1.2, "mi_right": 2.4}}}
    segs = [{"phase": "cue", "trial": i, "cls": c, "a": 1000 * i, "b": 1000 * i + 900, "id": f"e{i}"} for i, c in enumerate([M.REST, M.MOVE, M.REST])]
    ack = lambda i, at, late: {"kind": "voice_ack", "ref_event_id": f"e{i}", "sample": at, "payload": {"status": "played", "planned_ms": 220, "late_ms": late, "dur_ms": 1000}}
    s = A._onsets(segs, [ack(0, 640, 40), ack(1, 1000 + 5000, 300)], exp, FS)
    assert s[0]["on"] == 640 and s[0]["heard"]
    assert s[1]["on"] == 1000 + 760 + 250  # отметка сильно опоздала: не позже полсекунды от расчётного конца
    assert s[2]["on"] == 2000 + 600 and not s[2]["heard"]
    d = rec(1)
    for q in d["segs"]:
        q["on"] = q["a"] + 1000
    p = M.trials(d)
    cu = M.course(d, p["limits"])
    late = [i for i, t in enumerate(cu["t"]) if t >= 1]
    assert cu["base"] == "rest" and max(cu["t"]) <= 4 and abs(np.mean([cu["curves"]["mu:rest"][i] for i in late])) < 15
    assert np.mean([cu["curves"]["mu:move"][i] for i in late]) < -30
    assert all(t["total"] == M.trials(d)["trials"][0]["total"] for t in M.trials(d)["trials"])


def test_one_late_command_does_not_spoil_the_rhythm_chart():
    d = rec(1)
    for q in d["segs"]:
        q["on"] = q["a"] + 1000
    lim, good = M.trials(d)["limits"], M.course(d, M.trials(d)["limits"])
    d["segs"][5]["on"] = d["segs"][5]["b"] - 200  # компьютер подвис: команда прозвучала под конец задания
    c = M.course(d, lim)
    assert c["t"] == good["t"] and set(c["curves"]) == set(good["curves"]) and np.isfinite(list(c["curves"].values())).all()
    for q in d["segs"]:
        q["on"] = q["b"] + 900
    assert M.course(d, lim)["curves"] == {}


def test_real_movement_report_and_separation_from_imagery():
    c, _ = _client()

    def hand(d, kind="device"):
        ren = {M.MOVE: "hand_right", M.REST: "hand_rest"}
        exp = {"id": "hand_real", "title": "Рука", "paradigm": "cued", "setup": guides.MI_C3.stamp()}
        r = storage.Recorder({"title": "Рука", "source_kind": kind, "fs": FS, "n_channels": 1, "simulated": False, "positions": ["C3"], "experiment": exp})
        r.add(d["x"].astype(np.float32))
        for s in d["segs"]:
            for k, at in (("segment_start", s["a"]), ("segment_end", s["b"])):
                r.add_event({"kind": k, "phase": "cue", "trial": s["trial"], "class_id": ren[s["cls"]], "label": "", "sample": at})
        r.close()
        return A.analyse(r.id)
    with c:
        ok = hand(rec(1, names=("C3",)))
        assert ok["verdict"]["level"] == "clear" and ok["metrics"]["hand_mu"] < -30 and ok["method"] == "hand"
        assert hand(rec(2, 0, names=("C3",)))["verdict"]["level"] == "absent"
        d = rec(3, names=("C3",))
        assert hand({**d, "x": _noise(n=len(d["x"]))})["verdict"]["title"] == A.EMPTY_TITLE
        assert hand(rec(4, 0, muscle=2.0, names=("C3",)))["verdict"]["level"] == "absent"  # одни мышцы ослаблением ритма не считаются
        assert mi_lab.state("eeg2_c3_fpz", "device")["train_sessions"] == []


def test_lamp_release_lag_is_not_a_false_light_but_a_stuck_lamp_is():
    segs, t = [], 40.0
    for i in range(12):
        segs.append({"phase": "cue", "trial": i, "cls": M.MOVE if i % 2 else M.REST, "a": int(t * FS), "on": int((t + 1.5) * FS), "b": int((t + 9.5) * FS)})
        t += 9.5
    ev = [(int(s["a"] + d * FS), on) for s in segs for d, on in ([(3.0, True)] if s["cls"] == M.MOVE else [(3.5, False)])]
    r = M.control_result(segs, ev, FS)["stat"]
    assert r["hit"] == 1 and r["false"] == 0  # лампа зажглась и погасла с обычной задержкой
    late = [(i, on) for i, on in ev if on] + [(int(s["a"] + 7 * FS), False) for s in segs if s["cls"] == M.REST]
    assert M.control_result(segs, sorted(late), FS)["stat"]["false"] == 5 / 6  # до первого задания с воображением лампа ещё не горела
    assert M.control_result(segs, [(0, True)], FS)["stat"]["false"] == 1  # горит всегда — ошибка в каждом покое


def test_c3_c4_montage_uses_four_electrodes_and_common_negative():
    m = guides.MI_C34
    assert {e["pin"]: e["site"] for e in m.electrodes} == {"A0P": "C3", "A1P": "C4", "CN": "earL", "REF": "earR"}
    assert m.switches == {0: "CN", 1: "CN"} and m.names == ["C3", "C4"]
    assert "eeg2_c3_c4" in {x.id for x in guides.montages_for(library.BY_ID["hand_real"])}


def test_side_comparison_separates_one_sided_change_from_common_muscle():
    rng = np.random.default_rng(0)

    def ts(c3, c4):
        out = []
        for i in range(40):
            mv, common = i % 2, rng.normal(0, .5)  # общее для обеих сторон напряжение
            out.append({"cls": M.MOVE if mv else M.REST, "w": [{"beta": np.array([common + c3 * mv, common + c4 * mv]) + rng.normal(0, .2, 2)} for _ in range(6)]})
        return out
    one, both = A._side(ts(-.4, 0), ["C3", "C4"]), A._side(ts(-.4, -.4), ["C3", "C4"])
    assert one["change"] < -20 and one["p"] < 1e-4
    assert both["p"] > .05 and A._side(ts(-.4, 0), ["C3", "Fpz"]) is None


def test_report_charts_are_drawn_without_resizing():
    from pathlib import Path
    js = (Path(__file__).parent.parent / "web/js/results.js").read_text("utf-8")
    assert not [x for x in js.splitlines() if "//" in x and "requestAnimationFrame" in x.split("//", 1)[1]]


def test_lamp_training_does_not_depend_on_hand_diagnostics():
    """Отрицательный отчёт о реальном сжатии не закрывает обучение: этап лампы зависит только от записей лампы."""
    from eeg_studio import mi_lab, storage
    fake = [{"id": "h", "experiment": {"id": "hand_real", "setup": {"montage_id": "eeg2_c3_c4"}}, "source_kind": "device", "status": "done", "has_raw": True}]
    old, storage.list_sessions = storage.list_sessions, lambda: fake
    try:
        s = mi_lab.state("eeg2_c3_c4", "device")
    finally:
        storage.list_sessions = old
    assert s["next"] == "train" and not s["history"] and s["train_sessions"] == []


def test_dead_electrode_is_named_when_its_neighbour_works():
    from eeg_studio import prep
    rng = np.random.default_rng(3)
    n = int(prep.CHECK_S * 500)
    t = np.arange(n) / 500
    x = 2048 + rng.normal(0, 4, (n, 6))
    x[:, 0] += 40 * np.sin(2 * np.pi * 10 * t) + 60 * np.sin(2 * np.pi * 2 * t) + rng.normal(0, 14, n)
    r = prep.signal_check(x, 500, 4095, guides.MI_C34, live=True, lost=0, battery=80, simulated=False)
    c3, c4 = r["channels"]
    assert not r["ready"] and c3["level"] != "bad" and c4["level"] == "bad" and "замените чашечку C4" in c4["text"]


# ---------- темп управления и версии методики ----------
def test_control_pace_counts_false_lights_per_minute_and_delay():
    segs, t = [], 40.0
    for i in range(12):
        segs.append({"phase": "cue", "trial": i, "cls": M.MOVE if i % 2 else M.REST, "a": int(t * FS), "on": int((t + 1.5) * FS), "b": int((t + 9.5) * FS)})
        t += 9.5
    rest, move = segs[0::2], segs[1::2]
    ev = sorted([(int(s["on"] + 3.0 * FS), True) for s in move[:5]] + [(int(s["b"] + 2 * FS), False) for s in move[:5]] + [(int(rest[5]["on"] + 6 * FS), True), (int(rest[5]["on"] + 7 * FS), False)])
    r = M.control_pace(segs, ev, FS)
    assert r["rest_s"] == pytest.approx(6 * (8 - M.LAG_S)) and r["false_on"] == 1 and r["per_min"] == pytest.approx(60 / r["rest_s"])
    assert r["delay_s"] == pytest.approx(3.0) and r["missed"] == 1 and r["already"] == 0 and r["per_min_max"] > r["per_min"]
    on = M.control_pace(segs, [(0, True)], FS)  # горит всегда: ложное в каждом покое, задержку мерить не по чему
    assert on["false_on"] == 6 and on["delay_s"] is None and on["already"] == 6
    off = M.control_pace(segs, [], FS)
    assert off["false_on"] == 0 and off["per_min_max"] > 0 and off["missed"] == 6


def test_control_report_v3_adds_pace_and_v2_stays_reproducible():
    c, _ = _client()
    with c:
        d = rec(1, per_class=6)
        m = M.fit([rec(2)])
        sid = save(d, "control", model=m, test="x")
        a, b = (A.analyse(sid, save=False, force=True, version=v) for v in (2, 3))
        assert "mi_fpm" not in a["metrics"] and "pace" not in a["mi"] and a["params"] == {k: v for k, v in b["params"].items() if k not in ("pace", "model_choice")}
        assert b["mi"]["pace"]["false_on"] == 0 and b["mi"]["pace"]["missed"] == 6 and b["metrics"]["mi_fpm"] == 0 and b["metrics"]["mi_delay"] is None
        assert {k: a["metrics"][k] for k in a["metrics"]} == {k: b["metrics"][k] for k in a["metrics"]} and a["verdict"] == b["verdict"]


# ---------- личный выбор модели ----------
TWO = ("C3", "C4", "Fpz")


def _set(d):
    from eeg_studio import mi_models as K
    return K, K.Windows([M.trials(d, keep=True)], M.MOVE)


def test_one_channel_keeps_the_simple_model():
    d = rec(1)
    K, S = _set(d)
    assert not M.personal(["C3", "Fpz"]) and M.personal(["C3", "C4", "Fpz"])
    assert not {"csp", "tangent", "c3"} & set(K.available(["C3"]))
    assert mi_lab._fit([d]) == M.fit([d]) and "spec" not in M.fit([d])
    m = K.train("base", S, np.arange(len(S.y)), M._lda)  # тот же расчёт, что у прежней модели
    assert np.allclose(m["coef"], M.fit([d])["coef"], rtol=1e-6)


def test_choice_sees_only_training_trials():
    """Метки проверяемых испытаний не меняют ни выбора, ни модели; окна одного испытания не делятся."""
    K, S = _set(rec(1, 0.3, names=TWO))
    a, b = K.blocks(np.arange(len(S.y)))[2]
    assert not set(a) & set(b) and len(a) + len(b) == len(S.y)
    first = [(K.choose(S, a, M._lda), {k: K.train(k, S, a, M._lda) for k in K.available(S.names)})]
    S.y[b] = ~S.y[b]
    assert first == [(K.choose(S, a, M._lda), {k: K.train(k, S, a, M._lda) for k in K.available(S.names)})]


def test_simplest_model_wins_when_gain_is_within_one_error(monkeypatch):
    K, S = _set(rec(1, names=TWO))
    y, n = S.y, len(S.y)
    hit = lambda k: np.r_[np.zeros(k), np.ones(n - k)]
    monkeypatch.setattr(K, "_right", lambda *a: {"base": hit(9), "csp": hit(8)})
    assert K.choose(S, np.arange(n), M._lda, ["base", "csp"])[0] == "base"
    monkeypatch.setattr(K, "_right", lambda *a: {"base": hit(16), "csp": hit(2)})
    assert K.choose(S, np.arange(n), M._lda, ["base", "csp"])[0] == "csp"


def test_personal_model_passes_on_effect_but_not_on_noise_shuffled_labels_or_muscles():
    fit = lambda d: M.fit([d], choose=True)
    m = json.loads(json.dumps(fit(rec(1, names=TWO))))
    ok = [M.evaluate(rec(s, names=TWO), m, M.alpha_for(1), M.GUARD_P) for s in range(2, 12)]
    # проверки помех и глаз по построению отказывают примерно в 5 % случаев каждая, даже когда эффект настоящий
    assert m["kind"] in m["candidates"] and sum(e["passed"] for e in ok) >= 7 and all(e["eeg"]["p"] < M.alpha_for(1) for e in ok)
    noise = [M.evaluate(rec(100 + s, 0, names=TWO), fit(rec(200 + s, 0, names=TWO)), M.alpha_for(1), M.GUARD_P)["passed"] for s in range(4)]
    assert sum(noise) == 0

    def mix(d, seed):  # настоящий эффект есть, но метки переставлены случайно
        for q, c in zip(d["segs"], np.random.default_rng(seed).permutation([q["cls"] for q in d["segs"]])):
            q["cls"] = str(c)
        return d
    assert not any(M.evaluate(mix(rec(400 + s, names=TWO), s), k, M.alpha_for(1), M.GUARD_P)["passed"] for s in range(3) for k in (m, fit(mix(rec(300 + s, names=TWO), 50 + s))))
    for erd in (0.0, 0.6):
        assert not M.evaluate(rec(4, erd, muscle=2.0, names=TWO), fit(rec(3, erd, muscle=2.0, names=TWO)), M.alpha_for(1), M.GUARD_P)["passed"]


@pytest.mark.parametrize("kind", ["base", "c3", "bands", "csp", "tangent"])
def test_live_decisions_equal_the_report(kind, monkeypatch):
    """Каждый вид модели считается вживую тем же кодом, что и в отчёте."""
    from eeg_studio import mi_models as K
    monkeypatch.setattr(K, "choose", lambda S, use, lda, names=None: (kind, {kind: 1.0}))
    m = json.loads(json.dumps(M.fit([rec(1, names=TWO)], choose=True)))
    t = rec(2, names=TWO)
    lv, z = M.Live(m), {}
    n, st = int(M.WIN_S * FS), int(M.STEP_S * FS)
    for i in range(0, len(t["x"]) - n + 1, st):
        mean = lv.norm.mean()
        s = lv.step(t["x"][i:i + n], i / FS)
        if s["state"] in ("intent", "none") and mean is not None:
            z[i] = float((M._vec(M.window(t["x"][i:i + n], FS, lv.mi), lv.mi, lv.spec) - mean)[:lv.ne] @ lv.w + lv.b)
    p = M.trials(t, m["limits"], m["spec"])
    e = {x["trial"]: x["score"] for x in M.evaluate(t, m, 0.025, M.GUARD_P)["scores"]}
    for q in p["trials"]:
        if q["w"]:
            assert e[q["trial"]] == pytest.approx(np.mean([z[w["i"]] for w in q["w"]]), abs=2e-3)


def test_two_channel_records_get_a_personal_model_in_report_and_passport():
    c, _ = _client()
    with c:
        d = rec(1, names=TWO)
        exp = {"id": "mi_lamp", "title": "Лампа", "paradigm": "cued", "setup": {**guides.MI_C3.stamp(), "montage_id": "eeg3_c3_c4_fpz", "channels": [0, 1, 2], "names": list(TWO)}, "mi": {"stage": "train", "params": M.STAGES["train"]}}
        r = storage.Recorder({"title": "Лампа", "source_kind": "simulator", "fs": FS, "n_channels": 3, "simulated": True, "positions": list(TWO), "experiment": exp})
        r.add(d["x"].astype(np.float32))
        for s in d["segs"]:
            for k, at in (("segment_start", s["a"]), ("segment_end", s["b"])):
                r.add_event({"kind": k, "phase": "cue", "trial": s["trial"], "class_id": s["cls"], "label": "", "sample": at})
        r.close()
        a = A.analyse(r.id)
        st = mi_lab.start("eeg3_c3_c4_fpz", "simulator")
        assert st["stage"] == "test" and st["model"]["kind"] == a["mi"]["model_kind"] and any("Вид модели выбран" in x for x in a["notes"])
        assert "model_kind" not in A.analyse(r.id, save=False, force=True, version=2)["mi"]


def _forehead(kind, d, r):
    """Чем подменён сигнал лба; None — исправный электрод."""
    x, n = d["x"], len(d["x"])
    noise, pulse = 1290 + r.normal(0, 4, n), 250 * np.hanning(100)
    if kind == "pulse":
        t = np.cumsum(r.normal(.95, .05, int(n / FS)) * FS).astype(int)
        for i in t[t < n - 100]:
            noise[i:i + 60] += 45 * np.hanning(60)
    elif kind == "clicks":
        for i in r.integers(int(5 * FS), n - 200, 14):
            noise[i:i + 100] += pulse
    elif kind == "falls_off":
        k = M.blinks(d)[7] + int(FS / 2)
        noise[:k] = x[:k, 1]
    if kind:
        x[:, 1] = noise
    return d


@pytest.mark.parametrize("kind, why", [(None, {None}), ("pulse", {"often", "even"}), ("clicks", {"noise", "gap"}), ("falls_off", {"noise", "gap"})])
def test_impulses_on_the_forehead_are_not_proof_that_it_sees_the_eyes(kind, why):
    """Повторный аудит: шесть любых импульсов сходили за моргания, и прикрытые веки проходили как мысль."""
    from test_paradigms import _hand
    both = {("C3", "mu"): .6, ("C3", "beta"): .75, ("Fpz", "mu"): .6}  # альфа слабеет везде сразу, как от век
    m = M.fit([_hand(1, both, ["C3", "Fpz"])])
    for s in range(2, 6):
        d = _forehead(kind, _hand(s, both, ["C3", "Fpz"]), np.random.default_rng(s))
        assert M.sight(d)["why"] in why
        e = M.evaluate(d, m, M.alpha_for(1), M.GUARD_P)
        assert not e["passed"] and e["reason"] in (("blind",) if kind else ("eyes", "artifact"))
        assert not kind or M.sight_text(e["sight"])
