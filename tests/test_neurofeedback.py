"""Нейрофидбэк: подбор, живое решение, проверка и ложные подтверждения. Всё на синтетике: о человеке эти числа ничего не говорят."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from eeg_studio import neurofeedback as N

FS = 250.0


def record(classes, amp, *, names=("Pz", "Fpz"), cue=8.0, rest=2.0, lead=20.0, seed=0, extra=None):
    """Розовый шум + альфа 9,5 Гц со случайной амплитудой. amp(cls, trial) — множитель альфы над Pz; extra(x, a, b, cls, rng) — помеха."""
    rng = np.random.default_rng(seed)
    n = int((lead + len(classes) * (cue + rest) + 2) * FS)
    f = np.fft.rfftfreq(n, 1 / FS)
    pink = np.fft.irfft(np.fft.rfft(rng.normal(size=(n, len(names))), axis=0) / np.maximum(f, 0.5)[:, None] ** 0.5, n, axis=0)
    x = 2048 + 12 * pink / pink.std(axis=0) + rng.normal(0, 1.5, pink.shape)
    env = np.convolve(rng.normal(size=n), np.ones(int(FS)) / np.sqrt(FS), "same")
    g, segs = np.ones(n), []
    for i, c in enumerate(classes):
        a = int((lead + i * (cue + rest) + rest) * FS)
        b = a + int(cue * FS)
        g[a:b] = amp(c, i)
        segs.append({"phase": "cue", "trial": i, "cls": c, "a": a, "b": b})
        if extra:
            extra(x, a, b, c, rng)
    x[:, 0] += 5 * g * np.exp(0.35 * env) * np.sin(2 * np.pi * 9.5 * np.arange(n) / FS + 0.5 * env)
    return {"x": x, "fs": FS, "names": list(names), "segs": segs, "breaks": [], "meta": {"id": f"s{seed}"}}


def order(classes, n, seed):
    rng = np.random.default_rng(seed)
    return [c for _ in range(n) for c in rng.permutation(classes)]


def calib(gain=1.8, seed=0, **kw):
    return record(order(list(N.TASKS), 10, seed), lambda c, i: gain if c == N.CALM else 1.0, seed=seed, **kw)


def live(d, m):
    """Живой ход по записи: те же шаги, что делает студия."""
    lv, n, notes = N.Live(m, False), int(N.WIN_S * d["fs"]), []
    segs = {s["a"]: s for s in d["segs"]}
    cur, first = None, d["segs"][0]["a"]
    for e in range(n, len(d["x"]), int(N.STEP_S * d["fs"])):
        if e >= first and lv.lead is not None:
            lv.freeze_level()
            notes.append({"phase": "level", "level": lv.level, "ends": []})
        if cur and e > cur["b"]:
            notes.append({"phase": "decision", "trial": cur["trial"], "log": lv.log, "cut": lv.cut, "out": lv.decide()})
            cur = None
        s = next((s for a, s in segs.items() if a <= e < s["b"]), None)
        if s is not cur and s is not None:
            cur = s
            lv.begin()
        w = {k: v[0] for k, v in N.measure(d["x"][None, e - n:e], d["fs"]).items()}
        lv.step(w, e, bool(cur) and e - n >= cur["a"] + N.REACT_S * d["fs"])
    return notes


def test_alpha_is_found_with_the_right_task_and_direction():
    m = N.calibrate(calib())["model"]
    assert m["controllable"] and m["channel"] == "Pz" and m["feat"] in ("alpha1", "atr") and (m["sign"] > 0) == (m["on"] == N.CALM) and N.CALM in (m["on"], m["off"])


def test_nothing_controllable_is_said_honestly():
    bad = [N.calibrate(calib(1.0, seed=s))["model"]["controllable"] for s in range(12)]
    assert sum(bad) <= 2


def test_live_decisions_are_reproduced_from_the_recording():
    m, ok = N.calibrate(calib())["model"], []
    for seed in range(3):
        d = record(order([N.UP, N.DOWN], 8, 5 + seed), lambda c, i: 1.8 if (c == N.UP) == (m["on"] == N.CALM) else 1.0, seed=70 + seed)
        notes = live(d, m)
        again, dec = N.replay(d, m, notes), [e for e in notes if e["phase"] == "decision" and e["out"]]
        assert len(dec) >= 15 and all(again[e["trial"]] == pytest.approx(e["out"], abs=1e-3) for e in dec)
        y = {s["trial"]: s["cls"] == N.UP for s in d["segs"]}
        ok += [e["out"]["on"] == y[e["trial"]] for e in dec]
    assert np.mean(ok) >= 0.8


def test_artifact_freezes_the_lamp_and_cannot_light_it():
    d = calib()
    m = N.calibrate(d)["model"]
    n = int(N.WIN_S * FS)
    clean = d["x"][d["segs"][0]["a"] - n:d["segs"][0]["a"]].copy()
    rng, t = np.random.default_rng(1), np.arange(n) / FS
    for name, add in (("мышцы", rng.normal(0, 60, n)), ("моргание", 400 * np.exp(-((t - 1) / 0.08) ** 2)), ("закрытые", 60 * np.sin(2 * np.pi * 10 * t))):
        x = clean.copy()
        x[:, 1] += add
        lv = N.Live(m, False)
        lv.s = m["cut"]
        before = lv.bright()
        for k in range(6):
            r = lv.step({k: v[0] for k, v in N.measure(x[None], FS).items()}, n + k)
            assert name in r["bad"] and not r["lamp"] and r["bright"] == (before if k < 3 else 0)  # после двух секунд помех лампа погашена и на вид
    assert lv.decide() is None  # из одних помех решения нет


def test_threshold_adapts_slowly_in_demo_and_never_in_a_check():
    m = N.calibrate(calib())["model"]
    w = {k: v[0] for k, v in N.measure(calib()["x"][None, 500:1000], FS).items()}
    w = {**w, "feat": w["feat"] + 5 * m["sign"]}
    demo, check = N.Live(m, True), N.Live(m, False)
    for k in range(120):
        demo.step(w, k), check.step(w, k)
    assert check.cut == m["cut"] and 0.4 * m["gap"] < demo.cut - m["cut"] <= 0.51 * m["gap"]


def test_attempts_share_one_error_budget():
    assert N.alpha_for(1) == 0.025 and sum(N.alpha_for(k) for k in range(1, 500)) <= 0.05


# ---------------------------------------------------------------- ложные подтверждения: сотни проверок на уровне заданий
def many(runs, *, effect=0.0, emg=0.0, blink=0.0, lids=0.0, drift=0.0, fp=True, seed=0, n=16):
    """Доля подтверждённых проверок. Помеха действует в заданиях «зажечь» и просачивается в показатель."""
    rng, got, why = np.random.default_rng(seed), 0, {}
    for r in range(runs):
        y = np.concatenate([rng.permutation([True, False]) for _ in range(n)])
        base = lambda sd=1.0: rng.normal(0, sd, 2 * n)
        hf, lo, fa = 0.35 * base(), 0.35 * base(), 0.35 * base()
        hf, lo, fa = hf + emg * y, lo + blink * y, fa + lids * y
        ar = np.zeros(2 * n)
        for k in range(1, 2 * n):
            ar[k] = 0.6 * ar[k - 1] + rng.normal(0, 0.5)
        s = 0.8 * base() + ar + drift * np.linspace(-1, 1, 2 * n) + effect * y + 2.5 * (emg * y + blink * y + lids * y)
        s = s - (s.mean() if emg or blink or lids or effect else 0)
        art = np.column_stack([hf, hf + 0.2 * base(), lo, lo + 0.2 * base(), np.clip(1 - 0.1 * np.abs(base()), 0, 1)])
        j = N.judge(s > 0, y, s, art, fa if fp else None, 0, N.alpha_for(1), seed=r, blink={"n": 60, "p": 1.0})
        got += j["passed"]
        why[j["reason"]] = why.get(j["reason"], 0) + 1
    return got / runs, why


def test_chance_and_drift_stay_within_the_error_budget():
    assert many(600)[0] <= 0.03
    assert many(600, drift=2.0, seed=1)[0] <= 0.03


@pytest.mark.parametrize("kind", ["emg", "blink", "lids"])
def test_artifact_control_is_not_confirmed(kind):
    share, why = many(300, **{kind: 0.6}, seed=2)
    assert share <= 0.05, why


def test_real_control_passes_and_needs_the_forehead():
    share, why = many(200, effect=2.5, seed=3)
    assert share >= 0.7, why
    share, why = many(100, effect=2.5, seed=3, fp=False)
    assert share == 0 and why.get("forehead", 0) >= 60


# ---------------------------------------------------------------- пресеты
def test_presets_follow_the_published_rules():
    t = np.arange(1000) / 500
    beta, alpha = np.sin(2 * np.pi * 20 * t), np.sin(2 * np.pi * 10 * t)
    assert N.beta_share(beta[:256], 500) > 0.9 > 0.1 > N.beta_share(alpha[:256], 500)
    f, c = N.Preset("focion"), N.Preset("cuboid")
    for k in range(40):
        a, b = f.step(beta, 500, k * 0.25, None), c.step(beta, 500, k * 0.25, None)
    assert a["lamp"] and b["bright"] == pytest.approx(0.13 * 4, abs=0.14)
    assert not f.step(beta, 500, 11, "мышцы")["lamp"]
    c.step(beta, 500, 11, "мышцы")
    assert c.step(beta, 500, 13.5, "мышцы")["bright"] == 0


# ---------------------------------------------------------------- весь путь: симулятор -> живые решения -> запись -> отчёт
def session(method, *, montage="eeg2_pz_fpz", obey=True, short=None, seed=0, watch=None, tamper=None, forehead=None):
    """Запись протокола на симуляторе без ожидания реального времени: тот же NfLive и те же события, что в студии."""
    import random
    import time as clock
    from types import SimpleNamespace as NS

    from eeg_studio import nf_lab, storage, studies
    from eeg_studio.experiments import engine, guides, library
    from eeg_studio.nf_live import NfLive
    from eeg_studio.sources.simulator import Simulator
    p, setup = nf_lab.protocol(method), guides.MONTAGES[montage].stamp()
    nf = nf_lab.stamp(p, montage, "simulator")
    if tamper:
        tamper(nf)
    exp = {**studies.experiment_stamp(p, {"trials_per_class": p.trials_per_class}), "id": p.id, "setup": setup, "nf": nf}
    src = Simulator(seed=seed)
    src.set_positions([*setup["names"], *["O2"] * (6 - len(setup["names"]))])
    src._running = True
    fs = int(src.fs)
    rec = storage.Recorder({"title": p.title, "source_kind": "simulator", "fs": fs, "n_channels": 6, "simulated": True, "positions": src.positions, "experiment": exp})
    hub = NS(source=src, live=True, paused=False, on_board=False, total=0, _fresh=0, raw_buf=np.zeros((0, 6)), recorder=rec, run_id="r", runner=None, activity=True, mi=None)
    live = NfLive(hub)
    segs = [s for s in engine.build_timeline(p, random.Random(seed), {}) if s.phase != "done"][:short]
    hub.runner = NS(finished=False, segments=segs, idx=0)
    if nf["stage"] == "check":
        live.run(nf, exp, setup)
    for i, s in enumerate(segs):
        hub.runner.idx = i
        ev = {"phase": s.phase, "trial": s.trial, "class_id": s.class_id, "label": s.label}
        rec.add_event({"kind": "segment_start", **ev})
        src.set_task(s.class_id if s.phase == "cue" else None)
        live.on_event({"kind": "segment_start", **ev})
        if not obey:
            src.set_task(None)
        for _ in range(round(s.dur * 4)):
            x = src.generate(fs // 4, src._n_done / fs).samples
            if forehead:
                x[:, 1] = forehead(np.arange(hub.total, hub.total + len(x)))
            hub.raw_buf = np.vstack([hub.raw_buf, x])[-fs * 10:]
            hub.total, hub._fresh = hub.total + len(x), hub._fresh + len(x)
            rec.add(x.astype(np.float32))
            if live.advance() and watch:
                watch(live.state(), s)
        rec.add_event({"kind": "segment_end", **ev})
        live.on_event({"kind": "segment_end", **ev})
    rec.close()
    clock.sleep(0.01)
    return rec.id


def test_whole_path_from_calibration_to_a_confirmed_check():
    from eeg_studio import analysis as A
    from eeg_studio import mi_lab, nf_lab, report_files, storage
    assert nf_lab.state("eeg2_pz_fpz", "simulator")["next"] == "calib"
    with pytest.raises(ValueError):
        nf_lab.stamp(nf_lab.protocol("nf_check"), "eeg2_pz_fpz", "simulator")
    c = A.analyse(session("nf_calib"))
    assert c["verdict"]["level"] == "clear" and c["nf"]["channel"] == "Pz", c["verdict"]
    seen = []
    sid = session("nf_check", seed=1, watch=lambda st, s: seen.append((s.trial, s.phase, st)))
    r = A.analyse(sid)
    assert r["nf"]["passed"] and r["nf"]["transfer"]["p"] <= 0.05 and r["nf"]["blinks"] >= N.MIN_BLINKS and r["nf"]["replay_diff"] == 0, (r["verdict"], r["nf"])
    # пока лампа скрыта, на страницу не уходит ничего, по чему можно угадать показатель
    blind = [st for t, ph, st in seen if t >= N.FEEDBACK]
    assert blind and all(st["hidden"] and not {"lamp", "bright", "z", "bands"} & set(st) for st in blind)
    assert any(st.get("lamp") for t, ph, st in seen if t < N.FEEDBACK)
    # отчёт воспроизводится, таблицы строятся, лампа воображения и источник «Воображение» остаются закрыты
    assert A.fingerprint(A.analyse(sid, force=True, save=False)) == A.fingerprint(r)
    assert len(report_files.trials(sid, r)) == 49 and report_files.metrics_csv(r, "кто-то")
    from eeg_studio import report_image
    out = os.environ.get("NF_IMAGES")
    for k in (c["session"], sid):
        png = report_image.draw(k)
        assert png[:4] == b"\x89PNG"
        if out:
            (Path(out) / f"report-{A.analyse(k)['method']}.png").write_bytes(png)
    assert "why" in mi_lab.allowed("eeg3_fz_pz_fpz", "simulator")
    # удаление не возвращает попытку
    assert nf_lab.state("eeg2_pz_fpz", "simulator")["attempt"] == 2
    nf_lab.keep_attempt(sid)
    storage.delete_session(sid)
    assert nf_lab.state("eeg2_pz_fpz", "simulator")["attempt"] == 2


def test_check_without_control_is_not_confirmed_and_changed_decisions_are_noticed():
    from eeg_studio import analysis as A
    A.analyse(session("nf_calib"))
    r = A.analyse(session("nf_check", obey=False, seed=2))
    assert not r["nf"]["passed"] and r["nf"]["reason"] == "chance", r["verdict"]
    d = A._load(r["session"])
    for q in d["nf"]:
        if q["phase"] == "decision" and q["out"]:
            q["out"]["on"] = not q["out"]["on"]
    assert N and A.nf_report.check(d)["nf"]["reason"] == "replay"


def _trials(n=16):
    rng, y = np.random.default_rng(0), np.tile([True, False], n)
    noise = rng.normal(size=(2 * n, 6))
    noise[y] -= noise[y].mean(axis=0) - noise[~y].mean(axis=0)  # помехи не связаны с заданием по построению
    return y, np.where(y, 1.0, -1.0) + rng.normal(0, 0.3, 2 * n), noise[:, :5], noise[:, 5]


def test_forehead_must_see_ordinary_blinks_and_blinks_must_not_follow_the_task():
    y, s, art, fa = _trials()
    j = lambda b: N.judge(s > 0, y, s, art, fa, 0, 0.025, blink=b)
    assert j({"n": 40, "p": 1.0})["passed"]
    for b in (None, {"n": 0, "p": 1.0}, {"n": 5, "p": 1.0}):
        assert j(b) == {"passed": False, "reason": "blind"}  # точность не считалась
    assert j({"n": 40, "p": 0.005})["reason"] == "eyes"


@pytest.mark.parametrize("what", ["artifact", "eyes"])
def test_doubt_is_enough_to_refuse(what):
    """Помеха с p между 0,05 и 0,1: явного различия нет, но и отсутствия никто не доказал."""
    y, s, art, fa = _trials()
    for k in np.linspace(0, 1.5, 60):
        a, f = (art + k * y[:, None] * [1, 0, 0, 0, 0], fa) if what == "artifact" else (art, fa + k * y)
        j = N.judge(s > 0, y, s, a, f, 0, 0.025, blink={"n": 40, "p": 1.0})
        if 0.05 < j[f"{what}_p"] <= 0.1:
            assert j["reason"] == what
            return
    pytest.fail("нужной силы помехи не нашлось")


@pytest.mark.parametrize("kind", ["zeros", "constant", "noise", "mains"])
def test_silent_forehead_makes_the_check_invalid_and_spends_the_attempt(kind):
    from eeg_studio import analysis as A
    from eeg_studio import nf_lab, report_files
    A.analyse(session("nf_calib"))
    rng = np.random.default_rng(0)
    make = {"zeros": lambda i: 0 * i, "constant": lambda i: 0 * i + 2048, "noise": lambda i: 2048 + rng.normal(0, 8, len(i)), "mains": lambda i: 2048 + 300 * np.sin(2 * np.pi * 50 * i / 500)}[kind]
    r = A.analyse(session("nf_check", seed=1, forehead=make))
    assert r["nf"]["reason"] in ("blind", "few") and not r["nf"]["passed"], r["verdict"]
    assert not {"nf_correct", "nf_hit", "nf_false", "nf_hidden"} & {k for k, v in r["metrics"].items() if v is not None}
    assert all(t["score"] is None for t in r["nf_trials"]) and report_files.trials(r["session"], r)
    assert nf_lab.state("eeg2_pz_fpz", "simulator")["attempt"] == 2  # лампу человек уже видел: бесплатный повтор позволял бы бросать неудачные проверки


def test_report_of_an_older_method_gives_no_admission():
    """Отчёт прежней версии на диске сам по себе ни подбор, ни пройденную проверку не заменяет."""
    import json

    from eeg_studio import analysis as A
    from eeg_studio import config, nf_lab
    sid = session("nf_calib", obey=False, seed=6)
    r = A.analyse(sid)
    f = next((config.PROFILE_DIR / "results").glob(f"{sid}.nf_calib.v*.json"))
    f.unlink()
    (f.parent / f"{sid}.nf_calib.v0.json").write_text(json.dumps({**r, "version": 0, "model": {**r["model"], "controllable": True}}), "utf-8")
    assert nf_lab.state("eeg2_pz_fpz", "simulator")["next"] == "calib"


def test_without_forehead_only_a_demonstration():
    assert N.calibrate(calib(names=("Pz", "Oz")))["model"]["forehead"] is False
    assert N.calibrate(calib(names=("Fpz",)))["model"]["forehead"] is False  # лоб сам управляет: сторожа глаз нет


def test_short_stop_is_not_an_attempt():
    from eeg_studio import analysis as A
    from eeg_studio import nf_lab
    A.analyse(session("nf_calib"))
    r = A.analyse(session("nf_check", short=9, seed=3))
    assert r["nf"]["reason"] == "stopped" and "nf_correct" not in r["metrics"] and not r["nf"]["used"] and nf_lab.state("eeg2_pz_fpz", "simulator")["attempt"] == 1
    r = A.analyse(session("nf_check", short=25, seed=4))
    assert r["nf"]["used"] and nf_lab.state("eeg2_pz_fpz", "simulator")["attempt"] == 2
