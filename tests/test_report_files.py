"""Изображения отчётов, выгрузки, сравнение записей и дневник состояния. Все записи синтетические."""
from __future__ import annotations

import asyncio
import io
import json
import multiprocessing
import os
import re
import subprocess
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scipy import signal

from eeg_studio import analysis as A
from eeg_studio import backup, compare, config, diary, profiles, report_image, report_stats, storage
from eeg_studio import mi_switch as M
from eeg_studio import report_files as RF
from eeg_studio.experiments import guides, library, library_bio, library_neuro
from tests import test_mi_lamp as ML
from tests import test_paradigms as TP
from tests.test_personal_lab import ALPHA_EXP, FS, eyes, synth
from tests.test_profiles import _client, _hdr


# ---------- по записи на каждый вид отчёта ----------
def _cued(pid, x, segs, **kw):
    p = library.BY_ID[pid]
    ms = guides.montages_for(p)
    m = next((q for q in ms if len(q.channels) == x.shape[1]), None)
    return synth({"id": pid, "title": p.title, "paradigm": p.paradigm, **({"setup": m.stamp()} if m else {}), **kw}, x, segs)


def _bands(rng, pid="mi_lr", n_ch=6):
    p = library.BY_ID[pid]
    k = int(3 * FS)
    segs = [(p.classes[i % len(p.classes)].id, i * k, i * k + int(2.5 * FS)) for i in range(16)]
    return _cued(pid, np.cumsum(rng.normal(0, 2, (16 * k, n_ch)), axis=0) * 0.2 + rng.normal(0, 8, (16 * k, n_ch)), segs)


def _blink(rng):
    k = int(4 * FS)
    x = rng.normal(0, 5, 20 * k)
    for i in range(20):
        x[i * k + 200:i * k + 350] += 200 * np.hanning(150)
    return _cued("blink", np.repeat(x[:, None], len(library.BY_ID["blink"].positions), 1), [("blink", i * k, i * k + int(1.5 * FS)) for i in range(20)])


def _emg(rng):
    k = int(4 * FS)
    return _cued("emg_grip", np.concatenate([rng.normal(0, 40 * rng.uniform(.7, 1.3) if i % 2 == 0 else 10, k) for i in range(16)])[:, None],
                 [("grip" if i % 2 == 0 else "relax", i * k, (i + 1) * k) for i in range(16)])


def _ecg(rng):
    n = int(60 * FS)
    x, t = rng.normal(0, 4, n), 0.5
    while t < 59:
        x[int(t * FS):int(t * FS) + 20] += 200 * np.hanning(20)
        t += rng.normal(60 / 72, 0.03)
    return _cued("ecg_rest", x[:, None], [("ecg", 0, n)])


def _eog(rng):
    y, sg = rng.normal(0, 5, int(24 * 4 * FS)), []
    for i in range(24):
        a, c = int((i * 4 + 1.5) * FS), ("eye_left", "eye_right")[i % 2]
        y[a + 100:a + 400] += (1 if i % 2 == 0 else -1) * 120 * np.hanning(300)
        sg.append((c, a, a + 1000))
    return _cued("eog_h", y[:, None], sg)


def _erp(rng):
    x = rng.normal(0, 5, (int(130 * FS), 2))
    segs = [("tone_dev" if i % 5 == 4 else "tone_std", int((2 + i) * FS), int((2.3 + i) * FS)) for i in range(120)]
    for c, a, _ in segs:
        x[a + 50:a + 150] -= (30 if c == "tone_dev" else 10) * np.hanning(100)[:, None]
    return _cued("aep", x, segs, rare={"tone_dev": 0.2})


def _mi(stage):
    if stage == "train":
        return ML.save(ML.rec(1), "train")
    model = M.fit([ML.rec(1)])
    if stage == "test":
        return ML.save(ML.rec(2), "test", model=model, attempt=1, alpha=M.alpha_for(1), rule={"used_after": M.USED_AFTER, "eyes": M.GUARD_P})
    d = ML.rec(3, per_class=6)
    sid = ML.save(d, "control", model=model)
    return sid


def _hand(rng):
    d = ML.rec(1, names=("C3", "C4"))
    ren = {M.MOVE: "hand_right", M.REST: "hand_rest"}
    return _cued("hand_real", d["x"], [(ren[s["cls"]], s["a"], s["b"]) for s in d["segs"]])


def _pair(pid, name="test", n=20):
    """Лампа с другой парой: независимая проверка моделью, обученной на такой же синтетической записи."""
    if name == "train":
        return TP.stage(pid, 2, "train", n=n)
    p, m = library.BY_ID[pid], guides.montages_for(library.BY_ID[pid])[0]
    x, segs = TP.brain(1, [c for _ in range(20) for c in (p.pair.off, p.pair.on)], m.names, TP.EFFECT[pid])
    d = {"x": x, "fs": FS, "breaks": [], "names": m.names, "segs": [{"phase": "cue", "trial": i, "cls": c, "a": a, "b": b} for i, (c, a, b) in enumerate(segs)], "meta": {"id": "t"}}
    return TP.stage(pid, 2, name, n=n, model=M.fit([M.canon(d, p.pair)]), attempt=1, alpha=M.alpha_for(1), rule={"used_after": M.USED_AFTER, "eyes": M.GUARD_P})


def _screen(n=12):
    p = library.BY_ID["mi_screen"]
    m = guides.montages_for(p)[0]
    order = [c.id for i in range(n) for c in R(i).permutation(np.array(p.classes, object))]
    x, segs = TP.brain(1, order, m.names, {"calc": {("Fz", "theta"): 1.8, ("Pz", "mu"): .4}})
    return _cued(p.id, x, segs)


def _effort():
    return _cued("emg_effort", *TP.emg([("effort_max", 100), ("effort_half", 50), ("relax", 0)] * 4, 4))


def _fatigue(sec=60):
    rng, n = R(1), int(sec * FS)
    w = np.linspace(0, 1, n)
    lo, hi = (signal.sosfilt(signal.butter(3, b, "bandpass", fs=FS, output="sos"), rng.normal(size=n)) for b in ([25, 60], [90, 180]))
    y, q = 60 * (lo * w + hi * (1 - w)), rng.normal(size=int(5 * FS))
    k = len(q)
    return _cued("emg_fatigue", np.concatenate([q, y, q, y])[:, None], [("hold", k, k + n), ("hold", 2 * k + n, 2 * k + 2 * n)])


def _iaf(sec=120):
    n = int(sec * FS)
    t, rng = np.arange(n) / FS, R(0)
    x = signal.lfilter([1], [1, -.95], rng.normal(0, 3, n)) + 14 * np.sin(2 * np.pi * np.cumsum(9.6 + .3 * np.sin(2 * np.pi * .05 * t)) / FS)
    return _cued("alpha_peak", x[:, None], [("eyes_closed", 0, n)])


def _hrv(sec=330):
    rng, n, t = R(3), int(sec * FS), .5
    x = rng.normal(0, 4, n)
    for i in range(10 ** 6):
        if t > sec - 1:
            break
        if i != 100:  # один пропущенный удар: его интервал исключается
            x[int(t * FS):int(t * FS) + 20] += 300 * np.hanning(20)
        t += .9 + .04 * np.sin(.6 * t) + rng.normal(0, .015)
    return _cued("ecg_hrv", x[:, None], [("ecg", 0, n)])


def _nf(stage):
    """Нейрофидбэк: проверка возможна только после подбора у того же участника."""
    from tests.test_neurofeedback import session
    c = session("nf_calib")
    if stage == "calib":
        return c
    A.analyse(c)
    return session("nf_check", seed=1)


R = np.random.default_rng
KINDS = {
    "alpha": lambda: synth(ALPHA_EXP, *eyes(9, blinks=3)),
    "alpha_short": lambda: synth({**ALPHA_EXP, "id": "eyes_oc", "title": "Глаза: открыты и закрыты"}, *eyes(9, cycles=8, sec=10)),
    "bands": lambda: _bands(R(1)), "blink": lambda: _blink(R(2)), "emg": lambda: _emg(R(3)), "ecg": lambda: _ecg(R(4)), "eog": lambda: _eog(R(5)), "erp": lambda: _erp(R(6)),
    "mi": lambda: _mi("train"), "mi-test": lambda: _mi("test"), "mi-control": lambda: _mi("control"), "hand": lambda: _hand(R(7)),
    "mi_pair": lambda: _pair("calc_lamp"), "mi_pair-lr": lambda: _pair("mi_lamp_lr"), "mi_pair-feet": lambda: _pair("mi_lamp_feet", "train"), "mi_pair-control": lambda: _pair("mi_lamp_lr", "control", 6),
    "screen": _screen, "effort": _effort, "fatigue": _fatigue, "hrv": _hrv, "iaf": _iaf, "nf_calib": lambda: _nf("calib"), "nf_check": lambda: _nf("check"),
}


def _task(p):
    """Задание с ответами: условный участник, запись полной длины."""
    from eeg_studio import offline
    at = list(guides.montages_for(p)[0].names)
    return offline.synthesize_session(p.id, seed=3, positions=(at + [s for s in ("Fz", "Cz", "Pz", "FCz", "Oz", "C3", "C4") if s not in at])[:6])


def _state(p):
    """Спектр, состояния и движение: условный участник, укороченная запись."""
    from tests.test_neuro import record
    return record(p.id)


KINDS.update({p.method: (lambda p=p: _task(p)) for p in library_bio.CATALOG if p.task})
KINDS.update({p.method: (lambda p=p: _state(p)) for p in library_neuro.PROTOCOLS})


@pytest.fixture
def seen(monkeypatch):
    """Тексты страницы и символы, которых нет в шрифте."""
    import warnings
    texts = []
    real = report_image.Page.text
    monkeypatch.setattr(report_image.Page, "text", lambda self, x, y, s, *a, **k: (texts.append(str(s)), real(self, x, y, s, *a, **k))[1])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*[Gg]lyph.*")
        yield texts


def test_every_method_has_a_picture_sample():
    assert {k.split("-")[0] for k in KINDS} == set(A.METHODS)


@pytest.mark.parametrize("kind", KINDS)
def test_report_picture_for_every_method(kind, seen):
    sid = KINDS[kind]()
    r = A.analyse(sid)
    assert r["method"] == kind.split("-")[0]
    png = report_image.draw(sid)
    im = Image.open(io.BytesIO(png))
    assert im.width == 2100 and im.height > 1500 and im.info["EEG-Studio-Report"] == RF.stamp(r["digest"], profiles.get_profile("default")["name"])
    assert len(np.unique(np.asarray(im.convert("L"))[::4, ::4])) > 30  # не пустой лист
    t = "\n".join(seen)
    for need in ("СИНТЕТИЧЕСКИЙ СИГНАЛ", "Цель", "Подключение", "Графики и сравнение условий", "Качество сигнала", "Пригодные и исключённые испытания", "Размер эффекта", "Ограничения",
                 "Что делать дальше", r["verdict"]["title"], "Потеряно отсчётов", "Участник"):
        assert need in t, need
    assert "None" not in t and "nan" not in t and "График сигнала не построен" not in t
    assert report_image.panels(r, {})


# ---------- весь каталог ----------
def _phase(p, x, segs):
    """Запись на первой схеме протокола; у мысленных образов считается этап «представьте»."""
    m = guides.montages_for(p)[0]
    x = x if x.shape[1] == len(m.channels) else np.repeat(x[:, :1], len(m.channels), axis=1) + R(0).normal(0, 1, (len(x), len(m.channels)))
    rec = storage.Recorder({"title": p.title, "source_kind": "simulator", "fs": FS, "n_channels": x.shape[1], "simulated": True, "positions": m.names,
                            "experiment": {"id": p.id, "title": p.title, "paradigm": p.paradigm, "setup": m.stamp(), **({"rare": p.rare} if p.rare else {})}})
    rec.add(x.astype(np.float32))
    for t, (c, a, b) in enumerate(segs):
        for kind, at in (("segment_start", a), ("segment_end", b)):
            rec.add_event({"kind": kind, "phase": "imagine" if p.paradigm == "imagery" else "cue", "trial": t, "class_id": c, "label": c, "sample": int(at)})
    rec.close()
    return rec.id


def _catalog_bands(p):
    k, n = int(3 * FS), 6 * len(p.classes)
    return _phase(p, R(1).normal(0, 9, (n * k, len(guides.montages_for(p)[0].channels))), [(p.classes[i % len(p.classes)].id, i * k, i * k + int(2.6 * FS)) for i in range(n)])


def _like(kind):
    """Сигнал образца KINDS, но с протоколом, схемой и условиями самого протокола."""
    def f(p):
        old = storage.open_session(KINDS[kind]())
        ren = dict(zip(dict.fromkeys(e["payload"].get("class_id") if "payload" in e else e["class_id"] for e in old.events(["segment_start"])), [c.id for c in p.classes]))
        ids, ev = {c.id for c in p.classes}, old.events(["segment_start", "segment_end"])
        get = lambda e: (e.get("payload") or e)["class_id"]
        a, b = ([(get(e), int(e["sample"])) for e in ev if e["kind"] == k] for k in ("segment_start", "segment_end"))
        return _phase(p, old.read().astype(float), [(c if c in ids else ren[c], i, j) for (c, i), (_, j) in zip(a, b)])
    return f


# методика -> запись, на которой у неё есть что нарисовать; новой методике нужна своя строка
def _oddball_rec(p):
    n, step = 80, int(1.2 * FS)
    x = R(2).normal(0, 4, (n * step + int(FS), len(guides.montages_for(p)[0].channels)))
    rare = next(iter(p.rare))
    std = next(c.id for c in p.classes if c.id != rare)
    segs = []
    for i in range(n):
        cls = rare if i % 5 == 4 else std
        a = int(0.4 * FS) + i * step
        segs.append((cls, a, a + int(0.3 * FS)))
        if cls == rare:
            x[a + int(0.28 * FS):a + int(0.42 * FS)] += 12 * np.hanning(int(0.14 * FS))[:, None]
    return _phase(p, x, segs)


def _peak_rec(p):
    n = int(44 * FS)
    t = np.arange(n) / FS
    x = (8 * np.sin(2 * np.pi * 10 * t))[:, None] + R(3).normal(0, 2, (n, len(guides.montages_for(p)[0].channels)))
    return _phase(p, x, [(p.classes[0].id, int(2 * FS), n - int(FS))])


def _mu_rec(p):
    step, k = int(6 * FS), 12
    n = step * k * 2 + int(FS)
    t = np.arange(n) / FS
    ch = len(guides.montages_for(p)[0].channels)
    x = R(4).normal(0, 2, (n, ch))
    segs = []
    for i in range(k * 2):
        cls = p.classes[i % 2].id
        a, b = i * step + int(FS), i * step + int(5 * FS)
        segs.append((cls, a, b))
        amp = 3.0 if "rest" in cls else 0.6
        x[a:b, 0] += amp * np.sin(2 * np.pi * 10 * t[a:b])
    return _phase(p, x, segs)


def _faa_rec(p):
    n = int(44 * FS)
    t = np.arange(n) / FS
    x = R(5).normal(0, 1.5, (n, 2))
    x[:, 0] += 3 * np.sin(2 * np.pi * 10 * t)
    x[:, 1] += 7 * np.sin(2 * np.pi * 10 * t)
    return _phase(p, x, [(p.classes[0].id, int(2 * FS), n - int(FS))])


GEN = {**{k: _like(k) for k in ("alpha", "alpha_short", "blink", "emg", "ecg", "eog", "erp", "hand", "effort", "hrv")}, "bands": _catalog_bands, "mi": lambda p: _mi("test"),
       "mi_pair": lambda p: _pair(p.id), "screen": lambda p: _screen(8), "fatigue": lambda p: _fatigue(36), "iaf": lambda p: _iaf(60), "nf_calib": lambda p: _nf("calib"), "nf_check": lambda p: _nf("check"),
       "oddball": _oddball_rec, "peak": _peak_rec, "mu_erd": _mu_rec, "faa": _faa_rec, **{p.method: _task for p in library_bio.CATALOG if p.task}, **{p.method: _state for p in library_neuro.PROTOCOLS}}


def _solid(ax) -> bool:
    """На оси есть данные, а не только сетка и пороги."""
    data = lambda a: a.get_transform().contains_branch(ax.transData)
    lines = [q for q in ax.lines if len(q.get_xdata()) > 1 and np.isfinite(np.asarray(q.get_ydata(), float)).all() and q.get_transform() == ax.transData]
    bars = [q for c in ax.containers for q in c if getattr(q, "get_height", lambda: 0)()]
    maps = [q for q in ax.images if np.nanstd(np.ma.filled(np.ma.asarray(q.get_array(), float), np.nan)) > 1e-3]  # спектрограмма и карта ритмов: одноцветная картинка — не данные
    return bool(lines or bars or maps or [q for q in ax.collections if data(q) and q.get_paths()])


def _draws(p, sid=None, enough=True) -> None:
    """Запись -> отчёт -> PNG; ошибки — AssertionError с именем протокола."""
    r = A.analyse(sid or GEN[p.method](p))
    assert not enough or (r["metrics"] and r["verdict"]["level"] != "insufficient"), f"{p.id}: {r['verdict']}"
    figs, texts, build, text = [], [], report_image.build, report_image.Page.text
    report_image.build = lambda *a: figs.append((build(*a), a[1])) or figs[-1][0]
    report_image.Page.text = lambda self, x, y, s, *a, **k: (texts.append(str(s)), text(self, x, y, s, *a, **k))[1]
    try:
        png = report_image.draw(r["session"])
    finally:
        report_image.build, report_image.Page.text = build, text
    assert Image.open(io.BytesIO(png)).size[0] > 600
    (f, ex), t = figs[0], "\n".join(texts)
    assert "error" not in ex, f"{p.id}: {ex}"
    assert not re.search(r"\bNone\b|\bnan\b", t), p.id
    if enough:
        assert report_image.panels(r, ex), f"{p.id}: у методики {r['method']} нет графика"
        assert all(map(_solid, f.axes)), f"{p.id}: пустой график"
    assert len(RF.trials(r["session"], r)) > 1 and len(RF.metrics_csv(r, "я")) > 100, p.id


def _worker_setup(root):
    d = Path(root) / str(os.getpid())
    config.DATA_DIR, config.PROFILES_DIR, config.PROFILES_INDEX = d, d / "profiles", d / "profiles.json"
    profiles.ensure_default()
    report_image.SCALE = 0.5  # содержание то же, картинка меньше: каталог проверяется быстрее
    init, wide = report_image.Page.__init__, {}  # ширина одинаковых слов измеряется один раз на процесс, а не на страницу

    def shared(self):
        init(self)
        self.wide = wide
    report_image.Page.__init__ = shared


def _worker(pid, enough):
    p = library.BY_ID[pid]
    try:
        if enough:
            _draws(p)
        else:  # запись остановлена почти сразу
            _draws(p, _phase(p, R(0).normal(0, 9, (int(13 * FS), len(guides.montages_for(p)[0].channels))), [(p.classes[i % len(p.classes)].id, int(i * 2 * FS), int((i * 2 + 1.5) * FS)) for i in range(6)]), False)
    except Exception as e:
        return f"{pid}{'' if enough else ' (мало данных)'}: {type(e).__name__}: {e}"


def test_every_runnable_protocol_of_the_catalog_gets_a_picture(tmp_path):
    """Весь каталог, а не список: новый протокол или методика попадают сюда сами."""
    ps = [p for p in library_bio.CATALOG if not p.blocked]
    jobs = [(p.id, True) for p in ps] + [(q, False) for q in {p.method: p.id for p in ps}.values()]
    with ProcessPoolExecutor(4, multiprocessing.get_context("spawn"), _worker_setup, (str(tmp_path / "w"),)) as ex:
        bad = [e for e in ex.map(_worker, *zip(*jobs)) if e]
    assert not bad, "\n".join(bad)


def test_method_without_a_picture_is_caught(monkeypatch):
    p = replace(library.BY_ID["mi_lr"], id="novel", method="novel")
    monkeypatch.setitem(library.BY_ID, "novel", p)
    monkeypatch.setitem(A.METHODS, "novel", 1)
    monkeypatch.setitem(A.MAIN, "novel", "clean_share")
    monkeypatch.setitem(A.PARAMS, "novel", {})
    monkeypatch.setitem(guides.REPORTS, "novel", "Проверочный отчёт.")
    monkeypatch.setitem(A._FN, "novel", lambda d: {"metrics": {"clean_share": 50.0}, "notes": [], "verdict": ("described", "Есть", "Итог."), "novelty": [1, 2, 3]})
    with pytest.raises(KeyError):
        _draws(p)  # для новой методики не описана запись
    with pytest.raises(AssertionError, match="нет графика"):
        _draws(p, _catalog_bands(p))


def test_pair_words_come_from_the_report():
    def words(kind):
        r = A.analyse(KINDS[kind]())
        ps = report_image.panels(r, {})
        return r, " | ".join([*(f"{q['title']} {q['sub']} {[t for _, t in q.get('legend') or []]}" for q in ps), *report_image.effect(r)]).lower()
    r, t = words("mi_pair")
    assert "тета 4–8 гц над fz" in t and "альфа 8–13 гц" in t and "счёт в уме" in t and not re.search(r"\bмю\b|воображени|движени", t)
    assert "mi_correct" in report_stats.intervals(r)
    for k in ("mi_pair-lr", "mi_pair-control"):
        r, t = words(k)
        assert "правая рука" in t and "левая рука" in t and "поко" not in t and "воображени" not in t, t
        assert "mi_correct" in report_stats.intervals(r)
    r, t = words("effort")
    lo, hi, _ = report_stats.intervals(r)["effort_half"]
    assert lo < r["metrics"]["effort_half"] < hi


def test_curves_of_different_pairs_are_not_put_on_one_scale():
    a, b, c = _pair("mi_lamp_lr"), _pair("mi_lamp_lr", "train"), _phase(library.BY_ID["mi_lamp_feet"], *TP.brain(3, ["mi_rest", "mi_feet"] * 10, ["Cz"], {}))
    for s in (a, b, c):
        A.analyse(s)
    items = lambda *q: [{"profile": "default", "session": s} for s in q]
    assert "правая рука" in compare.compare(items(a, b), False)["curves"]["title"]
    assert compare.compare(items(a, c), False)["curves"] is None


def test_nothing_overflows_the_page():
    """Длинные имена и слова переносятся: ни одна подпись не выходит за край листа."""
    sid = KINDS["bands"]()
    r = {**A.analyse(sid), "title": "Очень длинное название опыта " * 8, "channels": ["Ж" * 60]}
    with report_image.matplotlib.rc_context(report_image.RC):
        f = report_image.build(r, report_image.extras(sid, r) | {"fs": FS}, "Ы" * 64)
        ren = f.canvas.get_renderer()
        w, h = f.canvas.get_width_height()
        # деления за пределами оси matplotlib создаёт, но не рисует: их не считаем
        seen_ticks = lambda ax: [q for lim, at, lab in ((ax.get_xlim(), ax.get_xticks(), ax.get_xticklabels()), (ax.get_ylim(), ax.get_yticks(), ax.get_yticklabels()))
                                 for v, q in zip(at, lab) if min(lim) - 1e-9 <= v <= max(lim) + 1e-9]
        texts = [*f.texts, *(q for ax in f.axes for q in [*seen_ticks(ax), *ax.texts])]
        boxes = [(t.get_text(), *t.get_window_extent(ren).extents.round(1)) for t in texts if t.get_text()]
    assert boxes and not [b for b in boxes if b[1] < 0 or b[2] < 0 or b[3] > w or b[4] > h], (w, h)


def test_deficient_signal_and_missing_quality_module(monkeypatch, seen):
    x, segs = eyes(4, cycles=1)
    sid = synth(ALPHA_EXP, x * 0, segs)
    assert report_image.draw(sid)[:4] == b"\x89PNG" and any("проверить контакт" in t for t in seen)
    from eeg_studio import sigdiag
    before = RF.stamp("x", "y")
    fake = lambda x, fs, names, breaks, **k: {"common": True, "titles": {"ok": "Хорошо", "flat": "Проверочная пометка"}, "channels": [
        {"name": n, "no_contact_pct": 40.0, "shares": {"ok": 60.0, "flat": 40.0}, "spans": [{"a": 0, "b": 30, "state": "ok"}, {"a": 30, "b": 50, "state": "flat"}]} for n in names]}
    for k, v in (("VERSION", sigdiag.VERSION + 1), ("summary", fake)):
        monkeypatch.setattr(sigdiag, k, v)
    assert report_image.draw(sid)[:4] == b"\x89PNG" and any("проверочная пометка — 40 %" in t for t in seen) and RF.stamp("x", "y") != before  # с модулем прежние картинки перерисуются


# ---------- неопределённость ----------
def test_intervals_come_only_from_report_repeats():
    lo, hi = report_stats.wilson(30, 40)
    assert lo == pytest.approx(0.598, abs=1e-3) and hi == pytest.approx(0.858, abs=1e-3)
    r = A.analyse(KINDS["mi-test"]())
    ci = report_stats.intervals(r)
    assert ci["mi_correct"][0] < r["metrics"]["mi_correct"] <= ci["mi_correct"][1] and str(len(r["scores"])) in ci["mi_correct"][2]
    assert "mi_correct" not in report_stats.intervals({**r, "metrics": {**r["metrics"], "mi_correct": 51.3}})  # чужие испытания интервала не дают
    a = A.analyse(KINDS["alpha"]())
    lo, hi, _ = report_stats.intervals(a)["alpha_ratio"]
    assert lo < a["metrics"]["alpha_ratio"] < hi
    assert report_stats.intervals(A.analyse(KINDS["ecg"]())) == {}


# ---------- создание файла ----------
def _wait(f, sec=60):
    t = time.time()
    while not (v := f()) and time.time() - t < sec:
        time.sleep(0.1)
    return v


def test_old_recordings_get_pictures_by_themselves_and_not_while_recording(monkeypatch):
    for k, v in (("AUTOSTART", True), ("START_S", 0.2), ("SETTLE_S", 0.2), ("PAUSE_S", 0.1), ("IDLE_S", 0.5)):
        monkeypatch.setattr(RF, k, v)
    spawn = RF.spawn  # проверяется очередь, а не скорость: с пониженным приоритетом на занятой машине рисование почти не получает процессора
    monkeypatch.setattr(RF, "spawn", lambda args, module="eeg_studio.report_image", low=True: spawn(args, module, low=False))
    old, second = synth(ALPHA_EXP, *eyes(9)), synth(ALPHA_EXP, *eyes(4, seed=2))  # до запуска студии, без отчётов
    res = config.PROFILE_DIR / "results"
    c, app = _client()
    im = app.state.images
    state = {"busy": True}
    real = im.busy
    im.busy = lambda: state["busy"] or real()
    with c:
        time.sleep(2.5)
        assert not list(res.glob("*.png"))
        assert c.get(f"/api/results/{old}/image", headers=_hdr()).status_code == 409
        state["busy"] = False
        assert _wait(lambda: len(list(res.glob("*.png"))) == 2, 300)
        assert {f.name for f in res.glob("*.png")} == {f"{s}.alpha.v2.png" for s in (old, second)}
        assert not list(res.glob("*.tmp"))
        f = res / f"{old}.alpha.v2.png"
        assert RF.stamp_of(f) == RF.stamp(A.analyse(old)["digest"], profiles.get_profile("default")["name"])
        # удалённая запись забирает изображение с собой
        assert c.delete(f"/api/sessions/{second}", headers=_hdr()).status_code == 200
        assert _wait(lambda: not (res / f"{second}.alpha.v2.png").exists(), 10)


def test_recording_state_blocks_drawing():
    c, app = _client()
    im = app.state.images
    with c:
        assert not im.busy()
        app.state.hub.recorder = object()
        try:
            assert im.busy()
        finally:
            app.state.hub.recorder = None


def test_drawing_stops_when_recording_starts():
    sid = KINDS["alpha"]()
    c, app = _client()
    im = app.state.images
    with c:
        n = {"i": 0}

        def busy():
            n["i"] += 1
            return n["i"] > 2  # запись началась уже во время рисования
        im.busy = busy
        assert c.get(f"/api/results/{sid}/image", headers=_hdr()).status_code == 409
    assert not list((config.PROFILE_DIR / "results").glob("*.png*"))


def _pythons(where: str) -> list[str]:
    """Номера живых процессов Python (замороженные тоже) по условию PowerShell."""
    q = f"Get-CimInstance Win32_Process | ? {{ $_.Name -like 'python*' -and ({where}) }} | % {{ $_.ProcessId }}"
    r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True, errors="replace", timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def _left(mark: str) -> list[str]:
    return _pythons(f"$_.CommandLine -like '*{mark}*'")


@pytest.mark.skipif(sys.platform != "win32", reason="оболочка venv есть только в Windows")
def test_killed_drawing_leaves_no_processes():
    """Рисует сам запущенный процесс: оболочка venv создала бы дочерний, и kill() до него не дошёл бы."""
    mark = f"kill-{uuid.uuid4().hex}"
    p = RF.spawn(["default", mark, "png", "x"])  # такой записи нет: программа загрузится целиком и выйдет с кодом 3
    looks = 0
    while p.poll() is None:
        kids = _pythons(f"$_.ParentProcessId -eq {p.pid}")
        if kids:
            p.wait(60)
        assert not kids, "рисует дочерний процесс, а не запущенный"
        looks += 1
    p.communicate()
    assert p.returncode == 3 and looks
    for i in range(20):
        p = RF.spawn(["default", mark, "png", "x"])
        time.sleep(i * 0.02)
        p.kill()
        p.communicate()
    assert _left(mark) == []


@pytest.mark.skipif(sys.platform != "win32", reason="список процессов берётся у Windows")
@pytest.mark.parametrize("by_button", [False, True])
def test_closing_the_studio_stops_drawing(monkeypatch, by_button):
    for k, v in (("AUTOSTART", not by_button), ("START_S", 0.0)):
        monkeypatch.setattr(RF, k, v)
    started, real = [], RF.spawn
    monkeypatch.setattr(RF, "spawn", lambda a, **k: started.append(real(a, **k)) or started[-1])
    sid = KINDS["alpha"]()
    A.analyse(sid)

    async def go():
        im = RF.Images(SimpleNamespace(recorder=None, activity=None))
        im.start()
        t = asyncio.create_task(im.make(sid)) if by_button else None
        while not started:
            await asyncio.sleep(0.01)
        t0 = time.monotonic()
        await im.stop()
        assert time.monotonic() - t0 < 30  # под полной нагрузкой Windows завершает процесс до 16 с; что рисование прервано, видно по отсутствию картинки ниже
        if t:
            with pytest.raises(RF.Busy):
                await t
    asyncio.run(asyncio.wait_for(go(), 60))
    assert len(started) == 1 and started[0].poll() is not None
    assert _left(sid) == []
    assert not list((config.PROFILE_DIR / "results").glob("*.png*"))


def test_pdf_does_not_wait_for_the_picture_queue(monkeypatch):
    """PDF ждёт человек: картинка из очереди прерывается, уступает и рисуется после него."""
    for k, v in (("AUTOSTART", True), ("START_S", 0.0), ("SETTLE_S", 0.1)):
        monkeypatch.setattr(RF, k, v)
    calls = []

    def fake(a, low=True):
        calls.append((a[2], low))
        code = "import time; time.sleep(50)" if len(calls) == 1 else "import sys, pathlib; pathlib.Path(sys.argv[1]).write_bytes(b'x')"
        return subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-c", code, a[3]], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    monkeypatch.setattr(RF, "spawn", fake)
    sid = KINDS["alpha"]()
    A.analyse(sid)

    async def go():
        im = RF.Images(SimpleNamespace(recorder=None, activity=None))
        im.start()
        while not calls:
            await asyncio.sleep(0.01)
        assert await im.pdf(sid) == b"x"
        while len(calls) < 3:
            await asyncio.sleep(0.05)
        await im.stop()
        assert not im.failed and not im.asked
    asyncio.run(asyncio.wait_for(go(), 45))
    assert calls[:3] == [("png", True), ("pdf", False), ("png", True)]


def test_picture_follows_the_report_and_renderer(monkeypatch):
    x, segs = eyes(5)
    sid = synth({k: v for k, v in ALPHA_EXP.items() if k != "setup"}, x, segs)
    root, m = config.PROFILE_DIR, "alpha"
    who = profiles.get_profile("default")["name"]
    A.analyse(sid)
    assert RF.fresh(root, sid, m, who) is None
    f = RF.png_path(root, sid, m)
    report_image.write(report_image.draw(sid), f)
    assert RF.fresh(root, sid, m, who) == f and RF.fresh(root, sid, m, "Другое имя") is None
    A.add_setup(sid, "eeg1_forehead")
    A.analyse(sid, force=True)
    assert RF.fresh(root, sid, m, who) is None  # отчёт изменился
    report_image.write(report_image.draw(sid), f)
    monkeypatch.setattr(RF, "RENDERER", RF.RENDERER + 1)
    assert RF.fresh(root, sid, m, who) is None


def test_downloads_names_and_profile_isolation():
    c, _ = _client()
    with c:
        sid = KINDS["mi-test"]()
        p = c.get(f"/api/results/{sid}/image", headers=_hdr())
        assert p.status_code == 200 and p.content[:4] == b"\x89PNG" and f'filename="eeg-{sid}.mi.v4.png"' in p.headers["content-disposition"]
        assert c.get(f"/api/results/{sid}", headers=_hdr()).json()["image"]
        assert c.get(f"/api/results/{sid}/image").status_code == 403
        assert c.get(f"/api/results/{sid}/pdf", headers=_hdr()).content[:5] == b"%PDF-"
        t = c.get(f"/api/results/{sid}/csv?part=trials", headers=_hdr()).content.decode("utf-8-sig").splitlines()
        assert len(t) == 41 and "Решение модели" in t[0]
        t = c.get(f"/api/results/{sid}/csv", headers=_hdr()).content.decode("utf-8-sig")
        assert "Верных решений" in t and "по 39 заданиям" in t  # одно задание забрало моргание
        assert c.get(f"/api/results/{sid}/csv?part=x", headers=_hdr()).status_code == 400
        b = c.post("/api/profiles", json={"name": "Другой"}, headers=_hdr()).json()["profile"]["id"]
        w = c.post("/api/profiles/switch", json={"id": b}, headers=_hdr())
        assert w.status_code == 200, w.text
        for u in ("image", "pdf", "csv"):
            assert c.get(f"/api/results/{sid}/{u}", headers=_hdr()).status_code == 404
        assert c.get("/api/results/..%2F..%2Fx/image", headers=_hdr()).status_code == 404


def test_csv_is_safe_for_excel():
    r = {"title": "=cmd|'x'!A0", "session": "s", "started": 0, "source_kind": "simulator", "method": "alpha", "version": 2, "verdict": {"title": "+1"}, "metrics": {"rel_open": -5.5}}
    t = RF.metrics_csv(r, '@имя "в" кавычках').decode("utf-8-sig")
    assert '"\'=cmd' in t and '"\'@имя ""в""' in t and '"\'+1"' in t and '"-5,5"' in t


# ---------- сравнение ----------
def _started(sid, t):
    p = config.SESSIONS_DIR / sid / "meta.json"
    m = json.loads(p.read_text("utf-8"))
    p.write_text(json.dumps({**m, "started": t}), "utf-8")


def test_compare_warns_and_never_mixes_sources():
    c, _ = _client()
    post = lambda items, **k: c.post("/api/compare", json={"items": items, **k}, headers=_hdr())
    it = lambda s, p="default": {"profile": p, "session": s}
    with c:
        a, b = synth(ALPHA_EXP, *eyes(9)), synth(ALPHA_EXP, *eyes(4, seed=1))
        _started(b, 1766000000)
        oz = synth({**ALPHA_EXP, "setup": guides.OZ.stamp()}, *eyes(5, seed=2))
        real = synth(ALPHA_EXP, *eyes(5, seed=3), source_kind="device", simulated=False)
        for s in (a, b, oz, real):
            A.analyse(s)
        r = post([it(a), it(b)]).json()
        assert [x["session"] for x in r["rows"]] == [b, a] and "abs_open" in r["metrics"] and len(r["curves"]["series"]) == 2
        assert any("Дни разные" in w for w in r["warnings"]) and not any("Схемы" in w for w in r["warnings"])
        r = post([it(a), it(oz)]).json()
        assert any("Схемы подключения разные" in w for w in r["warnings"]) and "abs_open" not in r["metrics"] and r["curves"] is None
        q = post([it(a), it(real)])
        assert q.status_code == 400 and "нельзя" in q.json()["detail"]
        assert post([it(a)]).status_code == 400 and post([it(a), it("нет")]).status_code == 404
        # чужие отчёты: только по явному выбору
        p2 = c.post("/api/profiles", json={"name": "Анна"}, headers=_hdr()).json()["profile"]["id"]
        c.post("/api/profiles/switch", json={"id": p2}, headers=_hdr())
        s2 = synth(ALPHA_EXP, *eyes(6, seed=5))
        A.analyse(s2)
        assert {x["profile"] for x in c.get("/api/compare", headers=_hdr()).json()["rows"]} == {p2}
        assert post([it(s2, p2), it(a)]).status_code == 404
        r = post([it(s2, p2), it(a)], people=True).json()
        assert any("Участники разные" in w for w in r["warnings"]) and r["curves"] is None and "abs_open" not in r["metrics"]


# ---------- дневник ----------
def test_diary_lives_with_the_profile():
    c, _ = _client()
    post = lambda **d: c.post("/api/diary", json=d, headers=_hdr())
    with c:
        sid = synth(ALPHA_EXP, *eyes(4))
        dg = A.analyse(sid)["digest"]
        assert post(day="2026-12-01", sleep_h="7.5", feel=4, note="<b>кофе</b>").status_code == 200
        assert post(day="2026-12-01", session=sid, caffeine=2).status_code == 200
        assert post(day="2026-12-01", sleep_h=6).json()["entry"]["sleep_h"] == 6  # замена, а не вторая отметка
        e = c.get("/api/diary", headers=_hdr()).json()["entries"]
        assert len(e) == 2 and A.analyse(sid, force=True)["digest"] == dg
        for bad in ({"day": "2026-13-01", "feel": 3}, {"day": "2999-01-01", "feel": 3}, {"day": "2026-12-01", "sleep_h": 30}, {"day": "2026-12-01", "feel": 2.5}, {"day": "x"}, {"day": "2026-12-01", "sleep_h": "nan"}):
            assert post(**bad).status_code == 400, bad
        assert post(day="2026-12-01", session="чужая", feel=1).status_code == 404
        name = backup.create()["name"]
        pid = backup.restore(name)["profile_id"]
        assert len(diary.entries(config.PROFILES_DIR / pid)) == 2
        c.post("/api/profiles/switch", json={"id": pid}, headers=_hdr())
        assert len(c.get("/api/diary", headers=_hdr()).json()["entries"]) == 2
        assert post(day="2026-12-01").json()["entry"] is None  # пустая форма убирает отметку
        i = c.get("/api/diary", headers=_hdr()).json()["entries"][0]["id"]
        assert c.delete(f"/api/diary/{i}", headers=_hdr()).status_code == 200 and c.delete(f"/api/diary/{i}", headers=_hdr()).status_code == 404
        c.post("/api/profiles/switch", json={"id": "default"}, headers=_hdr())
        assert len(c.get("/api/diary", headers=_hdr()).json()["entries"]) == 2
        assert c.delete(f"/api/profiles/{pid}", headers=_hdr()).status_code == 200 and not (config.PROFILES_DIR / pid).exists()
