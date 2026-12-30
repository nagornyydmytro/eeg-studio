"""Цепочка каждого протокола каталога на синтетике: описание, электроды, подготовка, стимулы, голос, запись, обработка, статистика, графики, отчёт и три исхода.

Отдельный запуск с таблицей: python -m tests.chain [протокол ...] [--out папка]. Сигналы здесь условные: проверяется программа, а не физиология."""
from __future__ import annotations

import asyncio
import io
import json
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image
from scipy import signal

from eeg_studio import analysis as A
from eeg_studio import advice, config, i18n, offline, profiles, report_files, report_image, report_stats, stimuli, storage, studies, voice
from eeg_studio.experiments import engine, guides, library, library_bio

sys.path.insert(0, str(Path(__file__).parent))  # часть тестов импортирует соседей без имени пакета
from tests import test_mi_lamp as ML
from tests import test_neurofeedback as NF
from tests import test_paradigms as TP
from tests import test_report_files as RP
from tests.test_catalog_complete import row

FS = 500.0
CATALOG = library_bio.CATALOG
STAGES = ("description", "electrodes", "preparation", "stimuli", "voice", "recording", "processing", "statistics", "figures", "png", "pdf", "export", "positive", "negative", "inconclusive")
OUTCOMES = ("positive", "negative", "inconclusive")
# Известные расхождения: пусто — все найденные этой проверкой исправлены. Строку, которая перестала падать, нужно убрать, иначе проверка скажет об этом
OPEN = {}
CYR = re.compile(r"[А-Яа-яЁё]")
BACK, FRONT, CENTRE = ("O1", "Oz", "O2", "P3", "Pz", "P4"), ("Fz", "F3", "F4"), ("C3", "Cz", "C4")
BANDS = {"theta": (4, 8), "alpha": (8.5, 12.5), "beta": (15, 28)}

# Что меняется в сигнале при известном эффекте: {класс: [(ритм, электроды или None — все, во сколько раз мощность)]}
EFFECT = {
    "alpha": {"eyes_closed": [("alpha", None, 5.0)]}, "asymmetry": {c: [("alpha", ("F4",), 2.0)] for c in ("eyes_open", "eyes_closed")},
    "workload": {"ld_calc": [("theta", FRONT, 2.5), ("alpha", BACK, 0.4)]}, "calm_focus": {"cf_calm": [("alpha", BACK, 2.5)]}, "breath": {"br_slow": [("alpha", BACK, 2.5)]},
    "recall_mood": {"rm_nice": [("alpha", ("F4",), 0.35)]}, "hand": {"hand_right": [("alpha", ("C3",), 0.3), ("beta", ("C3",), 0.4)]},
    "mu_mirror": {c: [("alpha", ("C3", "C4"), 0.3), ("beta", ("C3", "C4"), 0.4)] for c in ("mm_own", "mm_watch", "mm_imagine")},
    "move_beta": {"mv_ready": [("beta", CENTRE, 0.3)], "mv_go": [("beta", CENTRE, 0.3)]},
}
EFFECT.update({k: EFFECT["alpha"] for k in ("alpha_short", "alpha_react", "rest_profile")})
# Допустимый вывод: (эффект есть, эффекта нет). Методики, которые только описывают сигнал, вывода об эффекте не дают ни в одном случае; у них сверяются сами числа (_facts)
D = ("described",)
VERDICT = {"bands": (D, D), "erp": (D, D), "asymmetry": (D + ("weak",), D + ("weak",)), "ecg": (D, ("insufficient",)), "hrv": (D, ("insufficient",)), "cog_stop": (D, D), "cog_fatigue": (D, D)}
OLD = {"mi", "mi_pair", "screen", "nf_calib", "nf_check"}  # у этих методик запись своя, зерно не выбирается
COMMON = (("clear",), ("absent", "weak"))


class Broken(AssertionError):
    pass


def need(ok, what: str) -> None:
    if not ok:
        raise Broken(what)


# ---------------------------------------------------------------- ход записи: настоящий движок в условном времени
def run(p, seed: int = 1) -> list[dict]:
    """События движка от начала до конца; часы условные, поэтому полная запись проходит за доли секунды."""
    now, out = [0.0], []

    async def nap(s):
        now[0] += s
    fake = SimpleNamespace(sleep=nap, iscoroutine=asyncio.iscoroutine, CancelledError=asyncio.CancelledError, create_task=asyncio.create_task)
    with mock.patch.object(engine, "asyncio", fake), mock.patch.object(engine, "time", SimpleNamespace(perf_counter=lambda: now[0])):
        r = engine.Runner(p, lambda e: out.append({**e, "t": now[0]}), seed=seed)
        asyncio.run(r._run())
    need(r.finished and out[-1]["kind"] == "finished", "движок не дошёл до конца")
    need(abs(now[0] - r.total) < 0.03 * len(r.segments) + 1, f"длительность {now[0]:.0f} с вместо {r.total:.0f} с")
    return out


def _segments(events: list[dict]) -> list[dict]:
    segs, open_ = [], None
    for e in events:
        if e["kind"] == "segment_start":
            open_ = e
        elif e["kind"] == "segment_end":
            segs.append({"phase": e["phase"], "trial": e["trial"], "cls": e["class_id"], "a": int(open_["t"] * FS), "b": int(e["t"] * FS)})
    return segs


# ---------------------------------------------------------------- условный сигнал
def _pink(n, ch, rng):
    x = signal.lfilter([1], [1, -0.97], rng.normal(size=(n, ch)), axis=0)
    return 9 * x / x.std()


def _band(n, band, ch, rng):
    y = signal.sosfiltfilt(signal.butter(2, band, "bandpass", fs=FS, output="sos"), rng.normal(size=(n, ch)), axis=0)
    return y / y.std(axis=0)


def _bump(x, at, width_s, amp):
    k = int(width_s * FS)
    if 0 <= at and at + k <= len(x):
        x[at:at + k] += amp * np.hanning(k).reshape(-1, *[1] * (x.ndim - 1))


def _signal(p, names, segs, n, there: bool, rng) -> tuple[np.ndarray, dict]:
    """Сигнал с известным эффектом (there) или без него. Ответ: отсчёты и оценки звуков."""
    m, ch, marks = p.method, len(names), {}
    task = [s for s in segs if s["phase"] in engine.TASK_PHASES]
    if m in ("emg", "effort", "fatigue"):
        force = {"grip": 60, "effort_max": 100, "effort_half": 50, "hold": 60}
        lo, hi, x = _band(n, (25, 60), ch, rng), _band(n, (90, 180), ch, rng), 3 * rng.normal(size=(n, ch))
        for s in task:
            w = np.linspace(0, 1, s["b"] - s["a"])[:, None] if there and m == "fatigue" else 0.5
            x[s["a"]:s["b"]] += (force.get(s["cls"], 0) if there or m == "fatigue" else 20) * (lo[s["a"]:s["b"]] * w + hi[s["a"]:s["b"]] * (1 - w))
        return x, marks
    if m in ("ecg", "hrv"):
        x, t = 4 * rng.normal(size=(n, ch)), 0.5
        while there and t < n / FS - 1:
            _bump(x, int(t * FS), 0.04, 300)
            t += 0.9 + 0.04 * np.sin(0.6 * t) + rng.normal(0, 0.015)
        return x, marks
    if m in ("eog", "blink", "erp"):
        x = (3 if m == "erp" else 5) * rng.normal(size=(n, ch)) + (0 if m == "eog" else 0.3 * _pink(n, ch, rng))
        for s in task:
            if m == "blink" and there:
                _bump(x, s["a"] + int(0.4 * FS), 0.3, 200)
            elif m == "eog" and there:
                _bump(x, s["a"] + int(0.2 * FS), 0.6, 120 if s["cls"] in ("eye_left", "eye_up") else -120)
            elif m == "erp":
                _bump(x, s["a"] + int(0.1 * FS), 0.2, -30 if there and s["cls"] in p.rare else -10)
        return x, marks
    if m == "iaf":
        t = np.arange(n) / FS
        return _pink(n, ch, rng) + (14 * np.sin(2 * np.pi * np.cumsum(9.6 + 0.3 * np.sin(2 * np.pi * 0.05 * t)) / FS)[:, None] if there else 0), marks
    x = 2000 + _pink(n, ch, rng)
    eff = EFFECT.get(m, {}) if there else {}
    for band, lim in BANDS.items():
        g, amp = np.ones((n, ch)), {"theta": 5.0, "alpha": 8.0, "beta": 4.0}[band]
        for s in task:
            for b, sites, k in eff.get(s["cls"], []):
                if b == band:
                    g[s["a"]:s["b"], [i for i, c in enumerate(names) if sites is None or c in sites]] = k
            if m == "quiet_rest" and there and band == "alpha":
                g[s["a"]:s["b"]] = 5 * np.exp(-np.arange(s["b"] - s["a"]) / FS / 200)[:, None]
            if m == "sound_rating" and band == "alpha":
                z = int(rng.integers(3))
                marks[s["trial"]] = ("no", "unsure", "yes")[z]
                g[s["a"]:s["b"]] = (1, 4, 9)[z] if there else 1
            if m == "move_beta" and there and band == "beta" and s["cls"] == "mv_go":
                g[s["a"] + int(1.2 * FS):s["b"]] = 4.0
        x += amp * np.sqrt(g) * _band(n, lim, ch, rng)
    return x, marks


def _save(p, mt, segs, n, x, marks) -> str:
    rec = storage.Recorder({"title": p.title, "source_kind": "simulator", "fs": FS, "n_channels": x.shape[1], "simulated": True, "positions": list(mt.names),
                            "experiment": {**studies.experiment_stamp(p), "setup": mt.stamp()}})
    rec.add(x[:n].astype(np.float32))
    for s in segs:
        if s["a"] < n:
            e = {"phase": s["phase"], "trial": s["trial"], "class_id": s["cls"], "label": s["cls"] or s["phase"]}
            rec.add_event({**e, "kind": "segment_start", "sample": s["a"]})
            if s["phase"] == "rest" and s["trial"] - 1 in marks:
                rec.add_event({**e, "kind": "user_confirm", "sample": s["a"], "payload": {"value": marks[s["trial"] - 1]}})
            rec.add_event({**e, "kind": "segment_end", "sample": min(s["b"], n)})
    rec.close()
    return rec.id


def _special(p, outcome: str):
    """Опыты, где вывод делает модель, обученная на прежней записи: запись строит их собственная проверка."""
    there, few = outcome == "positive", outcome == "inconclusive"
    m = p.method
    if m == "mi":
        model = ML.M.fit([ML.rec(1)])
        return ML.save(ML.rec(2, erd=0.6 if there else 0.0, per_class=3 if few else 20), "test", model=model, attempt=1, alpha=ML.M.alpha_for(1), rule={"used_after": ML.M.USED_AFTER, "eyes": ML.M.GUARD_P})
    if m == "mi_pair":
        with mock.patch.dict(TP.EFFECT, {}):
            real = TP.stage
            with mock.patch.object(TP, "stage", lambda *a, **k: real(*a, **{**k, **({} if there else {"effect": {}})})):
                return RP._pair(p.id, n=3 if few else 20)
    if m == "screen":
        return TP.screen(1, {"calc": {("Fz", "theta"): 1.8, ("Pz", "mu"): .4}} if there else {})[1] if not few else RP._screen(1)
    if m == "nf_calib":
        return NF.session("nf_calib", obey=there, short=6 if few else None)
    A.analyse(NF.session("nf_calib"))
    return NF.session("nf_check", seed=1, obey=there, short=6 if few else None)


def make(p, outcome: str, seed: int = 1, montage=None) -> str:
    """Запись протокола с заданным исходом: эффект есть, эффекта нет, запись прервана почти сразу."""
    if p.method in ("mi", "mi_pair", "screen", "nf_calib", "nf_check"):
        r = _special(p, outcome)
        return r["session"] if isinstance(r, dict) else r
    mt = montage or guides.montages_for(p)[0]
    there = outcome != "negative"
    if p.task:
        spare = [s for s in ("Fz", "Cz", "Pz", "FCz", "Oz", "C3", "C4", "O1", "O2") if s not in mt.names]
        over = {"trials_per_class": 1} if outcome == "inconclusive" else None
        return offline.synthesize_session(p.id, seed=seed + 2, positions=[*mt.names, *spare][:6], effect=float(there), setup=mt.stamp(), overrides=over)
    segs = _segments(run(p, seed)) if not p.blocked else [{"phase": s.phase, "trial": s.trial, "cls": s.class_id, "a": 0, "b": 0, "dur": s.dur} for s in engine.build_timeline(p, random.Random(seed), {}) if s.phase != "done"]
    if p.blocked:
        t = 0
        for s in segs:
            s["a"], s["b"] = t, (t := t + int(s["dur"] * FS))
    n = segs[-1]["b"]
    x, marks = _signal(p, mt.names, segs, n, there, np.random.default_rng(seed))
    if outcome == "inconclusive":
        n = max(int(5 * FS), next(s["a"] for s in segs if s["phase"] in engine.TASK_PHASES) + int(3.5 * FS))  # остановлена в начале первого задания
    return _save(p, mt, segs, n, x, marks)


# ---------------------------------------------------------------- проверки этапов
def _english(x, where: str) -> None:
    if isinstance(x, str):
        t = i18n.tr(x, "en")
        need(not CYR.search(t), f"{where}: нет перевода «{t[:90]}»")
    elif isinstance(x, dict):
        for v in x.values():
            _english(v, where)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _english(v, where)


def description(p):
    miss = [k for k, v in row(p).items() if not v and k not in ("схема", "типы электродов", "переключатели", "число каналов", "время подготовки")]
    need(not miss, f"нет {miss}")
    _english([guides.guide(p), p.title, p.summary, p.instruction, [c.label for c in p.classes]], "описание")


def electrodes(p):
    ms = guides.montages_for(p)
    need(ms, "нет схемы")
    for m in ms:
        need(0 < len(m.channels) <= 6 and len(m.names) == len(m.channels) == len(set(m.channels)), f"{m.id}: каналы")
        need(set(m.switches.values()) <= {"A", "CN"} and len(m.switches) == len(m.channels), f"{m.id}: переключатели")
        used = [e for e in m.electrodes if e.get("channel") is not None and e["role"] == "plus"]
        need(sorted(e["channel"] for e in used) == sorted(m.channels), f"{m.id}: у канала нет своего электрода")
        pins = [e["pin"] for e in m.electrodes if e.get("pin")]
        need(len(pins) == len(set(pins)), f"{m.id}: один вход занят дважды")
        need(all(e.get("site") for e in m.electrodes), f"{m.id}: место не названо")


def preparation(p):
    g = guides.guide(p)
    need(all(m["prep_min"] >= 5 and m["electrodes"] for m in g["montages"]) and g["electrode_type"] and g["conduct"], "нет подготовки")
    if not p.blocked:
        from eeg_studio.mi_switch import STAGES as LAMP
        t = sum(s.dur for o in ([{k: q[k] for k in ("trials_per_class", "cue_s")} for q in LAMP.values()] if p.staged else [{}]) for s in engine.build_timeline(p, random.Random(1), o))
        need(abs(t - g["timing"]["record_s"]) < 0.1 * t + 5, f"карточка обещает {g['timing']['record_s']:.0f} с, запись идёт {t:.0f} с")


def stimulus(p):
    for c in p.classes:
        if c.glyph and ":" in str(c.glyph):
            s = stimuli.validate(c.glyph)
            if s.audio:
                need(stimuli.audio_safe(stimuli.render_audio(c.glyph))["safe"], f"{c.id}: звук")
            elif not p.blocked:
                need(stimuli.flash_safe(stimuli.visual_luminance_track(c.glyph), 30)["safe"], f"{c.id}: мерцание")
    for s in engine.build_timeline(p, random.Random(1), {}):
        it = s.item or {}
        for spec in {it.get("a")} - {None, ""}:
            need(stimuli.audio_safe(stimuli.render_audio(spec))["safe"], spec)
        for spec in {it.get("v")} - {None, ""}:
            stimuli.validate(spec)
        _english([s.cue, s.shown], "экран") if isinstance(s.shown, (str, type(None))) else _english(s.cue, "экран")


def spoken(p):
    need(voice.about(p)["text"], "нет ни голоса, ни причины")
    if not voice.cueable(p):
        return
    with i18n_en():
        miss = {f["text"] for f in voice.plan()["missing"]}
        own = {f["text"] for f in voice.phrases() if p.id in f["used"]}
        need(own, "нет ни одной фразы")
        need(not own & miss, f"нет готового английского файла: {sorted(own & miss)[:3]}")


def i18n_en():
    name = next(k for k, v in vars(i18n).items() if isinstance(v, type) and hasattr(v, "__enter__") and v.__module__ == i18n.__name__)
    return getattr(i18n, name)("en")


def recording(p, sid):
    if p.blocked:
        try:
            engine.Runner(p, lambda e: None)
        except PermissionError:
            return
        raise Broken("закрытый опыт запустился")
    ev = run(p)
    a, b = ([e for e in ev if e["kind"] == k] for k in ("segment_start", "segment_end"))
    need(len(a) == len(b) + 1 and a[-1]["phase"] == "done", "этапы не закрыты")
    r = storage.open_session(sid)
    need(r.meta["status"] in ("complete", "closed", "ok") or r.meta.get("n_samples"), "запись не закрыта")
    n = len(r.read())
    ev = r.events(["segment_start", "segment_end"])
    need(n and all(0 <= int(e["sample"]) <= n for e in ev) and sum(e["kind"] == "segment_start" for e in ev) == sum(e["kind"] == "segment_end" for e in ev), "разметка не совпадает с сигналом")


def processing(p, r):
    need(r["verdict"]["level"] != "insufficient" and r["metrics"], f"{r['verdict']}")
    main = r["metrics"].get(r["main"])
    need(main is not None and np.isfinite(main), f"главный показатель {r['main']} не посчитан")
    need(r["method"] in A.METHODS and r["channels"] and r["quality"]["channels"], "нет каналов или качества")
    need(A.fingerprint(A.analyse(r["session"], force=True, save=False)) == A.fingerprint(r), "повторный расчёт дал другое")


def statistics(p, r) -> str:
    """Числа без пустот, интервалы содержат своё значение. Ответ: есть ли у методики интервал или проверка."""
    json.dumps(r, allow_nan=False)
    for k in r["metrics"]:
        need(k in A.METRICS, f"показатель {k} без подписи")
    e = r.get("epochs") or {}
    if e:
        need(e["total"] > 0 and 0 <= e["clean"] <= e["total"], "счёт пригодных испытаний")
    for s in r.get("stats") or []:
        need(s["ci"] is None or s["value"] is None or s["ci"][0] <= s["value"] <= s["ci"][1], f"{s['id']}: значение вне интервала")
        need(s["p"] is None or 0 < s["p"] <= 1, f"{s['id']}: p")
        need(s["n"], f"{s['id']}: без числа испытаний")
    ci = report_stats.intervals(r)
    for k, v in ci.items():
        need(v[0] - 1e-6 <= r["metrics"][k] <= v[1] + 1e-6, f"{k}: значение вне интервала")
    return "inference" if ci or any(s["ci"] or s["p"] for s in r.get("stats") or []) else "description"


def page(r, fmt: str, english: bool) -> tuple[bytes, list]:
    figs, texts, build, text = [], [], report_image.build, report_image.Page.text
    with mock.patch.object(report_image, "build", lambda *a: figs.append((build(*a), a[1])) or figs[-1][0]), \
            mock.patch.object(report_image.Page, "text", lambda self, x, y, s, *a, **k: (texts.append(str(s)), text(self, x, y, s, *a, **k))[1]):
        if english:
            with i18n_en():
                data = report_image.draw(r["session"], fmt)
        else:
            data = report_image.draw(r["session"], fmt)
    need("error" not in figs[0][1], f"кривые не построены: {figs[0][1].get('error')}")
    t = "\n".join(texts)
    need(not re.search(r"\bNone\b|\bnan\b|\binf\b", t), "пустое значение в тексте отчёта")
    if english:
        who = profiles.get_profile(config.ACTIVE_PROFILE_ID)["name"]
        for q in texts:
            _english(q.replace(who, ""), "отчёт")
    return data, figs[0]


def _facts(p, r, there: bool) -> None:
    """У описательных методик верны ли сами числа: эффект виден там, где он заложен, и не виден там, где его нет."""
    m = r["metrics"]
    if p.method == "bands":
        t = {q["cls"]: q["rel"]["alpha"] for q in r["table"]}
        on = p.classes[-1].id if len(p.classes) > 1 else p.classes[0].id
        off = [v for k, v in t.items() if k != on]
        if off:
            need(t[on] > 1.12 * max(off) if there else max(t.values()) < 1.12 * min(t.values()), f"доля альфы {t}")
    elif p.method == "asymmetry":
        need(abs(m["fa_front"] - (np.log(2) if there else 0)) < 0.2, f"асимметрия {m['fa_front']}")
    elif p.method == "fatigue":
        need(m["mdf_slope"] < -5 if there else abs(m["mdf_slope"]) < 5, f"наклон {m['mdf_slope']}")
    elif p.method == "erp":
        w = next(q for q in r["waves"] if q["cls"] == "difference")
        need((min(w["mean"]) < -8) == there, f"разность {min(w['mean'])}")
    elif p.method in ("ecg", "hrv") and there:
        need(abs(m["hr_bpm"] - 66.7) < 2, f"пульс {m['hr_bpm']}")


def outcome(p, name: str, r) -> None:
    lv = r["verdict"]["level"]
    if name == "inconclusive":
        need(lv == "insufficient", f"по обрывку записи сделан вывод: {r['verdict']}")
        return
    there = name == "positive"
    want = VERDICT.get(p.method, COMMON)[not there]
    need(lv in want, f"ожидалось {want}, получено {r['verdict']}")
    if lv != "insufficient":
        _facts(p, r, there)


def check(pid: str, out=None) -> dict:
    """Все этапы одного протокола: {этап: None (верно) | причина}. Последующие этапы без записи не проверяются."""
    p, res, state = library.BY_ID[pid], {}, {}

    def step(name, fn):
        try:
            state[name] = fn()
            res[name] = None
        except Exception as e:
            res[name] = f"{type(e).__name__}: {e}"[:400]
    step("description", lambda: description(p))
    step("electrodes", lambda: electrodes(p))
    step("preparation", lambda: preparation(p))
    step("stimuli", lambda: stimulus(p))
    step("voice", lambda: spoken(p))
    step("made", lambda: make(p, "positive"))
    if res.pop("made", None) or "made" not in state:
        try:
            make(p, "positive")
        except Exception as e:
            return {**res, "recording": f"{type(e).__name__}: {e}"[:400]}
    sid = state["made"]
    step("recording", lambda: recording(p, sid))
    step("read", lambda: A.analyse(sid))
    bad = res.pop("read")
    if bad:
        return {**res, "processing": bad}
    r = state["read"]
    step("processing", lambda: processing(p, r))
    step("statistics", lambda: statistics(p, r))

    def png():
        data, (f, ex) = page(r, "png", False)
        im = Image.open(io.BytesIO(data))
        need(im.width > 600 and im.info["EEG-Studio-Report"] == report_files.stamp(r["digest"], profiles.get_profile("default")["name"]) and len(np.unique(np.asarray(im.convert("L"))[::4, ::4])) > 30, "пустой лист")
        if out:
            (out / f"{pid}.png").write_bytes(data)
        return f, ex

    def pdf():
        data, _ = page(r, "pdf", True)
        need(data[:5] == b"%PDF-" and b"%%EOF" in data[-64:] and len(data) > 5000, "PDF повреждён")

    def figures():
        need("png" in state, "страница не построена")
        f, ex = state["png"]
        need(report_image.panels(r, ex), "у методики нет графика")
        need(all(map(RP._solid, f.axes)), "пустой график")

    def export():
        need(len(report_files.trials(sid, r)) > 1 and len(report_files.metrics_csv(r, "я")) > 100 and report_files.trials_csv(sid, r), "пустая выгрузка")
    step("png", png)
    step("figures", figures)
    step("pdf", pdf)
    step("export", export)
    step("positive", lambda: outcome(p, "positive", r))
    for name in OUTCOMES[1:]:
        def other(name=name):
            for seed in (2, 3, 4):  # при пороге 0,05 одна ложная находка из двадцати законна, две из трёх — нет
                q = A.analyse(make(p, name, seed=seed))
                if name != "negative" or q["verdict"]["level"] != "clear" or p.method in OLD:
                    break
                state["false"] = state.get("false", 0) + 1
            need(state.get("false", 0) < 2, f"ложная находка: {q['verdict']}")
            outcome(p, name, q)
            page(q, "png", True)
        step(name, other)
    res["kind"] = state.get("statistics")
    return res


def table(rows: dict[str, dict]) -> dict[str, int]:
    return {s: sum(r.get(s, "нет") is None for r in rows.values()) for s in STAGES}


def _one(job):
    import contextlib
    import tempfile
    import warnings
    pid, out = job
    warnings.filterwarnings("ignore")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        config.DATA_DIR, config.PROFILES_DIR, config.PROFILES_INDEX = d, d / "profiles", d / "profiles.json"
        profiles.ensure_default()
        report_image.SCALE = 0.5
        with contextlib.redirect_stderr(io.StringIO()):
            return pid, check(pid, Path(out) if out else None)


def catalogue(ids: list[str], workers: int = 3, out=None, tell=lambda pid, r: None) -> dict[str, dict]:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    rows = {}
    with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn")) as ex:
        for pid, r in ex.map(_one, [(i, out) for i in ids]):
            rows[pid] = r
            tell(pid, r)
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    out = args.pop(args.index("--out") + 1) if "--out" in args else None
    args = [a for a in args if a != "--out"]
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)

    def tell(pid, r):
        bad = {k: v for k, v in r.items() if k in STAGES and v}
        print(pid, "верно" if not bad and all(s in r for s in STAGES) else bad, flush=True)
    rows = catalogue(args or [p.id for p in CATALOG], out=out, tell=tell)
    t = table(rows)
    print(json.dumps({**t, "of": len(rows), "with_inference": sum(r.get("kind") == "inference" for r in rows.values())}, ensure_ascii=False))
    raise SystemExit(any(v < len(rows) for v in t.values()))
