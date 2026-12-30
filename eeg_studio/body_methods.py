"""Мышцы, сердце и глаза, методики v2: числа прежних методик плюс проверка сигнала, интервалы, размер эффекта, рисунки и вывод «не видно» отдельно от «данных мало».

Основной расчёт остаётся в analysis.py и не меняется: версия 1 воспроизводится как была. Норм, диагнозов и медицинских выводов нет.
Источники — research/refs_body.json, пояснения — docs/BODY_METHODS.md. Живые показатели — body_live.py."""
from __future__ import annotations

import math

import numpy as np
from scipy import signal, stats

from . import voice
from . import metrics as M
from .neuro_methods import _an, _blocks, _diff, _holm, _power, _sig

OLD = ("blink", "emg", "ecg", "eog", "effort", "fatigue", "hrv")
_Q = {"bad_share": 0.3, "alpha": 0.05}  # больше трети секунд без годного сигнала — вывода нет
METHODS = dict.fromkeys(OLD, 2)
ADD = {
    "blink": {**_Q, "min_trials": 10, "react_s": 0.2, "shape_hz": [0.3, 20], "test": "within-trial sign flip, two-sided"},
    "emg": {**_Q, "min_pairs": 6, "low_hz": 40, "test": "within-pair sign flip, two-sided"},
    "ecg": {**_Q, "same_shape": 0.6, "block_beats": 10, "bootstrap": 2000},
    "eog": {**_Q, "min_side": 6, "test": "Mann-Whitney, two-sided"},
    "effort": {**_Q, "seen": 1.5},
    "fatigue": {**_Q, "held": 0.8, "test": "Mann-Kendall, Hamed-Rao variance"},
    "hrv": {**_Q, "same_shape": 0.6, "block_beats": 30, "bootstrap": 2000, "lf_hz": [0.04, 0.15], "hf_hz": [0.15, 0.4], "resample_hz": 4, "welch_s": 120},
}
METRICS = {
    "blink_ms": ("Длительность моргания", "мс", True), "emg_mdf": ("Медианная частота при сжатии", "Гц", True), "effort_seen": ("Полное усилие / покой", "раз", True),
    "pnn50": ("Доля соседних интервалов с разницей больше 50 мс", "%", True), "hrv_lf": ("Мощность ритма сердца 0,04–0,15 Гц", "мс²", True), "hrv_hf": ("Мощность ритма сердца 0,15–0,4 Гц", "мс²", True),
}
NO = "insufficient"


def _stat(key: str, label: str, value, unit: str = "", ci=None, effect=None, p=None, n=None, test: str | None = None) -> dict:
    r = _an()._r
    return {"id": key, "label": label, "value": r(value), "unit": unit, "ci": [r(ci[0]), r(ci[1])] if ci is not None and np.all(np.isfinite(ci)) else None,
            "effect": {"name": effect[0], "value": r(effect[1], 3)} if effect and effect[1] is not None else None, "p": r(p), "n": n, "test": test}


def _times(key: str, label: str, logs: np.ndarray, test: str = "смена знаков по парам") -> dict:
    """Отношение «во сколько раз» по парным разностям логарифмов."""
    r = M.paired(logs)
    return _stat(key, label, math.exp(r["mean"]), "раз", [math.exp(v) for v in r["ci"]] if r["ci"] else None, ("g", r["g"]), r["p"], r["n"], test)


# ---------------------------------------------------------------- годность сигнала
def seconds(d: dict, a: int, b: int, ch: list[int]) -> np.ndarray:
    """По секундам участка: True — на канале ровная линия, упор в предел АЦП или разрыв."""
    fs, out = int(d["fs"]), []
    for i in range(a, b - fs + 1, fs):
        w = d["x"][i:i + fs, ch]
        out.append(bool((np.ptp(w, axis=0) < 1e-9).any() or (_an()._saturated(w, d["adc"]).mean(axis=0) > 0.01).any() or any(i < k < i + fs for k in d["breaks"])))
    return np.array(out, bool)


def _checked(d: dict, ch: list[int], q: dict) -> tuple[dict, tuple | None]:
    """Пригодные секунды заданий; при их нехватке — готовый вывод «нет годного сигнала»."""
    bad = [seconds(d, s["a"], s["b"], ch) for s in d["segs"] if s["phase"] == "cue"]
    bad = np.concatenate(bad) if bad else np.zeros(0, bool)
    ep = {"total": len(bad), "clean": int((~bad).sum()), "rejected": int(bad.sum()), "reasons": {"нет годного сигнала": int(bad.sum())} if bad.any() else {}}
    if len(bad) and bad.mean() > q["bad_share"]:
        return ep, (NO, "Сигнал непригоден", f"В {100 * bad.mean():.0f} % времени заданий канал молчал, упирался в предел измерения или прерывался. Проверьте электроды и провода и повторите.")
    return ep, None


def _wave(d: dict, y: np.ndarray, at: list[tuple[str, int]], pre: float, post: float, title: str, xlabel: str, **kw) -> dict | None:
    """Средняя форма сигнала вокруг отметок, по условиям, с 95 % интервалом среднего."""
    from .viz import ci
    fs, A, ser = d["fs"], _an(), []
    i, step = np.arange(int(-pre * fs), int(post * fs)), max(1, int(fs * (pre + post) / 300))
    for c in dict.fromkeys(c for c, _ in at):
        w = np.array([y[a + i] for k, a in at if k == c and a + i[0] >= 0 and a + i[-1] < len(y)])
        if len(w) >= 3:
            m, lo, hi = (v[::step] for v in ci(w))
            ser.append({"label": d["labels"].get(c, c) or "Среднее", "y": [A._r(v) for v in m], "lo": [A._r(v) for v in lo], "hi": [A._r(v) for v in hi]})
    unit = A.unit_name(d["meta"]) if d.get("meta") else "АЦП"
    return {"kind": "line", "title": title, "x": [round(float(v), 4) for v in i[::step] / fs], "series": ser, "xlabel": xlabel, "ylabel": unit, "marks": [0], **kw} if ser else None


def _envelope(d: dict, y: np.ndarray, base: float, title: str, classes: tuple) -> dict | None:
    """Сила сигнала мышцы по ходу задания относительно покоя, среднее по повторам."""
    from .viz import ci
    fs, A, w = d["fs"], _an(), int(0.2 * d["fs"])
    segs = [s for s in d["segs"] if s["phase"] == "cue" and s["cls"] in classes]
    if not segs or base <= 0:
        return None
    n, ser = min(s["b"] - s["a"] for s in segs) // w, []
    for c in classes:
        v = np.array([[np.log(np.sqrt(np.mean(y[s["a"] + j * w:s["a"] + (j + 1) * w] ** 2)) / base + 1e-9) for j in range(n)] for s in segs if s["cls"] == c])
        if len(v) >= 3 and n > 2:
            m, lo, hi = (np.exp(k) for k in ci(v))
            ser.append({"label": d["labels"].get(c, c), "y": [A._r(k) for k in m], "lo": [A._r(k) for k in lo], "hi": [A._r(k) for k in hi]})
    return {"kind": "line", "title": title, "x": [round((j + 0.5) * w / fs, 2) for j in range(n)], "series": ser, "xlabel": "секунды от команды", "ylabel": "раз к покою"} if ser else None


def _out(core: dict, ep: dict, verdict: tuple | None = None, st: list = (), figs: list = (), notes: list = (), **m) -> dict:
    return {**core, "metrics": {**core["metrics"], **m}, "epochs": core.get("epochs") or ep, "verdict": verdict or core["verdict"], "stats": list(st), "figures": [f for f in figs if f],
            "notes": [*core["notes"], *(n for n in notes if n)]}


# ---------------------------------------------------------------- глаза
def _blink(d: dict) -> dict:
    A, q, fs = _an(), PARAMS["blink"], d["fs"]
    ep, stop = _checked(d, list(range(d["x"].shape[1])), q)
    if stop:
        return _out({"metrics": {}, "notes": []}, ep, stop)
    core = A._blink(d)
    y = A._filt(d["x"], fs, *q["band_hz"], d["breaks"])
    c = int(np.argmax(np.quantile(np.abs(y), 0.98, axis=0)))
    y, z = y[:, c], A._filt(d["x"][:, [c]], fs, *q["shape_hz"], d["breaks"])[:, 0]  # форма — в широкой полосе: узкая укорачивает волну
    h, rest = np.abs(y), {s["trial"]: s for s in d["segs"] if s["phase"] == "rest"}
    logs, at, wide = [], [], []
    for s in (s for s in d["segs"] if s["phase"] == "cue"):
        a = s["a"] + int(q["react_s"] * fs)
        n = int((q["after_s"] - q["react_s"]) * fs)
        r = rest.get(s["trial"]) or rest.get(s["trial"] + 1)
        end = min([z["a"] for z in d["segs"] if z["phase"] == "cue" and z["a"] > s["a"]] or [len(h)])
        n = min(n, (end - a) // 2) if r is None or r["b"] - (a + n) < n // 2 else min(n, r["b"] - (a + n))  # окно после ответа такой же длины, что и окно ответа
        if n < 0.5 * fs or a + 2 * n > len(h) or any(a < k < a + 2 * n for k in d["breaks"]):
            continue
        k = a + int(np.argmax(h[a:a + n]))
        logs.append(math.log((h[a:a + n].max() + 1e-9) / (h[a + n:a + 2 * n].max() + 1e-9)))
        if h[k] > core["threshold"]["amp"]:
            sg = np.sign(z[k])
            at.append(("", k))
            L, R = k, k
            while L > 0 and sg * z[L] > abs(z[k]) / 2:
                L -= 1
            while R < len(z) - 1 and sg * z[R] > abs(z[k]) / 2:
                R += 1
            wide.append(1000 * (R - L) / fs)
    if len(logs) < q["min_trials"]:
        return _out(core, ep, (NO, "Данных недостаточно", f"Пригодных команд {len(logs)}, нужно не меньше {q['min_trials']}. Проверьте электрод и повторите."))
    s = _times("blink_over", "Отклик на команду относительно фона после него", np.array(logs), "смена знаков по командам")
    seen = _sig(s, q) and s["value"] > 1
    v = core["verdict"] if seen else ("absent", "Морганий по команде не видно", "После команды сигнал не сильнее, чем в промежутке. Проверьте, что электрод стоит на лбу над глазом и плотно прилегает.")
    if v[0] == "clear" and not seen:
        v = ("weak", "Моргания видны нечётко", v[2])
    fig = _wave(d, z, at, 0.4, 0.6, "Среднее моргание", "секунды от вершины", sub=f"{len(at)} морганий") if seen else None
    return _out(core, ep, v, [s], [fig], ["Моргание измеряется по сигналу на лбу, веки прибор не видит. Движение бровей даёт похожую волну."], **({"blink_ms": float(np.median(wide))} if seen and wide else {}))


def _eog(d: dict) -> dict:
    from .report_stats import wilson
    A, q, fs = _an(), PARAMS["eog"], d["fs"]
    ep, stop = _checked(d, [0], q)
    if stop:
        return _out({"metrics": {}, "notes": []}, ep, stop)
    core = A._eog(d)
    y = A._filt(d["x"][:, :1], fs, *q["band_hz"], d["breaks"])[:, 0]
    v: dict[str, list] = {}
    at = []
    pre, post = int(q["base_s"] * fs), int(q["after_s"] * fs)
    for s in d["segs"]:
        a = s["a"]
        if s["phase"] != "cue" or a < pre or a + post > len(y) or any(a - pre < k < a + post for k in d["breaks"]):
            continue
        w = y[a:a + post] - y[a - pre:a].mean()
        v.setdefault(s["cls"], []).append(float(w[np.argmax(np.abs(w))]))
        at.append((s["cls"], a))
    a, b = (np.array(k) for k in v.values())
    if min(len(a), len(b)) < q["min_side"]:
        return _out(core, ep, (NO, "Данных недостаточно", f"Пригодных движений {len(a)} и {len(b)}, нужно не меньше {q['min_side']} в каждую сторону."))
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    n = len(a) + len(b)
    lo, hi = wilson(round(core["metrics"]["eog_correct"] * n / 100), n)
    st = [_stat("eog_correct", "Верно определено направление", core["metrics"]["eog_correct"], "%", (100 * lo, 100 * hi), ("r", 2 * u / len(a) / len(b) - 1), p, n, "Манн — Уитни, отклонения в две стороны")]
    verdict = core["verdict"] if p < q["alpha"] else ("absent", "Направления взгляда не различаются", "Отклонения сигнала в две стороны одинаковы. Проверьте места электродов и переводите взгляд к самому краю экрана.")
    if p < q["alpha"] and core["verdict"][0] != "clear":
        verdict = core["verdict"]
    return _out(core, ep, verdict, st, [_wave(d, y, at, q["base_s"], q["after_s"], "Среднее отклонение по направлениям", "секунды от команды")],
                ["Угол взгляда не измеряется: видно только направление и относительный размер отклонения.", "Моргание тоже отклоняет сигнал, сильнее всего при взгляде вверх и вниз."])


# ---------------------------------------------------------------- мышцы
def _mdf(y: np.ndarray, fs: float, band: list) -> float:
    f, p = signal.welch(y, fs, nperseg=min(len(y), int(fs)))
    use = (f >= band[0]) & (f <= band[1]) & (np.abs((f + 25) % 50 - 25) > 2)
    c = np.cumsum(p[use])
    return float(f[use][np.searchsorted(c, c[-1] / 2)])


def _emg(d: dict) -> dict:
    A, q, fs = _an(), PARAMS["emg"], d["fs"]
    ep, stop = _checked(d, [0], q)
    if stop:
        return _out({"metrics": {}, "notes": []}, ep, stop)
    core = A._emg(d)
    y, t = A._emg_y(d, q["band_hz"]), core["trials"]
    n = min(len([k for k in t if k["grip"]]), len(t))
    if n < q["min_pairs"]:
        return _out(core, ep, (NO, "Данных недостаточно", f"Пригодных пар {n}, нужно не меньше {q['min_pairs']}."))
    s = _times("emg_ratio", "Сжатие против расслабления", np.log([(k["grip"] + 1e-9) / (k["relax"] + 1e-9) for k in t]))
    skip = max(q["skip_s"], voice.skip_s(d["exp"], 1.5))
    # при подвижном проводе главная энергия внизу, поэтому полоса здесь шире рабочей
    wide = A._filt(d["x"][:, :1], fs, 5, q["band_hz"][1], d["breaks"])[:, 0]
    grips = [wide[int(k["a"] + skip * fs):k["b"]] for k in d["segs"] if k["phase"] == "cue" and k["cls"] == "grip" and k["b"] - k["a"] > (skip + 0.5) * fs]
    mdf = float(np.median([_mdf(w, fs, [5, q["band_hz"][1]]) for w in grips]))
    v = core["verdict"]
    if not (_sig(s, q) and s["value"] > 1):
        v = ("absent", "Напряжения мышцы не видно", "При сжатии сигнал не сильнее, чем в покое. Проверьте, что оба электрода стоят на самой мышце, и повторите.")
    elif mdf < q["low_hz"]:
        v = ("weak", "Сигнал похож на движение проводов", f"При сжатии он сильнее, но половина его энергии лежит ниже {A.ru(mdf, 0)} Гц, а у мышцы она обычно выше. Закрепите провода и повторите.")
    return _out(core, ep, v, [s], [_envelope(d, y, float(np.median([k["relax"] for k in t])), "Сила сигнала мышцы по ходу задания", ("grip", "relax"))],
                ["Это электрическая активность мышцы, а не сила в килограммах. Между днями и людьми её величину сравнивать нельзя: она зависит от кожи и места электродов."], emg_mdf=mdf)


def _effort(d: dict) -> dict:
    from .report_stats import log_ratio
    A, q = _an(), PARAMS["effort"]
    ep, stop = _checked(d, [0], q)
    if stop:
        return _out({"metrics": {}, "notes": []}, ep, stop)
    core = A._effort(d)
    lv = core["levels"]
    top = [(c["effort_max"] + 1e-9) / (c["relax"] + 1e-9) for c in lv]
    share, seen = [c["share"] for c in lv], float(np.exp(np.mean(np.log(top))))
    ci = log_ratio(top)
    st = [_stat("effort_half", "Усилие вполсилы от полного", core["metrics"]["effort_half"], "%", log_ratio(share), n=len(lv)), _stat("effort_seen", "Полное усилие против покоя", seen, "раз", ci, n=len(lv))]
    if ci is None or ci[0] <= 1 or seen < q["seen"]:
        core = {**core, "metrics": {}, "verdict": ("absent", "Напряжения мышцы не видно", "Даже при полном усилии сигнал почти не отличается от покоя, поэтому доля усилия не посчитана. Проверьте, что оба электрода стоят на самой мышце.")}
        st = st[1:]
    y = A._emg_y(d, q["band_hz"])
    return _out(core, ep, None, st, [_envelope(d, y, float(np.median([c["relax"] for c in lv])), "Сила сигнала мышцы по ходу задания", ("effort_max", "effort_half", "relax"))],
                [f"Циклов {len(lv)}: этого хватает для интервала, но не для проверки значимости."], effort_seen=seen)


def _fatigue(d: dict) -> dict:
    A, q = _an(), PARAMS["fatigue"]
    ep, stop = _checked(d, [0], q)
    if stop:
        return _out({"metrics": {}, "notes": []}, ep, stop)
    core = A._fatigue(d)
    st, ser, fell, full, ends = [], [], [], [], []
    for i, h in enumerate(core["holds"]):
        t, y, r = (np.array(h[k]) for k in ("t", "mdf", "rms"))
        z = M.trend(y, t)
        k = max(5, len(r) // 6)
        ends.append(float(np.median(r[-k:]) / np.median(r[:k])))
        st.append(_stat(f"mdf_{i + 1}", f"Медианная частота, удержание {i + 1}", 6000 * z["slope"] / h["start"], "% в минуту", [6000 * v / h["start"] for v in z["ci"]], ("τ", z["tau"]), z["p"], z["n"],
                        "Манна — Кендалла с поправкой на зависимость соседних точек"))
        if h["held"]:
            fell.append(z["p"] < q["alpha"] and z["slope"] < 0)
            full.append(ends[-1] >= q["held"])
        sm = lambda v: signal.medfilt(np.pad(v, 3, "edge"), 7)[3:-3]
        for name, v, c in (("частота", y / h["start"], "Частота"), ("сила", r / np.median(r[:k]), "Сила сигнала")):
            ser.append({"label": f"{c}, удержание {i + 1}", "x": [float(u) for u in t], "y": [A._r(100 * u) for u in sm(v)], "condition": name})
    A_ = A.ru(float(np.mean([s["value"] for s in st])), 0)
    v = (core["verdict"] if not fell else
         ("absent", "Сдвига частоты не видно", "За время удержания медианная частота устойчиво не снизилась. При лёгком усилии это обычно.") if not any(fell) else
         ("weak", "Частота снизилась не во всех удержаниях", f"Среднее изменение {A_} % за минуту. Повторите с таким же усилием: одного удержания для вывода мало.") if not all(fell) or len(fell) < 2 else
         ("weak", "Частота снижалась вместе с силой сигнала", f"Изменение {A_} % за минуту, но и сила сигнала к концу упала до {A.ru(100 * min(ends), 0)} %. Утомление нельзя отделить от ослабления усилия.") if not all(full) else
         ("clear", "Медианная частота устойчиво снижалась", f"Изменение {A_} % за минуту при сохранённой силе сигнала. Так обычно бывает при утомлении мышцы, но это не оценка выносливости."))
    x = max((s["x"] for s in ser), key=len)
    fig = {"kind": "line", "title": "Частота и сила сигнала во время удержания", "sub": "сглажено по 7 секундам, начало удержания — 100 %", "x": x, "series": ser, "xlabel": "секунды", "ylabel": "% от начала", "marks": []}
    return _out(core, ep, v, st, [fig])


# ---------------------------------------------------------------- сердце
def _boot(x: np.ndarray, fn, block: int, n: int, seed: int = 0) -> tuple[float, float] | None:
    """Интервал бутстрепом по блокам соседних ударов: соседние интервалы зависимы. Меньше четырёх блоков — без интервала."""
    k = len(x) // block
    if k < 4:
        return None
    i = np.random.default_rng(seed).integers(0, len(x) - block + 1, (n, k))[:, :, None] + np.arange(block)
    lo, hi = np.percentile([fn(x[j.ravel()]) for j in i], [2.5, 97.5])
    return float(lo), float(hi)


def likeness(y: np.ndarray, i: np.ndarray, fs: float) -> float:
    """Медианная корреляция ударов со средней формой. Удар сравнивается с формой, в которую сам не входил."""
    w = int(0.15 * fs)
    seg = np.array([y[k - w:k + w] for k in i if k >= w and k + w <= len(y)])
    if len(seg) < 4:
        return 0.0
    odd, even = np.median(seg[::2], axis=0), np.median(seg[1::2], axis=0)
    return float(np.median([np.corrcoef(s, even if j % 2 == 0 else odd)[0, 1] for j, s in enumerate(seg)]))


def _shape(d: dict, a: int, b: int) -> tuple[dict, float, np.ndarray]:
    """R-зубцы участка и сходство ударов со средней формой: у случайных выбросов общей формы нет."""
    from .viz import rpeaks
    A, fs = _an(), d["fs"]
    r = rpeaks(d["x"][a:b, 0], fs, [k - a for k in d["breaks"] if a < k < b])
    y = A._filt(d["x"][a:b, :1], fs, 1, 40, [k - a for k in d["breaks"] if a < k < b])[:, 0]
    return r, likeness(y, (np.asarray(r["t"]) * fs).round().astype(int), fs), y


def _pulse(d: dict, name: str):
    """Общая часть пульса и вариабельности: годность, прежний расчёт, форма удара."""
    A, q = _an(), PARAMS[name]
    ep, stop = _checked(d, [0], q)
    if stop:
        return _out({"metrics": {}, "notes": []}, ep, stop), None
    core = getattr(A, "_" + name)(d)
    if not core["metrics"]:
        return _out(core, ep), None
    s = next(s for s in d["segs"] if s["phase"] == "cue")
    r, same, y = _shape(d, s["a"], s["b"])
    if same < q["same_shape"]:
        return _out({"metrics": {}, "notes": []}, ep, (NO, "Пульс не определён", "Всплески есть, но их форма не повторяется, как у ударов сердца. Проверьте электроды на груди, сидите неподвижно и повторите.")), None
    at = [("", int(round(t * d["fs"]))) for t in r["t"]]
    fig = _wave({**d, "breaks": []}, y, at, 0.3, 0.5, "Средний удар сердца", "секунды от вершины", sub=f"{len(at)} ударов, 1–40 Гц")
    return _out(core, ep, None, [], [fig], [f"Сходство ударов со средней формой {A.ru(same, 2)} из 1."]), r


def _ecg(d: dict) -> dict:
    out, r = _pulse(d, "ecg")
    if r is None:
        return out
    q, m = PARAMS["ecg"], out["metrics"]
    rr = np.array(out["rr"], float)
    med = np.median(rr)
    ok = rr[np.abs(rr - med) <= q["max_rr_jump"] * med]
    f = lambda v: 60 / v.mean()
    return {**out, "stats": [_stat("hr_bpm", "Пульс", m["hr_bpm"], "уд/мин", _boot(ok, f, q["block_beats"], q["bootstrap"]), n=len(ok)),
                             _stat("rr_ms", "Интервал между ударами", m["rr_ms"], "мс", _boot(ok, lambda v: 1000 * v.mean(), q["block_beats"], q["bootstrap"]), n=len(ok))]}


def rhythm(at: np.ndarray, rr: np.ndarray, q: dict) -> tuple[np.ndarray, np.ndarray]:
    """Спектр интервалов, мс²/Гц: ряд переводится на ровную сетку, пропущенные интервалы интерполируются (taskforce1996_hrv)."""
    fs = q["resample_hz"]
    t = np.arange(at[0], at[-1], 1 / fs)
    z = signal.detrend(1000 * np.interp(t, at, rr))
    return signal.welch(z, fs, nperseg=min(len(z), int(q["welch_s"] * fs)), detrend="constant")


def _hrv(d: dict) -> dict:
    A = _an()
    out, r = _pulse(d, "hrv")
    if r is None:
        return out
    q, m = PARAMS["hrv"], out["metrics"]
    rr, ok = np.array(out["rr"], float), np.array(out["rr_ok"], bool)
    st, more, figs = [_stat("hr_bpm", "Пульс", m["hr_bpm"], "уд/мин", _boot(rr[ok], lambda v: 60 / v.mean(), q["block_beats"], q["bootstrap"]), n=int(ok.sum()))], {}, []
    if "rmssd" in m:
        dv = 1000 * np.diff(rr)[ok[1:] & ok[:-1]]
        st += [_stat("rmssd", "RMSSD", m["rmssd"], "мс", _boot(dv, lambda v: math.sqrt(np.mean(v ** 2)), q["block_beats"], q["bootstrap"]), n=len(dv)),
               _stat("sdnn", "SDNN", m["sdnn"], "мс", _boot(1000 * rr[ok], lambda v: v.std(ddof=1), q["block_beats"], q["bootstrap"]), n=int(ok.sum()))]
        t = np.cumsum(rr)
        f, p = rhythm(t[ok], rr[ok], q)
        pw = lambda b: float(p[(f >= b[0]) & (f < b[1])].sum() * (f[1] - f[0]))
        more = {"pnn50": 100 * float(np.mean(np.abs(dv) > 50)), "hrv_lf": pw(q["lf_hz"]), "hrv_hf": pw(q["hf_hz"])}
        st += [_stat(k, METRICS[k][0], v, METRICS[k][1], n=len(dv)) for k, v in more.items()]
        see = (f > 0) & (f <= 0.5)
        figs = [{"kind": "line", "title": "Спектр интервалов между ударами", "sub": "дыхание обычно видно в правой области", "x": [A._r(v) for v in f[see]], "series": [{"label": "Мощность", "y": [A._r(v) for v in p[see]]}],
                 "xlabel": "Гц", "ylabel": "мс²/Гц", "marks": [{"x0": q["lf_hz"][0], "x1": q["lf_hz"][1], "label": "0,04–0,15"}, {"x0": q["hf_hz"][0], "x1": q["hf_hz"][1], "label": "0,15–0,4"}]}]
        out["notes"].append("Отношение двух полос не считается: мерой «баланса» нервной системы оно не служит. При дыхании реже девяти раз в минуту дыхательная волна попадает в левую полосу.")
    return {**out, "metrics": {**m, **more}, "stats": st, "figures": [*out["figures"], *figs]}


def _version(new, name: str):
    """Версия 1 считается прежним кодом и по прежним правилам."""
    return lambda d: getattr(_an(), "_" + name)(d) if d.get("version") == 1 else new(d)


FN = {k: _version(globals()["_" + k], k) for k in OLD}
PARAMS: dict[str, dict] = {}
MAIN: dict[str, str] = {}
REPORTS = {
    "blink": "сколько морганий по команде замечено, средняя форма и длительность", "emg": "сила сигнала мышцы при сжатии и расслаблении с интервалом, ход во времени",
    "ecg": "пульс с интервалом, интервалы между ударами, средний удар", "eog": "направление взгляда с интервалом, средние отклонения в две стороны",
    "effort": "какую долю полного усилия вы держите и насколько ровно, ход во времени", "fatigue": "медианная частота и сила сигнала мышцы по секундам удержания, наклон с интервалом",
    "hrv": "пульс, RMSSD, SDNN и спектр интервалов, если чистых данных не меньше пяти минут",
}


def upgrade(params: dict, old: dict) -> None:
    """Параметры v1 сохраняются для сверки, v2 добавляет к ним свои."""
    for k in OLD:
        old[k, 1] = dict(params[k])
        PARAMS[k] = {**params[k], **ADD[k]}


# ---------------------------------------------------------------- прежние спектральные методики: только пояснение к готовым числам
EXTRA = ("alpha", "alpha_short", "iaf", "bands")
SHOWN = {"theta": ("Тета 4–8 Гц", (4, 8)), "alpha": ("Альфа 8–13 Гц", (8, 13)), "beta": ("Бета 13–30 Гц", (13, 30))}


def describe(method: str, out: dict, d: dict) -> dict:
    """stats и figures для методик, чьи версии и отпечатки менять нельзя. Вывод отчёта от них не зависит, в контрольную сумму они не входят."""
    A = _an()
    if out["verdict"]["level"] == NO:
        return {}
    if method in ("alpha", "alpha_short"):
        good = [c for c in out["cycles"] if c["valid"] and c["ratio"] and c["ratio"] > 0]
        return {"stats": [_times("alpha_ratio", "Альфа 8–13 Гц, закрытые глаза против открытых", np.log([c["ratio"] for c in good]), "смена знаков по циклам")]} if len(good) > 1 else {}
    if method == "iaf":
        return _iaf_ci(d, out, A)
    cls = list(dict.fromkeys(s["cls"] for s in d["segs"] if s["phase"] == "cue"))
    if len(cls) != 2 or d["paradigm"] == "imagery" or (d["exp"] or {}).get("rare"):
        return {}
    b = _blocks(d, {"skip_s": 0.5, "epoch_s": 1.0, "mad_k": 3.0, "min_epochs": 2, "min_share": 0.4})
    at = list(range(len(d["names"])))
    a, z = (d["labels"].get(c, c) for c in cls)
    dv = {k: _diff(_power(b, at, hz), *cls) for k, (_, hz) in SHOWN.items()}
    if min(map(len, dv.values())) < 7:
        return {}
    st = []
    for k, (name, _) in SHOWN.items():
        r = M.paired(dv[k])
        to = lambda v: 100 * (math.exp(v) - 1)
        st.append(_stat("bd_" + k, f"{name}: {a} против {z}", to(r["mean"]), "%", [to(v) for v in r["ci"]] if r["ci"] else None, ("g", r["g"]), r["p"], r["n"], "смена знаков по парам"))
    return {"stats": _holm(st)}


def _iaf_ci(d: dict, out: dict, A) -> dict:
    """Интервал пика: повторная выборка блоков по пять соседних окон, пик ищется так же, как в отчёте."""
    if out["metrics"].get("iaf_peak") is None:
        return {}
    q, fs = A.PARAMS["iaf"], d["fs"]
    segs = [s for s in d["segs"] if s["phase"] == "cue" and s["cls"] == A.CLOSED]
    ep = [e for e in A._epochs(d, segs, q["skip_s"], q["epoch_s"], q["mad_k"])[0] if e["why"] is None]
    w = int(q["epoch_s"] * fs)
    f = np.fft.rfftfreq(w, 1 / fs)
    p = np.array([A._psd(d["x"][e["i"]:e["i"] + w], fs).mean(axis=0) for e in ep])
    k = len(p) // 5
    if k < 4:
        return {}
    got = [A.alpha_peak(p[(i[:, None] + np.arange(5)).ravel()].mean(axis=0), f, q) for i in np.random.default_rng(0).integers(0, len(p) - 4, (500, k))]
    got = [v for v in got if v is not None]
    if len(got) < 475:  # пик пропадает чаще чем в одной выборке из двадцати: интервал был бы обманчиво узким
        return {}
    lo, hi = np.percentile(got, [2.5, 97.5])
    v = out["metrics"]["iaf_peak"]
    return {"stats": [_stat("iaf_peak", "Личный пик альфа-ритма", v, "Гц", (min(lo, v), max(hi, v)), n=len(p))]}
