"""Спектр, движение, эмоции: методики отчётов. Каждая запись FN получает то же, что и методики analysis.py, и возвращает metrics, verdict, notes, epochs
и необязательные stats и figures (docs/dev/INTERNATIONAL_CONTRACTS.md).

Общие правила. Единица счёта — блок задания, а не окно: окна одного блока зависимы. Условия сравниваются парами внутри одного повтора: порядок в повторе
случайный, поэтому обмен меток внутри пары — точная нулевая гипотеза (metrics.paired). Главные сравнения каждого опыта перечислены в PARAMS до данных и
получают поправку Холма между собой; дополнительные — отдельно и на вывод не влияют. Помехи отбрасываются одним порогом для всех условий."""
from __future__ import annotations

import math

import numpy as np
from scipy import signal, stats

from . import metrics as M
from . import voice

BACK, FRONT, CENTRE = ("Oz", "O1", "O2", "Pz", "P3", "P4"), ("Fz", "F3", "F4", "Cz"), ("C3", "Cz", "C4")
OPEN, CLOSED = "eyes_open", "eyes_closed"
ALPHA, THETA, BETA, REBOUND = (8, 13), (4, 8), (13, 30), (15, 30)
_B = {"mad_k": 3.0, "min_share": 0.4, "min_pairs": 6, "alpha": 0.05, "correction": "holm", "test": "within-repeat sign flip, two-sided", "ci": "studentized bootstrap 95%",
      "taper": "multitaper NW=2", "alpha_hz": list(ALPHA), "theta_hz": list(THETA), "fit_hz": [2, 40]}

METHODS: dict[str, int] = dict.fromkeys(("rest_profile", "alpha_react", "asymmetry", "quiet_rest", "workload", "calm_focus", "breath", "recall_mood", "sound_rating", "mu_mirror", "move_beta"), 1)
# Меньше min_pairs пар вывод невозможен и по арифметике: наименьший двусторонний p равен 2/2ⁿ, а главных сравнений два или три (поправка Холма).
PARAMS: dict[str, dict] = {
    "rest_profile": {**_B, "min_pairs": 7, "skip_s": 3.0, "epoch_s": 4.0, "min_epochs": 2, "primary": ["alpha closed-open", "exponent closed-open"], "shape_hz": 125, "sampen": [2, 0.2], "perm_order": 4, "higuchi_k": 8,
                     "link_hz": list(ALPHA), "link_epochs": 30, "surrogates": 200, "peak_halves_hz": 1.0},
    "alpha_react": {**_B, "skip_s": 2.5, "epoch_s": 2.0, "min_epochs": 2, "primary": ["alpha closed-open"]},
    "asymmetry": {"skip_s": 3.0, "epoch_s": 2.0, "mad_k": 3.0, "min_epochs": 8, "min_blocks": 6, "min_clean_s": 180, "steady_ln": 0.05, "alpha_hz": list(ALPHA), "value": "ln right - ln left", "halves": "odd/even epochs and first/second half", "ci": "studentized bootstrap over blocks"},
    "quiet_rest": {"skip_s": 5.0, "epoch_s": 2.0, "mad_k": 3.0, "bin_s": 30, "min_epochs": 5, "min_bins": 12, "alpha": 0.05, "test": "Mann-Kendall, Hamed-Rao variance", "primary": ["ln theta/alpha"],
                   "dfa_s": [3, 50], "dfa_share": 0.9, "dfa_min_s": 500},
    "workload": {**_B, "min_pairs": 7, "skip_s": 2.0, "epoch_s": 2.0, "min_epochs": 3, "primary": ["frontal theta calc-rest", "posterior alpha calc-rest"]},
    "calm_focus": {**_B, "min_pairs": 7, "skip_s": 2.0, "epoch_s": 2.0, "min_epochs": 3, "primary": ["posterior alpha calm-focus", "frontal theta calm-focus"]},
    "breath": {**_B, "skip_s": 5.0, "epoch_s": 2.0, "min_epochs": 5, "primary": ["posterior alpha slow-own"]},
    "recall_mood": {**_B, "min_pairs": 7, "skip_s": 2.5, "epoch_s": 2.0, "min_epochs": 3, "primary": ["frontal asymmetry nice-road", "posterior alpha nice-road"]},
    "sound_rating": {"skip_s": 0.6, "epoch_s": 3.0, "mad_k": 3.0, "alpha_hz": list(ALPHA), "min_answers": 20, "min_each": 5, "permutations": 5000, "alpha": 0.05, "test": "Spearman; within-sound permutation decides"},
    "mu_mirror": {**_B, "skip_s": 1.5, "epoch_s": 2.0, "min_epochs": 1, "min_pairs": 8, "beta_hz": list(BETA), "primary": ["mu own-still", "mu watch-still", "mu imagine-still"], "specific": ["watch-dot central", "central minus posterior"]},
    "move_beta": {**_B, "epoch_s": 1.0, "min_epochs": 1, "min_pairs": 12, "beta_hz": list(REBOUND), "windows_s": {"still": [1, 4], "ready": [1, 4], "move": [0, 1], "after": [1.2, 3.2]},
                  "primary": ["beta ready-still", "beta move-still", "beta after-still"], "map_s": [-2.0, 3.0], "map_hz": [6, 35]},
}
REPORTS: dict[str, str] = {
    "rest_profile": "спектр двух состояний, личный пик альфы, наклон фона, энтропия и сложность, связь каналов без нулевой задержки",
    "alpha_react": "изменение альфа-ритма при закрытых глазах с интервалом, высота ритма над фоном",
    "asymmetry": "разница альфы справа и слева с интервалом, совпадение двух половин данных, расчёт с другим общим электродом",
    "quiet_rest": "ход альфы и теты по полуминутам, наклон с интервалом, длинная память альфа-ритма",
    "workload": "изменение теты и альфы при счёте и воспоминании против покоя, с интервалами",
    "calm_focus": "разница альфы и теты между расслаблением и сосредоточением, с интервалами",
    "breath": "разница альфы и теты между обычным и медленным дыханием, с интервалами",
    "recall_mood": "разница асимметрии и альфы между двумя воспоминаниями, с интервалами",
    "sound_rating": "ваши оценки звуков и связь альфы с ними",
    "mu_mirror": "мю и бета при движении, наблюдении и представлении, сравнение с движущейся точкой и затылком",
    "move_beta": "карта по времени и частоте, бета до, во время и после движения, разница сторон",
}
METRICS: dict[str, tuple[str, str, bool]] = {
    "np_alpha": ("Альфа сзади: закрытые глаза против открытых", "%", True), "np_exp": ("Наклон фона: закрытые минус открытые", "", True), "np_exp_open": ("Наклон фона, глаза открыты", "", True),
    "np_exp_closed": ("Наклон фона, глаза закрыты", "", True), "np_iaf": ("Пик альфа-ритма над фоном", "Гц", True), "np_cog": ("Центр тяжести альфа-ритма над фоном", "Гц", True),
    "np_tbr": ("Отношение тета / бета, глаза открыты", "раз", True), "np_atr": ("Отношение альфа / тета, глаза закрыты", "раз", True), "np_height": ("Высота альфы над фоном: закрытые минус открытые", "log₁₀", True),
    "fa_front": ("Асимметрия альфы F4 − F3", "ln", True), "fa_centre": ("Асимметрия альфы C4 − C3", "ln", True), "fa_back": ("Асимметрия альфы P4 − P3", "ln", True), "fa_gap": ("Расхождение двух половин данных", "ln", True), "fa_clean": ("Чистых данных", "с", True),
    "qr_ratio": ("Тета / альфа: изменение за минуту", "%", True), "qr_alpha": ("Альфа: изменение за минуту", "%", True), "qr_theta": ("Тета: изменение за минуту", "%", True), "qr_dfa": ("Показатель длинной памяти альфа-ритма", "", True),
    "wl_theta": ("Тета спереди: счёт против покоя", "%", True), "wl_alpha": ("Альфа сзади: счёт против покоя", "%", True),
    "cf_alpha": ("Альфа сзади: расслабление против сосредоточения", "%", True), "cf_theta": ("Тета спереди: расслабление против сосредоточения", "%", True),
    "br_alpha": ("Альфа сзади: медленное дыхание против обычного", "%", True), "br_theta": ("Тета спереди: медленное дыхание против обычного", "%", True),
    "rm_asym": ("Асимметрия лобной альфы: приятное минус нейтральное", "ln", True), "rm_alpha": ("Альфа: приятное против нейтрального", "%", True),
    "sr_rho": ("Связь альфы с оценкой звука", "ρ", True), "sr_answers": ("Оценённых звуков", "", True),
    "mm_own": ("Мю: своё движение против неподвижной кисти", "%", True), "mm_watch": ("Мю: наблюдение против неподвижной кисти", "%", True), "mm_imagine": ("Мю: представление против неподвижной кисти", "%", True),
    "mm_side": ("Мю при движении: C3 относительно C4", "%", True), "mv_ready": ("Бета при подготовке против покоя", "%", True), "mv_move": ("Бета во время движения против покоя", "%", True),
    "mv_after": ("Бета после движения против покоя", "%", True), "mv_side": ("Бета во время движения: C3 относительно C4", "%", True),
}
MAIN: dict[str, str] = {"rest_profile": "np_alpha", "alpha_react": "np_alpha", "asymmetry": "fa_front", "quiet_rest": "qr_ratio", "workload": "wl_theta", "calm_focus": "cf_alpha", "breath": "br_alpha",
                        "recall_mood": "rm_asym", "sound_rating": "sr_rho", "mu_mirror": "mm_watch", "move_beta": "mv_after"}
PAIRED = "смена знаков по парам"
FIT_R2 = 0.9  # ниже — наклон фона не толкуется
NOT_BRAIN_PLACE = "Общий минус за ухом входит во все каналы, поэтому по этим числам нельзя сказать, где в мозге источник."


# ---------------------------------------------------------------- блоки и сравнения
def _an():
    from . import analysis
    return analysis


def _sites(d: dict, want: tuple) -> list[int]:
    """Номера нужных электродов; если таких нет — все, кроме лба над глазами: одноэлектродная схема тоже считается."""
    return [i for i, n in enumerate(d["names"]) if n in want] or [i for i, n in enumerate(d["names"]) if not n.startswith("Fp")] or list(range(len(d["names"])))


def _say(d: dict, at: list[int]) -> str:
    return ", ".join(d["names"][i] for i in at)


def _blocks(d: dict, q: dict, segs: list[dict] | None = None, skip: float | None = None) -> dict:
    """Пригодные окна и средний спектр каждого блока. Ответ: f, blocks [{cls, rep, psd | None, ep}], epochs, threshold."""
    A = _an()
    segs = segs if segs is not None else [s for s in d["segs"] if s["phase"] == "cue"]
    if not segs:
        raise A.AnalysisError("в записи нет размеченных этапов")
    skip = max(q["skip_s"], voice.skip_s(d["exp"], q["skip_s"])) if skip is None else skip
    ep, thr = A._epochs(d, segs, skip, q["epoch_s"], q["mad_k"], by_cls=True)
    fs, w = d["fs"], int(q["epoch_s"] * d["fs"])
    f, seen, out = np.fft.rfftfreq(w, 1 / fs), {}, []
    for si, s in enumerate(segs):
        mine = [e for e in ep if e["seg"] == si]
        good = [e for e in mine if e["why"] is None]
        for e in good:
            f, e["p"] = M.multitaper(d["x"][e["i"]:e["i"] + w].T, fs)
        rep = seen[s["cls"]] = seen.get(s["cls"], -1) + 1
        ok = len(good) >= q["min_epochs"] and len(good) >= q.get("min_share", 0) * len(mine)
        out.append({"cls": s["cls"], "rep": rep, "psd": np.mean([e["p"] for e in good], axis=0) if ok else None, "ep": good})
    return {"f": f, "blocks": out, "epochs": A._reject_summary(ep), "threshold": thr}


def _by(b: dict, value) -> dict[str, dict[int, float]]:
    """Значение value(спектр блока) по условиям и повторам."""
    out: dict[str, dict[int, float]] = {}
    for s in b["blocks"]:
        if s["psd"] is not None:
            out.setdefault(s["cls"], {})[s["rep"]] = float(value(s["psd"]))
    return out


def _diff(v: dict, a: str, z: str) -> np.ndarray:
    """Разности a − z по повторам, где пригодны оба блока."""
    x, y = v.get(a, {}), v.get(z, {})
    return np.array([x[r] - y[r] for r in sorted(set(x) & set(y))])


def _row(key: str, label: str, dv: np.ndarray, unit: str = "%") -> dict:
    """Строка stats по парным разностям. Единица «%»: разности логарифмов переводятся в проценты вместе с интервалом."""
    r = M.paired(dv)
    to = (lambda v: 100 * (math.exp(v) - 1)) if unit == "%" else float
    A = _an()
    return {"id": key, "label": label, "value": A._r(to(r["mean"])) if r["n"] else None, "unit": unit, "ci": [A._r(to(v)) for v in r["ci"]] if r["ci"] else None,
            "effect": {"name": "g", "value": A._r(r["g"], 3)} if r["g"] is not None else None, "p": A._r(r["p"]), "n": r["n"], "test": PAIRED}


def _holm(rows: list[dict]) -> list[dict]:
    """Поправка Холма внутри одного набора сравнений."""
    use = [r for r in rows if r["p"] is not None]
    if len(use) > 1:
        for r, p in zip(use, _an().holm([r["p"] for r in use])):
            r["p"], r["test"] = _an()._r(p), f"{r['test']}, поправка Холма на {len(use)}"
    return rows


def _pick(rows: list[dict], key: str) -> dict:
    return next(r for r in rows if r["id"] == key)


def _sig(r: dict, q: dict, sign: int = 0) -> bool:
    return r["p"] is not None and r["p"] < q["alpha"] and (not sign or r["value"] * sign > 0)


def _values(rows: list[dict]) -> dict:
    return {r["id"]: r["value"] for r in rows if r["id"] in METRICS}


def _enough(rows: list[dict], q: dict) -> tuple | None:
    n = min(r["n"] for r in rows)
    if n < q["min_pairs"]:
        return ("insufficient", "Данных недостаточно", f"После исключения помех пригодны {n} из нужных {q['min_pairs']} пар. Вывод не делается: расслабьте лицо, проверьте электроды и повторите.")
    return None


def _muscle(b: dict, at: list[int], pairs: list[tuple[str, str]], q: dict) -> str | None:
    """Менялся ли вместе с условием уровень 55–95 Гц: мышцы могли подделать отличие. Берётся сигнал после фильтра, а не спектр окна: туда просачивается сильная альфа."""
    v: dict[str, dict[int, float]] = {}
    for s in b["blocks"]:
        if s["psd"] is not None:
            v.setdefault(s["cls"], {})[s["rep"]] = float(np.log(np.mean([e["hf"][at] ** 2 for e in s["ep"]], axis=0) + 1e-12).mean())
    r = _holm([_row("hf", "", _diff(v, *k)) for k in pairs])
    if any(_sig(x, q) for x in r):
        return "Вместе с заданием менялся уровень 55–95 Гц, где главные — мышцы. Отличие ритмов может частично идти от них."
    return None


def _num(r: dict) -> str:
    """«−23,5 % (95 % интервал от −30 до −17)»."""
    ru = _an().ru
    u = f" {r['unit']}" if r["unit"] else ""
    nd = 1 if r["unit"] == "%" else 2
    s = lambda v: "0" if ru(v, nd) == "-0" else ru(v, nd).replace("-", "−")
    return f"{s(r['value'])}{u}" + (f", 95 % интервал от {s(r['ci'][0])} до {s(r['ci'][1])}{u}" if r["ci"] else "")


def _spectrum(d: dict, b: dict, at: list[int], title: str = "Спектр по условиям", hi: float = 45.0) -> dict:
    """Средний по блокам спектр условий, дБ, с 95 % интервалом среднего."""
    from .viz import ci
    f, A = b["f"], _an()
    see = (f >= 1) & (f <= hi)
    ser = []
    for c in dict.fromkeys(s["cls"] for s in b["blocks"]):
        v = [10 * np.log10(s["psd"][at][:, see].mean(axis=0) + 1e-12) for s in b["blocks"] if s["cls"] == c and s["psd"] is not None]
        if v:
            m, lo, up = ci(np.array(v))
            ser.append({"label": d["labels"].get(c, c), "y": [A._r(z) for z in m], **({"lo": [A._r(z) for z in lo], "hi": [A._r(z) for z in up]} if len(v) > 2 else {})})
    return {"kind": "line", "title": title, "sub": f"{_say(d, at)}; среднее по блокам", "x": [float(z) for z in f[see]], "series": ser, "xlabel": "Гц", "ylabel": "дБ"}


def _bars(title: str, rows: list[dict], names: list[str] | None = None, unit: str = "%") -> dict:
    ok = [r for r in rows if r["value"] is not None]
    ci = [r["ci"] or [None, None] for r in ok]
    return {"kind": "bars", "title": title, "x": names or [r["label"] for r in ok], "series": [{"label": "Изменение", "y": [r["value"] for r in ok], "lo": [c[0] for c in ci], "hi": [c[1] for c in ci]}], "ylabel": unit}


def _topo(d: dict, b: dict, band: tuple, a: str, z: str, title: str) -> list[dict]:
    """Изменение мощности по электродам: только измеренные точки."""
    if len(d["names"]) < 3:
        return []
    v = {}
    for i, n in enumerate(d["names"]):
        dv = _diff(_by(b, lambda p: M.log_power(b["f"], p[i], *band)), a, z)
        if len(dv):
            v[n] = _an()._r(10 * dv.mean() / math.log(10))
    return [{"kind": "topo", "title": title, "values": v, "zlabel": "дБ"}] if v else []


def _wrap(b: dict, prim: list[dict], extra: list[dict], verdict: tuple, notes: list, figures: list, **kw) -> dict:
    return {"metrics": _values(prim + extra), "verdict": verdict, "notes": [n for n in notes if n], "epochs": b["epochs"], "threshold": b["threshold"], "stats": prim + extra, "figures": figures, **kw}


def _power(b: dict, at: list[int], band: tuple) -> dict:
    return _by(b, lambda p: M.log_power(b["f"], p[at], *band).mean())


def _fits(b: dict, at: list[int], q: dict) -> dict[str, dict[int, tuple]]:
    """Наклон фона (None, если прямая плохо описывает спектр) и средняя высота альфы над ним в каждом блоке."""
    out: dict[str, dict[int, tuple]] = {}
    f = b["f"]
    m = (f >= ALPHA[0]) & (f <= ALPHA[1])
    for s in b["blocks"]:
        if s["psd"] is None:
            continue
        p = s["psd"][at].mean(axis=0)
        a = M.aperiodic(f, p, tuple(q["fit_hz"]))
        over = np.log10(p[m]) - (a["offset"] - a["exponent"] * np.log10(f[m]))
        out.setdefault(s["cls"], {})[s["rep"]] = (a["exponent"] if a["r2"] >= FIT_R2 else None, float(over.mean()))
    return out


def _part(v: dict, k: int) -> dict:
    return {c: {r: x[k] for r, x in q.items() if x[k] is not None} for c, q in v.items()}


# ---------------------------------------------------------------- покой
def _eyes(d: dict, q: dict) -> tuple:
    b = _blocks(d, q)
    back = _sites(d, BACK)
    fit = _fits(b, back, q)
    where = _say(d, back)
    alpha = _row("np_alpha", f"Альфа 8–13 Гц, {where}: закрытые глаза против открытых", _diff(_power(b, back, ALPHA), CLOSED, OPEN))
    slope = _row("np_exp", f"Наклон фона, {where}: закрытые минус открытые", _diff(_part(fit, 0), CLOSED, OPEN), "")
    height = _row("np_height", f"Высота альфы над фоном, {where}: закрытые минус открытые", _diff(_part(fit, 1), CLOSED, OPEN), "log₁₀")
    return b, back, fit, alpha, slope, height


def _eyes_verdict(alpha: dict, height: dict, q: dict) -> tuple:
    if v := _enough([alpha], q):
        return v
    if _sig(alpha, q, 1):
        if _sig(height, q, 1):
            return ("clear", "Альфа-ритм усиливается при закрытых глазах", f"Мощность 8–13 Гц изменилась на {_num(alpha)}. Вырос именно ритм над фоном, а не только фон.")
        return ("weak", "Мощность 8–13 Гц выросла, но отдельный ритм не подтверждён", f"Изменение {_num(alpha)}. Высота ритма над фоном достоверно не изменилась, поэтому часть роста может идти от фона.")
    if _sig(alpha, q, -1):
        return ("described", "Альфа при закрытых глазах ниже", f"Изменение {_num(alpha)}. Обычно бывает наоборот: проверьте, не перепутаны ли состояния и электроды.")
    return ("absent", "Отличия альфы не найдено", f"Изменение {_num(alpha)}. Это допустимый результат: у части людей альфа-ритм слабый или мало меняется.")


def _alpha_react(d: dict) -> dict:
    q = PARAMS["alpha_react"]
    b, back, fit, alpha, slope, height = _eyes(d, q)
    extra = [height, slope]  # height проверяется только вслед за альфой, поэтому поправки не требует
    v = _eyes_verdict(alpha, height, q)
    f, notes = b["f"], [_muscle(b, back, [(CLOSED, OPEN)], q)]
    m = {}
    shut = [s["psd"][back].mean(axis=0) for s in b["blocks"] if s["cls"] == CLOSED and s["psd"] is not None]
    if v[0] != "insufficient":
        p = M.iaf(f, np.mean(shut, axis=0))
        m = {"np_iaf": p["peak"], "np_cog": p["cog"]}
        if p["peak"] is None:
            notes.append("Отдельного пика альфы над фоном при закрытых глазах не видно, поэтому личная частота не указана.")
    if not {"O1", "Oz", "O2"} & set(d["names"]):
        notes.append("Электрода на затылке не было: ответ альфа-ритма здесь слабее.")
    out = _wrap(b, [alpha], extra, v, notes, [_spectrum(d, b, back), *_topo(d, b, ALPHA, CLOSED, OPEN, "Альфа: закрытые глаза против открытых")])
    out["metrics"].update(m)
    return out


SHAPE = {"lzc": "Сложность Лемпеля — Зива", "sampen": "Выборочная энтропия", "perm": "Перестановочная энтропия", "higuchi": "Фрактальная размерность Хигути", "mobility": "Подвижность Хьорта", "sent": "Спектральная энтропия"}


def _shape(d: dict, b: dict, at: list[int], q: dict) -> dict[str, dict]:
    """Сложность формы: среднее по окнам блока и электродам, сигнал 1–45 Гц, прореженный до 125 Гц."""
    fs, w = d["fs"], int(q["epoch_s"] * d["fs"])
    st = max(1, round(fs / q["shape_hz"]))
    y = _an()._filt(d["x"][:, at], fs, 1, 45, d["breaks"])
    out: dict[str, dict] = {k: {} for k in SHAPE}
    for s in b["blocks"]:
        if s["psd"] is None:
            continue
        rows = []
        for e in s["ep"]:
            for c in range(len(at)):
                x = y[e["i"]:e["i"] + w:st, c]
                rows.append((M.lempel_ziv(x), M.sample_entropy(x, *q["sampen"]), M.permutation_entropy(x, q["perm_order"]), M.higuchi(x, q["higuchi_k"]), float(M.hjorth(x, fs / st)["mobility"])))
        v = [*np.nanmean(rows, axis=0), float(M.spectral_entropy(b["f"], s["psd"][at]).mean())]
        for k, z in zip(SHAPE, v):
            out[k].setdefault(s["cls"], {})[s["rep"]] = float(z)
    return out


def _rest_profile(d: dict) -> dict:
    q, A = PARAMS["rest_profile"], _an()
    b, back, fit, alpha, slope, height = _eyes(d, q)
    prim = _holm([alpha, slope])
    f, notes = b["f"], [_muscle(b, back, [(CLOSED, OPEN)], q)]
    shape = _shape(d, b, back, q)
    unit = {"mobility": "Гц"}
    extra = [height, *_holm([_row(f"np_{k}", f"{t}: закрытые минус открытые", _diff(shape[k], CLOSED, OPEN), unit.get(k, "")) for k, t in SHAPE.items()])]  # height — вторая ступень проверки альфы, без поправки
    v = _eyes_verdict(alpha, height, q)
    mean = lambda cls, at: np.mean([s["psd"][at] for s in b["blocks"] if s["cls"] == cls and s["psd"] is not None], axis=0).mean(axis=0)
    ep = {c: [e for s in b["blocks"] if s["cls"] == c for e in s["ep"]] for c in (OPEN, CLOSED)}
    m, figs, table = {}, [_spectrum(d, b, back)], []
    if v[0] != "insufficient":
        po, pc = mean(OPEN, back), mean(CLOSED, back)
        ao, ac = M.aperiodic(f, po, tuple(q["fit_hz"])), M.aperiodic(f, pc, tuple(q["fit_hz"]))
        for k, a in (("np_exp_open", ao), ("np_exp_closed", ac)):
            m[k] = a["exponent"] if a["r2"] >= FIT_R2 else None
        if min(ao["r2"], ac["r2"]) < FIT_R2:
            notes.append("Прямая фона плохо описывает спектр, поэтому его наклон для этого состояния не указан.")
        pk = M.iaf(f, pc, ap=ac)
        half = np.array([e["p"][back].mean(axis=0) for e in ep[CLOSED]])
        same = pk["peak"] is not None and len(half) >= 20 and any(7 <= z["hz"] <= 14 for z in M.stable_peaks(f, half, q["peak_halves_hz"]))
        if same:
            m.update(np_iaf=pk["peak"], np_cog=pk["cog"])
        else:
            notes.append("Пик альфы не повторился в двух половинах записи или не поднялся над фоном, поэтому личная частота не указана.")
        r_o, r_c = M.powers(f, po)["ratio"], M.powers(f, pc)["ratio"]
        m.update(np_tbr=float(r_o["theta_beta"]), np_atr=float(r_c["alpha_theta"]))
        see = (ac["f"] >= 2) & (ac["f"] <= 40)
        figs.append({"kind": "line", "title": "Закрытые глаза: спектр и его фон", "sub": f"наклон {A.ru(ac['exponent'], 2)}, совпадение подгонки R² = {A.ru(ac['r2'], 3)}", "x": [float(z) for z in ac["f"][see]],
                     "series": [{"label": "Спектр", "y": [A._r(z) for z in np.log10(pc[(f >= 2) & (f <= 40)])]}, {"label": "Подгонка", "y": [A._r(z) for z in ac["fit"][see]]}, {"label": "Фон", "y": [A._r(z) for z in ac["background"][see]]}],
                     "xlabel": "Гц", "ylabel": "log₁₀ мощности", "marks": [{"x": z["hz"], "label": f"{A.ru(z['hz'])} Гц"} for z in ac["peaks"]]})
        figs += _topo(d, b, ALPHA, CLOSED, OPEN, "Альфа: закрытые глаза против открытых")
        links, more = _links(d, ep, q)
        figs += links
        notes += more
        table = [{"cls": c, "label": d["labels"].get(c, c), "exponent": A._r(a["exponent"]), "offset": A._r(a["offset"]), "r2": A._r(a["r2"]), "peaks": [{k: A._r(x) for k, x in z.items()} for z in a["peaks"]],
                  **{k: A._r(np.mean(list(shape[k][c].values()))) for k in SHAPE}} for c, a in ((OPEN, ao), (CLOSED, ac))]
        notes.append("Показатели сложности во многом повторяют наклон спектра: это не отдельные доказательства.")
    out = _wrap(b, prim, extra, v, notes, figs, profile=table)
    out["metrics"].update(m)
    return out


def _links(d: dict, ep: dict, q: dict) -> tuple[list, list]:
    """Связь каналов в альфа-полосе: wPLI² по каждому состоянию с порогом, когерентность — только для сравнения."""
    names, A = d["names"], _an()
    if len(names) < 2:
        return [], []
    w, figs, notes = int(q["epoch_s"] * d["fs"]), [], []
    for c, e in ep.items():
        lab = d["labels"].get(c, c)
        if len(e) < q["link_epochs"]:
            notes.append(f"Связь каналов не посчитана ({lab}): окон {len(e)}, нужно {q['link_epochs']}.")
            continue
        F = M.cross(np.array([d["x"][z["i"]:z["i"] + w].T for z in e]), d["fs"], tuple(q["link_hz"]))
        s = M.surrogate(F, q["surrogates"], keys=("wpli2",))["wpli2"]
        z = [[None if i == j else A._r(max(0.0, s["value"][i, j]), 3) for j in range(len(names))] for i in range(len(names))]
        figs.append({"kind": "matrix", "title": f"Связь каналов с задержкой, альфа: {lab}", "sub": f"порог случайной связи {A.ru(s['threshold'], 2)}", "x": names, "y": names, "z": z, "zlabel": "wPLI²"})
        iu = np.triu_indices(len(names), 1)
        got = [f"{names[i]}–{names[j]}" for i, j in zip(*iu) if s["p"][i, j] < 0.05]
        notes.append(f"{lab}: связь с задержкой выше случайной у пар {', '.join(got)}." if got else f"{lab}: связи с задержкой выше случайной не найдено.")
        coh = M.links(F)["coh"][iu].mean()
        notes.append(f"{lab}: средняя когерентность {A.ru(coh, 2)}. Она растёт от общего минуса и проведения тканями, поэтому связью не считается.")
    return figs, notes


FA = (("fa_front", "F3", "F4"), ("fa_centre", "C3", "C4"), ("fa_back", "P3", "P4"))


def _asymmetry(d: dict) -> dict:
    q, A = PARAMS["asymmetry"], _an()
    b = _blocks(d, q)
    names, f = d["names"], b["f"]
    have = [k for k in FA if k[1] in names and k[2] in names]
    if not have:
        raise A.AnalysisError("нет ни одной симметричной пары электродов")
    good = [s for s in b["blocks"] if s["psd"] is not None]
    clean = q["epoch_s"] * sum(len(s["ep"]) for s in good)
    rows, notes, figs, gaps = [], [], [], {}
    asym = lambda p, k: float(M.asymmetry(np.exp(M.log_power(f, p[names.index(k[1])], *ALPHA)), np.exp(M.log_power(f, p[names.index(k[2])], *ALPHA))))
    for k in have:
        r = _row(k[0], f"ln {k[2]} − ln {k[1]}, 8–13 Гц", np.array([asym(s["psd"], k) for s in good]), "ln")
        r.update(p=None, test="интервал по блокам")
        rows.append(r)
        if len(good) >= 2:
            part = lambda t: float(np.mean([asym(np.mean([e["p"] for e in s["ep"][t::2]], axis=0), k) for s in good]))
            n = len(good) // 2
            time_ = [float(np.mean([asym(s["psd"], k) for s in g])) for g in (good[:n], good[n:])]
            gaps[k[0]] = max(abs(part(0) - part(1)), abs(time_[0] - time_[1]))
            rows.append({"id": f"{k[0]}_halves", "label": f"{k[2]} − {k[1]}: вторая половина записи минус первая", "value": A._r(time_[1] - time_[0]), "unit": "ln", "ci": None, "effect": None, "p": None, "n": len(good), "test": "описание"})
            rows.append({"id": f"{k[0]}_odd", "label": f"{k[2]} − {k[1]}: чётные окна минус нечётные", "value": A._r(part(1) - part(0)), "unit": "ln", "ci": None, "effect": None, "p": None, "n": len(good), "test": "описание"})
    if len(names) >= 4 and good:  # тот же расчёт относительно среднего всех электродов
        alt = {**d, "x": d["x"] - d["x"].mean(axis=1, keepdims=True)}
        w = int(q["epoch_s"] * d["fs"])
        for k in have:
            v = [asym(np.mean([M.multitaper(alt["x"][e["i"]:e["i"] + w].T, d["fs"])[1] for e in s["ep"]], axis=0), k) for s in good]
            r = _row(f"{k[0]}_avg", f"{k[2]} − {k[1]} относительно среднего электродов", np.array(v), "ln")
            r.update(p=None, test="интервал по блокам")
            rows.append(r)
            one = _pick(rows, k[0])
            if one["ci"] and r["ci"] and one["value"] * r["value"] < 0 and all(z["ci"][0] * z["ci"][1] > 0 for z in (one, r)):
                notes.append(f"{k[2]} − {k[1]}: знак меняется при другом общем электроде. Направление асимметрии по этой записи не определено.")
    m = {"fa_clean": clean, "fa_gap": gaps.get(have[0][0])}
    if clean < q["min_clean_s"] or len(good) < q["min_blocks"]:
        v = ("insufficient", "Данных недостаточно", f"Чистых данных {A.ru(clean, 0)} с в {len(good)} блоках, нужно не меньше {q['min_clean_s']} с в {q['min_blocks']}. Асимметрия по короткой записи ненадёжна.")
        rows = []
    else:
        r = rows[0]
        steady = r["ci"] and gaps[have[0][0]] <= max(q["steady_ln"], r["ci"][1] - r["ci"][0])
        v = (("described", "Асимметрия измерена", f"{have[0][2]} − {have[0][1]}: {_num(r)}. Половины данных расходятся на {A.ru(gaps[have[0][0]], 2)}. Плюс значит, что альфа сильнее справа.") if steady else
             ("weak", "Асимметрия меняется внутри записи", f"{have[0][2]} − {have[0][1]}: {_num(r)}, но половины данных расходятся на {A.ru(gaps[have[0][0]], 2)}. Одним числом её описывать не стоит."))
        lab = [f"{i + 1}. {d['labels'].get(s['cls'], s['cls'])}" for i, s in enumerate(good)]
        figs = [{"kind": "line", "title": "Асимметрия по блокам", "sub": "ln справа − ln слева, 8–13 Гц", "x": lab, "series": [{"label": f"{k[2]} − {k[1]}", "y": [A._r(asym(s["psd"], k)) for s in good]} for k in have], "ylabel": "ln", "marks": [{"y": 0}]},
                _spectrum(d, b, [names.index(have[0][1]), names.index(have[0][2])])]
    notes += ["Разный контакт электродов тоже даёт постоянную разницу сторон, поэтому отличие от нуля само по себе ничего не значит.", "О настроении, характере и здоровье это число не говорит."]
    return {"metrics": {**(_values(rows) if rows else {}), **m}, "verdict": v, "notes": notes, "epochs": b["epochs"], "threshold": b["threshold"], "stats": rows, "figures": figs}


def _quiet(d: dict) -> dict:
    q, A = PARAMS["quiet_rest"], _an()
    segs = [s for s in d["segs"] if s["phase"] == "cue"]
    if not segs:
        raise A.AnalysisError("в записи нет размеченных этапов")
    s0, fs = segs[0], d["fs"]
    a0, step = int(s0["a"] + max(q["skip_s"], voice.skip_s(d["exp"], q["skip_s"])) * fs), int(q["bin_s"] * fs)
    bins = [{"phase": "cue", "cls": "bin", "trial": i, "a": a, "b": a + step} for i, a in enumerate(range(a0, s0["b"] - step + 1, step))]
    if not bins:
        raise A.AnalysisError("отдых короче полуминуты")
    b = _blocks(d, {**q, "min_share": 0}, bins, 0.0)
    back, front = _sites(d, BACK), _sites(d, FRONT)
    ok = [i for i, s in enumerate(b["blocks"]) if s["psd"] is not None]
    if len(ok) < q["min_bins"]:
        return {"metrics": {}, "notes": [], "epochs": b["epochs"], "threshold": b["threshold"], "stats": [], "figures": [],
                "verdict": ("insufficient", "Данных недостаточно", f"Пригодных полуминут {len(ok)}, нужно не меньше {q['min_bins']}. Ход времени не оценивается.")}
    al = np.array([M.log_power(b["f"], b["blocks"][i]["psd"][back], *ALPHA).mean() for i in ok])
    th = np.array([M.log_power(b["f"], b["blocks"][i]["psd"][front], *THETA).mean() for i in ok])
    per, rows = 60 / q["bin_s"], []
    pct = lambda v: 100 * (math.exp(v * per) - 1)
    for k, lab, y in (("qr_ratio", "Тета / альфа", th - al), ("qr_alpha", f"Альфа, {_say(d, back)}", al), ("qr_theta", f"Тета, {_say(d, front)}", th)):
        t = M.trend(y, np.array(ok))
        rows.append({"id": k, "label": f"{lab}: изменение за минуту", "value": A._r(pct(t["slope"])), "unit": "%", "ci": [A._r(pct(v)) for v in t["ci"]], "effect": {"name": "τ", "value": A._r(t["tau"], 3)}, "p": A._r(t["p"]), "n": t["n"],
                     "test": "Манна — Кендалла с поправкой на зависимость соседних точек"})
    prim, extra, notes = rows[:1], _holm(rows[1:]), []
    r = prim[0]
    m = {}
    x, whole = d["x"][a0:s0["b"]], not any(a0 < k < s0["b"] for k in d["breaks"])
    share = b["epochs"]["clean"] / max(1, b["epochs"]["total"])
    if whole and len(x) >= q["dfa_min_s"] * fs and share >= q["dfa_share"]:
        env = np.abs(signal.hilbert(A._filt(d["x"][:, back], fs, *ALPHA, d["breaks"])[a0:s0["b"]], axis=0))
        k = int(fs / 10)
        env = env[:len(env) // k * k].reshape(-1, k, len(back)).mean(axis=1)
        sc = np.unique(np.geomspace(q["dfa_s"][0] * 10, min(q["dfa_s"][1] * 10, len(env) // 10), 12).astype(int))
        z = [M.dfa(e, sc)["alpha"] for e in env.T]
        m["qr_dfa"] = float(np.mean(z))
        extra.append({"id": "qr_dfa", "label": "Длинная память альфа-ритма, окна 3–50 с", "value": A._r(m["qr_dfa"]), "unit": "", "ci": None, "effect": None, "p": None, "n": len(back), "test": "описание; 0,5 — памяти нет"})
    else:
        notes.append("Длинная память альфа-ритма не посчитана: для неё нужно больше восьми минут без разрывов и не меньше 90 % чистых данных.")
    if _sig(r, q):
        v = ("clear", "Отношение теты к альфе " + ("растёт" if r["value"] > 0 else "снижается"), f"За минуту оно меняется на {_num(r)}.")
    else:
        v = ("absent", "Устойчивого изменения со временем не видно", f"Отношение теты к альфе за минуту меняется на {_num(r)}: интервал включает ноль или связь со временем случайна.")
    notes.append("Это ход сигнала во времени, а не измерение сонливости. Так же действуют скука, расслабление и подсыхание пасты.")
    t = [A._r((i + 0.5) * q["bin_s"] / 60) for i in ok]
    db = lambda y: [A._r(10 * (z - y[0]) / math.log(10)) for z in y]
    fig = {"kind": "line", "title": "Альфа и тета во времени", "sub": "полуминутные средние относительно первой", "x": t, "series": [{"label": "Альфа", "y": db(al)}, {"label": "Тета", "y": db(th)}], "xlabel": "минуты", "ylabel": "дБ", "marks": [{"y": 0}]}
    out = _wrap(b, prim, extra, v, notes, [fig])
    out["metrics"].update(m)
    return out


# ---------------------------------------------------------------- состояния
def _state(d: dict, key: str, prim: list[tuple], extra: list[tuple], pairs: list[tuple], texts: dict, notes: list | None = None, topo: tuple | None = None) -> dict:
    """Общий отчёт «условия против условий». Сравнение: (показатель, подпись, a, z, зона, полоса | "tbr" | "exp" | "asym")."""
    q = PARAMS[key]
    b = _blocks(d, q)
    f, names, zone = b["f"], d["names"], {"front": _sites(d, FRONT[:3]), "back": _sites(d, BACK)}

    def one(k):
        mid, lab, a, z, at, what = k
        if what == "asym":
            if not {"F3", "F4"} <= set(names):
                return None
            l, r = names.index("F3"), names.index("F4")
            return _row(mid, lab, _diff(_by(b, lambda p: M.log_power(f, p[r], *ALPHA) - M.log_power(f, p[l], *ALPHA)), a, z), "ln")
        at = zone[at]
        lab = f"{lab}, {_say(d, at)}"
        if what == "exp":
            return _row(mid, lab, _diff(_part(_fits(b, at, q), 0), a, z), "")
        if what == "tbr":
            return _row(mid, lab, _diff(_by(b, lambda p: (M.log_power(f, p[at], *THETA) - M.log_power(f, p[at], *BETA)).mean()), a, z))
        return _row(mid, lab, _diff(_power(b, at, what), a, z))
    P, X = _holm([r for k in prim if (r := one(k))]), _holm([r for k in extra if (r := one(k))])
    hit, note = [r for r in P if _sig(r, q)], _muscle(b, list(range(len(names))), pairs, q)
    if v := _enough(P, q):
        pass
    elif hit:
        said = "; ".join(f"{r['label']}: {_num(r)}" for r in hit)
        v = ("weak" if note else "clear", texts["yes"], said + ("." if not note else ". Но вместе с заданием менялся и уровень мышц, поэтому источник отличия неясен."))
    else:
        v = ("absent", texts["no"], "; ".join(f"{r['label']}: {_num(r)}" for r in P) + ". Случайный разброс между повторами не меньше этого отличия.")
    figs = [_spectrum(d, b, zone["back"], "Спектр сзади")] + ([_spectrum(d, b, zone["front"], "Спектр спереди")] if zone["front"] != zone["back"] else [])
    figs.append(_bars("Изменения с 95 % интервалом", [r for r in P + X if r["unit"] == "%"]))
    if topo:
        figs += _topo(d, b, *topo)
    return _wrap(b, P, X, v, [note, *(notes or [])], figs)


def _workload(d: dict) -> dict:
    return _state(d, "workload", [("wl_theta", "Тета, счёт против покоя", "ld_calc", "ld_rest", "front", THETA), ("wl_alpha", "Альфа, счёт против покоя", "ld_calc", "ld_rest", "back", ALPHA)],
                  [("wl_recall_theta", "Тета, воспоминание против покоя", "ld_recall", "ld_rest", "front", THETA), ("wl_recall_alpha", "Альфа, воспоминание против покоя", "ld_recall", "ld_rest", "back", ALPHA),
                   ("wl_diff_theta", "Тета, счёт против воспоминания", "ld_calc", "ld_recall", "front", THETA), ("wl_diff_alpha", "Альфа, счёт против воспоминания", "ld_calc", "ld_recall", "back", ALPHA),
                   ("wl_exp", "Наклон фона, счёт минус покой", "ld_calc", "ld_rest", "front", "exp")], [("ld_calc", "ld_rest"), ("ld_recall", "ld_rest")],
                  {"yes": "Спектр при счёте отличается от покоя", "no": "Отличия счёта от покоя не найдено"},
                  ["Программа знает только заданную команду, а не то, что человек делал в уме.", NOT_BRAIN_PLACE], (ALPHA, "ld_calc", "ld_rest", "Альфа: счёт против покоя"))


def _calm_focus(d: dict) -> dict:
    return _state(d, "calm_focus", [("cf_alpha", "Альфа, расслабление против сосредоточения", "cf_calm", "cf_focus", "back", ALPHA), ("cf_theta", "Тета, расслабление против сосредоточения", "cf_calm", "cf_focus", "front", THETA)],
                  [("cf_tbr", "Тета / бета, расслабление против сосредоточения", "cf_calm", "cf_focus", "front", "tbr"), ("cf_exp", "Наклон фона, расслабление минус сосредоточение", "cf_calm", "cf_focus", "back", "exp")], [("cf_calm", "cf_focus")],
                  {"yes": "Спектр двух состояний различается", "no": "Отличия между состояниями не найдено"},
                  ["Отчёт сравнивает две команды. Уровень концентрации или расслабления он не измеряет.", NOT_BRAIN_PLACE], (ALPHA, "cf_calm", "cf_focus", "Альфа: расслабление против сосредоточения"))


def _breath(d: dict) -> dict:
    return _state(d, "breath", [("br_alpha", "Альфа, медленное дыхание против обычного", "br_slow", "br_own", "back", ALPHA)],
                  [("br_theta", "Тета, медленное дыхание против обычного", "br_slow", "br_own", "front", THETA), ("br_exp", "Наклон фона, медленное дыхание минус обычное", "br_slow", "br_own", "back", "exp")], [("br_slow", "br_own")],
                  {"yes": "Альфа при медленном дыхании отличается", "no": "Отличия альфы между видами дыхания не найдено"},
                  ["Само дыхание не измерялось. Круг на экране двигался только в одном из заданий: часть отличия может идти от картинки."])


def _recall_mood(d: dict) -> dict:
    no = [] if {"F3", "F4"} <= set(d["names"]) else ["Электродов F3 и F4 не было: асимметрия не посчитана."]
    return _state(d, "recall_mood", [("rm_asym", "Асимметрия ln F4 − ln F3, приятное минус нейтральное", "rm_nice", "rm_road", "front", "asym"), ("rm_alpha", "Альфа, приятное против нейтрального", "rm_nice", "rm_road", "back", ALPHA)],
                  [("rm_nice_rest", "Альфа, приятное против покоя", "rm_nice", "rm_look", "back", ALPHA), ("rm_road_rest", "Альфа, нейтральное против покоя", "rm_road", "rm_look", "back", ALPHA)], [("rm_nice", "rm_road")],
                  {"yes": "Два воспоминания различаются по спектру", "no": "Отличия между воспоминаниями не найдено"},
                  [*no, "Эмоции отчёт не распознаёт. Отличие может идти от яркости или интереса к воспоминанию, а не от его окраски.", NOT_BRAIN_PLACE])


def _sound_rating(d: dict) -> dict:
    q, A = PARAMS["sound_rating"], _an()
    b = _blocks(d, {**q, "min_epochs": 1})
    back = _sites(d, BACK)
    score, cues = {"yes": 1, "unsure": 0, "no": -1}, [s for s in d["segs"] if s["phase"] == "cue"]
    says = {t: score[v] for t, v in d.get("answers", {}).items()}
    table = []
    for c in dict.fromkeys(s["cls"] for s in cues):
        v = [says[s["trial"]] for s in cues if s["cls"] == c and s["trial"] in says]
        table.append({"cls": c, "label": d["labels"].get(c, c), "n": len(v), "mean": A._r(np.mean(v)) if v else None, "yes": v.count(1), "unsure": v.count(0), "no": v.count(-1)})
    use = [(says[c["trial"]], float(M.log_power(b["f"], s["psd"][back], *ALPHA).mean()), s["cls"]) for s, c in zip(b["blocks"], cues) if s["psd"] is not None and c["trial"] in says]
    rate, y, cls = (np.array(v) for v in zip(*use)) if use else (np.zeros(0), np.zeros(0), np.zeros(0, str))
    m = {"sr_answers": len(says)}
    figs = [{"kind": "bars", "title": "Ваши оценки звуков", "x": [t["label"] for t in table], "series": [{"label": n, "y": [t[k] for t in table]} for k, n in (("yes", "Приятно"), ("unsure", "Нейтрально"), ("no", "Неприятно"))], "ylabel": "ответов"}] if says else []
    base = {"epochs": b["epochs"], "threshold": b["threshold"], "ratings": table, "figures": figs}
    if len(rate) < q["min_answers"]:
        return {**base, "metrics": m, "notes": [], "stats": [], "verdict": ("insufficient", "Данных недостаточно", f"Звуков с ответом и чистым сигналом {len(rate)}, нужно не меньше {q['min_answers']}. Отвечайте после каждого звука.")}
    if sorted(np.unique(rate, return_counts=True)[1])[-2:][0] < q["min_each"] or len(set(rate)) < 2:
        return {**base, "metrics": m, "notes": [], "stats": [], "verdict": ("described", "Оценки записаны", "Почти все звуки получили одну и ту же оценку, поэтому связь с сигналом не считается.")}
    rng, R, Y = np.random.default_rng(0), stats.rankdata(rate), stats.rankdata(y)
    rho = float(np.corrcoef(R, Y)[0, 1])
    boot = [np.corrcoef(R[i], Y[i])[0, 1] for i in rng.integers(0, len(R), (2000, len(R))) if np.ptp(R[i]) > 0]
    grp = [np.flatnonzero(cls == c) for c in np.unique(cls)]

    def p_of(groups):
        """Двусторонний p перестановки ответов внутри групп."""
        real, rnd = 0.0, np.zeros(q["permutations"])
        for g in groups:
            r, z = R[g] - R[g].mean(), Y[g] - Y[g].mean()
            real += r @ z
            rnd += rng.permuted(np.tile(r, (len(rnd), 1)), axis=1) @ z
        return float((1 + (np.abs(rnd) >= abs(real) - 1e-9).sum()) / (1 + len(rnd)))
    allp, inp = p_of([np.arange(len(R))]), p_of(grp)
    row = lambda k, lab, v, ci, p, test: {"id": k, "label": lab, "value": A._r(v), "unit": "ρ", "ci": ci, "effect": None, "p": A._r(p), "n": len(R), "test": test}
    inner = np.concatenate([np.stack([R[g] - R[g].mean(), Y[g] - Y[g].mean()]) for g in grp], axis=1)
    rin = float((inner[0] @ inner[1]) / math.sqrt((inner[0] ** 2).sum() * (inner[1] ** 2).sum())) if (inner[0] ** 2).sum() > 0 else None
    st = [row("sr_rho", f"Альфа, {_say(d, back)}, и оценка звука", rho, [A._r(v) for v in np.percentile(boot, [2.5, 97.5])], allp, "Спирмен, перестановки ответов"),
          row("sr_within", "То же внутри одного и того же звука", rin, None, inp if rin is not None else None, "перестановки ответов внутри звука")]
    m["sr_rho"] = rho
    if rin is not None and inp < q["alpha"]:
        v = ("clear", "Альфа связана с вашей оценкой", f"Связь ρ = {A.ru(rho, 2)}. Она видна и внутри одного и того же звука, поэтому не сводится к различию звуков.")
    elif allp < q["alpha"]:
        v = ("weak", "Альфа и оценка связаны, но это может быть различие звуков", f"Связь ρ = {A.ru(rho, 2)}. Внутри одного и того же звука она не подтверждена.")
    else:
        v = ("absent", "Связи альфы с оценкой не найдено", f"Связь ρ = {A.ru(rho, 2)}: такая бывает и случайно.")
    figs.append({"kind": "points", "title": "Альфа во время звука и оценка", "sub": _say(d, back), "x": ["Неприятно", "Нейтрально", "Приятно"], "series": [{"label": "Альфа", "y": [[A._r(10 * z / math.log(10)) for z in y[rate == k]] for k in (-1, 0, 1)]}], "ylabel": "дБ"})
    return {**base, "metrics": m, "stats": st, "verdict": v, "notes": ["Начало звука берётся по программным меткам. Окно анализа начинается позже и от этой неточности почти не зависит.", "Оценка — это ваше ощущение. По сигналу студия её не угадывает."]}


# ---------------------------------------------------------------- движение
def _mu_mirror(d: dict) -> dict:
    q = PARAMS["mu_mirror"]
    b = _blocks(d, q)
    names, f = d["names"], b["f"]
    hand = [i for i, n in enumerate(names) if n in ("C3", "C4")]
    if not hand:
        raise _an().AnalysisError("нет электродов C3 и C4 над двигательной областью")
    back = [i for i, n in enumerate(names) if n in ("Oz", "O1", "O2")] or [i for i, n in enumerate(names) if n in BACK]
    mu, beta, occ = _power(b, hand, ALPHA), _power(b, hand, BETA), _power(b, back, ALPHA) if back else None
    where = _say(d, hand)
    say = {"mm_own": "своё движение", "mm_watch": "наблюдение", "mm_imagine": "представление", "mm_dot": "движущаяся точка"}
    P = _holm([_row(k, f"Мю, {where}: {say[k]} против неподвижной кисти", _diff(mu, k, "mm_still")) for k in ("mm_own", "mm_watch", "mm_imagine")])
    own, watch, imag = P
    X = [_row("mm_watch_dot", f"Мю, {where}: наблюдение против движущейся точки", _diff(mu, "mm_watch", "mm_dot"))]
    if occ:
        only = {c: {r: mu[c][r] - occ[c][r] for r in v if r in occ.get(c, {})} for c, v in mu.items()}
        X += [_row("mm_local", f"Наблюдение: {where} относительно {_say(d, back)}", _diff(only, "mm_watch", "mm_still")), _row("mm_imagine_local", f"Представление: {where} относительно {_say(d, back)}", _diff(only, "mm_imagine", "mm_still")),
              _row("mm_occ", f"Альфа, {_say(d, back)}: наблюдение против неподвижной кисти", _diff(occ, "mm_watch", "mm_still"))]
    spec = [dict(r) for r in X[:2]]  # обе проверки обязательны, поэтому поправка между ними не нужна
    X += [_row(f"{k}_beta", f"Бета, {where}: {say[k]} против неподвижной кисти", _diff(beta, k, "mm_still")) for k in ("mm_own", "mm_watch", "mm_imagine")]
    side = {"C3", "C4"} <= set(names)
    if side:
        l, r = names.index("C3"), names.index("C4")
        lat = _by(b, lambda p: M.log_power(f, p[l], *ALPHA) - M.log_power(f, p[r], *ALPHA))
        X += [_row("mm_side", "Мю при движении: C3 относительно C4", _diff(lat, "mm_own", "mm_still")), _row("mm_imagine_side", "Мю при представлении: C3 относительно C4", _diff(lat, "mm_imagine", "mm_still"))]
    _holm(X)
    notes = [_muscle(b, hand, [("mm_own", "mm_still"), ("mm_watch", "mm_still"), ("mm_imagine", "mm_still")], q)]
    if v := _enough(P, q):
        pass
    elif _sig(watch, q, -1):
        if occ and all(_sig(r, q, -1) for r in spec):
            v = ("clear", "Мю над двигательной областью слабеет при наблюдении", f"Наблюдение: {_num(watch)}. Ослабление сильнее, чем на затылке и чем при виде движущейся точки. Своё движение: {_num(own)}.")
        else:
            v = ("weak", "Мю слабеет при наблюдении, но это может быть затылочная альфа", f"Наблюдение: {_num(watch)}. Отдельно от затылка и от движущейся точки это ослабление не подтверждено" + ("." if occ else ": электрода сзади не было."))
    elif _sig(own, q, -1):
        v = ("described", "Мю слабеет при движении, при наблюдении отличия не видно", f"Своё движение: {_num(own)}. Наблюдение: {_num(watch)}. Представление: {_num(imag)}.")
    else:
        v = ("absent", "Ослабления мю не видно даже при своём движении", f"Своё движение: {_num(own)}. Проверьте места C3 и C4: без этого ответа остальные задания толковать нельзя.")
    notes.append("Двигалась ли рука при наблюдении и представлении, прибор не измерял.")
    names_ = {"mm_own": "Своё движение", "mm_watch": "Наблюдение", "mm_imagine": "Представление", "mm_dot": "Движущаяся точка"}
    zones = [("Мю", hand, ALPHA), ("Бета", hand, BETA)] + ([("Альфа сзади", back, ALPHA)] if back else [])
    ser = []
    for n, at, band in zones:
        r = [_row("", "", _diff(_power(b, at, band), k, "mm_still")) for k in names_]
        ser.append({"label": n, "y": [z["value"] for z in r], "lo": [(z["ci"] or [None] * 2)[0] for z in r], "hi": [(z["ci"] or [None] * 2)[1] for z in r]})
    figs = [{"kind": "bars", "title": "Изменение против неподвижной кисти", "x": list(names_.values()), "series": ser, "ylabel": "%"}, _spectrum(d, b, hand, "Спектр над двигательной областью"),
            *_topo(d, b, ALPHA, "mm_watch", "mm_still", "Мю: наблюдение против неподвижной кисти")]
    return _wrap(b, P, X, v, notes, figs)


def _move_beta(d: dict) -> dict:
    q, A, fs = PARAMS["move_beta"], _an(), d["fs"]
    names = d["names"]
    at = [names.index("C3")] if "C3" in names else _sites(d, CENTRE)
    cues = [s for s in d["segs"] if s["phase"] == "cue"]
    kind = {"mv_still": ["still"], "mv_ready": ["ready"], "mv_go": ["move", "after"]}
    on = lambda s: s.get("on", s["a"])
    segs = [{"phase": "cue", "cls": k, "trial": s["trial"], "a": int(on(s) + q["windows_s"][k][0] * fs), "b": min(int(on(s) + q["windows_s"][k][1] * fs), s["b"])} for s in cues for k in kind.get(s["cls"], [])]
    b = _blocks(d, q, segs, 0.0)
    say, w = {"ready": "подготовка", "move": "движение", "after": "после движения"}, _say(d, at)
    beta, mu = _power(b, at, REBOUND), _power(b, at, ALPHA)
    P = _holm([_row(f"mv_{k}", f"Бета 15–30 Гц, {w}: {say[k]} против покоя", _diff(beta, k, "still")) for k in say])
    X = [_row(f"mv_{k}_mu", f"Мю 8–13 Гц, {w}: {say[k]} против покоя", _diff(mu, k, "still")) for k in say]
    if {"C3", "C4"} <= set(names):
        l, r = names.index("C3"), names.index("C4")
        lat = _by(b, lambda p: M.log_power(b["f"], p[l], *REBOUND) - M.log_power(b["f"], p[r], *REBOUND))
        X += [_row("mv_side", "Бета во время движения: C3 относительно C4", _diff(lat, "move", "still")), _row("mv_after_side", "Бета после движения: C3 относительно C4", _diff(lat, "after", "still"))]
    _holm(X)
    ready, move, after = P
    notes = [_muscle(b, at, [("ready", "still"), ("move", "still"), ("after", "still")], q)]
    down, up = _sig(ready, q, -1) or _sig(move, q, -1), _sig(after, q, 1)
    all_ = f"Подготовка: {_num(ready)}. Движение: {_num(move)}. После: {_num(after)}." if min(r["n"] for r in P) else ""
    if v := _enough(P, q):
        pass
    elif down and up:
        v = ("clear", "Бета слабеет перед движением или во время него и усиливается после", all_)
    elif down:
        v = ("weak", "Бета слабеет, но усиления после движения не видно", all_ + " Попробуйте сжимать короче и сразу расслаблять кисть.")
    elif up:
        v = ("weak", "Бета усиливается после движения, но ослабления до него не видно", all_)
    else:
        v = ("absent", "Изменений беты вокруг движения не видно", all_ + " Проверьте место C3.")
    if not all("on" in s for s in cues):
        notes.append("Голос был выключен: время отсчитывается от появления команды на экране.")
    notes.append("Начало самого движения не измерялось, время отсчитывается от конца команды по программным меткам.")
    figs = [_bars("Бета по этапам, против покоя", P, [say[k].capitalize() for k in say])]
    if v[0] != "insufficient" and (z := _move_map(d, b, cues, on, at, q)):
        figs.insert(0, z)
    figs.append(_spectrum({**d, "labels": {"still": "Покой", "ready": "Подготовка", "move": "Движение", "after": "После движения"}}, b, at, "Спектр по этапам"))
    return _wrap(b, P, X, v, notes, figs)


def _move_map(d: dict, b: dict, cues: list, on, at: list[int], q: dict) -> dict | None:
    """Карта ослабления и усиления вокруг команды «сожмите», база — спокойная рука того же повтора."""
    fs, A, (t0, t1) = d["fs"], _an(), q["map_s"]
    fr, pad, bin_ = np.arange(q["map_hz"][0], q["map_hz"][1] + 1.0), 1.0, int(d["fs"] / 10)
    ok = {(s["cls"], s["rep"]) for s in b["blocks"] if s["psd"] is not None}
    by = {c: [s for s in cues if s["cls"] == c] for c in ("mv_still", "mv_go")}
    cut = lambda s, u, z: d["x"][int(on(s) + (u - pad) * fs):int(on(s) + (z + pad) * fs), at].T
    go, rest = [], []
    for r, (s, g) in enumerate(zip(by["mv_still"], by["mv_go"])):
        if not {("still", r), ("move", r), ("after", r)} <= ok or any(on(s) - fs < k < on(g) + (t1 + pad) * fs for k in d["breaks"]) or on(s) < 0 or on(g) + (t1 + pad) * fs > len(d["x"]):
            continue
        go.append(cut(g, t0, t1))
        rest.append(cut(s, 1.0, 3.0))
    if len(go) < q["min_pairs"]:
        return None
    P = np.mean([M.tf_power(np.array([x[c] for x in go]), fs, fr, pad) for c in range(len(at))], axis=0)
    R = np.mean([M.tf_power(np.array([x[c] for x in rest]), fs, fr, pad).mean(axis=2) for c in range(len(at))], axis=0)
    n = P.shape[2] // bin_
    e = M.erds(P[:, :, :n * bin_].reshape(len(P), len(fr), n, bin_).mean(axis=3), R)
    return {"kind": "heatmap", "title": f"Ослабление и усиление ритмов, {_say(d, at)}", "sub": f"среднее по {len(go)} движениям; база — спокойная рука", "x": [A._r(t0 + (i + 0.5) * bin_ / fs, 3) for i in range(n)], "y": [float(v) for v in fr],
            "z": [[A._r(v, 3) for v in row] for row in e], "xlabel": "секунды от команды", "ylabel": "Гц", "zlabel": "%", "marks": [{"x": 0, "label": "команда"}]}


FN: dict = {"rest_profile": _rest_profile, "alpha_react": _alpha_react, "asymmetry": _asymmetry, "quiet_rest": _quiet, "workload": _workload, "calm_focus": _calm_focus, "breath": _breath, "recall_mood": _recall_mood,
            "sound_rating": _sound_rating, "mu_mirror": _mu_mirror, "move_beta": _move_beta}
