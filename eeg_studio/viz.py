"""Расчёты для просмотра записей: кривые, спектрограммы, спектры с доверительной полосой, ERD/ERS, сердце, мышцы, решения модели.

Только показ: ни один показатель отчёта (analysis.py) отсюда не берётся и не меняется. Сигнал читается кусками, поэтому многочасовая запись не занимает память.
Единицы — отсчёты АЦП. Уровни в дБ — 10·log10 от АЦП²; сравнивать их можно только внутри одной записи. Источников в мозге и томографии здесь нет."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import signal, stats

from . import analysis as A
from . import config, sigdiag, storage
from .experiments import library

PIECE_S, PAD_S = 120.0, 4.0
LONG_S = 3600.0  # средние по заданиям считаются по записям не длиннее часа
EMG, ECG = ("emg", "effort", "fatigue"), ("ecg", "hrv")
VIEW = {"eeg": (1.0, 45.0), "emg": (20.0, 200.0), "ecg": (1.0, 40.0), "eog": (0.3, 10.0)}
FMAX = {"eeg": 45.0, "emg": 200.0, "ecg": 45.0, "eog": 20.0}
PAIRS = [("Fp1", "Fp2"), ("F7", "F8"), ("F3", "F4"), ("FC3", "FC4"), ("T7", "T8"), ("C3", "C4"), ("P7", "P8"), ("P3", "P4"), ("O1", "O2")]
MIN_ERD, MIN_ROC, UNIT_MIN = 8, 10, 6
Error = A.AnalysisError


# ---------------------------------------------------------------- запись
class Rec:
    """Паспорт записи и чтение любого куска; в память целиком она не читается."""

    def __init__(self, sid: str):
        self.sid, self.r = sid, storage.open_session(sid)
        m = self.meta = dict(self.r.meta)
        self.fs = float(m["fs"])
        self.exp = m.get("experiment") or {}
        self.n = int(self.r.n_samples)
        nch = int(m.get("n_channels") or 1)
        su = A.setup_of(m) or {}
        self.ch = [c for c in su.get("channels", []) if c < nch] or list(range(nch))
        pos = m.get("positions") or []
        self.names = [str(x) for x in su.get("names") or [pos[c] if c < len(pos) else f"K{c + 1}" for c in self.ch]]
        meth = A.method_for(m)
        self.kind = su.get("signal") or ("emg" if meth in EMG else "ecg" if meth in ECG else "eog" if meth == "eog" else "eeg")
        self.breaks = sorted(int(b) for b in self.r.segment_bounds())
        self.board = m.get("source_kind") == "device" and not m.get("simulated")

    def read(self, a: int, b: int) -> np.ndarray:
        return self.r.read(max(0, a), min(self.n, b)).astype(np.float64)[:, self.ch]

    def cuts(self, a: int, b: int) -> list[int]:
        return [k - a for k in self.breaks if a < k < b]


def _key(sid: str) -> tuple:
    f = config.SESSIONS_DIR / sid / "meta.json"
    return config.ACTIVE_PROFILE_ID, sid, f.stat().st_mtime_ns if f.exists() else 0


def cached(size: int):
    """Кэш по участнику, записи и времени её паспорта: чужое или прежнее не отдаётся."""
    def wrap(fn):
        g = lru_cache(size)(lambda key, *a: fn(key[1], *a))
        out = lambda sid, *a: g(_key(sid), *a)
        out.clear = g.cache_clear
        out.__name__ = fn.__name__
        CACHES.append(g)
        return out
    return wrap


CACHES: list = []


@cached(8)
def rec(sid: str) -> Rec:
    return Rec(sid)


def forget() -> None:
    for g in CACHES:
        g.cache_clear()


@cached(1)
def _whole(sid: str) -> dict:
    """Запись целиком для расчётов по заданиям (те же этапы и начало действия, что в отчёте)."""
    r = rec(sid)
    if r.n / r.fs > LONG_S:
        raise Error("запись длиннее часа: средние по заданиям для неё не считаются")
    d = A._load(sid)
    for s in d["segs"]:
        s["key"], s["label"] = _cond(s["phase"], s["cls"], d["labels"])
    return d


def _cond(phase: str, cls, labels: dict) -> tuple[str, str]:
    if phase in ("rest", "prep", "ready", "iti") or cls in (None, "", config.NO_COMMAND):
        return "rest", "Отдых"
    pre = {"show": "Показ: ", "delay": "Пауза: "}.get(phase, "")
    return (f"{phase}:" if pre else "") + str(cls), pre + str(labels.get(cls) or cls)


def pairs(names: list[str]) -> list[tuple[str, str]]:
    return [p for p in PAIRS if set(p) <= set(names)]


def info(sid: str) -> dict:
    r = rec(sid)
    m, ev = r.meta, r.r.events()
    p = library.BY_ID.get(r.exp.get("id") or "")
    lab = {c.id: c.label for c in p.classes} if p else {}
    said = {e.get("class_id"): e.get("label") for e in ev if e.get("kind") == "segment_start" and e.get("label")}
    segs = []
    for s in A._segments(ev, r.n):
        k, name = _cond(s["phase"], s["cls"], {**said, **lab})
        segs.append({"a": s["a"] / r.fs, "b": s["b"] / r.fs, "key": k, "label": name, "trial": s["trial"], "phase": s["phase"]})
    conds: dict[str, dict] = {}
    for s in segs:
        c = conds.setdefault(s["key"], {"key": s["key"], "label": s["label"], "n": 0, "s": 0.0})
        c["n"] += 1
        c["s"] = round(c["s"] + s["b"] - s["a"], 1)
    return {"id": sid, "title": m.get("title") or "Запись", "started": m.get("started"), "fs": r.fs, "duration": r.n / r.fs, "names": r.names, "channels": r.ch, "kind": r.kind, "unit": A.unit_name(m),
            "source_kind": m.get("source_kind"), "simulated": bool(m.get("simulated")), "protocol": r.exp.get("id"), "segs": segs, "conds": sorted(conds.values(), key=lambda c: c["key"] == "rest"),
            "marks": [{"t": int(e["sample"]) / r.fs, "label": e.get("label") or "метка"} for e in ev if e.get("kind") == "marker"],
            "breaks": [b / r.fs for b in r.breaks], "pairs": pairs(r.names) if r.kind == "eeg" else [], "view": VIEW[r.kind], "fmax": min(FMAX[r.kind], r.fs / 2 - 1),
            "positions": {n: config.POSITIONS_10_20[n] for n in r.names if n in config.POSITIONS_10_20} if r.kind == "eeg" else {},
            "long": r.n / r.fs > LONG_S, "report": A.method_for(m), "bands": {k: list(v) for k, v in config.BANDS.items()}}


# ---------------------------------------------------------------- осциллограммы
def _band(x: np.ndarray, fs: float, lo: float | None, hi: float | None, cuts: list[int]) -> np.ndarray:
    """Без сдвига по времени; отдельно на каждом непрерывном куске. lo/hi=None — сигнал как записан (без постоянной составляющей)."""
    if lo is None and hi is None:
        return x - np.median(x, axis=0)
    return A._filt(x, fs, max(0.1, lo or 0.1), hi or fs / 2 * 0.95, cuts)


def _pieces(r: Rec, a: int, b: int):
    step, pad = int(PIECE_S * r.fs), int(PAD_S * r.fs)
    for i in range(a, b, step):
        j = min(b, i + step)
        i0, j0 = max(0, i - pad), min(r.n, j + pad)
        yield i, j, i0, j0, r.read(i0, j0)


@cached(24)
def trace(sid: str, t0: float, t1: float, buckets: int, lo: float | None, hi: float | None, env: bool = False) -> dict:
    """Наименьшее и наибольшее в каждой корзине: короткий выброс не теряется ни при каком масштабе. env — огибающая мышцы (СКЗ по 0,1 с)."""
    r = rec(sid)
    a, b = max(0, int(t0 * r.fs)), min(r.n, int(np.ceil(t1 * r.fs)))
    if b - a < 2:
        raise Error("в этом участке нет данных")
    nb = int(min(max(50, buckets), 4000, b - a))
    ed = np.linspace(a, b, nb + 1).astype(int)
    mn, mx = np.full((len(r.ch), nb), np.inf, np.float32), np.full((len(r.ch), nb), -np.inf, np.float32)
    for i, j, i0, j0, x in _pieces(r, a, b):
        y = _band(x, r.fs, lo, hi, r.cuts(i0, j0))
        if env:
            y = envelope(y, r.fs)
        y = y[i - i0:j - i0]
        k0, k1 = np.searchsorted(ed, i, "right") - 1, np.searchsorted(ed, j, "left")
        st = np.maximum(ed[k0:k1], i) - i
        mn[:, k0:k1] = np.minimum(mn[:, k0:k1], np.minimum.reduceat(y, st, axis=0).T)
        mx[:, k0:k1] = np.maximum(mx[:, k0:k1], np.maximum.reduceat(y, st, axis=0).T)
    return {"t0": a / r.fs, "t1": b / r.fs, "min": mn, "max": mx}


def envelope(y: np.ndarray, fs: float, win_s: float = 0.1) -> np.ndarray:
    w = max(1, int(win_s * fs))
    c = np.cumsum(np.vstack([np.zeros((1, y.shape[1])), y ** 2]), axis=0)
    i = np.arange(len(y))
    a, b = np.maximum(0, i - w // 2), np.minimum(len(y), i + w - w // 2)
    return np.sqrt(np.maximum(c[b] - c[a], 0) / (b - a)[:, None])


# ---------------------------------------------------------------- время × частота
@cached(6)
def tf(sid: str, t0: float, t1: float, cols: int = 900) -> dict:
    """Спектр по окнам 1 с. Окно с разрывом — пропуск (NaN), а не ноль."""
    r = rec(sid)
    w = int(r.fs)
    a, b = max(0, int(t0 * r.fs)), min(r.n, int(t1 * r.fs))
    if b - a < w:
        raise Error("участок короче секунды: спектр не считается")
    st = np.unique(np.linspace(a, b - w, int(min(max(2, cols), max(2, (b - a - w) / r.fs / 0.1)))).astype(int))
    f = np.fft.rfftfreq(w, 1 / r.fs)
    keep = f <= min(FMAX[r.kind], r.fs / 2 - 1)
    P = np.full((len(st), len(r.ch), int(keep.sum())), np.nan, np.float32)
    br = np.array(r.breaks)
    win = np.hanning(w)[:, None]
    for i in range(0, len(st), 200):
        q = st[i:i + 200]
        x = r.read(q[0], q[-1] + w)
        for j, s in enumerate(q):
            if len(br) and ((br > s) & (br < s + w)).any():
                continue
            y = x[s - q[0]:s - q[0] + w]
            P[i + j] = (2 * np.abs(np.fft.rfft((y - y.mean(axis=0)) * win, axis=0)) ** 2 / (r.fs * (win ** 2).sum())).T[:, keep]
    f = f[keep]
    B = np.stack([P[:, :, (f >= lo) & (f < hi)].sum(axis=2) if ((f >= lo) & (f < hi)).any() else np.zeros(P.shape[:2]) for lo, hi in config.BANDS.values()], axis=2)
    db = lambda v: 10 * np.log10(v + 1e-6)
    return {"t": (st + w / 2) / r.fs, "f": f, "P": db(P).transpose(1, 2, 0), "bands": db(B).transpose(1, 2, 0), "names": list(config.BANDS)}


# ---------------------------------------------------------------- качество контакта
@cached(4)
def quality(sid: str) -> dict:
    """Состояние каждого канала по секундам (sigdiag). Многочасовая запись считается по десять минут."""
    r = rec(sid)
    w, out = int(600 * r.fs), None
    size = r.n if r.n / r.fs <= LONG_S else w
    for i in range(0, r.n, size):
        q = sigdiag.summary(r.read(i, i + size), r.fs, r.names, r.cuts(i, i + size), adc=r.meta.get("adc_max"), sig=r.kind, board=r.board)
        if out is None:
            out = {"titles": q["titles"], "step_s": q["step_s"], "channels": [{"name": n, "spans": []} for n in r.names]}
        for c, z in zip(out["channels"], q["channels"]):
            c["spans"] += [{**s, "a": s["a"] + i / r.fs, "b": s["b"] + i / r.fs} for s in z["spans"]]
    # строка sigdiag описывает окно в две секунды от своего начала, поэтому её место на оси — середина окна
    half, end = (sigdiag.WIN_S - sigdiag.HOP_S) / 2, round(r.n / r.fs, 3)
    for c in out["channels"]:
        for i, s in enumerate(c["spans"]):
            s["a"], s["b"] = s["a"] + half if i else 0.0, s["b"] + half if i + 1 < len(c["spans"]) else max(end, s["b"] + half)
        t = sum(s["b"] - s["a"] for s in c["spans"]) or 1
        c["good_pct"] = round(100 * sum(s["b"] - s["a"] for s in c["spans"] if s["state"] == "ok") / t, 1)
        c["lost_pct"] = round(100 * sum(s["b"] - s["a"] for s in c["spans"] if s["state"] in sigdiag.CONTACT) / t, 1)
    return {**out, "contact": list(sigdiag.CONTACT)}


# ---------------------------------------------------------------- спектры условий
def ci(v: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Среднее и доверительный интервал Стьюдента по строкам; меньше трёх строк — интервала нет (NaN)."""
    v = np.asarray(v, float)
    m = v.mean(axis=0)
    if len(v) < 3:
        return m, m * np.nan, m * np.nan
    h = stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(axis=0, ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


@cached(6)
def _units(sid: str, picked: tuple | None = None) -> dict:
    """Спектры пригодных окон 2 с по условиям и единица счёта: задание (среднее его окон), а если заданий меньше шести — само окно."""
    d = _whole(sid)
    fs = d["fs"]
    if picked:
        a, b = (int(q * fs) for q in picked)
        n = len(d["x"])
        segs = [{"a": a, "b": min(b, n), "cls": "in", "key": "in", "label": "Выделенный участок"}] + [{"a": i, "b": j, "cls": "out", "key": "out", "label": "Остальная запись"} for i, j in ((0, a), (b, n)) if j > i]
    else:
        segs = [{**s, "cls": s["key"], "a": s.get("on", s["a"])} for s in d["segs"]]
    # записи без этапов: один спектр всей записи
    segs = segs or [{"a": 0, "b": len(d["x"]), "cls": "all", "key": "all", "label": "Вся запись"}]
    ep, _ = A._epochs(d, segs, 0.5 if not picked and len(segs) > 1 else 0.0, 2.0, 3.0, by_cls=True)
    if not ep:
        raise Error("этапы короче двух секунд: спектр условий не считается")
    w = int(2 * fs)
    f = np.fft.rfftfreq(w, 1 / fs)
    keep = (f >= 1) & (f <= min(100, fs / 2 - 1))
    by: dict[str, dict[int, list]] = {}
    at: dict[str, list[int]] = {}
    total: dict[str, int] = {}
    for e in ep:
        s = segs[e["seg"]]
        total[s["key"]] = total.get(s["key"], 0) + 1
        if e["why"] is None:
            by.setdefault(s["key"], {}).setdefault(e["seg"], []).append(A._psd(d["x"][e["i"]:e["i"] + w], fs)[:, keep] + 1e-6)
            at.setdefault(s["key"], []).append(e["i"])
    trials = bool(by) and min(map(len, by.values())) >= UNIT_MIN
    return {"f": f[keep], "names": d["names"], "label": {s["key"]: s["label"] for s in segs}, "by": by, "at": at, "total": total, "trials": trials, "w": w,
            "raw": {k: np.array([np.mean(v, axis=0) for v in seg.values()] if trials else [v for q in seg.values() for v in q]) for k, seg in by.items()}}


@cached(6)
def spectra(sid: str, picked: tuple | None = None) -> dict:
    """Спектр каждого условия в дБ. Единица счёта — задание (среднее его пригодных окон); если заданий меньше шести, то окно 2 с: такая полоса уже настоящей, и это сказано.
    picked=(a, b) в секундах — выделенный участок против остальной записи."""
    u0 = _units(sid, picked)
    f, names, by = u0["f"], u0["names"], u0["by"]
    rows, asym = [], []
    ps = pairs(names) if rec(sid).kind == "eeg" else []
    for k, seg in by.items():
        raw = u0["raw"][k]
        m, lo, hi = ci(10 * np.log10(raw))
        rows.append({"key": k, "label": u0["label"][k], "n": len(raw), "windows": sum(map(len, seg.values())), "total": u0["total"][k], "mean": m, "lo": lo, "hi": hi})
        for bn, (a, b) in config.BANDS.items():
            z = 10 * np.log10(raw[:, :, (f >= a) & (f < b)].sum(axis=2))
            for left, right in ps:
                v = z[:, names.index(right)] - z[:, names.index(left)]
                m1, l1, h1 = ci(v)
                asym.append({"pair": f"{left}/{right}", "band": bn, "key": k, "mean": float(m1), "lo": A._r(l1), "hi": A._r(h1), "n": len(v)})
    return {"f": f, "names": names, "rows": rows, "unit": "trials" if u0["trials"] else "windows", "asym": asym}


# ---------------------------------------------------------------- распределения и сравнение условий
@cached(6)
def dist(sid: str) -> dict:
    """Мощность ритмов каждого задания (или окна) в дБ и разница каждой пары условий: дБ, 95 % интервал Уэлча, размер эффекта g Хеджеса; надёжность — с поправкой на все каналы и ритмы."""
    u = _units(sid)
    if rec(sid).kind != "eeg":
        raise Error("это не ЭЭГ: ритмы здесь не сравниваются")
    f, keys = u["f"], list(u["raw"])
    val = {k: np.stack([10 * np.log10(u["raw"][k][:, :, (f >= a) & (f < b)].sum(axis=2)) for a, b in config.BANDS.values()], axis=1) for k in keys}  # (единица, ритм, канал)
    diffs = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            x, y = val[a], val[b]
            n, m = len(x), len(y)
            if min(n, m) < 5:
                continue
            va, vb = x.var(axis=0, ddof=1) / n, y.var(axis=0, ddof=1) / m
            se, d = np.sqrt(va + vb) + 1e-12, x.mean(axis=0) - y.mean(axis=0)
            df = (va + vb) ** 2 / (va ** 2 / (n - 1) + vb ** 2 / (m - 1) + 1e-30)
            h = stats.t.ppf(0.975, df) * se
            sd = np.sqrt(((n - 1) * x.var(axis=0, ddof=1) + (m - 1) * y.var(axis=0, ddof=1)) / (n + m - 2)) + 1e-12
            p = 2 * stats.t.sf(np.abs(d / se), df)
            diffs.append({"a": a, "b": b, "d": d.astype(np.float32), "lo": (d - h).astype(np.float32), "hi": (d + h).astype(np.float32), "g": (d / sd * (1 - 3 / (4 * (n + m) - 9))).astype(np.float32),
                          "p": p.astype(np.float32), "sig": fdr(p).astype(np.float32)})
    return {"names": u["names"], "bands": list(config.BANDS), "unit": "trials" if u["trials"] else "windows",
            "conds": [{"key": k, "label": u["label"][k], "n": len(val[k]), "v": val[k].astype(np.float32)} for k in keys], "diffs": diffs}


# ---------------------------------------------------------------- связность
MIN_WPLI, WPLI_PERM = 20, 400


def wpli(X: np.ndarray, rng, perm: int = WPLI_PERM) -> tuple[np.ndarray, np.ndarray]:
    """Взвешенный индекс запаздывания фазы без смещения (Vinck, 2011), среднее по частотам: X (окна, каналы, частоты), комплексный спектр → значение и p каждой пары каналов.
    p — перестановкой окон одного канала: мощность та же, одновременность потеряна."""
    i, j = np.triu_indices(X.shape[1], 1)

    def stat(q):  # q: (..., окна, частоты), мнимая часть взаимного спектра
        s2 = (q ** 2).sum(axis=-2)
        num, den = q.sum(axis=-2) ** 2 - s2, np.abs(q).sum(axis=-2) ** 2 - s2
        return np.sqrt(np.maximum((num / np.maximum(den, 1e-30)).mean(axis=-1), 0))
    v = np.array([stat((X[:, a] * X[:, b].conj()).imag) for a, b in zip(i, j)])
    hit = np.ones(len(v))
    for _ in range(perm):
        o = rng.permutation(len(X))
        hit += np.array([stat((X[:, a] * X[o][:, b].conj()).imag) for a, b in zip(i, j)]) >= v
    return v, hit / (perm + 1)


@cached(4)
def connect(sid: str) -> dict:
    """Связность каналов по условиям и ритмам. Одновременные (без запаздывания) совпадения индекс не учитывает: их даёт и общий опорный электрод, и растекание сигнала по голове."""
    r = rec(sid)
    if r.kind != "eeg":
        raise Error("связность считается только для ЭЭГ")
    if len(r.names) < 2:
        raise Error("нужны хотя бы два канала")
    u, x, rng = _units(sid), _whole(sid)["x"], np.random.default_rng(0)
    w, fs = u["w"], r.fs
    f = np.fft.rfftfreq(w, 1 / fs)
    n, rows = len(u["names"]), []
    i, j = np.triu_indices(n, 1)
    for k, at in u["at"].items():
        if len(at) < MIN_WPLI:
            continue
        seg = np.array([x[a:a + w] for a in at], float)
        X = np.fft.rfft((seg - seg.mean(axis=1, keepdims=True)) * np.hanning(w)[None, :, None], axis=1).transpose(0, 2, 1)
        z, sig = np.full((len(config.BANDS), n, n), np.nan, np.float32), np.zeros((len(config.BANDS), n, n), np.float32)
        for bi, (a, b) in enumerate(config.BANDS.values()):
            v, p = wpli(X[:, :, (f >= a) & (f < b)], rng)
            ok = fdr(p)
            z[bi, i, j] = z[bi, j, i] = v
            sig[bi, i, j] = sig[bi, j, i] = ok
        rows.append({"key": k, "label": u["label"][k], "n": len(at), "z": z, "sig": sig})
    if not rows:
        raise Error(f"для связности нужно не меньше {MIN_WPLI} пригодных окон по 2 секунды в одном условии")
    return {"names": u["names"], "bands": list(config.BANDS), "conds": rows}


# ---------------------------------------------------------------- вызванный ответ
@cached(4)
def erp(sid: str) -> dict:
    """Средний ответ на начало задания: 0,5–30 Гц, −0,2…0,8 с, минус средний уровень до начала; 95 % интервал по заданиям и каждое задание строкой.
    Время — по программным меткам: пока задержка вывода не измерена, постоянный сдвиг не исключён, поэтому задержки пиков здесь не считаются."""
    d = _whole(sid)
    if rec(sid).kind != "eeg":
        raise Error("это не ЭЭГ: вызванный ответ здесь не считается")
    fs, br = d["fs"], np.array(d["breaks"])
    cues = [s for s in d["segs"] if s["key"] != "rest" and s["phase"] not in ("feedback",)]
    a0, b0 = int(0.2 * fs), int(0.8 * fs)
    cues = [s for s in cues if s["a"] - a0 >= 0 and s["a"] + b0 <= len(d["x"]) and not ((br > s["a"] - a0) & (br < s["a"] + b0)).any()]
    y = A._filt(d["x"], fs, 0.5, 30, d["breaks"])
    e = np.array([y[s["a"] - a0:s["a"] + b0] for s in cues]).reshape(len(cues), a0 + b0, y.shape[1])
    total = {k: sum(s["key"] == k for s in cues) for k in dict.fromkeys(s["key"] for s in cues)}
    if len(e):
        m = np.ptp(e, axis=1)
        good = ~(m > A.limit_by_condition(m, [s["key"] for s in cues], 4.0, MIN_ERD)).any(axis=1)
        e, cues = e[good], [s for s, g in zip(cues, good) if g]
    who = np.array([s["key"] for s in cues])
    use = [k for k in total if (who == k).sum() >= MIN_ERD]
    if not use:
        raise Error(f"нужно не меньше {MIN_ERD} пригодных заданий одного вида")
    e = e - e[:, :a0].mean(axis=1, keepdims=True)
    q = max(1, int(fs / 125))
    n = e.shape[1] // q
    e = e[:, :n * q].reshape(len(e), n, q, -1).mean(axis=2)
    label, out = {s["key"]: s["label"] for s in cues}, []
    for k in use:
        v = e[who == k]
        m, lo, hi = ci(v)
        out.append({"key": k, "label": label[k], "n": len(v), "total": total[k], "mean": m.T.astype(np.float32), "lo": lo.T.astype(np.float32), "hi": hi.T.astype(np.float32), "v": v.transpose(2, 0, 1).astype(np.float32)})
    return {"names": d["names"], "t": (np.arange(n) + 0.5) * q / fs - a0 / fs, "conds": out}


# ---------------------------------------------------------------- ERD/ERS
def morlet(x: np.ndarray, fs: float, freqs: np.ndarray) -> np.ndarray:
    """Мощность вейвлетами Морле: x (задания, отсчёты) → (задания, частоты, отсчёты). Число периодов растёт с частотой: 3 на 4 Гц, 10 на 20 Гц и выше."""
    n = x.shape[-1]
    f = np.fft.fftfreq(n, 1 / fs)
    X = np.fft.fft(x, axis=-1)
    sd = freqs / np.clip(freqs / 2, 3, 10)  # ширина по частоте, Гц
    G = 2 * np.exp(-0.5 * ((f[None, :] - freqs[:, None]) / sd[:, None]) ** 2) * (f > 0)
    return np.abs(np.fft.ifft(X[:, None, :] * G[None], axis=-1)) ** 2


def fdr(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Поправка Бенджамини — Хохберга: какие точки карты отличаются от базового уровня, если ложных среди них допускается доля q."""
    v = np.sort(np.nan_to_num(p, nan=1.0).ravel())
    ok = np.flatnonzero(v <= q * np.arange(1, len(v) + 1) / len(v))
    return p <= v[ok[-1]] if len(ok) else np.zeros(p.shape, bool)


@cached(4)
def erds(sid: str) -> dict:
    """Изменение мощности вокруг начала задания, % от базового уровня, среднее по заданиям (минус — ослабление ритма, плюс — усиление).
    Базовый уровень: 1,5…0,5 с до задания, если перед ним был отдых; при чередовании заданий без отдыха — средний уровень по всему показанному отрезку всех заданий."""
    d = _whole(sid)
    if rec(sid).kind != "eeg":
        raise Error("это не ЭЭГ: ослабление и усиление ритмов здесь не считаются")
    fs, x, br = d["fs"], d["x"], np.array(d["breaks"])
    cues = [s for s in d["segs"] if s["phase"] in ("cue", "imagine", "think") and s["key"] != "rest" and not s.get("cut")]
    if len(cues) < MIN_ERD:
        raise Error(f"нужно не меньше {MIN_ERD} заданий одного вида")
    at = [int(s.get("on", s["a"])) for s in cues]
    durs = [(s["b"] - o) / fs for s, o in zip(cues, at)]
    post = float(min(np.median(durs), 12.0))
    if post < 1:
        raise Error("задания короче секунды")
    rest = [s for s in d["segs"] if s["key"] == "rest"]
    before = np.mean([any(r["b"] >= o - 0.1 * fs and r["a"] <= o - 1.5 * fs for r in rest) for o in at]) > 0.8
    pre, pad, tail = 2.0, 1.0, 1.0
    a0, b0 = int((pre + pad) * fs), int((post + tail + pad) * fs)
    ok = [i for i, o in enumerate(at) if o - a0 >= 0 and o + b0 <= len(x) and not ((br > o - a0) & (br < o + b0)).any()]
    freqs = np.arange(4.0, min(40.0, fs / 2 - 5) + 1)
    bin_ = max(1, int(fs / 20))
    n = (a0 + b0) // bin_
    t = (np.arange(n) + 0.5) * bin_ / fs - pre - pad
    see = (t >= -pre) & (t <= post + tail)
    raw = np.array([x[at[i] - a0:at[i] + b0] for i in ok]).reshape(len(ok), a0 + b0, x.shape[1])
    if len(raw):  # порог для всех заданий один; для размаха — больший из порогов условий: сильный ритм не помеха
        y, h = A._filt(x, fs, 1, 45, d["breaks"]), A._filt(x, fs, 55, 95, d["breaks"]) if fs > 200 else None
        cut = lambda v: np.array([v[at[i] - int(pre * fs):at[i] + int(post * fs)] for i in ok])
        m = np.ptp(cut(y), axis=1)
        bad = (m > A.limit_by_condition(m, [cues[i]["key"] for i in ok], 4.0, MIN_ERD)).any(axis=1)
        if h is not None:
            q = cut(h).std(axis=1)
            bad |= (q > [A.clip_threshold(c, 4.0) for c in q.T]).any(axis=1)
        raw, ok = raw[~bad], [i for i, z in zip(ok, bad) if not z]
    keys = list(dict.fromkeys(s["key"] for s in cues))
    label = {s["key"]: s["label"] for s in cues}
    who = np.array([cues[i]["key"] for i in ok])
    base = (t >= -1.5) & (t <= -0.5) if before else see
    bands = {"mu": (8, 13), "beta": (13, 30)}
    use = [k for k in keys if (who == k).sum() >= MIN_ERD]
    if not use:
        raise Error(f"после исключения помех осталось меньше {MIN_ERD} заданий каждого вида")
    maps = np.zeros((len(use), x.shape[1], len(freqs), int(see.sum())), np.float32)
    curves = np.zeros((len(use), x.shape[1], 2, 3, int(see.sum())), np.float32)
    sig = np.zeros(maps.shape, np.float32)
    rng = np.random.default_rng(0)
    for c in range(x.shape[1]):
        P = np.concatenate([morlet(raw[i:i + 8, :, c] - raw[i:i + 8, :, c].mean(axis=1, keepdims=True), fs, freqs)[:, :, :n * bin_].reshape(-1, len(freqs), n, bin_).mean(axis=3) for i in range(0, len(raw), 8)])
        common = np.mean([P[who == k][:, :, base].mean(axis=(0, 2)) for k in use], axis=0)
        for ki, k in enumerate(use):
            q = P[who == k]
            maps[ki, c] = 100 * (q.mean(axis=0)[:, see] / (q[:, :, base].mean(axis=(0, 2)) if before else common)[:, None] - 1)
            sig[ki, c] = fdr(stats.ttest_1samp(q[:, :, see] - (q[:, :, base].mean(axis=2) if before else common[None])[:, :, None], 0, axis=0).pvalue)
            for bi, (lo, hi) in enumerate(bands.values()):
                # каждая частота делится на свой базовый уровень: иначе кривую определяли бы самые низкие частоты полосы
                m = (freqs >= lo) & (freqs < hi)
                z = (q[:, m] / (q[:, m][:, :, base].mean(axis=(0, 2)) if before else common[m])[None, :, None]).mean(axis=1)
                pick = rng.integers(0, len(z), (400, len(z)))
                bs = z[pick].mean(axis=1)
                bs = 100 * (bs[:, see] / bs[:, base].mean(axis=1, keepdims=True) - 1) if before else 100 * (bs[:, see] - 1)
                curves[ki, c, bi] = [100 * (z.mean(axis=0)[see] - 1), *np.percentile(bs, [2.5, 97.5], axis=0)]
    return {"t": t[see], "f": freqs, "names": d["names"], "bands": {k: list(v) for k, v in bands.items()}, "post": post, "baseline": [-1.5, -0.5] if before else None,
            "conds": [{"key": k, "label": label[k], "n": int((who == k).sum()), "total": sum(s["key"] == k for s in cues)} for k in use], "maps": maps, "sig": sig, "curves": curves}


# ---------------------------------------------------------------- сердце
def rpeaks(x: np.ndarray, fs: float, breaks: list[int] = ()) -> dict:
    """R-зубцы одного канала. Поиск — тот же, что в отчёте (analysis.beats), вершина уточняется параболой. ok — интервал без разрыва, в пределах 40–180 ударов в минуту
    и отличается от соседних не больше чем на 30 %: иначе зубец пропущен или найден лишний."""
    y = A._filt(np.asarray(x, float)[:, None], fs, *A.PARAMS["ecg"]["band_hz"], list(breaks))[:, 0]
    pk, h = A.beats(y, fs), int(0.05 * fs)
    if len(pk) < 3:
        return {"t": [], "rr": [], "ok": [], "sign": 1}
    loc = [y[max(0, i - h):i + h + 1] for i in pk]
    sign = 1 if np.median([v.max() for v in loc]) >= np.median([-v.min() for v in loc]) else -1
    at = []
    for i in pk:
        k = int(np.clip(max(0, i - h) + np.argmax(sign * y[max(0, i - h):i + h + 1]), 1, len(y) - 2))
        a, b, c = sign * y[k - 1:k + 2]
        at.append(k + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0))
    at = np.array(at)
    rr = np.diff(at) / fs
    ok = np.array([not any(at[i] < k <= at[i + 1] for k in breaks) and 60 / 180 <= rr[i] <= 60 / 40 for i in range(len(rr))])
    for i in range(len(rr)):
        near = np.r_[rr[max(0, i - 5):i], rr[i + 1:i + 6]]
        ok[i] &= abs(rr[i] - np.median(near)) <= 0.3 * np.median(near)
    return {"t": at / fs, "rr": rr, "ok": ok, "sign": sign}


@cached(4)
def heart(sid: str) -> dict:
    r = rec(sid)
    if r.kind != "ecg":
        raise Error("в этой записи нет ЭКГ")
    if r.n / r.fs > LONG_S:
        raise Error("запись длиннее часа: зубцы для неё не ищутся")
    q = rpeaks(r.read(0, r.n)[:, 0], r.fs, r.breaks)
    if len(q["rr"]) < 10:
        raise Error("удары сердца не выделяются уверенно")
    good = float(np.mean(q["ok"]))
    v = np.asarray(q["rr"])[np.asarray(q["ok"], bool)]
    return {**q, "good": good, "bpm": 60 / float(np.mean(v)) if len(v) else None}


# ---------------------------------------------------------------- решения модели
def roc(score: np.ndarray, pos: np.ndarray) -> dict:
    """ROC по заданиям. Площадь равна доле пар «есть/нет», где у «есть» оценка выше (ничья — половина)."""
    score, pos = np.asarray(score, float), np.asarray(pos, bool)
    u = np.unique(score)[::-1]
    fp = [0.0] + [float((score[~pos] >= t).mean()) for t in u]
    tp = [0.0] + [float((score[pos] >= t).mean()) for t in u]
    return {"fpr": fp, "tpr": tp, "auc": float(np.trapezoid(tp, fp))}


def chance_limit(n: int, k: int) -> float:
    """Доля верных ответов, которую чистое угадывание из k равновероятных вариантов превышает реже чем в 5 % случаев."""
    return float(stats.binom.ppf(0.95, n, 1 / k) / n) if n else float("nan")


def decisions(rows: list[dict], classes: list[str]) -> dict:
    """rows: {cls, p: {класс: вероятность}} по одному на задание → матрица ошибок, доля верных, порог случайности, ROC для двух классов."""
    ix = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), int)
    for r in rows:
        r["pred"] = max(classes, key=lambda c: r["p"][c])
        r["conf"], r["ok"] = float(r["p"][r["pred"]]), r["pred"] == r["cls"]
        cm[ix[r["cls"]], ix[r["pred"]]] += 1
    n = len(rows)
    rec_ = [cm[i, i] / cm[i].sum() for i in range(len(classes)) if cm[i].sum()]
    out = {"classes": classes, "rows": rows, "confusion": cm.tolist(), "n": n, "accuracy": float(np.trace(cm) / n) if n else None, "balanced": float(np.mean(rec_)) if rec_ else None,
           "chance": 1 / len(classes), "limit": chance_limit(n, len(classes)), "roc": None}
    if len(classes) == 2 and cm.sum(axis=1).min() >= MIN_ROC:
        out["roc"] = roc([r["p"][classes[1]] for r in rows], [r["cls"] == classes[1] for r in rows])
    return out


def models_for(sid: str) -> list[dict]:
    from .ml import train
    r = rec(sid)
    return [{"id": m["id"], "name": m["algorithm_name"], "created": m["created"], "trained_here": sid in (m["sessions"] or [])} for m in train.list_models()
            if r.exp.get("id") and m.get("protocol_id") == r.exp.get("id") and m.get("positions") == r.meta.get("positions") and m.get("source_kind") == r.meta.get("source_kind") and abs((m.get("fs") or 0) - r.fs) < 1e-6]


@cached(4)
def classifier(sid: str, mid: str) -> dict:
    """Готовая модель на этой записи: ничего не обучается и не сохраняется. Если запись была в обучении, числа завышены, и это отмечено."""
    from .ml import train
    from .ml.dataset import build_windows
    from . import profiles
    me = next((m for m in models_for(sid) if m["id"] == mid), None)
    if me is None:
        raise Error("модель не подходит к этой записи: другой опыт, электроды или частота")
    profiles.require_model(mid)
    b = train.load_model(mid)
    est, meta = b["model"], b["meta"]
    ws = build_windows([sid], win_s=meta["win_s"], step_s=meta["step_s"], reject_artifacts=False)
    order = [str(c) for c in est.classes_]
    P = est.predict_proba(ws.X)
    cls = [c for c in order if c != config.NO_COMMAND]
    p = library.BY_ID.get(rec(sid).exp.get("id") or "")
    lab = {config.NO_COMMAND: "нет команды", **({c.id: c.label for c in p.classes} if p else {})}
    rows = []
    for g in dict.fromkeys(ws.groups.tolist()):
        for c in cls:
            m = (ws.groups == g) & (ws.y == c) & ~ws.artifact
            if m.any():
                q = P[m][:, [order.index(k) for k in cls]].mean(axis=0)
                q = q / max(1e-9, q.sum())
                rows.append({"cls": c, "t": float(ws.t_start[m].min()), "b": float(ws.t_start[m].max() + meta["win_s"]), "p": {k: float(v) for k, v in zip(cls, q)}})
    if not rows or len(cls) < 2:
        raise Error("в записи нет пригодных заданий из набора модели")
    i = np.argsort(ws.t_start)
    return {**decisions(sorted(rows, key=lambda r: r["t"]), cls), "model": me["name"], "trained_here": me["trained_here"], "threshold": meta.get("confidence_threshold"), "labels": lab, "order": order,
            "t": ws.t_start[i] + meta["win_s"], "P": P[i].T.astype(np.float32), "win_s": meta["win_s"]}


# ---------------------------------------------------------------- несколько записей
def overlay(sids: list[str]) -> dict:
    """Спектры и мощность полос нескольких записей одного участника. Условия берутся общие; интервалы — внутри каждой записи."""
    R = [rec(s) for s in sids]
    if len({(r.meta.get("source_kind"), bool(r.meta.get("simulated"))) for r in R}) > 1:
        raise Error("синтетику, наборы данных и личные записи сравнивать между собой нельзя")
    if {r.kind for r in R} != {"eeg"}:
        raise Error("спектры сравниваются только для записей ЭЭГ")
    names = [n for n in R[0].names if all(n in r.names for r in R)]
    if not names:
        raise Error("у этих записей нет общих электродов")
    S = [spectra(s) for s in sids]
    keys = [q["key"] for q in S[0]["rows"] if all(any(z["key"] == q["key"] for z in s["rows"]) for s in S)]
    if not keys:
        raise Error("у этих записей нет общих заданий")
    out = []
    for sid, r, s in zip(sids, R, S):
        c = [s["names"].index(n) for n in names]
        rows = {q["key"]: q for q in s["rows"]}
        out.append({"session": sid, "started": r.meta.get("started"), "rows": [{"key": k, "n": rows[k]["n"], "mean": rows[k]["mean"][c], "lo": rows[k]["lo"][c], "hi": rows[k]["hi"][c]} for k in keys]})
    return {"f": S[0]["f"], "names": names, "unit": S[0]["unit"] if len({s["unit"] for s in S}) == 1 else "mixed", "conds": [{"key": k, "label": next(q["label"] for q in S[0]["rows"] if q["key"] == k)} for k in keys], "records": out}
