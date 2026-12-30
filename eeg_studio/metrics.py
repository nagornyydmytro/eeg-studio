"""Показатели ЭЭГ: чистые функции без файлов и состояния. Время — последняя ось. Источники — ключи research/refs_neuro.json.

Главные ограничения шести каналов с одним общим минусом за ухом. Общий электрод добавляет один и тот же сигнал во все каналы, а ткани головы
разносят один источник по соседним электродам. И то и другое даёт связь БЕЗ задержки, поэтому корреляция, когерентность и PLV здесь не доказывают
взаимодействия областей. Главные меры связи — нечувствительные к нулевой задержке (imcoh, wpli2), и только вместе с порогом surrogate().
Полностью вопрос они не снимают: два смешанных источника с задержкой между собой дают ненулевые значения и на электродах, которые их лишь «слышат».

Единицы сигнала — отсчёты АЦП: абсолютная мощность сравнима только внутри одной записи, отношения и формы спектра — шире."""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, signal, stats

from . import dsp
from .ml.physiology import sign_flip_p

RATIOS = {"theta_beta": ("theta", "beta"), "alpha_theta": ("alpha", "theta")}


class TooShort(ValueError):
    """Данных меньше, чем нужно методу."""


def _need(have: float, need: float, what: str) -> None:
    if have < need:
        raise TooShort(f"{what}: нужно не меньше {need:g}, есть {have:g}")


# ---------------------------------------------------------------- спектр
def multitaper(x: np.ndarray, fs: float, nw: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Односторонняя спектральная плотность: среднее периодограмм с K = 2·NW − 1 окнами Слепяна (thomson1982_multitaper).
    P(f) = 2/(fs·K) · Σ_k |Σ_t x(t)·v_k(t)·e^(−2πift)|². Полуширина сглаживания NW/T Гц: 0,5 Гц для 4 с и NW = 2. Нужна хотя бы одна секунда.
    Для длинной записи и усреднения по окнам есть dsp.welch_psd (welch1967_psd)."""
    n = x.shape[-1]
    _need(n / fs, 1.0, "секунд")
    v = signal.windows.dpss(n, nw, int(2 * nw - 1))
    y = signal.detrend(x, axis=-1)
    p = np.zeros((*y.shape[:-1], n // 2 + 1))
    for w in v:  # по одному окну: длинная запись не требует памяти на все окна сразу
        p += np.abs(np.fft.rfft(y * w, axis=-1)) ** 2
    p *= 2 / (fs * len(v))
    p[..., 0] /= 2
    if n % 2 == 0:
        p[..., -1] /= 2
    return np.fft.rfftfreq(n, 1 / fs), p


def powers(f: np.ndarray, p: np.ndarray, bands: dict | None = None, total: tuple = (1.0, 45.0)) -> dict:
    """Абсолютная и относительная мощность диапазонов и их отношения. p: (…, частоты). abs = Σ P·Δf; rel = abs / мощность в total.
    Относительные доли связаны между собой: рост одной уменьшает остальные, а сдвиг фона 1/f меняет их без всякого ритма (donoghue2020_aperiodic)."""
    q = p.reshape(-1, p.shape[-1])
    a = {k: v.reshape(p.shape[:-1]) for k, v in dsp.band_powers(f, q, bands).items()}
    t = dsp.band_powers(f, q, {"t": total})["t"].reshape(p.shape[:-1])
    return {"abs": a, "rel": {k: v / t for k, v in a.items()}, "ratio": {k: a[u] / a[d] for k, (u, d) in RATIOS.items() if u in a and d in a}}


def log_power(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """ln средней плотности в [lo, hi): разность двух таких чисел не зависит от усиления канала."""
    m = (f >= lo) & (f < hi)
    return np.log(p[..., m].mean(axis=-1) + 1e-12)


def spectral_entropy(f: np.ndarray, p: np.ndarray, band: tuple = (1.0, 45.0)) -> np.ndarray:
    """Энтропия нормированного спектра, 0…1: −Σ q·ln q / ln N, q = P/ΣP (inouye1991_spectral_entropy). Равномерный спектр — 1, одна линия — около 0.
    Шумная оценка спектра занижает энтропию, поэтому сравнивать можно только спектры с одинаковым усреднением."""
    q = p[..., (f >= band[0]) & (f <= band[1])]
    q = q / q.sum(axis=-1, keepdims=True)
    return -(q * np.log(q + 1e-300)).sum(axis=-1) / math.log(q.shape[-1])


def _gauss(f, *g):
    return sum((a * np.exp(-((f - c) ** 2) / (2 * s ** 2)) for c, a, s in zip(g[0::3], g[1::3], g[2::3])), np.zeros(len(f)))


def aperiodic(f: np.ndarray, p: np.ndarray, band: tuple = (2.0, 40.0), max_peaks: int = 6, threshold: float = 2.0, min_height: float = 0.1,
              width: tuple = (1.0, 8.0)) -> dict:
    """Фон 1/f и ритмы над ним: log10 P(f) = offset − exponent·log10 f + Σ гауссиан (donoghue2020_aperiodic, вариант без «колена»).
    Порядок тот же, что в публикации: прямая по всем точкам → прямая по точкам не выше неё → поиск пиков выше threshold·SD остатка → совместная подгонка
    гауссиан → повторная прямая по спектру без пиков. width — допустимая полная ширина пика, Гц. Реализация своя, пакет specparam не используется.
    Условия: шаг частоты не крупнее 0,5 Гц, полоса не уже 15 Гц и без сетевой помехи; при r2 < 0,9 показатель степени не толкуется. Показатель зависит
    от полосы. Ответ: offset, exponent, r2, peaks [{hz, height (log10 над фоном), width}], f, fit, background."""
    m = (f >= max(band[0], 1e-6)) & (f <= band[1])
    f, y = f[m], np.log10(p[m] + 1e-30)
    _need(len(f), 20, "точек спектра")
    lf, df = np.log10(f), f[1] - f[0]
    line = lambda k: np.polyfit(lf[k], y[k], 1)
    b = line(np.ones(len(f), bool))
    low = y - np.polyval(b, lf) <= 0
    b = line(low) if low.sum() >= 3 else b
    r = y - np.polyval(b, lf)
    guess = []
    while len(guess) < max_peaks:
        i = int(np.argmax(r))
        if r[i] <= threshold * r.std() or r[i] <= min_height:
            break
        half = r[i] / 2  # ширина по ближайшему спаду до половины высоты: соседний пик её не раздувает
        a, z = i, i
        while a > 0 and r[a] > half:
            a -= 1
        while z < len(r) - 1 and r[z] > half:
            z += 1
        s = float(np.clip(2 * min(i - a or 99, z - i or 99) * df, *width) / 2.3548)
        guess.append((f[i], r[i], s))
        r = r - _gauss(f, *guess[-1])
    guess = [g for g in guess if f[0] + g[2] <= g[0] <= f[-1] - g[2]]  # пик на краю полосы не отличить от фона
    guess.sort()
    keep: list = []
    for g in guess:
        if keep and g[0] - 0.75 * g[2] < keep[-1][0] + 0.75 * keep[-1][2]:
            keep[-1] = max(keep[-1], g, key=lambda q: q[1])
        else:
            keep.append(g)
    g = [v for q in keep for v in q]
    if g:
        lo = [v for c, a, s in keep for v in (max(f[0], c - 3 * s), 0.0, width[0] / 2.3548)]
        hi = [v for c, a, s in keep for v in (min(f[-1], c + 3 * s), np.inf, width[1] / 2.3548 + 1e-9)]
        try:
            g = list(optimize.curve_fit(_gauss, f, y - np.polyval(b, lf), p0=np.clip(g, lo, hi), bounds=(lo, hi), max_nfev=2000)[0])
        except (RuntimeError, ValueError):
            pass
    pk = _gauss(f, *g)
    slope, offset = np.polyfit(lf, y - pk, 1)
    fit = offset + slope * lf + pk
    peaks = [{"hz": float(c), "height": float(a), "width": float(2.3548 * s)} for c, a, s in zip(g[0::3], g[1::3], g[2::3]) if a > min_height]
    ss = ((y - y.mean()) ** 2).sum()
    return {"offset": float(offset), "exponent": float(-slope), "r2": float(1 - ((y - fit) ** 2).sum() / ss) if ss > 0 else 0.0, "peaks": peaks,
            "f": f, "fit": fit, "background": offset + slope * lf}


def iaf(f: np.ndarray, p: np.ndarray, search: tuple = (7.0, 14.0), ap: dict | None = None) -> dict:
    """Личная частота альфа-ритма: пик над фоном 1/f и центр тяжести Σ f·A / Σ A, где A — мощность над фоном в search (corcoran2018_iaf).
    Нет отдельного пика — обе величины None: центр тяжести чистого шума всегда лежит посередине полосы и ничего не значит.
    Условия: не меньше 40 с чистых данных, шаг частоты не крупнее 0,5 Гц."""
    ap = ap or aperiodic(f, p)
    at = [q for q in ap["peaks"] if search[0] <= q["hz"] <= search[1]]
    if not at:
        return {"peak": None, "cog": None, "height": None}
    top = max(at, key=lambda q: q["height"])
    m = (f >= search[0]) & (f <= search[1])
    a = np.clip(p[m] - 10 ** (ap["offset"] - ap["exponent"] * np.log10(f[m])), 0, None)
    return {"peak": top["hz"], "cog": float((f[m] * a).sum() / a.sum()) if a.sum() > 0 else None, "height": top["height"]}


def stable_peaks(f: np.ndarray, epochs: np.ndarray, tol: float = 1.0, **kw) -> list[dict]:
    """Пики, которые есть и в первой, и во второй половине записи не дальше tol Гц друг от друга. epochs: (окна, частоты), по порядку записи.
    Пик одной половины может быть выбросом шума (donoghue2020_aperiodic советует проверять качество подгонки). Не меньше 10 окон в половине."""
    n = len(epochs) // 2
    _need(n, 10, "окон в половине записи")
    a, b = (aperiodic(f, e.mean(axis=0), **kw)["peaks"] for e in (epochs[:n], epochs[n:]))
    out = []
    for q in a:
        near = min(b, key=lambda r: abs(r["hz"] - q["hz"]), default=None)
        if near and abs(near["hz"] - q["hz"]) <= tol:
            out.append({"hz": (q["hz"] + near["hz"]) / 2, "height": (q["height"] + near["height"]) / 2, "halves": [q["hz"], near["hz"]]})
    return out


def asymmetry(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """ln(справа) − ln(слева) по мощности (allen2004_asymmetry_methods). Альфа обратна активности лишь предположительно, поэтому знак — о мощности, а не
    об «активности полушария». Условия: симметричные электроды и несколько минут чистых данных; контакт и толщина кости тоже дают постоянный сдвиг."""
    return np.log(right) - np.log(left)


# ---------------------------------------------------------------- форма и сложность сигнала
def hjorth(x: np.ndarray, fs: float) -> dict:
    """Параметры Хьорта (hjorth1970_parameters): activity = var x; mobility = √(var x′/var x), здесь в Гц (делено на 2π); complexity = mobility(x′)/mobility(x).
    У чистого синуса mobility равна его частоте, complexity — единице. Зависят от полосы фильтра."""
    d1 = np.gradient(x, 1 / fs, axis=-1)
    d2 = np.gradient(d1, 1 / fs, axis=-1)
    v0, v1, v2 = (np.var(q, axis=-1) for q in (x, d1, d2))
    return {"activity": v0, "mobility": np.sqrt(v1 / v0) / (2 * np.pi), "complexity": np.sqrt(v2 * v0) / v1}


def sample_entropy(x: np.ndarray, m: int = 2, r: float = 0.2) -> float:
    """SampEn = −ln(A/B): B — пары шаблонов длины m с расстоянием Чебышёва меньше r·SD, A — те же пары длины m + 1 (richman2000_sample_entropy).
    Память N², поэтому считается на окнах до 5000 отсчётов. Нужно не меньше 200 отсчётов; зависит от частоты дискретизации и фильтра.
    nan — ни одной совпавшей пары длины m + 1."""
    x = np.asarray(x, np.float32)
    n = len(x)
    _need(n, 200, "отсчётов")
    if n > 5000:
        raise ValueError("слишком длинное окно: разбейте запись")
    near = np.abs(x[:, None] - x[None, :]) < r * x.std()
    k = n - m
    b = near[:k, :k].copy()
    for i in range(1, m):
        b &= near[i:i + k, i:i + k]
    a = b & near[m:m + k, m:m + k]
    nb, na = int(b.sum()) - k, int(a.sum()) - k
    return float(-math.log(na / nb)) if na > 0 and nb > 0 else float("nan")


def permutation_entropy(x: np.ndarray, order: int = 4, delay: int = 1) -> float:
    """Энтропия порядковых узоров, 0…1: −Σ p·ln p / ln(order!) (bandt2002_permutation_entropy). Не зависит от усиления канала.
    Нужно не меньше 5·order! отсчётов."""
    x = np.asarray(x, float)
    n = len(x) - (order - 1) * delay
    _need(n, 5 * math.factorial(order), "отсчётов")
    k = np.argsort(np.lib.stride_tricks.sliding_window_view(x, (order - 1) * delay + 1)[:, ::delay], axis=1, kind="stable")
    c = np.unique(k @ (order ** np.arange(order)), return_counts=True)[1] / n
    return float(-(c * np.log(c)).sum() / math.log(math.factorial(order)))


def lz_phrases(s: str) -> int:
    """Число фраз разбора LZ76: каждая новая фраза — самая короткая, которой ещё не было в уже прочитанном тексте."""
    i = c = 0
    while i < len(s):
        k = 1
        while i + k <= len(s) and s[i:i + k] in s[:i + k - 1]:
            k += 1
        c, i = c + 1, i + k
    return c


def lempel_ziv(x: np.ndarray) -> float:
    """Сложность Лемпеля — Зива: c(n)·log2(n)/n для сигнала, разделённого по медиане (lempel1976_complexity). Случайный ряд — около 1 (при коротком окне
    чуть больше), периодический — близко к 0. Нужно не меньше 200 отсчётов; сравнимы только окна одной длины."""
    n = len(x)
    _need(n, 200, "отсчётов")
    s = (np.asarray(x) > np.median(x)).astype(np.uint8) + 48
    return lz_phrases(s.tobytes().decode()) * math.log2(n) / n


def higuchi(x: np.ndarray, kmax: int = 8) -> float:
    """Фрактальная размерность Хигути, 1…2: наклон ln L(k) от ln(1/k), L(k) — длина кривой по отсчётам через k (higuchi1988_fractal).
    Гладкая кривая — 1, броуновский шум — 1,5, белый — 2. Нужно не меньше 200 отсчётов; почти дублирует наклон спектра."""
    x = np.asarray(x, float)
    n = len(x)
    _need(n, max(200, 10 * kmax), "отсчётов")
    ks, L = np.arange(1, kmax + 1), []
    for k in ks:
        d = np.abs(x[k:] - x[:-k])
        L.append(np.mean([d[m::k].sum() * (n - 1) / (((n - 1 - m) // k) * k * k) for m in range(k)]))
    return float(np.polyfit(np.log(1 / ks), np.log(L), 1)[0])


def dfa(x: np.ndarray, scales: np.ndarray) -> dict:
    """Анализ флуктуаций без тренда (peng1994_dfa): интеграл центрированного ряда режется на окна s (перекрытие половина), в каждом вычитается прямая,
    F(s) — корень среднего квадрата остатка, alpha — наклон ln F от ln s. 0,5 — без памяти, 0,5…1 — длинная память, 1 — розовый шум, 1,5 — броуновский.
    Условия (hardstone2012_dfa_guide): наибольший масштаб не больше десятой части ряда; для ритма ЭЭГ берётся огибающая и масштабы много длиннее отклика
    фильтра, запись не короче нескольких минут без разрывов."""
    x = np.asarray(x, float)
    scales = np.unique(np.asarray(scales, int))
    _need(len(x), 10 * scales.max(), "отсчётов")
    _need(len(scales), 5, "масштабов")
    y, F = np.cumsum(x - x.mean()), []
    for s in scales:
        w = np.lib.stride_tricks.sliding_window_view(y, s)[::max(1, s // 2)]
        t = np.linspace(-1, 1, s)
        e = w - w.mean(axis=1, keepdims=True)
        e = e - np.outer(e @ t / (t @ t), t)
        F.append(np.sqrt(np.mean(e ** 2)))
    b = np.polyfit(np.log(scales), np.log(F), 1)
    r = np.log(F) - np.polyval(b, np.log(scales))
    return {"alpha": float(b[0]), "r2": float(1 - r.var() / np.log(F).var()), "scales": scales, "F": np.array(F)}


# ---------------------------------------------------------------- связь каналов
LINKS = ("coh", "plv", "imcoh", "pli", "wpli2")
ZERO_LAG_SAFE = ("imcoh", "pli", "wpli2")


def cross(epochs: np.ndarray, fs: float, band: tuple) -> np.ndarray:
    """Коэффициенты Фурье окон в полосе: (окна, каналы, частоты)."""
    n = epochs.shape[-1]
    f = np.fft.rfftfreq(n, 1 / fs)
    return np.fft.rfft(signal.detrend(epochs, axis=-1) * np.hanning(n), axis=-1)[..., (f >= band[0]) & (f <= band[1])]


def links(F: np.ndarray) -> dict[str, np.ndarray]:
    """Меры связи по окнам: матрицы каналы × каналы, среднее по частотам полосы. S — кросс-спектр окна, ⟨·⟩ — среднее по окнам.
    coh   |⟨S⟩| / √(⟨P1⟩⟨P2⟩) (nunez1997_coherence); plv |⟨S/|S|⟩| (lachaux1999_plv) — обе растут от общего минуса и проведения тканями;
    imcoh |Im⟨S⟩| / √(⟨P1⟩⟨P2⟩) (nolte2004_imaginary_coherency); pli |⟨sign Im S⟩| (stam2007_pli);
    wpli2 — квадрат wPLI без смещения: (|Σ Im S|² − Σ(Im S)²) / ((Σ|Im S|)² − Σ(Im S)²) (vinck2011_wpli), около нуля без связи, может быть чуть отрицательной.
    Все, кроме wpli2, завышены при малом числе окон (bastos2016_connectivity): сравнивайте с surrogate(). Условие: не меньше 30 окон."""
    n, c, _ = F.shape
    _need(n, 30, "окон")
    i, j = np.triu_indices(c, 1)
    S = F[:, i] * F[:, j].conj()
    P = (np.abs(F) ** 2).mean(axis=0)
    norm = np.sqrt(P[i] * P[j]) + 1e-30
    im, m = S.imag, S.mean(axis=0)
    q = (im ** 2).sum(axis=0)
    w = np.abs(im).sum(axis=0) ** 2 - q
    v = {"coh": np.abs(m) / norm, "plv": np.abs((S / (np.abs(S) + 1e-30)).mean(axis=0)), "imcoh": np.abs(m.imag) / norm, "pli": np.abs(np.sign(im).mean(axis=0)),
         "wpli2": (im.sum(axis=0) ** 2 - q) / np.where(w > 1e-12 * (np.abs(S) ** 2).sum(axis=0), w, np.inf)}
    out = {}
    for k, z in v.items():
        M = np.eye(c)
        M[i, j] = M[j, i] = z.mean(axis=1)
        out[k] = M
    return out


def surrogate(F: np.ndarray, n: int = 200, seed: int = 0, keys: tuple = ZERO_LAG_SAFE, alpha: float = 0.05) -> dict[str, dict]:
    """Порог и p с поправкой на число пар: окна каждого канала переставляются независимо, спектры остаются, связь исчезает; берётся наибольшее
    по парам значение (nichols2002_permutation). {мера: {value, p (матрица), threshold}}. Проверяет только «есть ли связь», не её направление."""
    rng = np.random.default_rng(seed)
    real, iu = links(F), np.triu_indices(F.shape[1], 1)
    top = {k: np.zeros(n) for k in keys}
    for t in range(n):
        G = np.stack([F[rng.permutation(len(F)), c] for c in range(F.shape[1])], axis=1)
        L = links(G)
        for k in keys:
            top[k][t] = L[k][iu].max()
    return {k: {"value": real[k], "p": (1 + (top[k][:, None, None] >= real[k][None]).sum(axis=0)) / (n + 1), "threshold": float(np.quantile(top[k], 1 - alpha))} for k in keys}


def correlation(epochs: np.ndarray) -> np.ndarray:
    """Среднее по окнам (через z Фишера) корреляций Пирсона каналов. Нулевая задержка: при общем минусе высокая корреляция ожидаема и без всякой связи областей."""
    r = np.array([np.corrcoef(e) for e in epochs])
    out = np.tanh(np.arctanh(np.clip(r, -0.999999, 0.999999)).mean(axis=0))
    np.fill_diagonal(out, 1.0)
    return out


# ---------------------------------------------------------------- время и частота
def tf_power(x: np.ndarray, fs: float, freqs: np.ndarray, pad_s: float = 1.0) -> np.ndarray:
    """Мощность вейвлетами Морле (tallon1997_wavelet): (задания, частоты, отсчёты) без pad_s с каждого края — там окно выходит за данные.
    Ядро то же, что у карт просмотрщика (viz.morlet): от 3 периодов на 6 Гц до 10 на 20 Гц."""
    from .viz import morlet
    k = int(pad_s * fs)
    _need(x.shape[-1], 2 * k + 1, "отсчётов")
    return morlet(x - x.mean(axis=-1, keepdims=True), fs, np.asarray(freqs, float))[:, :, k:x.shape[-1] - k]


def erds(p: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Ослабление и усиление ритма, %: 100·(A − R)/R, где A — средняя по заданиям мощность, R — средняя мощность базового участка (pfurtscheller1999_erd).
    p: (задания, частоты, время); base: (задания, частоты) — у каждого задания свой участок. Сначала усредняются задания, затем берётся отношение:
    деление в каждом задании завышает усиление (grandchamp2011_baseline)."""
    return 100 * (p.mean(axis=0) / base.mean(axis=0)[:, None] - 1)


# ---------------------------------------------------------------- вывод по блокам
def paired(d: np.ndarray, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Среднее парных разностей по блокам: двусторонний p сменой знаков (точный до 16 пар), интервал стьюдентизированным бутстрепом, размер эффекта
    Hedges g_z. Единица счёта — блок, а не окно: окна одного блока зависимы. Меньше пяти блоков — без интервала."""
    d = np.asarray(d, float)
    n = len(d)
    out = {"n": n, "mean": float(d.mean()) if n else None, "p": None, "ci": None, "g": None}
    if n < 2:
        return out
    out["p"] = min(1.0, 2 * min(sign_flip_p(d), sign_flip_p(-d)))
    sd = d.std(ddof=1)
    if sd > 0:
        out["g"] = float(d.mean() / sd * (1 - 3 / (4 * n - 5)))
        if n >= 5:
            b = np.random.default_rng(seed).choice(d, (n_boot, n))
            s = b.std(axis=1, ddof=1)
            ok = s > 1e-9 * sd
            t = (b.mean(axis=1)[ok] - d.mean()) / (s[ok] / np.sqrt(n))
            lo, hi = np.quantile(t, [(1 + level) / 2, (1 - level) / 2])
            out["ci"] = [float(d.mean() - lo * sd / np.sqrt(n)), float(d.mean() - hi * sd / np.sqrt(n))]
    return out


def trend(y: np.ndarray, at: np.ndarray | None = None) -> dict:
    """Наклон Тейла — Сена и p критерия Манна — Кендалла с поправкой на зависимость соседних точек (hamed1998_trend, эффективное число наблюдений —
    по автокорреляции рангов остатка первого порядка). at — номера точек, если часть пропущена. Не меньше 12 точек."""
    y = np.asarray(y, float)
    n = len(y)
    _need(n, 12, "точек")
    t = np.arange(n) if at is None else np.asarray(at, float)
    slope, _, lo, hi = stats.theilslopes(y, t)
    s = float(np.sign(y[None, :] - y[:, None])[np.triu_indices(n, 1)].sum())
    e = stats.rankdata(y - slope * t)
    e = e - e.mean()
    r = float((e[1:] * e[:-1]).sum() / (e ** 2).sum())
    r = min(0.95, max(0.0, (n * r + 2) / (n - 4)))  # после вычитания наклона оценка занижена примерно на (2 + 4r)/n
    k = np.arange(1, n)
    infl = 1 + 2 * float(((1 - k / n) * r ** k).sum())
    var = n * (n - 1) * (2 * n + 5) / 18 * infl
    z = (abs(s) - 1) / math.sqrt(var) if s else 0.0
    half = max(hi - slope, slope - lo) * math.sqrt(infl)
    return {"slope": float(slope), "ci": [float(slope - half), float(slope + half)], "p": float(2 * stats.norm.sf(max(0.0, z))), "n": n, "tau": s / (n * (n - 1) / 2)}
