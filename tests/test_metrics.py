"""Показатели eeg_studio/metrics.py на сигналах с известным ответом."""
from __future__ import annotations

import json
import math
import re
import time

import numpy as np
import pytest

from eeg_studio import config, research
from eeg_studio import metrics as M

FS = 500


def colored(n: int, beta: float, rng, shape: tuple = ()) -> np.ndarray:
    """Шум со спектром 1/f^beta."""
    f = np.fft.rfftfreq(n, 1 / FS)
    f[0] = f[1]
    x = np.fft.irfft(np.fft.rfft(rng.normal(size=(*shape, n)), axis=-1) * f ** (-beta / 2), n, axis=-1)
    return x / x.std()


def epochs(beta: float, rng, n: int = 60, sec: int = 4) -> np.ndarray:
    return colored(sec * FS * n, beta, rng).reshape(n, -1)


# ---------- спектр ----------
def test_multitaper_keeps_power_and_finds_the_line():
    t = np.arange(4 * FS) / FS
    f, p = M.multitaper(3 * np.sin(2 * np.pi * 10 * t), FS)
    assert abs(p.sum() * (f[1] - f[0]) - 4.5) < 0.05 and abs(f[np.argmax(p)] - 10) <= 0.5
    w = np.random.default_rng(0).normal(0, 2, (200, 1000))
    f, p = M.multitaper(w, FS)
    assert abs(p[:, 5:-5].mean() * FS / 2 - 4) < 0.1  # белый шум: дисперсия 4 ровно по всей полосе
    single = np.abs(np.fft.rfft(w * np.hanning(1000), axis=1)[:, 5:-5]) ** 2
    assert (p[:, 5:-5].std(axis=0) / p[:, 5:-5].mean(axis=0)).mean() < 0.7 * (single.std(axis=0) / single.mean(axis=0)).mean()  # три окна: разброс в √3 меньше
    with pytest.raises(M.TooShort):
        M.multitaper(w[0, :300], FS)


def test_band_powers_ratios_and_gain():
    t = np.arange(8 * FS) / FS
    x = np.stack([2 * np.sin(2 * np.pi * 6 * t) + np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 20 * t)] * 2)
    f, p = M.multitaper(x, FS)
    q = M.powers(f, p)
    assert np.allclose(q["ratio"]["theta_beta"], 4, rtol=0.03) and np.allclose(q["ratio"]["alpha_theta"], 0.25, rtol=0.03)
    assert np.allclose(sum(q["rel"].values()), 1, atol=0.01) and np.allclose(q["abs"]["theta"], 2, rtol=0.03)
    g = M.powers(f, 49 * p)
    assert np.allclose(g["rel"]["alpha"], q["rel"]["alpha"]) and np.allclose(M.log_power(f, 49 * p, 8, 13) - M.log_power(f, p, 8, 13), math.log(49))


@pytest.mark.parametrize("beta", [0.0, 1.0, 2.0])
def test_aperiodic_exponent_of_coloured_noise(beta):
    f, p = M.multitaper(epochs(beta, np.random.default_rng(1)), FS)
    a = M.aperiodic(f, p.mean(axis=0))
    assert abs(a["exponent"] - beta) < 0.06 and all(q["height"] < 0.2 for q in a["peaks"])
    if beta:
        assert a["r2"] > 0.97


def test_aperiodic_recovers_the_published_model():
    """Спектр построен по формуле публикации: фон, три гауссианы над ним. Точность подгонки — порядка указанной авторами (ошибка наклона около 0,1)."""
    f = np.arange(0.25, 60, 0.25)
    for off, ex in ((1.5, 1.3), (0.0, 0.7), (3.0, 2.2)):
        y = off - ex * np.log10(f) + M._gauss(f, 6, 0.4, 0.8, 10, 0.9, 1.2, 21, 0.3, 2.0)
        a = M.aperiodic(f, 10 ** (y + np.random.default_rng(2).normal(0, 0.02, len(f))))
        assert abs(a["exponent"] - ex) < 0.1 and abs(a["offset"] - off) < 0.12 and a["r2"] > 0.99
        assert np.allclose([q["hz"] for q in a["peaks"]], [6, 10, 21], atol=0.3) and np.allclose([q["height"] for q in a["peaks"]], [0.4, 0.9, 0.3], atol=0.08)
        assert np.allclose([q["width"] for q in a["peaks"]], np.array([0.8, 1.2, 2.0]) * 2.3548, atol=0.7)


def test_slope_change_is_not_mistaken_for_a_rhythm():
    f = np.arange(0.25, 60, 0.25)
    flat, steep = (M.aperiodic(f, 10 ** (1 - ex * np.log10(f))) for ex in (1.0, 1.6))
    assert not flat["peaks"] and not steep["peaks"]
    a, b = (M.powers(f, 10 ** (1 - ex * np.log10(f)))["rel"]["beta"] for ex in (1.0, 1.6))
    assert b < 0.75 * a  # доля беты упала без всякого ритма


def test_alpha_frequency_and_stable_peaks():
    rng = np.random.default_rng(3)
    e = epochs(1.2, rng)
    t = np.arange(e.shape[1]) / FS
    s = e + 0.5 * np.sin(2 * np.pi * 10.3 * t + rng.uniform(0, 6, (len(e), 1)))
    f, p = M.multitaper(s, FS)
    q = M.iaf(f, p.mean(axis=0))
    assert abs(q["peak"] - 10.3) < 0.15 and abs(q["cog"] - 10.3) < 0.25
    st = M.stable_peaks(f, p)
    assert len(st) == 1 and abs(st[0]["hz"] - 10.3) < 0.15
    f, p0 = M.multitaper(e, FS)
    assert M.iaf(f, p0.mean(axis=0))["peak"] is None and M.iaf(f, p0.mean(axis=0))["cog"] is None
    half = np.concatenate([p[:30], p0[30:]])  # ритм только в первой половине записи
    assert not [z for z in M.stable_peaks(f, half) if abs(z["hz"] - 10.3) < 1]


def test_spectral_entropy_limits():
    rng = np.random.default_rng(4)
    f, p = M.multitaper(rng.normal(size=(200, 2000)), FS)
    _, s = M.multitaper(np.sin(2 * np.pi * 10 * np.arange(2000) / FS), FS)
    white, line, pink = M.spectral_entropy(f, p.mean(axis=0)), M.spectral_entropy(f, s), M.spectral_entropy(f, M.multitaper(epochs(1, rng), FS)[1].mean(axis=0))
    assert white > 0.995 and line < 0.35 and line < pink < white


def test_asymmetry_sign():
    assert M.asymmetry(np.array(1.0), np.array(math.e)) == pytest.approx(1) and M.asymmetry(np.array(2.0), np.array(2.0)) == 0


# ---------- сложность ----------
def test_hjorth_of_a_sine():
    h = M.hjorth(2 * np.sin(2 * np.pi * 7 * np.arange(5000) / FS), FS)
    assert h["activity"] == pytest.approx(2, rel=0.01) and h["mobility"] == pytest.approx(7, rel=0.01) and h["complexity"] == pytest.approx(1, rel=0.01)


def test_sample_entropy_known_values():
    rng = np.random.default_rng(5)
    w = rng.normal(size=4000)
    assert M.sample_entropy(w) == pytest.approx(-math.log(math.erf(0.2 / 2)), abs=0.06)  # независимый гауссов ряд: −ln P(|x−y| < r), r = 0,2 SD
    assert M.sample_entropy(np.sin(2 * np.pi * np.arange(2000) / 71.3)) < 0.3
    assert M.sample_entropy(7 * w + 3) == pytest.approx(M.sample_entropy(w), abs=1e-3)
    small = w[:220]  # прямой подсчёт по определению
    r, k = 0.2 * small.std(), 218
    tm = lambda m: np.array([small[i:i + m] for i in range(k)])
    cnt = lambda T: sum(np.abs(T[i] - T[j]).max() < r for i in range(k) for j in range(k) if i != j)
    assert M.sample_entropy(small) == pytest.approx(-math.log(cnt(tm(3)) / cnt(tm(2))), abs=1e-6)


def logistic(n: int) -> np.ndarray:
    x = [0.4]
    for _ in range(n - 1):
        x.append(4 * x[-1] * (1 - x[-1]))
    return np.array(x)


def test_permutation_entropy():
    rng = np.random.default_rng(6)
    assert M.permutation_entropy(rng.normal(size=20000)) > 0.998 and M.permutation_entropy(np.arange(1000.0)) == 0
    x = np.array([4, 7, 9, 10, 6, 11, 3.0])  # пример из статьи: порядок 2 — 4 роста из 6, H = 0,918 бит
    k = np.argsort(np.lib.stride_tricks.sliding_window_view(x, 2), axis=1)
    c = np.unique(k[:, 0], return_counts=True)[1] / 6
    assert -(c * np.log2(c)).sum() == pytest.approx(0.918, abs=0.001) and M.permutation_entropy(np.tile(x, 40), 2) < 1
    lg = M.permutation_entropy(logistic(20000), 3)  # у логистического отображения три спада подряд невозможны: пять узоров из шести
    assert lg == pytest.approx(-(4 * 1 / 6 * 0 + sum(p * math.log(p) for p in _logistic_patterns())) / math.log(6), abs=0.01)
    with pytest.raises(M.TooShort):
        M.permutation_entropy(np.arange(100.0), 5)


def _logistic_patterns() -> list[float]:
    """Частоты порядков трёх точек по инвариантной мере x = sin²(πu/2), u равномерно, шаг — «палатка»."""
    u = (np.arange(200000) + 0.5) / 200000
    T = lambda v: 1 - np.abs(1 - 2 * v)
    k = np.argsort(np.stack([u, T(u), T(T(u))], 1), axis=1) @ np.array([1, 3, 9])
    c = np.unique(k, return_counts=True)[1] / len(u)
    assert len(c) == 5
    return list(c)


def test_lempel_ziv():
    assert M.lz_phrases("0001101001000101") == 6  # разбор 0·001·10·100·1000·101 из статьи
    assert M.lz_phrases("0" * 50) == 2 and M.lz_phrases("01" * 30) == 3
    rng = np.random.default_rng(7)
    white, sine, brown = M.lempel_ziv(rng.normal(size=5000)), M.lempel_ziv(np.sin(np.arange(5000) / 9.0)), M.lempel_ziv(np.cumsum(rng.normal(size=5000)))
    assert 0.95 < white < 1.12 and sine < 0.15 and sine < brown < 0.5


def test_higuchi():
    rng = np.random.default_rng(8)
    assert M.higuchi(rng.normal(size=5000)) == pytest.approx(2, abs=0.03) and M.higuchi(np.cumsum(rng.normal(size=5000))) == pytest.approx(1.5, abs=0.05)
    assert M.higuchi(np.linspace(0, 1, 1000)) == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize("beta,alpha", [(0, 0.5), (0.5, 0.75), (1, 1.0), (2, 1.5)])
def test_dfa_of_fractional_noise(beta, alpha):
    """alpha = (beta + 1)/2: дробный гауссов шум и движение."""
    rng = np.random.default_rng(9)
    a = np.mean([M.dfa(colored(2 ** 16, beta, rng)[:2 ** 15], np.geomspace(16, 1500, 12))["alpha"] for _ in range(4)])
    assert a == pytest.approx(alpha, abs=0.05)
    with pytest.raises(M.TooShort):
        M.dfa(np.zeros(1000), np.array([5, 10, 20, 50, 400]))


# ---------- связь ----------
def _fourier(*ch):
    return M.cross(np.stack(ch, 1), FS, (8, 13))


def _parts(seed: int, n: int = 60, w: int = 1000):
    rng = np.random.default_rng(seed)
    src = colored(n * w + 50, 1, rng)
    return rng, src, lambda: 0.5 * colored(n * w, 1, rng).reshape(n, w), lambda lag: src[lag:n * w + lag].reshape(n, w)


def test_volume_conduction_fools_coherence_but_not_lagged_measures():
    rng, src, nz, at = _parts(10)
    F = _fourier(at(0) + nz(), 0.7 * at(0) + nz(), nz())
    L, s = M.links(F), M.surrogate(F)
    assert L["coh"][0, 1] > 0.6 and L["plv"][0, 1] > 0.5
    assert all(s[k]["p"][0, 1] > 0.05 for k in M.ZERO_LAG_SAFE) and abs(L["wpli2"][0, 1]) < 0.06 and L["imcoh"][0, 1] < 0.12
    assert M.correlation(np.stack([at(0) + nz(), at(0) + nz()], 1))[0, 1] > 0.6


def test_lagged_coupling_is_detected():
    _, _, nz, at = _parts(11)
    F = _fourier(at(10) + nz(), at(0) + nz(), nz())  # задержка 20 мс
    s = M.surrogate(F)
    assert all(s[k]["p"][0, 1] < 0.01 and s[k]["value"][0, 1] > s[k]["threshold"] for k in M.ZERO_LAG_SAFE) and s["wpli2"]["value"][0, 1] > 0.7
    assert s["wpli2"]["p"][0, 2] > 0.05
    with pytest.raises(M.TooShort):
        M.links(F[:20])


def test_common_reference_alone_does_not_look_like_a_link():
    """Общий минус вычитается из всех каналов: когерентность появляется у независимых источников, меры с задержкой молчат."""
    _, _, nz, at = _parts(12)
    s, L = M.surrogate(F := _fourier(*(2 * nz() - at(0) for _ in range(5)))), None
    L = M.links(F)
    iu = np.triu_indices(5, 1)
    assert L["coh"][iu].min() > 0.25 and s["wpli2"]["p"][iu].min() > 0.05


def test_surrogate_threshold_keeps_the_false_positive_rate():
    hit = {k: 0 for k in M.ZERO_LAG_SAFE}
    for k in range(120):
        rng = np.random.default_rng(1000 + k)
        s = M.surrogate(_fourier(*(colored(40 * 500, 1, rng).reshape(40, 500) for _ in range(4))), n=60, seed=k)
        for m in hit:
            hit[m] += s[m]["p"][np.triu_indices(4, 1)].min() <= 0.05
    assert all(v / 120 <= 0.11 for v in hit.values()), hit  # номинал 0,05 на все шесть пар вместе


# ---------- время — частота, вывод ----------
def test_erd_map_finds_the_suppression():
    rng = np.random.default_rng(13)
    n, t = 6 * FS, np.arange(6 * FS) / FS
    amp = np.where((t > 3) & (t < 4.5), 0.5, 1.0)  # амплитуда вдвое меньше → мощность −75 %
    x = 3 * amp * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6, (30, 1))) + 0.05 * colored(n, 1, rng, (30,))
    fr = np.arange(6, 31.0)
    p = M.tf_power(x, FS, fr)
    e, tt = M.erds(p, p[:, :, :FS].mean(axis=2)), t[FS:-FS]
    mid, i = (tt > 3.4) & (tt < 4.1), int(np.flatnonzero(fr == 10)[0])
    assert p.shape == (30, 25, 4 * FS) and e[i, mid].mean() == pytest.approx(-75, abs=4) and abs(e[i, tt < 2.4].mean()) < 4


def test_paired_statistics():
    r = M.paired(np.array([1.0, 1.2, 0.8, 1.1, 0.9, 1.3, 0.7, 1.0]))
    assert r["p"] == pytest.approx(2 / 256) and r["ci"][0] < 1 < r["ci"][1] and r["g"] > 3 and r["n"] == 8
    assert M.paired(np.array([1.0]))["p"] is None and M.paired(np.array([]))["mean"] is None and M.paired(np.array([1, 2, 3.0]))["ci"] is None
    rng = np.random.default_rng(14)
    q = [M.paired(rng.normal(0.5, 1, 8), 400, k) for k in range(400)]
    assert 0.90 <= np.mean([z["ci"][0] <= 0.5 <= z["ci"][1] for z in q]) <= 0.98
    assert np.mean([M.paired(rng.normal(0, 1, 10), 50)["p"] < 0.05 for _ in range(600)]) < 0.075


def test_trend_with_dependent_points():
    rng = np.random.default_rng(15)

    def ar(phi, n=20):
        y, z = np.zeros(n + 50), rng.normal(size=n + 50)
        for i in range(1, n + 50):
            y[i] = phi * y[i - 1] + z[i]
        return y[50:]
    assert np.mean([M.trend(ar(0.4))["p"] < 0.05 for _ in range(500)]) < 0.09
    r = M.trend(0.4 * np.arange(20) + ar(0.2))
    assert r["p"] < 0.05 and r["slope"] == pytest.approx(0.4, abs=0.1) and r["ci"][0] < 0.4 < r["ci"][1]
    keep = np.r_[0:8, 12:24]
    assert M.trend(0.4 * keep + ar(0.2)[:20], keep)["slope"] == pytest.approx(0.4, abs=0.1)  # пропущенные точки время не сжимают


def test_five_minutes_of_six_channels_take_seconds():
    x = colored(125 * 300, 1, np.random.default_rng(16), (6,)).reshape(6, -1, 500)
    t = time.time()
    for w in x.reshape(-1, 500):
        M.sample_entropy(w), M.lempel_ziv(w), M.permutation_entropy(w), M.higuchi(w)
    assert time.time() - t < 15


# ---------- источники ----------
def test_every_source_is_verified_and_used():
    r = json.loads((research.DIR / "refs_neuro.json").read_text("utf-8"))
    assert all(v["doi"] and v["verified"] and v["title"] and v["authors"] and v["kind"] in ("meta-analysis", "review", "guideline", "study", "dataset") for v in r.values())
    text = "".join((config.ROOT / "eeg_studio" / n).read_text("utf-8") for n in ("metrics.py", "neuro_methods.py", "experiments/library_neuro.py")) + (config.ROOT / "docs" / "NEURO_METHODS.md").read_text("utf-8")
    assert not [k for k in r if k not in text]
    assert not {k for k in re.findall(r"\b[a-z]+(?:19|20)\d\d_[a-z_]+\b", text)} - set(r)
