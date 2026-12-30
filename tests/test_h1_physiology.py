"""H1: анализ альфа-контраста на синтетике с известным ответом (проверка расчёта, не физиологии)."""
import numpy as np
import pytest

from eeg_studio.ml import physiology as H1

FS, POS = 500.0, ["O1", "Oz", "O2", "P3", "Pz", "P4"]


def world(gain, seed=0, pairs=5, dur=12.0):
    rng = np.random.default_rng(seed)
    x, ev, n = [], [], 0
    for i in range(pairs):
        order = ["eyes_open", "eyes_closed"]
        rng.shuffle(order)
        for j, c in enumerate(order):
            k = int(dur * FS)
            a = gain if c == "eyes_closed" else 1.0
            t = np.arange(k) / FS
            sig = rng.normal(0, 10, (k, 6)) + 2000
            sig[:, :3] += a * 8 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6))[:, None]
            trial = 2 * i + j
            ev += [{"kind": "segment_start", "phase": "cue", "trial": trial, "class_id": c, "sample": n},
                   {"kind": "segment_end", "phase": "cue", "trial": trial, "class_id": c, "sample": n + k}]
            x.append(sig)
            n += k
    return np.vstack(x), ev


def test_known_effect_is_measured_with_right_sign_and_size():
    r = H1.alpha_contrast(*_a(world(3.0)))
    assert r["n_pairs"] == 5 and r["p_one_sided"] == pytest.approx(1 / 32)
    assert 1.5 < r["mean_difference_ln"] < 2 * np.log(3) + 0.1  # мощность ~ амплитуда^2, шум уменьшает контраст
    assert H1.alpha_contrast(*_a(world(1 / 3)))["p_one_sided"] == 1.0  # обратный эффект не подтверждает гипотезу


def _a(w):
    return w[0], FS, w[1], POS, 4095.0


def test_false_positive_rate_is_controlled_without_effect():
    rng = np.random.default_rng(1)
    p = [H1.sign_flip_p(rng.normal(size=8)) for _ in range(1500)]
    assert np.mean(np.array(p) <= 0.05) < 0.065


def test_bad_blocks_are_excluded_with_reason_and_pair_is_dropped():
    x, ev = world(3.0)
    x[:int(6 * FS), 0] = 4095
    r = H1.alpha_contrast(x, FS, ev, POS, 4095.0, breaks=[int(30 * FS)])
    assert [b["excluded"] for b in r["blocks"]][:3] == ["насыщение АЦП", None, "разрыв потока"] and r["n_pairs"] == 3


def test_motor_montage_is_refused_and_days_are_reported_separately():
    x, ev = world(3.0)
    with pytest.raises(ValueError):
        H1.alpha_contrast(x, FS, ev, ["C3", "Cz", "C4", "F3", "Fz", "F4"])
    s = H1.summarize({"d1": [H1.alpha_contrast(*_a(world(3.0, 1)))], "d2": [H1.alpha_contrast(*_a(world(1 / 3, 2)))]})
    assert s["days_positive"] == 1 and s["days_p_below_alpha"] == 1 and s["n_pairs"] == 10


def test_large_sample_uses_monte_carlo_and_never_returns_zero():
    assert 0 < H1.sign_flip_p(np.ones(40), n_perm=500) <= 1 / 500
