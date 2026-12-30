"""Регрессии научного аудита CP-03: перестановочный тест с покоем, направление TRF, решение по испытанию, перенос, допуск модели."""
import numpy as np
import pytest

from eeg_studio.ml import imagery as im
from eeg_studio.ml import trf as TRF
from eeg_studio.ml import visual_decode as VD

C = ["left", "none", "right"]


def design(n=24, rest=3, task=3):
    y, g = [], []
    for i in range(n):
        y += ["none"] * rest + [("left", "right")[i % 2]] * task
        g += [f"s:{i}"] * (rest + task)
    return np.array(y), np.array(g)


def test_constant_rest_prediction_is_never_significant():
    y, g = design()
    r = im.permutation_test(y, np.full(len(y), "none"), g, C, n_perm=300)
    assert r["p_value"] == 1.0 and "покой не переставляется" in r["method"]


def test_perfect_rest_with_random_task_keeps_false_positive_rate():
    y, g = design()
    rng, ps = np.random.default_rng(0), []
    for _ in range(80):
        pred = y.copy()
        for i in range(24):
            m = (g == f"s:{i}") & (y != "none")
            pred[m] = ("left", "right")[rng.integers(2)]
        ps.append(im.permutation_test(y, pred, g, C, n_perm=200, seed=1)["p_value"])
    assert np.mean(np.array(ps) < 0.05) < 0.15
    assert im.permutation_test(y, y.copy(), g, C, n_perm=300)["p_value"] < 0.01  # настоящее различие находится


def test_single_task_class_uses_within_trial_swap():
    y, g = design()
    y = np.where(y == "none", "none", "inner")
    cl = ["inner", "none"]
    assert im.permutation_test(y, y.copy(), g, cl, n_perm=300)["p_value"] < 0.01
    assert im.permutation_test(y, np.full(len(y), "none"), g, cl, n_perm=300)["p_value"] == 1.0


def test_trial_level_uses_only_task_windows():
    y, g = design(6, rest=5, task=4)
    P = np.array([[0.9 * (c == k) + 0.03 for k in C] for c in y])
    assert im.trial_level(P, y, g, C)["accuracy"] == 1.0


def test_trf_finds_response_after_sound_and_not_before():
    fs, n = 50.0, 6000
    rng = np.random.default_rng(0)
    env = np.convolve(rng.normal(size=n), np.ones(5) / 5, "same")
    noise = 0.3 * rng.normal(size=(n, 3))
    lag = int(0.2 * fs)
    after = TRF.fit_predict_trf(np.roll(env, lag)[:, None] + noise, env, fs)["pearson"]
    before = TRF.fit_predict_trf(np.roll(env, -lag)[:, None] + noise, env, fs)["pearson"]
    assert after > 0.7 and before < 0.4


def test_transfer_refuses_wrong_or_overlapping_sessions():
    from eeg_studio import offline
    ov = {"trials_per_class": 2}
    p, i = (offline.synthesize_session(x, seed=1, overrides=ov) for x in ("im_percept", "im_ct"))
    for a, b in [([i], [i]), ([i], [p]), ([p], [p])]:
        with pytest.raises(VD.VisualDecodeError):
            VD.transfer_perception_to_imagery(a, b)


def test_free_inner_speech_interval_is_a_task_not_rest():
    from eeg_studio.ml.dataset import apply_task
    t = {"id": "onset_offset", "single_class": "inner_speech", "class_map": {}, "drop_rest": False}
    assert apply_task({"cls": "none", "phase": "imagine"}, t)["cls"] == "inner_speech"
    assert apply_task({"cls": "none", "phase": "rest"}, t)["cls"] == "none"


def test_h1_saturation_of_one_channel_excludes_block():
    from eeg_studio.ml import physiology as PH
    fs = 500.0
    x = np.random.default_rng(0).normal(2000, 50, (int(fs * 20), 3))
    x[::50, 0] = 4095  # 2 % в одном канале, 0,7 % в среднем
    ev = [{"kind": k, "phase": "cue", "trial": 0, "class_id": "eyes_open", "sample": s} for k, s in (("segment_start", 0), ("segment_end", len(x)))]
    b = PH.alpha_contrast(x, fs, ev, ["O1", "Oz", "O2"], adc_max=4095)["blocks"][0]
    assert b["excluded"] == "насыщение АЦП"
