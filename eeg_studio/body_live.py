"""Живые показатели мышц, сердца и глаз по последним секундам сигнала. Только показ: в отчёт не входят и управлением не служат.

Ответ: {"kind", "ok", "why", ...}. ok=False — числа не показываются, why объясняет причину. Расчёт тот же, что в отчётах."""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import analysis as A
from . import dsp
from .body_methods import _mdf, likeness

WINDOW_S = {"ecg": 20.0, "emg": 10.0, "eog": 8.0}  # сколько последних секунд нужно
MIN_S = {"ecg": 8.0, "emg": 2.0, "eog": 3.0}


def live(kind: str, x: np.ndarray, fs: float, adc: float | None = None) -> dict:
    """x — непрерывный кусок одного канала без пропусков, до WINDOW_S[kind] последних секунд."""
    x = np.asarray(x, float).ravel()[-int(WINDOW_S[kind] * fs):]
    no = lambda why: {"kind": kind, "ok": False, "why": why}
    if len(x) < MIN_S[kind] * fs:
        return no("собираю данные")
    last = x[-int(2 * fs):]
    if np.ptp(last) < 1e-9:
        return no("канал молчит")
    if adc is not None and float(np.mean(dsp.at_rail(last, adc))) > 0.01:
        return no("сигнал упирается в предел измерения")
    return {"kind": kind, **{"ecg": _ecg, "emg": _emg, "eog": _eog}[kind](x, fs, no)}


def _ecg(x: np.ndarray, fs: float, no) -> dict:
    from .viz import rpeaks
    r = rpeaks(x, fs)
    rr, ok = np.asarray(r["rr"]), np.asarray(r["ok"], bool)
    if len(rr) < 5 or ok.mean() < 0.8:
        return no("удары сердца не выделяются")
    y = A._filt(x[:, None], fs, 1, 40, [])[:, 0]
    if likeness(y, (np.asarray(r["t"]) * fs).round().astype(int), fs) < A.PARAMS["ecg"]["same_shape"]:
        return no("удары сердца не выделяются")
    good = rr[ok]
    return {"ok": True, "bpm": round(60 / float(good.mean()), 1), "rr_ms": round(1000 * float(good[-1])), "good": round(float(ok.mean()), 2), "ago_s": round(len(x) / fs - float(r["t"][-1]), 2)}


def _emg(x: np.ndarray, fs: float, no) -> dict:
    q = A.PARAMS["emg"]["band_hz"]
    y = signal.filtfilt(*signal.iirnotch(50, 30, fs), A._filt(x[:, None], fs, *q, [])[:, 0])
    w = int(0.1 * fs)
    env = np.sqrt(np.mean(y[len(y) % w:].reshape(-1, w) ** 2, axis=1))
    return {"ok": True, "level": round(float(np.sqrt(np.mean(env[-3:] ** 2))), 2), "low": round(float(np.percentile(env, 10)), 2), "top": round(float(env.max()), 2),
            "mdf": round(_mdf(y[-int(2 * fs):], fs, q), 1), "env": [round(float(v), 2) for v in env[-50:]]}


def _eog(x: np.ndarray, fs: float, no) -> dict:
    y = A._filt(x[:, None], fs, *A.PARAMS["eog"]["band_hz"], [])[:, 0]
    z = np.abs(A._filt(x[:, None], fs, *A.PARAMS["blink"]["band_hz"], [])[:, 0])
    med = float(np.median(z))
    thr = med + A.PARAMS["blink"]["mad_k"] * 1.4826 * float(np.median(np.abs(z - med)))
    pk, _ = signal.find_peaks(z, height=thr, distance=int(0.4 * fs))
    return {"ok": True, "now": round(float(y[-int(0.1 * fs):].mean()), 1), "top": round(float(np.abs(y).max()), 1), "moves": len(pk), "span_s": round(len(x) / fs, 1)}
