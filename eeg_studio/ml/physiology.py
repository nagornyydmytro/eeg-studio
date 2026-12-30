"""H1: альфа-контраст «глаза закрыты / открыты» по предрегистрации.

Показатель блока: среднее по затылочным каналам от ln(мощность 8-13 Гц) сырого сигнала (единицы АЦП сокращаются в разности).
Порядок условий рандомизирован движком ВНУТРИ соседних пар блоков (engine.balanced_order), поэтому обмениваемы только метки
внутри пары: точный тест меняет знак разностей пар (2^n вариантов), а не все размещения меток.
"""
from __future__ import annotations

from itertools import product

import numpy as np

from .. import dsp
from .dataset import VOICE_CUE_SKIP_S, segments_from_events

OCCIPITAL = ("O1", "Oz", "O2")
ALPHA = (8.0, 13.0)
SKIP_S = VOICE_CUE_SKIP_S  # голосовая подсказка и открывание/закрывание глаз
MAX_SATURATED = 0.01
MAX_EXACT = 16


def sign_flip_p(d: np.ndarray, seed: int = 0, n_perm: int = 20000) -> float | None:
    """Односторонний (среднее > 0) тест обмена условий внутри пар: точный до MAX_EXACT пар, иначе Монте-Карло с поправкой +1."""
    d = np.asarray(d, dtype=float)
    if not len(d):
        return None
    if len(d) <= MAX_EXACT:
        s = np.array(list(product((1.0, -1.0), repeat=len(d))))
        return float(np.mean(s @ d >= d.sum() - 1e-12))
    s = np.random.default_rng(seed).choice((1.0, -1.0), size=(n_perm, len(d)))
    return float((1 + np.sum(s @ d >= d.sum() - 1e-12)) / (n_perm + 1))


def alpha_contrast(raw: np.ndarray, fs: float, events: list[dict], positions: list[str], adc_max: float | None = None,
                   breaks: list[int] | None = None) -> dict:
    """Одна запись протокола eyes_oc. Пара с исключённым блоком не участвует; причина сохраняется."""
    ch = [i for i, p in enumerate(positions) if p in OCCIPITAL]
    if not ch:
        raise ValueError("нет затылочных каналов O1/Oz/O2")
    raw = np.asarray(raw, dtype=np.float64)
    blocks = []
    for s in segments_from_events(events):
        if s["cls"] not in ("eyes_open", "eyes_closed"):
            continue
        a, b = int(s["a"] + SKIP_S * fs), int(min(s["b"], len(raw)))
        why = f"отмечен недействительным: {s['invalid']}" if s["invalid"] else None
        x = raw[a:b][:, ch]
        if why:
            pass
        elif len(x) < fs * 4:
            why = "короче 4 с"
        elif any(a < k < b for k in breaks or []):
            why = "разрыв потока"
        elif adc_max and np.mean((x <= 2) | (x >= adc_max - 2), axis=0).max() > MAX_SATURATED:
            why = "насыщение АЦП"
        elif (np.ptp(x, axis=0) < 1e-9).any():
            why = "плоский канал"
        v = None
        if why is None:
            f, p = dsp.welch_psd(x, fs)
            v = float(np.mean(np.log(p[:, (f >= ALPHA[0]) & (f < ALPHA[1])].sum(axis=1) * (f[1] - f[0]))))
        blocks.append({"trial": int(s["trial"]), "class_id": s["cls"], "log_alpha": v, "excluded": why})
    blocks.sort(key=lambda z: z["trial"])
    diffs = []
    for i in range(0, len(blocks) - 1, 2):
        pair = {z["class_id"]: z for z in blocks[i:i + 2]}
        if len(pair) == 2 and all(z["excluded"] is None for z in pair.values()):
            diffs.append(pair["eyes_closed"]["log_alpha"] - pair["eyes_open"]["log_alpha"])
    return {"channels": [positions[i] for i in ch], "blocks": blocks, "pair_differences": diffs, "n_pairs": len(diffs),
            "mean_difference_ln": float(np.mean(diffs)) if diffs else None, "p_one_sided": sign_flip_p(np.array(diffs))}


def summarize(days: dict[str, list[dict]], alpha: float = 0.05) -> dict:
    """Сводка по дням. Правило вывода задаёт предрегистрация; здесь только числа."""
    per = {}
    for day, rs in sorted(days.items()):
        d = [x for r in rs for x in r["pair_differences"]]
        per[day] = {"n_pairs": len(d), "mean_difference_ln": float(np.mean(d)) if d else None, "p_one_sided": sign_flip_p(np.array(d))}
    alld = np.array([x for rs in days.values() for r in rs for x in r["pair_differences"]])
    return {"days": per, "days_positive": sum(1 for v in per.values() if (v["mean_difference_ln"] or 0) > 0),
            "days_p_below_alpha": sum(1 for v in per.values() if v["p_one_sided"] is not None and v["p_one_sided"] < alpha),
            "pooled_p_one_sided": sign_flip_p(alld), "n_pairs": int(len(alld))}
