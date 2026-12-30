"""Размер эффекта и неопределённость по числам готового отчёта. Новых проверок гипотез здесь нет: p берутся только из отчёта.

Интервал считается там, где в отчёте есть независимые повторы: доли верных решений (Уилсон) и отношения по циклам или парам (t для логарифма)."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import t as student

MOVE, REST = "mi_right", "mi_rest"
RHYTHM = {"theta": ("Тета", (4, 8)), "mu": ("Мю", (8, 13)), "beta": ("Бета", (13, 30))}


def states(r: dict) -> dict:
    """Как называть два состояния и ритмы. У пар лампы слова и полосы лежат в самом отчёте (r["pair"]); без пары — правая рука и покой."""
    hand = r["method"] == "hand"
    p = r.get("pair") or {"on": "hand_right" if hand else MOVE, "off": "hand_rest" if hand else REST, "a": "сжатие" if hand else "воображение", "b": "покой", "kind": "motor", "bands_hz": {}}
    out = {**{k: p[k] for k in ("on", "off", "a", "b")}, "of_b": "покоя" if p["b"] == "покой" else f"«{p['b']}»", "rhythm": {}, "name": {}}
    for k, (name, hz) in RHYTHM.items():
        q = [v for b, v in p["bands_hz"].items() if b.rstrip("0123456789") in ((k, "alpha") if k == "mu" else (k,))]
        lo, hi = (min(v[0] for v in q), max(v[1] for v in q)) if q else hz
        out["name"][k] = "Альфа" if k == "mu" and p["kind"] == "cognitive" else name  # мю — ритм двигательной области, у мысленной задачи его нет
        out["rhythm"][k] = f"{out['name'][k]} {lo:g}–{hi:g} Гц".replace(".", ",")
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return max(0.0, c - h), min(1.0, c + h)


def log_ratio(v: list[float]) -> tuple[float, float] | None:
    """95 % для среднего геометрического отношения; меньше трёх повторов — интервала нет."""
    if len(v) < 3 or min(v) <= 0:
        return None
    x = np.log(v)
    h = float(student.ppf(0.975, len(x) - 1)) * float(x.std(ddof=1)) / math.sqrt(len(x))
    return float(np.exp(x.mean() - h)), float(np.exp(x.mean() + h))


def decisions(r: dict) -> list[tuple[bool, bool]]:
    """(было ли первое состояние пары, решила ли модель, что оно) по заданиям проверки или управления."""
    on = (r.get("pair") or {}).get("on", MOVE)
    if r.get("scores"):
        return [(s["cls"] == on, s["score"] > 0) for s in r["scores"]]
    return [(s["cls"] == on, bool(s["lit"])) for s in r.get("lamp") or []]


def intervals(r: dict) -> dict[str, tuple[float, float, str]]:
    """показатель -> (нижняя, верхняя граница 95 %, как посчитано)."""
    out, m = {}, r["metrics"]
    good = [c for c in r.get("cycles") or [] if c["valid"]]
    for key, f in (("alpha_ratio", "ratio"), ("alpha_rel_ratio", "rel_ratio"), ("alpha_narrow_ratio", "narrow_ratio")):
        if m.get(key) is not None and (q := log_ratio([c[f] for c in good])):
            out[key] = (*q, f"по {len(good)} циклам")
    tr = r.get("trials") or []
    if m.get("emg_ratio") is not None and all(t["relax"] for t in tr) and (q := log_ratio([t["grip"] / t["relax"] for t in tr])):
        out["emg_ratio"] = (*q, f"по {len(tr)} парам")
    lv = r.get("levels") or []
    if m.get("effort_half") is not None and (q := log_ratio([c["share"] for c in lv])):
        out["effort_half"] = (*q, f"по {len(lv)} циклам")
    if r.get("nf"):
        from .nf_image import intervals as nf_intervals  # noqa: PLC0415
        out.update(nf_intervals(r))
    y = decisions(r)
    for key, hit in (("mi_correct", [a == b for a, b in y]), ("mi_hit", [b for a, b in y if a]), ("mi_false", [b for a, b in y if not a])):
        # число обязано совпасть с отчётом: иначе это не те испытания, и интервал не показывается
        if hit and m.get(key) is not None and abs(100 * sum(hit) / len(hit) - m[key]) < 0.1:
            lo, hi = wilson(sum(hit), len(hit))
            out[key] = (100 * lo, 100 * hi, f"по {len(hit)} заданиям")
    for s in r.get("stats") or []:  # интервал самого отчёта главнее: у одного числа не бывает двух интервалов
        if s.get("id") in out and s.get("ci"):
            out[s["id"]] = (*s["ci"], out[s["id"]][2])
    return out
