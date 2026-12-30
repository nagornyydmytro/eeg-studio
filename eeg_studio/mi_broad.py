"""Предупреждение: в обучающей записи вместе с мю и бетой менялись медленные (1–4 Гц) и высокие (55–95 Гц) частоты.

Только пояснение к отчёту: на модель, пригодность обучения и допуск к лампе не влияет."""
from __future__ import annotations

import numpy as np
from scipy import stats

ALPHA = 0.05
BANDS = {"lo": "1–4 Гц", "hf": "55–95 Гц"}


def changes(ts: list[dict], names: list[str], chans: list[int], a: str, b: str) -> list[dict]:
    """Изменение a относительно b, %; порог 0,05 поделён на число сравнений."""
    out = []
    for c in chans:
        for k in BANDS:
            g = {q: np.array([np.mean([w[k][c] for w in t["w"]]) for t in ts if t["cls"] == q and t["w"]]) for q in (a, b)}
            if min(map(len, g.values())) >= 3:
                out.append({"channel": names[c], "band": k, "change": float(100 * (np.exp(np.median(g[a]) - np.median(g[b])) - 1)),
                            "p": float(stats.mannwhitneyu(g[a], g[b], alternative="two-sided")[1])})
    return [{**x, "found": x["p"] < ALPHA / len(out)} for x in out]


def note(rows: list[dict], kind: str = "motor") -> str | None:
    hit = [x for x in rows if x["found"]]
    if not hit:
        return None
    s = "; ".join(f"{x['channel']}, {BANDS[x['band']]}: {'+' if x['change'] > 0 else '−'}{abs(x['change']):.0f} %" for x in hit)
    w = "мю и бетой менялись частоты, не связанные с представлением движения" if kind == "motor" else "ожидаемыми ритмами менялись частоты, которые со счётом в уме не связывают"
    return f"Вместе с {w} ({s}). Модель могла выучить общее состояние: неподвижность, напряжение или внимание. Такое различие может не повториться на независимой проверке."
