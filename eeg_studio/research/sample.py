"""Место отчёта в открытой исследовательской выборке EEGMMIDB (109 человек). Это не клиническая норма: возраст и состояние здоровья выборки не описаны.

Сравнение делается, только если измерено то же самое. Условия, без любого из них — отказ с причиной:
- тот же метод студии, та же версия и те же параметры, которыми посчитана выборка (scripts/build_open_eegmmidb.py);
- тот же набор электродов: помеха на любом канале снимает окно у всех, а мощность усредняется по каналам;
- измерение человека с платы: у синтетики нет человека, у импорта неизвестны усилитель и референт;
- пригодный отчёт: при недостатке данных чисел нет;
- величина без единиц прибора. Отношение «закрыты / открыты» одного человека и частота пика сокращают усиление. Абсолютная мощность не сравнивается никогда.
  Доли диапазонов тоже не сравниваются: в знаменателе 1–45 Гц стоит собственный шум усилителя, а у платы он не измерен;
- не меньше MIN_N человек с этим показателем.
Остаются различия, которые здесь не исправить: в выборке одна пара по минуте вместо нескольких циклов (разброс шире), другой усилитель, 160 Гц, референт не указан."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent / "open_eegmmidb.json"
MIN_N, BINS = 50, 24
METRICS = {"alpha": ("alpha_ratio", "alpha_narrow_ratio", "alpha_rel_ratio", "peak_hz"), "iaf": ("iaf_peak", "iaf_cog")}
LOG = {"alpha_ratio", "alpha_narrow_ratio", "alpha_rel_ratio"}  # отношения рисуются в логарифмической шкале
ABSOLUTE = "Абсолютная мощность зависит от прибора и между людьми не сравнивается"
SHARE = "Доля диапазона зависит от шума усилителя, поэтому с другим прибором не сравнивается"


class Refused(ValueError):
    """Сравнение было бы неверным; текст — причина для человека."""


@lru_cache(maxsize=1)
def data() -> dict:
    return json.loads(FILE.read_text("utf-8"))


def values(names: list[str], metric: str) -> np.ndarray:
    key = "+".join(sorted(names))
    return np.sort([p["sites"][key][metric] for p in data()["people"] if p["sites"].get(key, {}).get(metric) is not None])


def percentile(v: np.ndarray, x: float) -> float:
    """Доля выборки ниже значения, совпавшие считаются наполовину: 0–100."""
    return float(100 * (np.count_nonzero(v < x) + 0.5 * np.count_nonzero(v == x)) / len(v))


def check(r: dict) -> None:
    from .. import analysis as A
    d, m = data(), r.get("method")
    if m not in METRICS:
        raise Refused("Для этого опыта открытой выборки с тем же измерением нет")
    if r.get("simulated") or r.get("source_kind") != "device":
        raise Refused("С выборкой людей сравнивается только запись с платы")
    have = d["methods"][m]
    if r.get("version") != have["version"] or json.loads(json.dumps(r.get("params"))) != have["params"] or A.METHODS[m] != have["version"]:
        raise Refused("Отчёт посчитан другой версией методики")
    if "+".join(sorted(r.get("channels") or [])) not in d["people"][0]["sites"]:
        raise Refused("В выборке нет такого набора электродов")
    if r["verdict"]["level"] == "insufficient" or not r["metrics"]:
        raise Refused("В записи недостаточно чистых данных")


def place(r: dict) -> dict:
    """Место показателей отчёта в распределении выборки. Refused — сравнивать нельзя."""
    check(r)
    d, rows = data(), []
    for k in METRICS[r["method"]]:
        x, v = r["metrics"].get(k), values(r["channels"], k)
        if x is None or len(v) < MIN_N:
            continue
        f = np.log2 if k in LOG else np.asarray
        lo, hi = (float(q) for q in np.percentile(f(v), [1, 99]))
        n, _ = np.histogram(np.clip(f(v), lo, hi), BINS, (lo, hi))
        pc = percentile(v, x)
        rows.append({"id": k, "value": x, "percentile": round(pc) if pc in (0, 100) else int(np.clip(round(pc), 1, 99)), "n": len(v), **{f"p{q}": float(f"{np.percentile(v, q):.4g}") for q in (5, 25, 50, 75, 95)},
                     "hist": n.tolist(), "at": float(np.clip((f(x) - lo) / (hi - lo), 0, 1))})
    if not rows:
        raise Refused("В отчёте нет показателей, которые можно сопоставить с выборкой")
    skipped = [{"id": k, "reason": ABSOLUTE if k.startswith("abs_") else SHARE} for k, x in r["metrics"].items() if x is not None and k.startswith(("abs_", "rel_"))]
    return {"sample": {k: d[k] for k in ("id", "title", "url", "doi", "license", "n", "refs")}, "channels": r["channels"], "rows": rows, "skipped": skipped}
