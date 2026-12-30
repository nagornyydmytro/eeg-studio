"""Карточка участника: короткая сводка по уже сохранённым записям, отчётам и моделям. Сигнал не читается, новых расчётов нет.

Симулятор, импортированные наборы и плата — три отдельные сводки: числа разных источников не складываются и не стоят в одном ряду."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import analysis as A
from . import profiles

KINDS = ("device", "dataset", "simulator")
POINTS = 24  # столько последних записей показывает ряд
# Строка карточки берёт первый показатель списка, который у участника есть: разные показатели в один ряд не смешиваются
MEASURES = (("iaf", "Личная частота альфа-ритма", ("iaf_peak", "peak_hz", "iaf_cog")),
            ("alpha", "Альфа-ритм с закрытыми глазами", ("alpha_ratio", "alpha_rel_ratio")),
            ("faa", "Асимметрия альфа-ритма", ("faa",)),
            ("mu", "Реакция моторного ритма", ("erd_mu", "hand_mu")))
ERP_PREFIX = ("p300", "erp", "n200", "p200", "n100", "mmn", "n400", "ern")
NF_TASK = "nf_check"


def _json(p: Path) -> dict | None:
    try:
        v = json.loads(p.read_text("utf-8"))
        return v if isinstance(v, dict) else None
    except (OSError, ValueError):
        return None


def _kind(d: dict) -> str:
    k = "simulator" if d.get("simulated") else d.get("source_kind")
    return k if k in KINDS else "dataset"


def _good(r: dict) -> bool:
    return r["verdict"]["level"] != "insufficient"


def _has(r: dict, k: str) -> bool:
    v = r["metrics"].get(k)
    return _good(r) and isinstance(v, (int, float)) and bool(np.isfinite(v))


def _row(key: str, title: str, ids, rows: list[dict]) -> dict | None:
    """Последнее значение и ряд сравнимых записей (тот же опыт, методика, схема подключения)."""
    for k in ids:
        have = [r for r in rows if _has(r, k)]
        if not have:
            continue
        cur = have[0]  # отчёты идут от новых к старым
        same = [r for r in have if A.group_key(r) == A.group_key(cur)][:POINTS][::-1]
        label, unit, _ = A.METRICS.get(k, (k, "", False))
        return {"key": key, "id": k, "title": title, "label": label, "unit": A.unit_text(cur, unit), "value": A._r(cur["metrics"][k]), "session": cur["session"], "at": cur["started"],
                "points": [{"t": r["started"], "v": A._r(r["metrics"][k]), "session": r["session"]} for r in same]}
    return None


def _group(kind: str, metas: list[dict], results: list[dict], models: list[dict]) -> dict:
    ok = [r for r in results if _good(r)]
    mains = {r["main"] for r in ok}
    erp = sorted({k for r in ok for k in r["metrics"] if k.startswith(ERP_PREFIX) and _has(r, k)}, key=lambda k: (k not in mains, k))
    rows = [_row(k, t, ids, results) for k, t, ids in MEASURES] + [_row("erp", "Вызванный ответ", erp, results)]
    nf = [r for r in ok if r["method"] == NF_TASK and (r.get("nf") or {}).get("passed") and _has(r, "nf_correct")]
    best = max(nf, key=lambda r: r["metrics"]["nf_correct"], default=None)
    q = [r["score"] for r in results if r.get("score") is not None]
    return {"kind": kind, "sessions": len(metas), "duration_s": round(sum((m.get("n_samples") or 0) / (m.get("fs") or 1) for m in metas)),
            "reports": len(ok), "clear": sum(r["verdict"]["level"] == "clear" for r in results), "kinds": len({r["protocol"] for r in ok}),
            "quality": round(100 * float(np.mean(q))) if q else None, "measures": [r for r in rows if r],
            "neurofeedback": best and {"value": A._r(best["metrics"]["nf_correct"]), "unit": "%", "session": best["session"], "at": best["started"]},
            "models": len(models), "models_ok": sum(bool(m.get("practical_ready")) for m in models)}


def card(pid: str) -> dict:
    profiles.get_profile(pid)
    root = profiles._profile_dir(pid)
    metas = [m for p in (root / "sessions").glob("*/meta.json") if (m := _json(p))]
    models = [m for p in (root / "models").glob("*/result.json") if (m := _json(p)) and m.get("algorithm")]
    results = A.results_of(root)
    by = {k: [[d for d in rows if _kind(d) == k] for rows in (metas, results, models)] for k in KINDS}
    return {"id": pid, "groups": [_group(k, *v) for k, v in by.items() if v[0] or v[2]]}
