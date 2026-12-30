"""P7: отчёты экспериментов. Каждый запуск обучения/оценки/анализа сохраняется как отчёт — в том числе НЕГАТИВНЫЕ результаты (не лучше шанса,
не лучше базового уровня, no-go). Отчёт хранит метрики, доверительные интервалы, перестановочный p, источник, версию набора и честный вердикт.
Удалять отчёты может только владелец вручную; приложение не отбирает лучшие запуски молча (ничего не скрывается)."""
from __future__ import annotations

import json
import time
import uuid

from . import config, profiles


def _dir():
    d = config.PROFILE_DIR / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def verdict_of(result: dict) -> tuple[str, str]:
    """(вердикт, причина) по унифицированным полям результата; без явных данных — NOT_TESTED."""
    m = result.get("metrics") or result
    if result.get("verdict") and "go" in result["verdict"]:
        return ("positive" if result["verdict"]["go"] else "negative"), result["verdict"].get("reason", "")
    if "above_chance_supported" in result:
        return ("positive" if result["above_chance_supported"] else "negative"), "поддержка выше шанса по перестановочному тесту и ДИ" if result["above_chance_supported"] else "не выше шанса или контролей"
    if "supported" in result:
        return ("positive" if result["supported"] else "negative"), "сравнение с контролями"
    t = result.get("test") or {}
    if "balanced_accuracy" in t:
        perm = t.get("permutation") or result.get("permutation") or {}
        pv = perm.get("p_value")
        if t.get("chance") is not None:
            chance = float(t["chance"])
        elif t.get("classes"):
            chance = 1.0 / max(2, len(t["classes"]))
        else:
            chance = 1.0 / max(2, len(result.get("classes") or [0, 1]))
        # без перестановочного p успех не объявляется: одной точности недостаточно
        ok = t["balanced_accuracy"] > chance and pv is not None and pv < 0.05
        why = f"bAcc {t['balanced_accuracy']:.3f}, шанс {chance:.3f}" + (f", p={pv:.3f}" if pv is not None else ", p нет")
        return ("positive" if ok else "negative"), why
    return "not_tested", "в результате нет метрик для вердикта"


def save(kind: str, title: str, result: dict, *, dataset: dict | None = None, params: dict | None = None) -> dict:
    v, why = verdict_of(result)
    kinds = result.get("source_kind") or (dataset or {}).get("source_kind")
    rep = {"id": uuid.uuid4().hex[:12], "created": time.time(), "kind": kind, "title": title[:100], "verdict": v, "verdict_reason": why, "source_kind": kinds,
           "synthetic": kinds == "simulator", "dataset": ({"id": dataset["id"], "name": dataset["name"], "version": dataset["version"], "digest": dataset["digest"]} if dataset else None),
           "params": params or {}, "profile_id": config.ACTIVE_PROFILE_ID, "result": result}
    (_dir() / f"{rep['id']}.json").write_text(json.dumps(rep, ensure_ascii=False, default=lambda o: None if o != o else str(o)), "utf-8")
    return rep


def list_reports() -> list[dict]:
    out = []
    for f in sorted(_dir().glob("*.json"), reverse=True):
        try:
            r = json.loads(f.read_text("utf-8"))
            out.append({k: r.get(k) for k in ("id", "created", "kind", "title", "verdict", "verdict_reason", "source_kind", "synthetic", "dataset")})
        except Exception:
            continue
    return out


def load(rid: str) -> dict:
    f = _dir() / f"{rid}.json"
    if not rid.isalnum() or not f.exists():
        raise KeyError(rid)
    return json.loads(f.read_text("utf-8"))


def summary() -> dict:
    rs = list_reports()
    c: dict = {}
    for r in rs:
        c[r["verdict"]] = c.get(r["verdict"], 0) + 1
    return {"total": len(rs), "by_verdict": c, "synthetic": sum(1 for r in rs if r["synthetic"])}
