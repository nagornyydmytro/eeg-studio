"""Сравнение выбранных отчётов: показатели рядом и предупреждения о том, что мешает их сопоставить. Выводов о причинах нет.

Синтетика, наборы данных и личные записи вместе не показываются никогда. Чужие отчёты берутся только по явному выбору и только краткие: без сигнала и кривых."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import analysis as A
from . import config, profiles
from .report_stats import states

MAX = 8


def listing(people: bool) -> list[dict]:
    """Готовые отчёты для выбора. Без people — только активного участника; архивные не показываются."""
    out = []
    for p in profiles.list_profiles():
        if p["active"] or (people and not p.get("archived")):
            out += [{**r, "profile": p["id"], "name": p["name"], "own": p["active"]} for r in A.results_of(config.PROFILES_DIR / p["id"])]
    return sorted(out, key=lambda r: -(r["started"] or 0))


def warnings(rows: list[dict]) -> list[str]:
    diff = lambda f: len({f(r) for r in rows}) > 1
    day = lambda r: time.strftime("%Y-%m-%d", time.localtime(r["started"] or 0))
    out = []
    if diff(lambda r: r["protocol"]):
        out.append("Эксперименты разные: одинаковые показатели получены при разных заданиях.")
    if diff(lambda r: r["method"]):
        out.append("Методы расчёта разные: общих показателей может не быть.")
    elif diff(lambda r: r["version"]):
        out.append("Версии методики разные: часть разницы могла появиться из-за расчёта.")
    if diff(lambda r: r["montage"]) or any(r["montage"] is None for r in rows):
        out.append("Схемы подключения разные или не записаны: электроды стояли в разных местах, числа напрямую не сопоставимы.")
    if diff(lambda r: r["profile"]):
        out.append("Участники разные: на числа влияют строение головы, контакт электродов и состояние. О здоровье и способностях разница не говорит.")
    if diff(lambda r: (r.get("mi") or {}).get("stage")):
        out.append("Этапы опыта с лампой разные: точность на обучении, проверке и управлении означает разное.")
    if diff(day):
        out.append("Дни разные: электроды ставились заново, поэтому контакт мог отличаться.")
    if bad := [r for r in rows if r["verdict"]["level"] == "insufficient"]:
        out.append(f"Записей, где данных не хватило: {len(bad)}. Их показатели ненадёжны или отсутствуют.")
    if any((r.get("lost_pct") or 0) >= 1 for r in rows):
        out.append("В части записей потеряно больше 1 % отсчётов.")
    return out


def _curves(rows: list[dict]) -> dict | None:
    """Кривые на одной шкале: только свои записи одного метода, версии и схемы."""
    if not all(r["own"] for r in rows) or len({(r["method"], r["version"], r["montage"]) for r in rows}) > 1:
        return None
    s = []
    for r in rows:
        f = json.loads((config.PROFILE_DIR / "results" / f"{r['session']}.{r['method']}.v{r['version']}.json").read_text("utf-8"))
        if f.get("spectra"):
            s.append({"title": "Спектр с закрытыми глазами", "sub": "АЦП²/Гц, логарифмическая шкала", "log": True, "x": f["spectra"]["freqs"], "y": f["spectra"]["closed"]})
        elif (c := f.get("course")) and (b := next((k for k in (q.split(":")[0] for q in c["curves"]) if k + ":move" in c["curves"]), None)):
            w = states(f)
            s.append({"title": f"{w['rhythm'][b]} над {c['channel']}: {w['a']}", "sub": "% от исходного уровня", "log": False, "x": c["t"], "y": c["curves"][b + ":move"]})
        else:
            return None
    if len({q["title"] for q in s}) > 1:  # разные пары состояний или ритмы: общей шкалы нет
        return None
    return {**{k: s[0][k] for k in ("title", "sub", "log")}, "series": [{"x": q["x"], "y": q["y"]} for q in s]}


def compare(items: list[dict], people: bool) -> dict:
    """items: [{profile, session}]. KeyError — отчёта нет или он чужой, ValueError — сравнивать нельзя."""
    by = {(r["profile"], r["session"]): r for r in listing(people)}
    keys = list(dict.fromkeys((str(i.get("profile")), str(i.get("session"))) for i in items))
    if not 2 <= len(keys) <= MAX:
        raise ValueError(f"выберите от двух до {MAX} записей")
    rows = sorted((by[k] for k in keys), key=lambda r: r["started"] or 0)
    if len({(r["source_kind"], bool(r["simulated"])) for r in rows}) > 1:
        raise ValueError("синтетику, наборы данных и личные записи сравнивать между собой нельзя")
    # отсчёты АЦП зависят от контакта и места электрода: между людьми и схемами такие числа не показываются
    same = len({(r["profile"], r["montage"]) for r in rows}) == 1 and rows[0]["montage"] is not None and len({A.unit_text(r, "АЦП") for r in rows}) == 1
    have = [k for k in A.METRICS if any(r["metrics"].get(k) is not None for r in rows)]
    ms = [k for k in have if same or A.METRICS[k][2]]
    w = warnings(rows)
    adc = all(A.unit_text(r, "АЦП") == "АЦП" for r in rows)
    if len(ms) < len(have):
        w.append("Величины в отсчётах АЦП скрыты: между схемами и участниками они не сравнимы." if adc else "Абсолютные величины скрыты: между схемами, участниками и единицами измерения они не сравнимы.")
    elif not all(A.METRICS[k][2] for k in ms):
        w.append("Величины в отсчётах АЦП зависят от контакта электродов: сравнивайте их осторожно." if adc else "Абсолютные величины зависят от места и контакта электродов: сравнивайте их осторожно.")
    cv = _curves(rows) if len({A.unit_text(r, "АЦП") for r in rows}) == 1 else None
    if cv:
        cv["sub"], cv["unit"] = A.unit_text(rows[0], cv["sub"]), A.unit_text(rows[0], "АЦП")
    return {"rows": rows, "metrics": ms, "warnings": w, "curves": cv, "info": A.metric_info(rows[0])}
