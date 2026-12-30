"""Нейрофидбэк: порядок шагов участника. Подбор ритма -> живой экран -> проверка. Записи и отчёты свои, с «лампой воображения» (mi_lab) не связаны."""
from __future__ import annotations

import json
import time

from . import analysis as A
from . import config, storage
from . import neurofeedback as N
from .experiments import guides, library, library_bio

CALIB, CHECK = "nf_calib", "nf_check"  # методики отчёта; протокол находится по ним


def protocol(method: str):
    return next(p for p in library_bio.CATALOG if p.method == method)


def _rows(method: str, kind: str) -> list[dict]:
    """Всегда отчёт нынешней версии методики: сохранённый прежней версией допуска не даёт."""
    pid, out = protocol(method).id, []
    active = {d.replace("\\", "/").rsplit("/", 1)[-1] for d in map(str, storage.recfmt.ACTIVE_DIRS)}
    for m in storage.list_sessions():
        if (m.get("experiment") or {}).get("id") != pid or m.get("source_kind") != kind or not m.get("has_raw") or m["id"] in active \
                or m.get("status") not in ("done", "closed", "recovered_incomplete", "aborted", "failed"):
            continue
        try:
            out.append(A.analyse(m["id"]))
        except A.AnalysisError:
            continue
    return sorted(out, key=lambda r: r["started"] or 0)


def spent(r: dict) -> bool:
    """Проверка израсходовала попытку: она дошла до вывода или показала достаточно заданий, чтобы человек понял, как идёт дело."""
    q = r.get("nf") or {}
    return bool(q.get("complete") or q.get("used"))  # и при негодных данных: ход лампы человек уже видел


def _gone(kind: str) -> list[dict]:
    """Отчёты удалённых проверок: удаление записи попытку не возвращает."""
    have, out = {m["id"] for m in storage.list_sessions()}, []
    for f in (config.PROFILE_DIR / "results").glob(f"*.{CHECK}.v*.json"):
        try:
            r = json.loads(f.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if r.get("session") not in have and r.get("source_kind") == kind and spent(r):  # потрачена хотя бы по одной версии методики
            out.append(r)
    return list({r["session"]: r for r in out}.values())


def state(montage: str | None, kind: str) -> dict:
    """Что уже сделано и что дальше. Калибровка годится для той же схемы и 12 часов; попытки проверки считаются по всем схемам вместе."""
    mine = lambda r: (r.get("setup") or {}).get("montage_id") == montage
    calibs, checks = [r for r in _rows(CALIB, kind) if mine(r) and r.get("model")], _rows(CHECK, kind)
    fresh = [r for r in calibs if time.time() - (r["started"] or 0) < N.FRESH_S]
    c = fresh[-1] if fresh else None
    attempt = 1 + sum(map(spent, [*checks, *_gone(kind)]))
    m = next((x for x in guides.montages_for(protocol(CALIB)) if x.id == montage), None)
    proof = bool(m and N.forehead(m.names) and len(N.controlled(m.names)) < len(m.names))
    why = ("Калибровке больше 12 часов: ритм и контакт могли измениться." if calibs and not fresh else "Сначала короткая калибровка: по ней студия выберет ритм." if not c else
           "" if c["model"]["controllable"] else "Управляемый ритм не найден, поэтому проверять пока нечего. Живой экран доступен для пробы.")
    brief = lambda r: {"session": r["session"], "started": r["started"], "title": r["verdict"]["title"], **{k: (r.get("nf") or {}).get(k) for k in ("passed", "reason", "attempt")}}
    return {"montage": montage, "source_kind": kind, "calib": c and {**brief(c), "model": c["model"]}, "next": "check" if c and c["model"]["controllable"] else "calib", "why": why,
            "attempt": attempt, "alpha": N.alpha_for(attempt), "proof": proof, "checks": [brief(r) for r in checks if mine(r)][-5:]}


def stamp(p, montage: str, kind: str) -> dict:
    """Паспорт записи. Для проверки модель, правила и порог попадают в него до начала и больше не меняются."""
    if p.method == CALIB:
        return {"stage": "calib"}
    s = state(montage, kind)
    if s["next"] != "check":
        raise ValueError(s["why"])
    return {"stage": "check", "model": s["calib"]["model"], "attempt": s["attempt"], "alpha": s["alpha"], "feedback": N.FEEDBACK,
            "rule": {"min_trials": N.MIN_TRIALS, "used_after": N.USED_AFTER, "react_s": N.REACT_S}}


def keep_attempt(sid: str) -> None:
    """Перед удалением записи: отчёт проверки остаётся, иначе удаление возвращало бы попытку."""
    try:
        meta = storage.open_session(sid).meta
    except (OSError, ValueError, KeyError):
        return
    e = meta.get("experiment") or {}
    p = library.BY_ID.get(e.get("id") or "")
    if p is None or p.method != CHECK:
        return
    try:
        A.analyse(sid)
    except A.AnalysisError:  # до первого задания: попытки не было
        return
    except Exception:  # запись не читается: попытка считается использованной
        d = config.PROFILE_DIR / "results"
        d.mkdir(parents=True, exist_ok=True)
        storage.recfmt.atomic_write_json(d / f"{sid}.{CHECK}.v0.json", {"session": sid, "protocol": e["id"], "title": meta.get("title"), "method": CHECK, "version": 0, "started": meta.get("started"),
                                         "source_kind": meta.get("source_kind"), "setup": e.get("setup"), "nf": {"stage": "check", "used": True, "passed": False, "reason": "stopped"}})
