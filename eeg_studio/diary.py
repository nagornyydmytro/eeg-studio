"""Дневник состояния: сон, самочувствие, кофеин и заметка — ко дню или к отдельной записи. Всё необязательно.

Файл diary.json лежит в папке профиля: попадает в его резервную копию и удаляется вместе с ним. На расчёты и отчёты дневник не влияет."""
from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path

from . import config, keepjson

FEEL = {1: "очень плохо", 2: "плохо", 3: "обычно", 4: "хорошо", 5: "отлично"}
_lock = threading.Lock()


def _file(root: Path | None = None) -> Path:
    return (root or config.PROFILE_DIR) / "diary.json"


def entries(root: Path | None = None) -> list[dict]:
    try:
        rows = keepjson.read(_file(root), lambda v: isinstance(v, dict) and isinstance(v.get("entries"), list) and all(isinstance(e, dict) and "day" in e and "at" in e for e in v["entries"]))["entries"]
    except (FileNotFoundError, keepjson.Broken):  # испорченный файл отложен рядом: дневник начинается заново, отчёты открываются
        return []
    return sorted(rows, key=lambda e: (e["day"], e["at"]), reverse=True)


def _write(rows: list[dict]) -> None:
    keepjson.write(_file(), {"version": 1, "entries": rows})


def _num(v, lo: float, hi: float, name: str, whole: bool = False):
    if v in (None, ""):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: нужно число") from None
    if not lo <= x <= hi or (whole and x != int(x)):
        raise ValueError(f"{name}: от {lo:g} до {hi:g}")
    return int(x) if whole else round(x, 2)


def save(day: str, session: str | None, d: dict) -> dict | None:
    """Одна отметка на день и одна на запись: повторное сохранение заменяет прежнюю, пустая форма её убирает."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day or ""):
        raise ValueError("день: ГГГГ-ММ-ДД")
    try:
        t = time.strptime(day, "%Y-%m-%d")
    except ValueError:
        raise ValueError("такого дня нет") from None
    if time.mktime(t) > time.time():
        raise ValueError("этот день ещё не наступил")
    v = {"sleep_h": _num(d.get("sleep_h"), 0, 24, "сон, часов"), "feel": _num(d.get("feel"), 1, 5, "самочувствие", True),
         "caffeine": _num(d.get("caffeine"), 0, 20, "кофеин, чашек"), "note": str(d.get("note") or "").strip()[:500]}
    with _lock:
        rows = entries()
        old = next((e for e in rows if e["day"] == day and e.get("session") == session), None)
        rows = [e for e in rows if e is not old]
        e = None
        if any(x not in (None, "") for x in v.values()):
            e = {"id": old["id"] if old else uuid.uuid4().hex[:12], "day": day, "session": session, **v, "at": time.time()}
            rows.append(e)
        _write(rows)
    return e


def delete(eid: str) -> bool:
    with _lock:
        rows = entries()
        left = [e for e in rows if e["id"] != eid]
        if len(left) != len(rows):
            _write(left)
        return len(left) != len(rows)
