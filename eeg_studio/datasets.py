"""P7: версии наборов данных и замороженные разбиения. Манифест неизменяем: изменение состава создаёт НОВУЮ версию (прежняя остаётся).
Разбиение — целыми сеансами (никогда не окнами и не испытаниями); гейт утечки проверяет пересечения сеансов, одинаковое содержимое под разными id,
смешение source_kind/исследования/версии спецификации, испытания в разных частях и принадлежность профилю. Тестовая часть не участвует в выборе модели:
`selection_uses_test` всегда False, и каждая оценка на тесте записывается в журнал обращений."""
from __future__ import annotations

import hashlib
import json
import time
import uuid

import numpy as np

from . import config, profiles, storage

PARTS = ("train", "val", "test")


class DatasetError(ValueError):
    pass


def _dir():
    d = config.PROFILE_DIR / "datasets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _content_hash(rd) -> str:
    """Полный отпечаток сигнала и журнала событий: изменение любого отсчёта или метки меняет версию."""
    n = rd.n_samples
    h = hashlib.sha256(f"{n}:{rd.meta.get('fs')}:{rd.n_channels}".encode())
    step = 4096
    for a in range(0, n, step):
        h.update(np.ascontiguousarray(rd.read(a, min(n, a + step)), dtype=np.float32).tobytes())
    evs = rd.events() if hasattr(rd, "events") else []
    h.update(json.dumps(evs, sort_keys=True, default=str, ensure_ascii=False).encode())
    return h.hexdigest()[:24]


def describe_session(sid: str) -> dict:
    if not profiles.profile_owns_session(sid):
        raise DatasetError(f"сеанс {sid} не принадлежит активному профилю")
    rd = storage.open_session(sid)
    m = rd.meta
    e = m.get("experiment") or {}
    return {"id": sid, "started": m.get("started"), "source_kind": m.get("source_kind"), "study_id": e.get("study_id"), "spec_digest": e.get("spec_digest"),
            "spec_version": e.get("spec_version"), "label_method": e.get("label_method"), "fs": m.get("fs"), "positions": list(m.get("positions", [])),
            "unit": m.get("unit"), "n_samples": rd.n_samples, "content": _content_hash(rd), "task_kind": e.get("task_kind"), "license": m.get("license"),
            "closed_loop": bool(e.get("closed_loop"))}


def _digest(man: dict) -> str:
    core = {k: man[k] for k in ("name", "sessions", "split", "source_kind", "study_id", "spec_digest")}
    return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def gate(sessions: list[dict], split: dict) -> list[str]:
    """Список проблем разбиения/состава. Пусто — набор допустим."""
    p: list[str] = []
    ids = [s["id"] for s in sessions]
    if len(set(ids)) != len(ids):
        p.append("сеанс указан дважды")
    seen: dict = {}
    for part in PARTS:
        for sid in split.get(part, []):
            if sid in seen:
                p.append(f"сеанс {sid} одновременно в «{seen[sid]}» и «{part}»")
            seen[sid] = part
    if set(seen) != set(ids):
        p.append("разбиение не покрывает ровно сеансы набора")
    if not split.get("train") or not split.get("test"):
        p.append("нужны непустые части train и test")
    by = {s["id"]: s for s in sessions}
    ch: dict = {}
    for s in sessions:
        ch.setdefault(s["content"], []).append(s["id"])
    for h, grp in ch.items():
        if len(grp) > 1 and len({seen.get(i) for i in grp}) > 1:
            p.append(f"одинаковое содержимое под разными id в разных частях: {grp}")
        elif len(grp) > 1:
            p.append(f"дубликат содержимого: {grp}")
    for k, label in (("source_kind", "источники данных"), ("study_id", "исследования"), ("spec_digest", "версии спецификации"), ("fs", "частоты"),
                     ("positions", "электроды"), ("unit", "единицы"), ("closed_loop", "режимы с обратной связью")):
        if len({json.dumps(s.get(k)) for s in sessions}) > 1:
            p.append(f"смешаны {label}")
    te_t = [by[i]["started"] for i in split.get("test", []) if i in by and by[i].get("started")]
    tr_t = [by[i]["started"] for i in split.get("train", []) if i in by and by[i].get("started")]
    if te_t and tr_t and min(te_t) < max(tr_t):
        p.append("тестовый сеанс записан раньше конца обучающих: нарушен хронологический порядок")
    return p


def auto_split(sessions: list[dict], val_frac: float = 0.2, test_frac: float = 0.2) -> dict:
    """Хронологически: самые поздние сеансы — test, перед ними — val, остальные — train (сеанс целиком)."""
    s = sorted(sessions, key=lambda x: (x.get("started") or 0, x["id"]))
    n = len(s)
    if n < 3:
        raise DatasetError("для train/val/test нужно не меньше 3 сеансов (при меньшем числе используйте разбиение по блокам внутри сеанса, оно не независимо)")
    nt = max(1, round(n * test_frac))
    nv = max(1, round(n * val_frac)) if n - nt >= 2 else 0
    ids = [x["id"] for x in s]
    return {"train": ids[: n - nt - nv], "val": ids[n - nt - nv: n - nt], "test": ids[n - nt:]}


def create(name: str, session_ids: list[str], split: dict | None = None, notes: str = "") -> dict:
    if not name or len(name) > 60:
        raise DatasetError("имя набора: 1–60 знаков")
    if not session_ids:
        raise DatasetError("выберите сеансы")
    sess = [describe_session(i) for i in session_ids]
    sp = split or auto_split(sess)
    sp = {k: [str(x) for x in sp.get(k, [])] for k in PARTS}
    prob = gate(sess, sp)
    if prob:
        raise DatasetError("гейт утечки: " + "; ".join(prob))
    prev = [m for m in list_all() if m["name"] == name]
    man = {"id": uuid.uuid4().hex[:12], "name": name, "version": 1 + max([m["version"] for m in prev], default=0), "created": time.time(), "sessions": sess, "split": sp,
           "source_kind": sess[0]["source_kind"], "study_id": sess[0]["study_id"], "spec_digest": sess[0]["spec_digest"], "profile_id": config.ACTIVE_PROFILE_ID,
           "selection_uses_test": False, "notes": notes[:300], "frozen": True, "test_access_log": []}
    man["digest"] = _digest(man)
    (_dir() / f"{man['id']}.json").write_text(json.dumps(man, ensure_ascii=False), "utf-8")
    return man


def list_all() -> list[dict]:
    out = []
    for f in sorted(_dir().glob("*.json")):
        try:
            out.append(json.loads(f.read_text("utf-8")))
        except Exception:
            continue
    return out


def load(did: str) -> dict:
    f = _dir() / f"{did}.json"
    if not did.isalnum() or not f.exists():
        raise KeyError(did)
    return json.loads(f.read_text("utf-8"))


def verify(did: str) -> list[str]:
    """Манифест не изменён, сеансы на месте и их содержимое совпадает с зафиксированным; гейт по-прежнему проходит."""
    man = load(did)
    p = []
    if _digest(man) != man["digest"]:
        p.append("манифест изменён после создания")
    for s in man["sessions"]:
        try:
            now = describe_session(s["id"])
        except Exception as e:
            p.append(f"сеанс {s['id']}: {e}")
            continue
        if now["content"] != s["content"] or now["n_samples"] != s["n_samples"]:
            p.append(f"сеанс {s['id']}: содержимое изменилось после создания набора")
    return p + gate(man["sessions"], man["split"])


def part(did: str, name: str, *, purpose: str = "") -> list[str]:
    """Сеансы части. Доступ к test журналируется; использовать test для выбора модели нельзя (purpose='selection' запрещён)."""
    if name not in PARTS:
        raise DatasetError("часть: train, val или test")
    man = load(did)
    if name == "test":
        if purpose == "selection":
            raise DatasetError("тестовая часть не используется для выбора модели")
        man["test_access_log"].append({"t": time.time(), "purpose": purpose or "final_evaluation"})
        (_dir() / f"{did}.json").write_text(json.dumps(man, ensure_ascii=False), "utf-8")
    return list(man["split"][name])
