"""Порядок этапов «лампы» для действующего участника: какие записи есть, что делать дальше, какую модель взять. Один код на все пары состояний."""
from __future__ import annotations

import json
import threading
from dataclasses import asdict

from . import analysis as A
from . import config, storage, voice
from . import mi_switch as M
from .experiments import guides, library, library_bio

_lock = threading.Lock()
_models: dict[tuple, dict] = {}


def lamps() -> list:
    """Протоколы-лампы каталога."""
    return [p for p in library_bio.CATALOG if p.pair and p.staged]


def data(sid: str) -> dict:
    d = A._load(sid)
    pair = A.pair_of(d["exp"])
    d = {**d, "skip_s": voice.skip_s(d["exp"], 0.0)}
    return d if pair.id == library.HAND.id else M.canon(d, pair)


def _fit(ds: list[dict]) -> dict:
    return M.fit(ds, choose=M.personal(ds[0]["names"], ds[0].get("pair")))


def model(sids: list[str]) -> dict:
    key = (str(config.PROFILE_DIR), *sids)
    with _lock:
        if key not in _models:
            _models.clear()
            _models[key] = _fit([data(s) for s in sids])
        return _models[key]


def _rows(pid: str, montage: str | None, kind: str, sessions: list[dict]) -> list[dict]:
    """Отчёты этапов по времени. montage=None — все схемы. Проверка, оборванная сбоем программы, тоже видна: правило для прерванных проверок одно."""
    active = {d.replace("\\", "/").rsplit("/", 1)[-1] for d in map(str, storage.recfmt.ACTIVE_DIRS)}
    rows = []
    for m in sessions:
        e = m.get("experiment") or {}
        mi = e.get("mi") or {}
        ok = ("done", "closed", "recovered_incomplete", "aborted", "failed") if mi.get("stage") == "test" and mi.get("rule") else ("done", "closed")
        if e.get("id") != pid or m.get("source_kind") != kind or (montage is not None and (e.get("setup") or {}).get("montage_id") != montage) \
                or not m.get("has_raw") or m.get("status") not in ok or m["id"] in active:
            continue
        try:
            rows.append({**A.analyse(m["id"]), "part": list(mi.get("continues") or [])})
        except A.AnalysisError:  # остановлено в первые секунды: ни одного задания не показано
            continue
    rows.sort(key=lambda r: r["started"] or 0)
    by = {r["session"]: r for r in rows}
    for r in rows:
        r["part_n"] = [by[s]["mi"]["n"] for s in r["part"] if s in by and by[s].get("mi")]
    return rows


def _failed(r: dict) -> bool:
    m = r.get("mi") or {}
    return m.get("stage") == "test" and bool(m.get("complete") or m.get("used")) and not m.get("passed") and m.get("reason") not in ("few", "blind")


def _tests(kind: str, sessions: list[dict]) -> tuple[list[dict], list[dict]]:
    """Отчёты этапов всех ламп на всех схемах: существующие записи и удалённые."""
    live = [r for p in lamps() for r in _rows(p.id, None, kind, sessions)]
    have, ids = {m["id"] for m in sessions}, {p.id for p in lamps()}
    gone: dict[str, dict] = {}
    for f in (config.PROFILE_DIR / "results").glob("*.mi*.v*.json"):
        if f.name.split(".")[0] in have:
            continue
        try:
            r = json.loads(f.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if r.get("protocol") in ids and r.get("source_kind") == kind:
            if r["session"] not in gone or r["version"] > gone[r["session"]]["version"]:
                gone[r["session"]] = r
    return live, list(gone.values())


def _montage(r: dict) -> str | None:
    return (r.get("setup") or {}).get("montage_id")


def _forehead(montage: str | None) -> bool:
    """Глаза в этой схеме проверяемы. Без этого проверку нельзя считать доказательством управления по воображению."""
    m = guides.MONTAGES.get(montage or "")
    return bool(m and any(n.startswith("Fp") for n in m.names))


def keep_attempt(sid: str) -> None:
    """Перед удалением записи: след проверки лампы остаётся, даже если отчёт ещё не посчитан. Иначе удаление возвращало бы попытку."""
    try:
        meta = storage.open_session(sid).meta
    except (OSError, ValueError, KeyError):
        return
    e = meta.get("experiment") or {}
    mi = e.get("mi") or {}
    if mi.get("stage") != "test" or e.get("id") not in {p.id for p in lamps()}:
        return
    try:
        A.analyse(sid)
    except A.AnalysisError:  # остановлено до первого задания: попытки не было
        return
    except Exception:  # запись не читается: считаем попытку использованной, а не подаренной
        d = config.PROFILE_DIR / "results"
        d.mkdir(parents=True, exist_ok=True)
        storage.recfmt.atomic_write_json(d / f"{sid}.mi.v0.json", {
            "session": sid, "protocol": e["id"], "title": meta.get("title"), "method": "mi", "version": 0, "started": meta.get("started"), "source_kind": meta.get("source_kind"),
            "setup": e.get("setup"), "mi": {"stage": "test", "used": True, "passed": False, "reason": "stopped"}})


def state(montage: str | None, kind: str, pid: str = M.PROTOCOL) -> dict:
    """Следующий этап. Учитываются только записи этого участника с той же парой, той же схемой подключения и тем же видом источника."""
    sessions = storage.list_sessions()
    rows, (live, gone) = _rows(pid, montage, kind, sessions), _tests(kind, sessions)
    # лампу открывает любая пара и любая схема, поэтому неудачи всех считаются вместе, включая удалённые записи
    other = [r["started"] or 0 for r in [*gone, *(r for r in live if r["protocol"] != pid or _montage(r) != montage)] if _failed(r)]
    out = {**M.plan(rows, elsewhere=other), "protocol": pid, "montage": montage, "source_kind": kind, "cv": None,
           "history": [{"session": r["session"], "started": r["started"], "title": r["verdict"]["title"], **{k: (r.get("mi") or {}).get(k) for k in ("stage", "complete", "passed", "reason", "used")}} for r in rows]}
    if out["next"] == "test":
        try:
            mod = model(out["train_sessions"])
            out["cv"] = mod["cv"]
            if mod["cv"] < M.MIN_CV and out["n_train"] < M.MAX_TRAIN:
                pr = library.BY_ID[pid].pair
                out.update(next="train", why=f"На обучении {pr.b} и {pr.a} пока различаются слабо ({100 * mod['cv']:.0f} % при угадывании 50 %). Нужен ещё один обучающий блок.")
        except ValueError as e:
            out.update(next="train", why=str(e)[:1].upper() + str(e)[1:] + ".")
    if not _forehead(montage):
        out.update(closed=True, next="train", why="В этой схеме нет электрода на лбу, поэтому закрытые глаза нельзя отличить от воображения движения. Выберите на шаге «Подключение» схему с электродом на лбу.")
    if out["next"] != "train":
        out["resume"] = None
    out["title"] = M.STAGES[out["next"]]["title"]
    out["path"] = guides.lamp_path(library.BY_ID[pid], out["next"], (out["resume"] or {}).get("trials_per_class"))
    return out


def start(montage: str | None, kind: str, pid: str = M.PROTOCOL, fresh: bool = False) -> dict:
    """Паспорт следующего этапа. Модель попадает в него до начала записи и потом не меняется. fresh — не продолжать прерванное обучение, а начать блок заново."""
    s, pair = state(montage, kind, pid), library.BY_ID[pid].pair
    if s.get("closed"):
        raise ValueError(s["why"])
    out = {"stage": s["next"], "params": dict(M.STAGES[s["next"]])}
    if pair.id != library.HAND.id:
        out["pair"] = asdict(pair)
    if s["next"] == "train" and s["resume"] and not fresh:
        out["continues"] = s["resume"]["sessions"]
        out["params"]["trials_per_class"] = s["resume"]["trials_per_class"]
    if s["next"] == "test":
        out.update(model=model(s["train_sessions"]), attempt=s["attempt"], alpha=s["alpha"], rule={"used_after": M.USED_AFTER, "eyes": M.GUARD_P})
    elif s["next"] == "control":
        out.update(model=storage.open_session(s["test"]).meta["experiment"]["mi"]["model"], test=s["test"])
    return out


def allowed(montage: str | None, kind: str) -> dict:
    """Можно ли управлять по воображению: только моделью, прошедшей независимую проверку, и только пока проверка свежая. {protocol, title, model} или {why}."""
    fit = [p for p in lamps() if montage in {m.id for m in guides.montages_for(p)}]
    if not fit:
        return {"why": "Для этой схемы электродов нет опыта с проверкой команды по воображению."}
    for p in fit:
        if state(montage, kind, p.id)["next"] == "control":
            m = start(montage, kind, p.id)
            return {"protocol": p.id, "title": p.title, "model": m["model"], "test": m["test"], "pair": p.pair}
    return {"why": "Управление по воображению закрыто: нет модели, прошедшей независимую проверку с этими электродами за последние 12 часов. Проведите обучение и проверку в опыте «Лампа воображения»."}
