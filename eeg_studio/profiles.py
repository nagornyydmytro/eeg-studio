"""Локальные пользовательские профили: изоляция данных без облака и паролей.

Структура:
  data/profiles.json                 — реестр и активный id
  data/profiles/<id>/sessions/       — записи
  data/profiles/<id>/models/         — модели
  data/profiles/<id>/settings.json   — электроды, привязки, настройки профиля
"""
from __future__ import annotations

import functools
import logging
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from . import config, keepjson

log = logging.getLogger("eeg.data")
_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")
DEFAULT_ID = "default"
DEFAULT_NAME = "По умолчанию"
DEMO = "demo-"  # начало id участника демонстрации (demo_mode.py): по нему папка узнаётся и без списка
DEMO_NAME = "Демонстрация"


_LOCK = threading.RLock()  # чтение активного участника и смена не должны перемежаться: иначе пути останутся от прежнего


def _locked(fn):
    @functools.wraps(fn)
    def run(*a, **k):
        with _LOCK:
            return fn(*a, **k)
    return run


def _index_path() -> Path:
    return config.PROFILES_INDEX


def _profiles_root() -> Path:
    return config.PROFILES_DIR


def _profile_dir(pid: str) -> Path:
    if not _ID_RE.match(pid):
        raise ValueError("некорректный id профиля")
    return _profiles_root() / pid


_pin: str | None = None  # отдельная программа (demo_data.py) работает только с одним участником, кто бы ни был выбран в студии


def pin(pid: str) -> None:
    global _pin
    if not get_profile(pid).get("demo"):
        raise ValueError("закрепляется только участник демонстрации")
    _pin = pid
    apply_paths(pid)


def _read_index() -> dict:
    idx = _read()
    return {**idx, "active_id": _pin} if _pin else idx


def _read() -> dict:
    try:
        return keepjson.read(_index_path(), lambda v: isinstance(v, dict) and isinstance(v.get("profiles"), list) and all(isinstance(q, dict) and "id" in q for q in v["profiles"]),
                             _from_copy)
    except (FileNotFoundError, keepjson.Broken):  # папки участников есть, а списка нет: он потерян, а не «ещё не создан»
        idx = _rebuild()
        if idx["profiles"]:
            _write_index(idx)
        return idx


def _from_copy(v: dict, stale: bool) -> dict:
    """Список из второй копии. Копия могла устареть: согласие могли отозвать после неё, поэтому оно считается не данным, а удаление участников — не подтверждённым."""
    ps = v["profiles"]
    if stale:
        ps = [{**p, "consent": {**p["consent"], "given": False}} if (p.get("consent") or {}).get("given") else p for p in ps]
        for pid in _trash():
            _give_back(pid)
    return {**v, "profiles": ps + _found({q["id"] for q in ps})}


def _trash() -> dict[str, list[Path]]:
    """Папки участников, переименованные для удаления."""
    out: dict[str, list[Path]] = {}
    for g in sorted(_profiles_root().glob(".deleted-*")):
        out.setdefault(g.name[len(".deleted-"):].rpartition("-")[0], []).append(g)
    return out


def _give_back(pid: str) -> None:
    """Удаление не состоялось: данные возвращаются в папку участника, уже лежащее там не заменяется. Что не вышло, повторит следующий запуск."""
    for g in _trash().get(pid, []):
        d = _profile_dir(pid)
        try:
            if not d.exists():
                g.rename(d)
                continue
            for f in [f for f in g.rglob("*") if f.is_file()]:
                if not (t := d / f.relative_to(g)).exists():
                    t.parent.mkdir(parents=True, exist_ok=True)
                    f.rename(t)
            if not any(f.is_file() for f in g.rglob("*")):
                shutil.rmtree(g, ignore_errors=True)
        except OSError as e:
            log.warning("папка участника %s пока не возвращена: %s", pid, e)


@_locked
def finish_deletions() -> None:
    """Стереть папки тех, кого в списке уже нет; кто в списке остался, тому папку вернуть."""
    if not (left := _trash()):
        return
    known = {p["id"] for p in _read_index()["profiles"]}
    for pid in left:
        if pid in known:
            _give_back(pid)
        else:
            _erase(pid)


def _erase(pid: str) -> None:
    for g in _trash().get(pid, []):
        shutil.rmtree(g, ignore_errors=True)  # остаток уберёт следующий запуск


def _found(known: set[str]) -> list[dict]:
    """Участники, чьи папки есть, а в списке их нет. Имён и согласий в папках нет, поэтому имя условное, а согласие нужно дать снова."""
    return [{"id": d.name, "name": DEFAULT_NAME if d.name == DEFAULT_ID else f"Восстановленный участник {d.name[:8]}", "created": d.stat().st_ctime}
            for d in sorted(_profiles_root().glob("*")) if d.name not in known and not d.name.startswith(DEMO) and d.is_dir() and _ID_RE.match(d.name) and (d / "sessions").is_dir()]


def _rebuild() -> dict:
    for pid in _trash():  # списка нет, значит и удаление ничем не подтверждено
        _give_back(pid)
    ps = _found(set())
    ps += [{"id": pid, "name": f"Восстановленный участник {pid[:8]}", "created": time.time()} for pid in _trash() if _ID_RE.match(pid) and pid not in {p["id"] for p in ps}]
    return {"version": 1, "active_id": ps[0]["id"] if ps else DEFAULT_ID, "profiles": ps}


_rev = 0  # растёт с каждым изменением списка: страница отличает опоздавший старый ответ от нового


def _write_index(idx: dict) -> None:
    global _rev
    if _pin:
        raise RuntimeError("список участников меняет только студия")
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    keepjson.write(_index_path(), idx)
    _rev += 1


def apply_paths(profile_id: str) -> Path:
    """Направить SESSIONS_DIR / MODELS_DIR / SETTINGS_FILE на каталог профиля."""
    root = _profile_dir(profile_id)
    if not root.exists():
        _give_back(profile_id)
    root.mkdir(parents=True, exist_ok=True)
    sessions = root / "sessions"
    models = root / "models"
    sessions.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    config.ACTIVE_PROFILE_ID = profile_id
    config.PROFILE_DIR = root
    config.SESSIONS_DIR = sessions
    config.MODELS_DIR = models
    config.SETTINGS_FILE = root / "settings.json"
    return root


def _legacy_present() -> bool:
    """Старые данные лежат прямо в data/ (до введения профилей)."""
    return any((
        (config.DATA_DIR / "sessions").exists(),
        (config.DATA_DIR / "models").exists(),
        (config.DATA_DIR / "settings.json").exists(),
    ))


def migrate_legacy_if_needed() -> bool:
    """Перенос существующих sessions/models/settings в профиль по умолчанию без потерь.

    Возвращает True, если миграция выполнена.
    """
    if _index_path().exists() or not _legacy_present():
        return False
    root = _profiles_root() / DEFAULT_ID
    root.mkdir(parents=True, exist_ok=True)
    for name in ("sessions", "models"):
        src, dst = config.DATA_DIR / name, root / name
        if src.exists() and not dst.exists():
            shutil.move(str(src), str(dst))
        else:
            dst.mkdir(exist_ok=True)
    legacy_settings = config.DATA_DIR / "settings.json"
    target_settings = root / "settings.json"
    if legacy_settings.exists() and not target_settings.exists():
        shutil.move(str(legacy_settings), str(target_settings))
    idx = {
        "version": 1,
        "active_id": DEFAULT_ID,
        "profiles": [{"id": DEFAULT_ID, "name": DEFAULT_NAME, "created": time.time()}],
        "migrated_at": time.time(),
    }
    _write_index(idx)
    apply_paths(DEFAULT_ID)
    return True


@_locked
def ensure_default() -> None:
    """Гарантировать индекс, каталог активного профиля и актуальные пути config.*."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    _profiles_root().mkdir(parents=True, exist_ok=True)
    migrated = migrate_legacy_if_needed()
    idx = _read_index()
    if not idx.get("profiles"):
        idx = {
            "version": 1,
            "active_id": DEFAULT_ID,
            "profiles": [{"id": DEFAULT_ID, "name": DEFAULT_NAME, "created": time.time()}],
        }
        if migrated:
            idx["migrated_at"] = time.time()
        _write_index(idx)
    active = idx.get("active_id") or DEFAULT_ID
    ids = {p["id"] for p in idx["profiles"]}
    if active not in ids:
        active = next((p["id"] for p in idx["profiles"] if not p.get("demo") and not p.get("archived")), idx["profiles"][0]["id"])
        idx["active_id"] = active
        _write_index(idx)
    apply_paths(active)


@_locked
def listing() -> dict:
    """Список участников вместе с номером его изменения — для страницы."""
    ps = list_profiles()
    return {"profiles": ps, "people_rev": _rev}


def list_profiles() -> list[dict]:
    """Кого видно сейчас. В демонстрации — только её участника, в обычной работе — всех, кроме него."""
    ps = _all()
    demo = any(p["active"] and p.get("demo") for p in ps)
    return [p for p in ps if bool(p.get("demo")) == demo]


def personal() -> list[dict]:
    """Все настоящие участники, даже когда открыта демонстрация: для копий и восстановления."""
    return [p for p in _all() if not p.get("demo")]


def _all() -> list[dict]:
    ensure_default()
    idx = _read_index()
    return [{**p, "active": p["id"] == idx["active_id"]} for p in idx["profiles"]]


# ---------- участник демонстрации: один, синтетический, удаляется целиком ----------
def demo() -> dict | None:
    return next((p for p in _all() if p.get("demo")), None)


def in_demo() -> bool:
    return config.ACTIVE_PROFILE_ID.startswith(DEMO)


@_locked
def create_demo() -> dict:
    ensure_default()
    idx = _read_index()
    if any(p.get("demo") for p in idx["profiles"]):
        raise RuntimeError("демонстрация уже есть")
    entry = {"id": DEMO + uuid.uuid4().hex[:8], "name": DEMO_NAME, "created": time.time(), "demo": {"ready": False}, "consent": {"given": True, "at": time.time(), "version": CONSENT_VERSION, "log": []}}
    for x in ("sessions", "models"):
        (_profile_dir(entry["id"]) / x).mkdir(parents=True, exist_ok=True)
    idx["profiles"].append(entry)
    _write_index(idx)
    return entry


def demo_ready(pid: str) -> dict:
    return _update(pid, lambda p, idx: p["demo"].update(ready=True))


def demo_back(pid: str, back: str) -> dict:
    """Кого выбрать при выходе из демонстрации."""
    return _update(pid, lambda p, idx: p["demo"].update(back=back))


def drop_demo() -> None:
    if (p := demo()):
        delete_profile(p["id"])


def active_id() -> str:
    ensure_default()
    return _read_index()["active_id"]


def get_profile(pid: str) -> dict:
    ensure_default()
    for p in _read_index()["profiles"]:
        if p["id"] == pid:
            return dict(p)
    raise KeyError(pid)


def shown_name(pid: str) -> str:
    """Имя для отчёта и таблиц. Имя человека не переводится, демонстрацию назвала сама студия."""
    from . import i18n
    p = get_profile(pid)
    return i18n.tr(p["name"]) if p.get("demo") else p["name"]


@_locked
def create_profile(name: str) -> dict:
    ensure_default()
    name = (name or "").strip()
    if not name or len(name) > 64:
        raise ValueError("имя профиля: 1–64 символа")
    if in_demo():
        raise ValueError("сначала выйдите из демонстрации: в ней личные участники не создаются")
    idx = _read_index()
    if any(p["name"].casefold() == name.casefold() for p in idx["profiles"]):
        raise ValueError("профиль с таким именем уже есть")
    pid = "p" + uuid.uuid4().hex[:10]
    entry = {"id": pid, "name": name, "created": time.time()}
    # каталоги нового профиля без смены глобальных путей активного (иначе гонка с обучением/записью)
    root = _profile_dir(pid)
    (root / "sessions").mkdir(parents=True, exist_ok=True)
    (root / "models").mkdir(parents=True, exist_ok=True)
    idx["profiles"].append(entry)
    _write_index(idx)
    return entry


@_locked
def rename_profile(pid: str, name: str) -> dict:
    ensure_default()
    name = (name or "").strip()
    if not name or len(name) > 64:
        raise ValueError("имя профиля: 1–64 символа")
    idx = _read_index()
    if any(p["id"] != pid and p["name"].casefold() == name.casefold() for p in idx["profiles"]):
        raise ValueError("профиль с таким именем уже есть")
    for p in idx["profiles"]:
        if p["id"] == pid:
            p["name"] = name
            _write_index(idx)
            return dict(p)
    raise KeyError(pid)


@_locked
def delete_profile(pid: str) -> None:
    ensure_default()
    idx = _read_index()
    if idx["active_id"] == pid:
        raise RuntimeError("нельзя удалить активный профиль: сначала переключитесь")
    if not any(p["id"] != pid and not p.get("demo") for p in idx["profiles"]):
        raise RuntimeError("нельзя удалить последний профиль")
    if not any(p["id"] == pid for p in idx["profiles"]):
        raise KeyError(pid)
    idx["profiles"] = [p for p in idx["profiles"] if p["id"] != pid]
    d, gone = _profile_dir(pid), _profiles_root() / f".deleted-{pid}-{uuid.uuid4().hex[:6]}"
    if d.exists():
        try:
            d.rename(gone)  # целиком или никак: пока файл внутри открыт, Windows не даёт переименовать папку
        except OSError as e:
            raise RuntimeError("данные участника сейчас используются: закройте файлы из его папки и повторите") from e
    try:
        _write_index(idx)
    except BaseException:
        _give_back(pid)
        raise
    _erase(pid)


@_locked
def _update(pid: str, fn) -> dict:
    ensure_default()
    idx = _read_index()
    for p in idx["profiles"]:
        if p["id"] == pid:
            fn(p, idx)
            _write_index(idx)
            return dict(p)
    raise KeyError(pid)


def set_archived(pid: str, value: bool) -> dict:
    """Архив скрывает участника из списка; его записи, модели и отчёты остаются на месте."""
    def f(p, idx):
        if value and idx["active_id"] == pid:
            raise RuntimeError("нельзя архивировать выбранного участника: сначала переключитесь на другого")
        p["archived"] = bool(value)
    return _update(pid, f)


def summary(pid: str) -> dict:
    """Объём данных участника: число записей и моделей, размер папки, дата последней записи."""
    get_profile(pid)
    root = _profile_dir(pid)
    metas = list((root / "sessions").glob("*/meta.json"))

    def st(p: Path):
        try:  # временный файл мог исчезнуть, пока считается размер
            return p.stat()
        except FileNotFoundError:
            return None
    files = [s for s in (st(p) for p in root.rglob("*") if p.is_file()) if s]
    return {"id": pid, "sessions": len(metas), "models": sum(1 for _ in (root / "models").glob("*/result.json")),
            "bytes": sum(s.st_size for s in files), "last": max((s.st_mtime for s in map(st, metas) if s), default=None)}


CONSENT_VERSION = 1
CONSENT_TEXT = [
    "Студия записывает электрические сигналы тела участника: мозга, мышц, глаз или сердца.",
    "Записи, отчёты и имя профиля хранятся только на этом компьютере. В интернет они не отправляются.",
    "Показатели могут сравниваться с показателями других участников внутри этой программы.",
    "Это исследовательский прибор, а не медицинский: диагнозов он не ставит.",
    "Участник может остановить запись в любой момент, отозвать согласие и попросить удалить свои данные.",
]


def set_consent(pid: str, given: bool) -> dict:
    """Согласие на регистрацию и хранение. Отзыв запрещает новые записи человека; прежние данные удаляются только отдельным действием."""
    def f(p, idx):
        old = p.get("consent") or {}
        log = [*old.get("log", []), {"given": bool(given), "at": time.time(), "version": CONSENT_VERSION}]
        p["consent"] = {"given": bool(given), "at": log[-1]["at"], "version": CONSENT_VERSION, "log": log[-20:]}
    return _update(pid, f)


def consent_ok(pid: str | None = None) -> bool:
    c = get_profile(pid or config.ACTIVE_PROFILE_ID).get("consent") or {}
    return bool(c.get("given")) and c.get("version") == CONSENT_VERSION


@_locked
def set_active(pid: str) -> dict:
    """Записать активный профиль в индекс и переключить пути. Не трогает Hub."""
    ensure_default()
    idx = _read_index()
    if not any(p["id"] == pid for p in idx["profiles"]):
        raise KeyError(pid)
    if next(p for p in idx["profiles"] if p["id"] == pid).get("archived"):
        raise RuntimeError("участник в архиве: сначала верните его")
    idx["active_id"] = pid
    _write_index(idx)
    apply_paths(pid)
    return get_profile(pid)


def profile_owns_session(session_id: str) -> bool:
    """Сессия принадлежит текущему профилю (есть meta в его каталоге)."""
    ensure_default()
    if not session_id.replace("-", "").replace("_", "").isalnum():
        return False
    return (config.SESSIONS_DIR / session_id / "meta.json").exists()


def profile_owns_model(model_id: str) -> bool:
    """Модель принадлежит текущему профилю."""
    ensure_default()
    if not model_id or not str(model_id).replace("-", "").replace("_", "").isalnum():
        return False
    return (config.MODELS_DIR / model_id / "result.json").exists()


def require_session(session_id: str) -> None:
    if not profile_owns_session(session_id):
        raise FileNotFoundError(session_id)


def require_model(model_id: str) -> None:
    if not profile_owns_model(model_id):
        raise FileNotFoundError(model_id)
