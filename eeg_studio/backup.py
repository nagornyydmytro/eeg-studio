"""Локальные резервные копии участников и восстановление. Только файлы на этом компьютере (zip), без облака.

Манифест содержит sha256 каждого файла. Копия пишется во временный файл, перечитывается, сверяется и только потом получает
своё имя: оборванная копия в списке не появляется. Восстановление проверяет суммы и НЕ перезаписывает существующие данные
(создаётся новый участник). Автоматические копии (имя auto-…) ротируются, сделанные вручную не удаляются никогда."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
import uuid
import zipfile
import zlib
from pathlib import Path, PureWindowsPath

from . import config

SKIP_DIRS = {"__pycache__", ".cache", ".trash"}
# ключам и журналам в профиле не место; если они туда попали, в копию они не идут
SECRET_RE = re.compile(r"(\.(dpapi|key|pem|pfx|env|token|log|lock|tmp)$)|(^\.env)|(^\.session_token$)", re.I)
MIN_FREE = 10 * 1024 ** 3  # на диске всегда остаётся не меньше 10 ГБ
_LOCK = threading.Lock()  # одновременно выполняется одна операция с копиями


class BackupError(ValueError):
    pass


class BackupStopped(BackupError):
    """Копирование уступило место записи."""


def busy() -> bool:
    return _LOCK.locked()


class _Busy:
    def __enter__(self):
        if not _LOCK.acquire(blocking=False):
            raise BackupError("резервное копирование уже идёт: дождитесь его окончания")

    def __exit__(self, *a) -> None:
        _LOCK.release()


def backups_dir() -> Path:
    d = config.DATA_DIR / "backups"
    d.mkdir(parents=True, exist_ok=True)
    return d


def free_bytes() -> int:
    return shutil.disk_usage(backups_dir()).free


def check_space(need: int) -> None:
    free = free_bytes()
    if free - need < MIN_FREE:
        raise BackupError(f"мало места на диске {backups_dir().resolve().drive or ''} свободно {free / 1024 ** 3:.1f} ГБ, "
                          f"нужно оставить не меньше {MIN_FREE // 1024 ** 3} ГБ. Освободите место: копия не создана")


def _files(root: Path) -> list[Path]:
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and not p.is_symlink() and not (set(rel.parts) & SKIP_DIRS) and not SECRET_RE.search(p.name):
            out.append(p)
    return out


def state_of(root: Path) -> str:
    """Отпечаток состава папки (имена, размеры, время изменения): без изменений новая автоматическая копия не нужна."""
    h = hashlib.sha256()
    for p in _files(root):
        try:
            s = p.stat()
        except OSError:
            continue
        h.update(f"{p.relative_to(root).as_posix()}|{s.st_size}|{s.st_mtime_ns}\n".encode())
    return h.hexdigest()


def archive(root: Path, files: list[Path], out: Path, info: dict, stop=lambda: False) -> int:
    """Сложить файлы в проверенный архив. stop() прерывает работу между порциями. Возвращает число файлов."""
    check_space(sum(p.stat().st_size for p in files if p.exists()))
    tmp, man = out.with_suffix(".part"), {}
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                rel = p.relative_to(root).as_posix()
                h, n = hashlib.sha256(), 0
                try:
                    src = open(p, "rb")
                except FileNotFoundError:
                    continue  # файл удалили, пока шло копирование
                with src, z.open(zipfile.ZipInfo.from_file(p, "data/" + rel), "w", force_zip64=True) as dst:
                    for b in iter(lambda: src.read(1 << 20), b""):  # сумма считается по тем же байтам, что попали в архив
                        if stop():
                            raise BackupStopped("копирование остановлено: началась запись")
                        h.update(b)
                        dst.write(b)
                        n += len(b)
                man[rel] = {"sha256": h.hexdigest(), "size": n}
            z.writestr("manifest.json", json.dumps({"format": 1, "created": time.time(), **info, "files": man}, ensure_ascii=False))
        if not _verify(tmp, stop)["ok"]:
            raise BackupError("копия не прошла проверку и не сохранена: повторите, затем проверьте диск")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return len(man)


def create(label: str = "", pid: str | None = None, auto: bool = False, stop=lambda: False) -> dict:
    from . import profiles
    profiles.ensure_default()
    pid = pid or config.ACTIVE_PROFILE_ID
    entry = profiles.get_profile(pid)
    root = config.PROFILES_DIR / pid
    with _Busy():
        state = state_of(root)
        name = ("auto-" if auto else "") + time.strftime("%Y%m%d-%H%M%S") + "-" + pid
        out = backups_dir() / f"{name}.zip"
        if out.exists():  # вторая копия в ту же секунду
            out = backups_dir() / f"{name}-{uuid.uuid4().hex[:4]}.zip"
        n = archive(root, _files(root), out, {"profile_id": pid, "profile_name": entry["name"], "label": label[:60], "state": state}, stop)
    return {"name": out.name, "bytes": out.stat().st_size, "files": n, "profile_id": pid, "state": state}


_PART_RE = re.compile(r"((auto-)?\d{8}-\d{6}-.+|before-schema-\d+-\d{8}-\d{6})\.part")


def clean_parts() -> None:
    """Недописанные копии после отключения питания. Вызывает только хозяин папки данных до начала работы: идущей копии быть не может."""
    for p in backups_dir().glob("*.part"):
        if _PART_RE.fullmatch(p.name):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass  # занят другой программой: уйдёт в следующий запуск


def list_backups() -> list[dict]:
    out = []
    for p in backups_dir().glob("*.zip"):
        s = p.stat()
        out.append({"name": p.name, "bytes": s.st_size, "created": s.st_mtime, "auto": p.name.startswith("auto-")})
    return sorted(out, key=lambda x: (x["created"], x["name"]), reverse=True)


def auto_copies(pid: str) -> list[Path]:
    """Автоматические копии участника, новые первыми."""
    rx = re.compile(rf"auto-\d{{8}}-\d{{6}}-{re.escape(pid)}(-[0-9a-f]{{4}})?\.zip")
    return sorted((p for p in backups_dir().glob("auto-*.zip") if rx.fullmatch(p.name)), key=lambda p: p.name, reverse=True)


def drop_auto(pid: str, keep: int = 0) -> int:
    old = auto_copies(pid)[keep:]
    for p in old:
        p.unlink(missing_ok=True)
    return len(old)


def _path(name: str) -> Path:
    if not name.endswith(".zip") or "/" in name or "\\" in name or ".." in name:
        raise BackupError("неверное имя копии")
    p = backups_dir() / name
    if not p.exists():
        raise BackupError("копия не найдена")
    return p


def _safe_rel(rel: str) -> Path:
    """Путь внутри профиля. Windows: «/x» не считается абсолютным, но уводит в корень диска, а «C:x» - на другой диск."""
    w = PureWindowsPath(rel)
    if not rel or w.drive or w.root or ":" in rel or ".." in w.parts:
        raise BackupError("небезопасный путь в копии")
    return Path(*w.parts)


def _verify(p: Path, stop=lambda: False) -> dict:
    bad = []
    try:
        with zipfile.ZipFile(p) as z:
            man = json.loads(z.read("manifest.json"))
            entries = [i.filename for i in z.infolist() if not i.is_dir() and i.filename != "manifest.json"]
            if len(set(entries)) != len(entries) or set(entries) != {"data/" + rel for rel in man["files"]}:
                raise BackupError("состав копии не совпадает с манифестом")
            for rel in man["files"]:
                _safe_rel(rel)
            for rel, info in man["files"].items():
                h = hashlib.sha256()
                try:
                    with z.open("data/" + rel) as f:
                        for b in iter(lambda: f.read(1 << 20), b""):
                            if stop():
                                raise BackupStopped("копирование остановлено: началась запись")
                            h.update(b)
                except (zipfile.BadZipFile, zlib.error, EOFError):
                    bad.append(rel)
                    continue
                if h.hexdigest() != info["sha256"]:
                    bad.append(rel)
    except (zipfile.BadZipFile, KeyError, TypeError, AttributeError, json.JSONDecodeError):
        raise BackupError("файл копии повреждён или это не копия EEG Studio") from None
    return {"ok": not bad, "files": len(man["files"]), "corrupt": bad, "profile_id": man.get("profile_id"), "profile_name": man.get("profile_name"),
            "bytes": sum(int(i.get("size", 0)) for i in man["files"].values())}


def verify(name: str) -> dict:
    return _verify(_path(name))


def restore(name: str) -> dict:
    """Восстановление в НОВОГО участника (существующие данные не затираются). Согласие в копию не входит: его дают заново."""
    from . import profiles
    from .ml import trust
    with _Busy():
        trust.ensure()  # до распаковки: модели из копии не должны попасть в список доверенных
        v = verify(name)
        if not v["ok"]:
            raise BackupError("копия повреждена: " + ", ".join(v["corrupt"][:5]))
        p = _path(name)
        check_space(v["bytes"])
        title = "Восстановлено " + time.strftime("%Y-%m-%d %H:%M:%S") + (f" · {v['profile_name']}" if v["profile_name"] else "")
        try:
            entry = profiles.create_profile(title[:64])
        except ValueError:  # второе восстановление в ту же секунду
            entry = profiles.create_profile(title[:58] + " " + uuid.uuid4().hex[:4])
        new_id = entry["id"]
        dest = config.PROFILES_DIR / new_id
        try:
            with zipfile.ZipFile(p) as z:
                for info in z.infolist():
                    if info.filename.startswith("data/") and not info.is_dir():
                        t = dest / _safe_rel(info.filename[5:])
                        if not t.resolve().is_relative_to(dest.resolve()):
                            raise BackupError("небезопасный путь в копии")
                        t.parent.mkdir(parents=True, exist_ok=True)
                        with z.open(info) as s, open(t, "wb") as d:
                            shutil.copyfileobj(s, d, 1 << 20)
            _adopt(dest, v["profile_id"], new_id)
        except BaseException:  # половина восстановленного участника хуже, чем отказ
            profiles.delete_profile(new_id)
            raise
    return {"profile_dir": str(dest), "profile_id": new_id, "profile_name": entry["name"], "files": v["files"]}


def _adopt(dest: Path, old: str | None, new: str) -> None:
    """Паспорта записей указывают на участника: у восстановленных он новый, иначе студия считает их чужими."""
    from .recfmt import atomic_write_json
    for f in [*dest.glob("sessions/*/meta.json"), *dest.glob("sessions/*/manifest.json"), *dest.glob("models/*/result.json"), *dest.glob("imagery_checks/*.json"), dest / "settings.json"]:
        try:
            d = json.loads(f.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and old and d.get("profile_id") == old:
            atomic_write_json(f, {**d, "profile_id": new, "restored_from_profile": old})
