"""Студия, поставленная установщиком: запуск, остановка, прежняя версия, обновление. Только стандартная библиотека.

Раскладка (папка программы, по умолчанию %LOCALAPPDATA%\\Programs\\EEG Studio):

    studio.pyw                   этот файл; на него указывают ярлыки
    current.json                 {"current": версия, "previous": версия или null}
    versions/<версия>/           version.json, python/ (встраиваемый Python), lib/ (библиотеки), app/ (программа)

Данные лежат отдельно, в %LOCALAPPDATA%\\EEG-Studio\\data: обновление, возврат и удаление программы их не трогают.
Установка из репозитория (scripts/setup.ps1) этим файлом не пользуется, её версии меняет scripts/version_tool.py.

    pythonw studio.pyw                    открыть студию
    pythonw studio.pyw --stop             закрыть (во время записи откажется)
    pythonw studio.pyw --previous         спросить и вернуться к другой установленной версии
    pythonw studio.pyw --to <версия>      то же без вопроса (кнопка в студии)
    pythonw studio.pyw --before-update    для установщика: закрыть студию и скопировать данные (код 3 — копия не получилась)
    pythonw studio.pyw --activate <вер.>  для установщика: проверить новую версию и сделать её текущей"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
DATA = Path(os.environ.get("EEG_STUDIO_DATA") or Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "EEG-Studio" / "data")
QUIET = bool(os.environ.get("EEG_STUDIO_NO_WINDOW"))
RC_NO_COPY = 3


class PackagedError(RuntimeError):
    pass


def tr(ru: str, en: str) -> str:
    """Окна Windows вне студии: по-русски на русской Windows, иначе по-английски."""
    try:
        import ctypes
        return ru if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x19 else en
    except (AttributeError, OSError):
        return en


def box(text: str, ask: bool = False) -> bool:
    if QUIET or sys.platform != "win32":
        print(text, file=sys.stderr or open(os.devnull, "w"))
        return True
    import ctypes
    return ctypes.windll.user32.MessageBoxW(None, text, "EEG Studio", (0x4 | 0x20) if ask else 0x40) in (1, 6)


def is_packaged(root: Path) -> bool:
    return (root.parent / "version.json").is_file() and root.parent.parent.name == "versions"


def home(root: Path) -> Path:
    """Папка программы по папке versions/<версия>/app."""
    return root.resolve().parents[2]


def passport(app: Path, ver: str) -> dict:
    try:
        return json.loads((app / "versions" / ver / "version.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def read_state(app: Path) -> dict:
    try:
        st = json.loads((app / "current.json").read_text("utf-8"))
        return {"current": st.get("current"), "previous": st.get("previous")}
    except (OSError, ValueError, AttributeError):
        return {"current": None, "previous": None}


def write_state(app: Path, st: dict) -> None:
    """Целиком или никак и сразу на диск."""
    tmp = app / "current.tmp"
    with open(tmp, "w", encoding="utf-8") as o:
        json.dump(st, o)
        o.flush()
        os.fsync(o.fileno())
    tmp.replace(app / "current.json")


def installed(app: Path) -> list[str]:
    """Целые версии на диске, новые первыми."""
    vs = [d.name for d in (app / "versions").glob("*") if passport(app, d.name)]
    return sorted(vs, key=lambda v: passport(app, v).get("built", ""), reverse=True)


def current(app: Path) -> str:
    """Текущая версия. Если запись о ней потеряна или версия повреждена — самая новая из целых."""
    st, vs = read_state(app), installed(app)
    if st["current"] in vs:
        return st["current"]
    if not vs:
        raise PackagedError(tr("файлы программы не найдены: установите студию заново, записи сохранены", "program files are missing: install EEG Studio again, your recordings are safe"))
    return vs[0]


def data_schema() -> int:
    try:
        return int(json.loads((DATA / "schema.json").read_text("utf-8"))["schema"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def info(root: Path) -> dict:
    """То же, что version_tool.info, для раздела «Обслуживание»."""
    app = home(root)
    here = root.resolve().parent.name
    me = passport(app, here)
    vs = installed(app)
    rows = [{"ref": v, "date": p.get("built", "")[:10], "commit": p.get("commit", "")[:10] or v, "title": v,
             "problem": "эта версия не умеет читать нынешние данные" if data_schema() > int(p.get("schema", 0)) else None}
            for v in vs if v != here for p in [passport(app, v)]]
    newest = next((r for r in rows if vs and r["ref"] == vs[0]), None)
    out = {"available": any(r["problem"] is None for r in rows), "reason": None, "latest": newest, "targets": [r for r in rows if r is not newest],
           "current": {"commit": me.get("commit", "")[:10], "branch": None, "date": me.get("built", "")[:10], "title": here},
           "update_note": "Чтобы обновить студию, запустите установщик новой версии: записи сохранятся, прежняя версия останется для возврата."}
    if not out["available"]:
        out["reason"] = rows[0]["problem"] if rows else "прежней версии нет: она появится после первого обновления"
    return out


# ---------------------------------------------------------------- процессы
def _env() -> dict:
    return {**os.environ, "EEG_STUDIO_DATA": str(DATA), "EEG_STUDIO_WEIGHTS": os.environ.get("EEG_STUDIO_WEIGHTS") or str(DATA), "PYTHONUTF8": "1"}


def run(app: Path, ver: str, *args: str, timeout: float | None = None) -> subprocess.CompletedProcess:
    d = app / "versions" / ver
    return subprocess.run([str(d / "python" / "pythonw.exe"), *args], cwd=d / "app", env=_env(), stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", creationflags=NOWIN, timeout=timeout)


def launch(app: Path, ver: str, *args: str) -> int:
    """launch.py этой версии. Вывод не перехватывается: сторож и сервер живут дольше лаунчера и держали бы канал открытым."""
    d = app / "versions" / ver
    return subprocess.run([str(d / "python" / "pythonw.exe"), "launch.py", *args], cwd=d / "app", env=_env(), creationflags=NOWIN,
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode


def running() -> bool:
    """Работает ли студия именно с нашей папкой данных: проверяется её замок (eeg_studio/maintenance.py, DataLock)."""
    f = DATA / "server.pid"
    if os.name != "nt" or not f.exists():
        return False
    import msvcrt
    try:
        with open(f, "r+b") as h:
            h.seek(1 << 30)
            msvcrt.locking(h.fileno(), msvcrt.LK_NBLCK, 1)
            h.seek(1 << 30)
            msvcrt.locking(h.fileno(), msvcrt.LK_UNLCK, 1)
        return False
    except OSError:
        return True


def _port_busy() -> bool:
    import socket
    try:
        with socket.create_connection(("127.0.0.1", int(os.environ.get("EEG_STUDIO_PORT", "8765"))), timeout=0.4):
            return True
    except OSError:
        return False


def start(app: Path, ver: str | None = None) -> int:
    if not running() and _port_busy():  # иначе открылось бы окно чужой студии с чужими записями
        box(tr("Уже работает другая студия (например, установленная из репозитория) или порт занят другой программой. Закройте её и запустите студию снова.",
               "Another EEG Studio (for example, one installed from the repository) is running, or another program uses the port. Close it and start EEG Studio again."))
        return 1
    return launch(app, ver or current(app))


def stop(app: Path) -> int:
    """Чужую студию на том же порту не трогаем: останавливается только работающая с нашими данными."""
    return launch(app, current(app), "--stop") if running() else 0


def copy_data(app: Path, ver: str) -> str | None:
    """Копии всех участников. None — готово или копировать нечего, иначе причина."""
    if not (DATA / "profiles.json").exists():
        return None
    try:
        r = run(app, ver, "-m", "eeg_studio.maintenance", "backup", timeout=3600)
    except (OSError, subprocess.SubprocessError):
        return tr("копирование не завершилось", "the backup did not finish")
    return (r.stderr.strip().splitlines() or [tr("неизвестная ошибка", "unknown error")])[-1][:300] if r.returncode else None


# ---------------------------------------------------------------- смена версии
def switch(app: Path, ver: str, no_copy=lambda why: False) -> None:
    """Сделать другую установленную версию текущей. Не запустилась — вернуть прежнюю."""
    back = current(app)
    if ver == back or ver not in installed(app):
        raise PackagedError(tr("такой версии нет", "there is no such version"))
    if data_schema() > int(passport(app, ver).get("schema", 0)):
        raise PackagedError(tr("записи сделаны более новой версией студии", "your recordings were made by a newer version"))
    if stop(app):
        raise PackagedError(tr("студия занята", "EEG Studio is busy"))
    if (why := copy_data(app, back)) and not no_copy(why):
        start(app, back)
        raise PackagedError(tr("копия данных не создана: ", "the backup was not created: ") + why)
    write_state(app, {"current": ver, "previous": back})
    if launch(app, ver):
        write_state(app, {"current": back, "previous": ver})
        launch(app, ver, "--stop")
        launch(app, back)
        raise PackagedError(tr("выбранная версия не запустилась, прежняя возвращена", "the selected version did not start, so the previous one was restored"))


def activate(app: Path, ver: str) -> None:
    """После копирования файлов установщиком: новая версия становится текущей, только если загружается. Хранятся она и предыдущая."""
    r = run(app, ver, "-c", "import eeg_studio.app, eeg_studio.report_image, bleak", timeout=600)
    if r.returncode:
        raise PackagedError(tr("новая версия не загружается, осталась прежняя", "the new version does not load, the previous one stays") + ": " + (r.stderr.strip().splitlines() or [""])[-1][:300])
    st = read_state(app)
    prev = st["current"] if st["current"] != ver else st["previous"]
    prev = prev if prev in installed(app) else None
    write_state(app, {"current": ver, "previous": prev})
    for d in (app / "versions").glob("*"):
        if d.name not in (ver, prev):
            shutil.rmtree(d, ignore_errors=True)


def ask_without_copy(why: str) -> bool:
    if QUIET or sys.platform != "win32":
        return False
    import ctypes
    text = tr(f"Копия данных не создана: {why}.\n\nПродолжить без копии? Записи не меняются.", f"The backup was not created: {why}.\n\nContinue without it? Recordings are not changed.")
    return ctypes.windll.user32.MessageBoxW(None, text, "EEG Studio", 0x4 | 0x30 | 0x100 | 0x40000) == 6


def main(argv: list[str], app: Path) -> int:
    cmd, arg = (argv + [None, None])[:2]
    try:
        if cmd is None:
            return start(app)
        if cmd == "--stop":
            return stop(app)
        if cmd == "--before-update":
            if not installed(app):
                return 0
            if stop(app):
                return 1
            return RC_NO_COPY if copy_data(app, current(app)) else 0
        if cmd == "--activate" and arg:
            activate(app, arg)
            return 0
        if cmd in ("--previous", "--to"):
            here = current(app)
            if cmd == "--previous":
                arg = next((v for v in (read_state(app)["previous"], *installed(app)) if v and v != here and passport(app, v)), None)
                if not arg:
                    raise PackagedError(tr("прежней версии нет: она появится после первого обновления", "there is no previous version yet: it appears after the first update"))
                if not box(tr(f"Перейти с версии {here} на версию {arg}?\n\nЗаписи и отчёты останутся на месте, перед сменой будет сделана их копия.",
                              f"Switch from version {here} to version {arg}?\n\nRecordings and reports stay in place, and a backup is made first."), ask=True):
                    return 0
            switch(app, arg, ask_without_copy if cmd == "--previous" else lambda why: False)
            box(tr(f"Готово: работает версия {arg}.", f"Done: version {arg} is running."))
            return 0
        box(f"unknown option: {cmd}")
        return 2
    except (PackagedError, OSError, subprocess.SubprocessError) as e:
        box(tr("Не получилось: ", "Did not work: ") + str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], Path(__file__).resolve().parent))
