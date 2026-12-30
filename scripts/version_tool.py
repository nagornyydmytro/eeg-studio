"""Возврат к предыдущей рабочей версии студии и обратно. Без сети и без терминала.

Версии — метки git, которые ставятся перед каждым обновлением (before-…, release-…). Порядок: проверить, что запись не идёт и файлы программы
не изменены; остановить студию; сделать копию данных; переключить файлы программы; запустить и проверить. Не запустилась —
вернуть прежнюю версию. Записи и отчёты не меняются: переключаются только файлы программы. Куда возвращаться, записывается до переключения:
после отключения питания посередине работает и кнопка в студии, и data/EEG-Studio-Return.bat. Копия не удалась — решает владелец, по умолчанию отказ.

    pythonw scripts/version_tool.py --previous      спросить и вернуться к предыдущей версии (EEG-Rollback.bat)
    pythonw scripts/version_tool.py --to <метка>    то же без вопроса (кнопка в студии)
    pythonw scripts/version_tool.py --return        снова поставить последнюю версию (data/EEG-Studio-Return.bat)

Модуль самостоятельный (только стандартная библиотека): копия кладётся в data/, потому что в старой версии его может не быть."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PORT = int(os.environ.get("EEG_STUDIO_PORT", "8765"))
URL = f"http://127.0.0.1:{PORT}"
START_WAIT_S = float(os.environ.get("EEG_STUDIO_START_WAIT_S", "300"))  # столько ждём запуска: лишний отказ на занятом компьютере хуже ожидания
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
REQS = ["requirements.txt", "requirements-lock.txt"]
DATA_SCHEMA_WITHOUT_FILE = 2  # версии без maintenance.py работают с раскладкой данных 2


class VersionError(RuntimeError):
    pass


class _Only:
    """Смену версии этой папки программы одновременно выполняет только один процесс. Windows снимает мьютекс при любой смерти процесса."""

    def __init__(self, root: Path) -> None:
        self.name = "Local\\EEGStudioVersion-" + hashlib.sha256(os.path.normcase(root.resolve()).encode()).hexdigest()[:16]
        self.k = self.h = None
        if sys.platform == "win32":
            import ctypes
            k = self.k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.CreateMutexW.restype, k.CreateMutexW.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
            k.CloseHandle.argtypes = [ctypes.c_void_p]

    def __enter__(self) -> "_Only":
        if self.k:
            import ctypes
            for i in range(10):
                self.h = self.k.CreateMutexW(None, 0, self.name)  # занятость — само существование мьютекса
                if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
                    return self
                self.__exit__()
                time.sleep(0.05 if i < 9 else 0)  # страница, которая лишь спрашивает (switching), держит его мгновение
            raise VersionError("смена версии уже идёт: дождитесь её окончания")
        return self

    def __exit__(self, *a) -> None:
        if self.h:
            self.k.CloseHandle(self.h)
            self.h = None


def switching(root: Path) -> bool:
    """Только вопрос: мьютекс не создаётся, поэтому начинающейся смене он не мешает."""
    o = _Only(root)
    if not o.k:
        return False
    import ctypes
    o.k.OpenMutexW.restype, o.k.OpenMutexW.argtypes = ctypes.c_void_p, [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    o.h = o.k.OpenMutexW(0x100000, 0, o.name)
    busy = bool(o.h)
    o.__exit__()
    return busy


def _git(root: Path, *a: str, stdin: bytes = b"", env: dict | None = None) -> subprocess.CompletedProcess:
    """Вывод байтами: содержимое файлов нельзя ни перекодировать, ни обрезать."""
    exe = shutil.which("git")
    if not exe:
        raise VersionError("программа git не найдена: смена версии недоступна")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", **(env or {})}
    return subprocess.run([exe, "-C", str(root), *a], input=stdin, capture_output=True, creationflags=NOWIN, env=env, timeout=120)


def git(root: Path, *a: str, check: bool = True, stdin: str = "") -> str:
    r = _git(root, *a, stdin=stdin.encode())
    if check and r.returncode:
        raise VersionError(f"git {a[0]}: {r.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return r.stdout.decode("utf-8", "replace").strip() if r.returncode == 0 else ""


def _checkout(root: Path, *a: str) -> None:
    git(root, "-c", "core.fsync=all", "checkout", "-q", *a)  # индекс и метки сразу на диск: иначе после отключения питания в них нули


def data_dir(root: Path) -> Path:
    return Path(os.environ.get("EEG_STUDIO_DATA", root / "data"))


def _state_file(root: Path) -> Path:
    return data_dir(root) / "version_state.json"


def read_state(root: Path) -> dict:
    try:
        return json.loads(_state_file(root).read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def _write_state(root: Path, st: dict) -> None:
    """Целиком или никак и сразу на диск: по этой записи возвращаются после отключения питания."""
    f = _state_file(root)
    if not st:
        f.unlink(missing_ok=True)
        return
    tmp = f.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as o:
        json.dump(st, o, ensure_ascii=False, indent=1)
        o.flush()
        os.fsync(o.fileno())
    tmp.replace(f)


def _index_broken(root: Path) -> bool:
    """После отключения питания .git/index бывает из нулей, и тогда отказывает любая команда git."""
    if not (root / ".git").is_dir():
        return False
    try:
        b = (root / ".git" / "index").read_bytes()
    except FileNotFoundError:
        return True
    whole = b[:4] == b"DIRC" and b[-20:] in (hashlib.sha1(b[:-20]).digest(), bytes(20))  # нули в конце — index.skipHash
    return not whole or _git(root, "ls-files").returncode != 0


def _saved_dir(root: Path) -> Path:
    return data_dir(root) / f"version_recovered-{time.time_ns() // 1_000_000}"


def _copy_as_is(root: Path, names: list[str], to: Path) -> None:
    for n in names:
        if (root / n).is_dir():
            shutil.copytree(root / n, to / n, dirs_exist_ok=True)
        elif (root / n).exists():
            (to / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / n, to / n)


def _patch_exact(root: Path, patch: Path) -> bool:
    """Патч ложится на чистую версию и даёт в точности нынешние файлы. Проверка идёт на отдельном индексе, файлы программы не меняются."""
    idx = patch.with_suffix(".index")
    try:
        return not any(_git(root, *a, env={"GIT_INDEX_FILE": str(idx)}).returncode for a in (
            ["read-tree", "HEAD"], ["apply", "--cached", "--check", "--whitespace=nowarn", str(patch)], ["apply", "--cached", "--whitespace=nowarn", str(patch)],
            ["diff", "--quiet", "--no-ext-diff"]))
    finally:
        idx.unlink(missing_ok=True)


def _save_changes(root: Path) -> None:
    """Отличия файлов программы от записанной версии — в data: патчем, а если он их точно не воспроизводит, самими файлами. Не сохранилось — исключение."""
    to = _saved_dir(root)
    patch = to.with_name(to.name + ".patch")
    d = _git(root, "diff", "--binary", "--no-color", "--no-ext-diff", "--no-textconv", "--src-prefix=a/", "--dst-prefix=b/", "HEAD")
    try:
        if not d.returncode:
            with open(patch, "wb") as o:
                o.write(d.stdout)
                o.flush()
                os.fsync(o.fileno())
            if _patch_exact(root, patch):
                return
        patch.unlink(missing_ok=True)
        _copy_as_is(root, [n for n in git(root, "diff", "--name-only", "--no-renames", "-z", "HEAD").split("\0") if n], to)
    except OSError:
        patch.unlink(missing_ok=True)
        shutil.rmtree(to, ignore_errors=True)
        raise


def recover(root: Path) -> bool:
    """Питание пропало посреди переключения файлов: часть из них уже от другой версии. Смена начинается только с неизменённых файлов,
    поэтому отличия оставила она сама, и файлы возвращаются к версии, которая записана в git. Отличия на всякий случай сохраняются в data. True — пришлось восстанавливать.
    Испорченный индекс git создаётся заново в любом случае: файлы программы это не меняет."""
    st = read_state(root)
    broken = _index_broken(root)
    if not st.pop("switching", False) and not broken:
        return False
    with _Only(root):
        lock = root / ".git" / "index.lock"
        if broken:
            lock.unlink(missing_ok=True)
            git(root, "-c", "core.fsync=all", "read-tree", "HEAD")
        if not read_state(root).get("switching"):
            return False
        st["leftover"] = True  # новые файлы чужой версии могли остаться: следующая смена их заменит
        if not lock.exists() and not git(root, "status", "--porcelain", "--untracked-files=no"):
            _write_state(root, st)  # файлы целы: метка снимается, чтобы позже не принять за обрыв чужую правку
            return False
        stop_studio(root)
        try:
            lock.unlink(missing_ok=True)
            _save_changes(root)
            _checkout(root, "-f")
            _write_state(root, st)
        except (VersionError, OSError, subprocess.SubprocessError) as e:
            why = "на диске нет места: освободите его и повторите" if isinstance(e, OSError) and e.errno == 28 else str(e)
            ok = start_studio(root, not os.environ.get("EEG_STUDIO_NO_WINDOW"))
            raise VersionError(f"Прошлая смена прервалась, восстановить файлы программы не удалось: {why}. {'Студия снова работает' if ok else 'Запустите студию ярлыком'}.") from e
        return True


def _save_untracked(root: Path, ref: str) -> tuple[Path, list[str]]:
    """Файлы владельца, которых нет в git, но которые заменила бы версия ref: их копии и имена. Такие же, как в ref, сохранять незачем."""
    raw = git(root, "diff", "--raw", "--no-abbrev", "--no-renames", "--diff-filter=A", "-z", "HEAD", ref).split("\0")
    names: dict[str, None] = {}
    for head, n in zip(raw[::2], raw[1::2]):
        at = next((q for q in [*reversed(Path(n).parents[:-1]), Path(n)] if (root / q).is_file()), Path(n))  # на месте папки может лежать файл
        if (root / at).is_dir() or (root / at).is_file() and (at != Path(n) or git(root, "hash-object", "--", n) != head.split()[3]):
            names[at.as_posix()] = None
    to = _saved_dir(root)
    _copy_as_is(root, list(names), to)
    return to, list(names)


def _only_added(root: Path, ref: str, blob: dict, base: str) -> bool:
    """Все требования выбранной версии дословно есть в требованиях base (по ней установлены библиотеки): ей хватает установленного."""
    lines = lambda q: {s for ln in git(root, "show", q).splitlines() if (s := ln.strip()) and not s.startswith("#")}  # noqa: E731
    for f in REQS:
        old, new = blob.get(f"{ref}:{f}"), blob.get(f"{base}:{f}")
        if old != new and (not old or not new or not lines(f"{ref}:{f}") <= lines(f"{base}:{f}")):
            return False
    return True


def problems(root: Path, refs: list[str]) -> dict[str, str | None]:
    """Почему на эти версии нельзя перейти (None — можно). Откат библиотеки не трогает: после него они остаются от последней версии (libs). Вызовы git общие для всех версий, кроме сравнения отличающихся требований."""
    if not refs:
        return {}
    files = ["launch.py", *REQS]
    st = read_state(root)
    base = st["libs"] if st.get("libs") and git(root, "branch", "--show-current") == "" else "HEAD"
    ask = [f"{r}:{f}" for r in dict.fromkeys([base, *refs]) for f in files]
    got = git(root, "cat-file", "--batch-check", stdin="\n".join(ask) + "\n").splitlines()
    blob = {q: (None if a.endswith("missing") else a.split()[0]) for q, a in zip(ask, got)}
    schema = {}
    for ln in git(root, "grep", "-E", "^SCHEMA = [0-9]+", *refs, "--", "eeg_studio/maintenance.py", check=False).splitlines():
        r, _, rest = ln.partition(":eeg_studio/maintenance.py:")
        if (m := re.match(r"SCHEMA = (\d+)", rest)):
            schema[r] = int(m.group(1))
    try:
        have = int(json.loads((data_dir(root) / "schema.json").read_text("utf-8"))["schema"])
    except (OSError, ValueError, KeyError, TypeError):
        have = DATA_SCHEMA_WITHOUT_FILE
    out: dict[str, str | None] = {}
    for r in refs:
        if not blob.get(f"{r}:launch.py"):
            out[r] = "в этой версии нет запуска студии"
        elif not _only_added(root, r, blob, base):
            out[r] = "у этой версии другой набор библиотек: переключение одной кнопкой небезопасно"
        elif have > schema.get(r, DATA_SCHEMA_WITHOUT_FILE):
            out[r] = "эта версия не умеет читать нынешние данные"
        else:
            out[r] = None
    return out


def _packaged(root: Path):
    """scripts/packaged.py, если программу поставил установщик (тогда git нет); иначе None."""
    if not (root.parent / "version.json").is_file():
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("eeg_packaged", root / "scripts" / "packaged.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def info(root: Path) -> dict:
    """Что установлено и куда можно перейти. Только локальные сведения."""
    out: dict = {"available": False, "reason": None, "current": None, "targets": [], "latest": None,
                 "update_note": "Студия сама в интернет не ходит: новые версии ставит разработчик, перед этим сохраняя метку для возврата."}
    if (pk := _packaged(root)):
        return pk.info(root)
    try:
        if not (root / ".git").exists():
            raise VersionError("программа установлена без истории версий")
        if _index_broken(root):
            raise VersionError("список файлов программы повреждён (так бывает после отключения питания): откройте EEG-Rollback.bat, он его исправит")
        head, date, title = git(root, "log", "-1", "--format=%H%n%cs%n%s").split("\n", 2)
        out["current"] = {"commit": head[:10], "branch": git(root, "branch", "--show-current") or None, "date": date, "title": title[:120]}
        latest = read_state(root).get("latest")
        if latest and git(root, "rev-parse", latest, check=False) in ("", head):
            latest = None
        fmt = "%09".join(["%(refname:short)", "%(creatordate:short)", "%(objectname)", "%(*objectname)", "%(subject)", "%(*subject)"])
        for ln in git(root, "for-each-ref", "--sort=-creatordate", "--merged=HEAD", f"--format={fmt}", "refs/tags").splitlines():
            name, day, obj, peeled, subj, psubj = (ln.split("\t") + [""] * 6)[:6]
            sha = peeled or obj
            if sha != head and re.fullmatch(r"(before|release)-[\w.-]+", name) and len(out["targets"]) < 8:
                out["targets"].append({"ref": name, "date": day, "commit": sha[:10], "title": (psubj or subj)[:120]})
        why = problems(root, [t["ref"] for t in out["targets"]] + ([latest] if latest else []))
        for t in out["targets"]:
            t["problem"] = why[t["ref"]]
        if latest:
            out["latest"] = {"ref": latest, "problem": why[latest]}
        if git(root, "status", "--porcelain", "--untracked-files=no"):
            raise VersionError("файлы программы изменены: сначала их нужно сохранить или отменить")
        if not latest and not any(t["problem"] is None for t in out["targets"]):
            raise VersionError("нет подходящей предыдущей версии")
        out["available"] = True
    except (VersionError, OSError, ValueError, subprocess.SubprocessError) as e:
        out["reason"] = str(e) if isinstance(e, VersionError) else "сведения о версиях прочитать не удалось"
    return out


# ---------------------------------------------------------------- работающая студия
def _call(path: str, tok: str | None = None, body: dict | None = None, timeout: float = 15):
    h = {"Content-Type": "application/json", **({"X-EEG-Token": tok} if tok else {})}
    rq = urllib.request.Request(URL + path, data=json.dumps(body).encode() if body is not None else None, headers=h)
    with urllib.request.urlopen(rq, timeout=timeout) as r:
        return r.read().decode("utf-8")


def studio() -> str | None:
    """Ключ страницы работающей студии; None — на порту никого."""
    try:
        m = re.search(r'name="?eeg-token"? content="([^"]+)"', _call("/", timeout=10))
    except urllib.error.HTTPError as e:
        raise VersionError("порт студии занят другой программой") from e
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
        if isinstance(e, TimeoutError) or "timed out" in str(e):
            raise VersionError("студия не отвечает: перезагрузите компьютер и повторите") from e
        return None
    if not m:
        raise VersionError("порт студии занят другой программой")
    return m.group(1)


def _listener_pid() -> int | None:
    r = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, errors="replace", creationflags=NOWIN).stdout
    m = re.search(rf"127\.0\.0\.1:{PORT}\s+0\.0\.0\.0:0\s+\S+\s+(\d+)", r)
    return int(m.group(1)) if m else None


def _guarded() -> bool:
    """Работает лаунчер или сторож этого порта (launch.py)."""
    if sys.platform != "win32":
        return False
    import ctypes
    k = ctypes.WinDLL("kernel32")
    k.OpenMutexW.restype, k.OpenMutexW.argtypes = ctypes.c_void_p, [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    hs = [k.OpenMutexW(0x100000, 0, f"Local\\EEGStudio{n}-{PORT}") for n in ("Launcher", "Watch")]
    for h in hs:
        if h:
            k.CloseHandle(h)
    return any(hs)


def stop_studio(root: Path) -> bool:
    """Остановить студию. Запись или расчёт не прерываются: тогда отказ. True — студия работала."""
    mark = data_dir(root) / "stop_asked"
    if mark.parent.is_dir():
        mark.write_text(str(time.time()))  # лаунчер и сторож, начатые раньше, по этой отметке уходят
    try:
        tok = studio()
        if tok is not None:
            _close(tok)
    except BaseException:
        mark.unlink(missing_ok=True)
        raise
    t = time.time()
    while _listener_pid() is not None or _guarded():
        if time.time() - t > START_WAIT_S:
            raise VersionError("студия так и не закрылась")
        time.sleep(0.3)
    return tok is not None


def _close(tok: str) -> None:
    st = json.loads(_call("/api/state", tok))
    if st.get("recording"):
        raise VersionError("идёт запись: сначала завершите её")
    try:
        _call("/api/maintenance/shutdown", tok, {})
    except urllib.error.HTTPError as e:
        if e.code == 409:
            raise VersionError(json.loads(e.read().decode("utf-8")).get("detail", "студия занята")) from e
        if e.code not in (404, 405):
            raise
        pid = _listener_pid()  # прежние версии не умеют закрываться сами: завершается ровно тот процесс, который отвечает на порту студии
        if pid:
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, creationflags=NOWIN)
    except (urllib.error.URLError, ConnectionError):
        pass  # студия закрылась раньше, чем дошёл ответ


def start_studio(root: Path, window: bool) -> bool:
    exe = root / ".venv" / "Scripts" / "pythonw.exe"
    exe = str(exe) if exe.exists() else sys.executable
    env = {**os.environ, **({} if window else {"EEG_STUDIO_NO_WINDOW": "1"})}
    flags = NOWIN | getattr(subprocess, "DETACHED_PROCESS", 0)
    args = [exe, "launch.py"] if window or "NO_WINDOW" in (root / "launch.py").read_text("utf-8") else [exe, "-m", "eeg_studio.app"]
    subprocess.Popen(args, cwd=root, env=env, creationflags=flags, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    t = time.time()
    while time.time() - t < START_WAIT_S:
        try:
            if (tok := studio()) and json.loads(_call("/api/state", tok)).get("version"):
                return True
        except (VersionError, OSError, ValueError):
            pass
        time.sleep(0.5)
    return False


def _return_files(root: Path) -> Path:
    d = data_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    if Path(__file__).resolve() != (d / "version_tool.py").resolve():
        shutil.copyfile(__file__, d / "version_tool.py")
    bat = d / "EEG-Studio-Return.bat"
    bat.write_bytes('@echo off\r\nchcp 65001 >nul\r\ncd /d "%~dp0"\r\nstart "" "{0}\\.venv\\Scripts\\pythonw.exe" version_tool.py --root "{0}" --return\r\n'.format(root).encode("utf-8"))
    return bat


def _copy_data(root: Path) -> str | None:
    """Копии всех участников нынешней версией программы. None — готово, иначе причина."""
    if not (root / "eeg_studio" / "maintenance.py").exists():
        return None
    exe = root / ".venv" / "Scripts" / "python.exe"
    try:
        r = subprocess.run([str(exe) if exe.exists() else sys.executable, "-m", "eeg_studio.maintenance", "backup"], cwd=root, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"}, creationflags=NOWIN, timeout=3600)
    except (OSError, subprocess.SubprocessError):
        return "копирование не завершилось"
    if not r.returncode:
        return None
    last = (r.stderr.strip().splitlines() or [""])[-1][:300]
    return last if re.search("[а-яё]", last, re.I) else "программа копирования не работает"


def switch(root: Path, ref: str, window: bool = True, no_copy=lambda why: False) -> dict:
    """Переключить версию. Любой сбой возвращает прежнюю. no_copy(причина) — продолжить ли, если копия данных не удалась."""
    with _Only(root):
        return _switch(root, ref, window, no_copy)


def _switch(root: Path, ref: str, window: bool, no_copy) -> dict:
    cur = info(root)
    if cur["current"] is None or git(root, "status", "--porcelain", "--untracked-files=no"):
        raise VersionError(cur["reason"] or "файлы программы изменены")
    st = read_state(root)
    back = cur["current"]["branch"] or git(root, "rev-parse", "HEAD")
    latest = st.get("latest") if cur["current"]["branch"] is None and st.get("latest") else back
    if ref != latest and ref not in {t["ref"] for t in cur["targets"]}:
        raise VersionError("такой версии нет в списке")
    if (p := problems(root, [ref])[ref]):
        raise VersionError(p)
    stop_studio(root)
    changed, own = False, (None, [])
    try:
        if (why := _copy_data(root)) and not no_copy(why):  # переключение файлов данные не трогает, но без согласия владельца не продолжаем
            raise VersionError(f"копия данных не создана, версия не менялась: {why}")
        bat = _return_files(root)
        is_branch = bool(git(root, "rev-parse", "--verify", "--quiet", f"refs/heads/{ref}", check=False))
        res = {"latest": latest, "current": ref, "previous": back, "return_file": str(bat),
               "libs": st.get("libs") if cur["current"]["branch"] is None and st.get("libs") else git(root, "rev-parse", "HEAD"), "switching": True}
        if st.get("leftover"):
            own = _save_untracked(root, ref)
        changed = True
        _write_state(root, res)  # до переключения: иначе после отключения питания возвращаться было бы некуда
        _checkout(root, *(["-f"] if st.get("leftover") else []), *([ref] if is_branch else ["--detach", ref]))
        if not start_studio(root, window):
            raise VersionError("выбранная версия не запустилась")
    except BaseException as e:
        if changed:
            try:
                stop_studio(root)
            except VersionError:
                pass
            try:  # даже если на диске нет места, прежняя студия должна запуститься
                _checkout(root, "-f", back)
                _copy_as_is(own[0], [n for n in own[1] if not (root / n).exists()], root)
                _write_state(root, st)
            except (VersionError, OSError, subprocess.SubprocessError):
                pass
        ok = start_studio(root, window)
        raise VersionError(f"{e}. {'Прежняя версия снова работает' if ok else 'Запустите студию ярлыком'}.") from e
    res["at"] = time.time()  # смена закончена
    del res["switching"]
    try:
        _write_state(root, res)
    except OSError:
        pass  # выбранная версия уже работает, а куда возвращаться, записано до переключения
    return {**res, "kept": str(own[0]) if own[1] else None}


_tr = str  # перевод сообщений; загружается до переключения файлов


def _language() -> None:
    global _tr
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from eeg_studio import i18n
        i18n.tr("")
        if i18n.language() != i18n.SOURCE:
            i18n.catalogue(i18n.language())
        _tr = i18n.tr
    except Exception:  # другая версия без перевода: сообщения остаются русскими
        pass


def _box(text: str, ask: bool = False) -> bool:
    text = _tr(text)
    if os.environ.get("EEG_STUDIO_NO_WINDOW") or sys.platform != "win32":
        print(text)
        return True
    import ctypes
    return ctypes.windll.user32.MessageBoxW(None, text, "EEG Studio", (0x4 | 0x20) if ask else 0x40) in (1, 6)


def ask_without_copy(why: str) -> bool:
    """Вопрос владельцу; кнопка по умолчанию — «Нет», спросить некого — тоже нет."""
    if os.environ.get("EEG_STUDIO_NO_WINDOW") or sys.platform != "win32":
        return False
    import ctypes
    text = (f"Копия данных не создана: {why}.\n\nПродолжить без копии?\n\nПри смене версии переключаются только файлы программы, "
            "записи и отчёты не меняются. Но если с ними что-то случится позже, свежей копии не будет.")
    return ctypes.windll.user32.MessageBoxW(None, _tr(text), "EEG Studio", 0x4 | 0x30 | 0x100 | 0x40000) == 6  # да/нет, внимание, по умолчанию «Нет», поверх окон


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--to")
    g.add_argument("--previous", action="store_true")
    g.add_argument("--return", dest="back", action="store_true")
    a = ap.parse_args()
    _language()
    root = a.root.resolve()
    if (pk := _packaged(root)):
        app = pk.home(root)
        os.chdir(app)
        return pk.main(["--to", a.to] if a.to else ["--previous"], app)
    os.chdir(root)
    res: dict = {}
    try:
        if recover(root):
            ok = start_studio(root, not os.environ.get("EEG_STUDIO_NO_WINDOW"))
            _box("Прошлая смена версии прервалась. Файлы программы восстановлены, записи не затронуты. " + ("Студия снова работает." if ok else "Запустите студию ярлыком."))
            return 0
        i = info(root)
        if a.back:
            if not i["latest"]:
                raise VersionError(i["reason"] or "последняя версия уже установлена")
            ref = i["latest"]["ref"]
        elif a.previous:
            t = next((t for t in i["targets"] if t["problem"] is None), None)
            if not i["available"] or t is None:
                raise VersionError(i["reason"] or "нет подходящей предыдущей версии")
            if not _box(f"Вернуть предыдущую версию студии?\n\n{t['ref']} от {t['date']}\n{t['title']}\n\nЗаписи и отчёты останутся на месте, перед сменой будет сделана их копия.", ask=True):
                return 0
            ref = t["ref"]
        else:
            ref = a.to
        # запрос из студии (--to) без копии не продолжается: такой выбор есть только в отдельном окне
        res = switch(root, ref, not os.environ.get("EEG_STUDIO_NO_WINDOW"), *([] if a.to else [ask_without_copy]))
        _box(("Готово: установлена последняя версия." if ref == res["latest"] else f"Готово: установлена версия {ref}.\n\nВернуть последнюю: двойной щелчок по файлу\n{res['return_file']}")
             + (f"\n\nВаши файлы с такими же именами сохранены в папке\n{res['kept']}" if res["kept"] else ""))
        return 0
    except (VersionError, OSError, subprocess.SubprocessError, urllib.error.URLError) as e:
        _box(f"Версия не изменена. {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
