"""Запуск EEG Studio одним действием: поднимает локальный сервер (если ещё не запущен) и открывает окно студии.

Окно — режим приложения Chrome или Edge: без вкладок и адресной строки, с обычным профилем браузера, поэтому тема,
голос и разрешения те же, что во вкладке. Если окно уже открыто, оно выводится вперёд. Без Chrome и Edge открывается вкладка.

Ярлык Windows указывает на .venv\\Scripts\\pythonw.exe launch.py (без окна консоли).
Сервер слушает только 127.0.0.1.

За сервером следит сторож (этот же файл с ключом --watch, без окна): после аварии поднимает его снова, не чаще 5 раз за 10 минут;
открытая страница обновляется сама. Закрытие окна сервер не останавливает: запись и расчёт не должны зависеть от окна.
Обычное завершение — EEG-Stop.bat (--stop) или простой без окон, записи и расчётов (см. eeg_studio/maintenance.py): тогда сторож уходит вместе с сервером.
Если пропал сам сторож, сервер продолжает работать, а следующий щелчок по ярлыку ставит сторожа заново.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("EEG_STUDIO_PORT", "8765"))
URL = f"http://127.0.0.1:{PORT}/"
TITLE = "EEG Studio"  # как <title> в web/index.html
DATA = Path(os.environ.get("EEG_STUDIO_DATA", ROOT / "data"))
NO_WINDOW = bool(os.environ.get("EEG_STUDIO_NO_WINDOW"))  # для проверок: ни окон, ни сообщений
# когда попросили открыть студию. Сторож получает время своего лаунчера; сам лаунчер чужому не верит: смена версии запускает его из-под студии с её окружением
ASKED = float("--watch" in sys.argv and os.environ.get("EEG_STUDIO_ASKED") or time.time())
RESTARTS, RESTART_WINDOW_S = 5, 600.0
START_WAIT_S = float(os.environ.get("EEG_STUDIO_START_WAIT_S", "300"))  # столько ждём запуска: лишний отказ на занятом компьютере хуже ожидания
HANG_S = float(os.environ.get("EEG_STUDIO_HANG_S", "120"))  # столько сервер может не отвечать, прежде чем сторож его заменит
EXIT_REFUSED = 78  # сервер отказался работать с этими данными: перезапуск не поможет (eeg_studio/maintenance.py)


def is_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=0.4):
            return True
    except OSError:
        return False


def page(timeout: float = 5.0, watch: bool = False) -> tuple[str, str]:
    """Кто отвечает на порту: ("ours", ключ страницы) | ("foreign", "") | ("hung", "") | ("down", ""). Опрос сторожа (watch) использованием студии не считается."""
    if not is_up():
        return "down", ""
    try:
        rq = urllib.request.Request(URL, headers={"X-EEG-Watch": "1"} if watch else {})
        with urllib.request.urlopen(rq, timeout=timeout) as r:
            m = re.search(r'name="?eeg-token"? content="([^"]+)"', r.read(200_000).decode("utf-8", "replace"))
        return ("ours", m.group(1)) if m else ("foreign", "")
    except (urllib.error.HTTPError, ValueError):
        return "foreign", ""
    except OSError as e:
        return ("hung" if isinstance(e, TimeoutError) or "timed out" in str(e) else "down"), ""
    except Exception:  # на порту не HTTP
        return "foreign", ""


def say(text: str) -> None:
    """Сообщение без терминала, на языке студии."""
    try:
        from eeg_studio.i18n import tr
        text = tr(text)
    except Exception:  # сообщение важнее перевода: пакета может не быть или он повреждён
        pass
    if NO_WINDOW or sys.platform != "win32":
        print(text, file=sys.stderr or open(os.devnull, "w"))
        return
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, text, TITLE, 0x30 | 0x40000)  # значок «внимание», поверх окон


class SingleInstance:
    """Именованный Windows Mutex: одновременно запуск сервера выполняет только один лаунчер.
    Остальные ждут освобождения, затем видят поднятый порт и просто открывают браузер."""

    NAME = f"Local\\EEGStudioLauncher-{PORT}"

    def __init__(self, name: str = NAME, wait_ms: int = 120_000) -> None:
        self.name, self.wait_ms, self.mine = name, wait_ms, True
        self.h = None
        if sys.platform == "win32":
            import ctypes
            self._k = ctypes.WinDLL("kernel32", use_last_error=True)
            self._k.CreateMutexW.restype = ctypes.c_void_p
            self._k.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
            self._k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            self._k.ReleaseMutex.argtypes = [ctypes.c_void_p]
            self._k.CloseHandle.argtypes = [ctypes.c_void_p]
            self.h = self._k.CreateMutexW(None, 0, self.name)

    def __enter__(self):
        if self.h:
            self.mine = self._k.WaitForSingleObject(self.h, self.wait_ms) in (0, 0x80)  # WAIT_ABANDONED тоже означает, что мьютекс наш
        return self

    def __exit__(self, *a) -> None:
        if self.h:
            if self.mine:
                self._k.ReleaseMutex(self.h)
            self._k.CloseHandle(self.h)


def browsers() -> list[str]:
    """Chrome и Edge из реестра Windows; браузер по умолчанию первым."""
    if sys.platform != "win32":
        return []
    import winreg

    def value(root, key: str, name: str = "") -> str:
        try:
            with winreg.OpenKey(root, key) as k:
                return str(winreg.QueryValueEx(k, name)[0])
        except OSError:
            return ""
    names = ["chrome.exe", "msedge.exe"]
    if value(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\http\UserChoice", "ProgId").startswith("MSEdge"):
        names.reverse()
    found = [value(r, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{n}").strip('"') for n in names for r in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE)]
    return [p for p in dict.fromkeys(found) if p and Path(p).is_file()]


def show_existing(new: bool = False) -> bool:
    """Вывести вперёд уже открытое окно студии. У окна-приложения заголовок точно «EEG Studio», у вкладки к нему добавлено имя браузера."""
    if sys.platform != "win32":
        return False
    import ctypes
    u = ctypes.WinDLL("user32")
    u.FindWindowW.restype = ctypes.c_void_p
    u.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *[ctypes.c_int] * 4, ctypes.c_uint]
    u.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
    for f in (u.IsIconic, u.SetForegroundWindow):
        f.argtypes = [ctypes.c_void_p]
    u.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
    h = u.FindWindowW("Chrome_WidgetWin_1", TITLE)
    if not h:
        return False
    if new:
        u.ShowWindow(h, 3)  # только что открытое окно — на весь экран
    elif u.IsIconic(h):
        u.ShowWindow(h, 9)  # SW_RESTORE
    for after in (-1, -2):  # поверх всех и сразу обратно: окно встаёт наверх, даже если Windows не отдаёт фокус фоновому процессу
        u.SetWindowPos(h, after, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)  # NOSIZE | NOMOVE | NOACTIVATE
    u.SetForegroundWindow(h)
    return True


def open_window() -> str:
    if show_existing():
        return "existing"
    for exe in browsers():
        try:
            subprocess.Popen([exe, f"--app={URL}"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
        except OSError:
            continue
        for _ in range(50):  # пока окно не появилось, второй щелчок по ярлыку ждёт под мьютексом
            if show_existing(new=True):
                break
            time.sleep(0.2)
        return "app"
    webbrowser.open(URL)
    return "tab"


# ---------------------------------------------------------------- сторож
def _exe() -> str:
    w = Path(sys.executable).with_name("pythonw.exe")
    return str(w) if w.is_file() else sys.executable


def _spawn(*args: str, stderr=subprocess.DEVNULL, **env: str) -> subprocess.Popen:
    flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS if sys.platform == "win32" else 0
    return subprocess.Popen([_exe(), *args], cwd=ROOT, creationflags=flags, env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=stderr, close_fds=True)


def _note(**kw) -> None:
    """Состояние сторожа для раздела «Оборудование и настройки»."""
    f = DATA / "watchdog.json"
    try:
        old = json.loads(f.read_text("utf-8"))
    except (OSError, ValueError):
        old = {}
    try:
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({**old, **kw}, ensure_ascii=False), "utf-8")
        tmp.replace(f)
    except OSError:
        pass  # сведения справочные


def _listener() -> int:
    """Номер процесса, который отвечает на порту студии."""
    r = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    m = re.search(rf"127\.0\.0\.1:{PORT}\s+0\.0\.0\.0:0\s+\S+\s+(\d+)", r.stdout)
    return int(m.group(1)) if m else 0


def stop_asked() -> bool:
    """После нашего запуска студию попросили закрыть. Без этого лаунчер, ещё ждущий медленного запуска, поднимал закрытую студию снова."""
    f = DATA / "stop_asked"
    try:
        at = float(f.read_text())
        if at > time.time() + 1:  # часы перевели назад: отметка из будущего недействительна и позже сработать не должна
            f.unlink(missing_ok=True)
            return False
        return at > ASKED
    except (OSError, ValueError):
        return False


def _starting_or_guarded() -> bool:
    """Где-то ещё работает лаунчер или сторож этого порта (их мьютексы существуют)."""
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


def _shutdown(tok: str) -> str | None:
    """Попросить сервер закрыться. None — согласился, иначе причина отказа."""
    rq = urllib.request.Request(URL + "api/maintenance/shutdown", data=b"{}", headers={"X-EEG-Token": tok, "Content-Type": "application/json"})
    try:
        urllib.request.urlopen(rq, timeout=15).close()
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode("utf-8"))["detail"]
        except (ValueError, KeyError):
            return "студия отказалась закрываться"
    except OSError:
        pass  # закрылась раньше, чем дошёл ответ
    return None


class _Running:
    """Уже работающий сервер, запущенный не этим сторожем: процесс по номеру из data/server.pid."""

    def __init__(self) -> None:
        import ctypes
        self._k = ctypes.WinDLL("kernel32")
        self._k.OpenProcess.restype = ctypes.c_void_p
        for f in (self._k.WaitForSingleObject, self._k.GetExitCodeProcess, self._k.TerminateProcess):
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p if f is self._k.GetExitCodeProcess else ctypes.c_uint32]
        try:
            pid = int((DATA / "server.pid").read_text())
        except (OSError, ValueError):
            pid = 0
        if pid and pid != _listener():  # номер от прошлого запуска мог достаться чужой программе
            pid = 0
        self.h = self._k.OpenProcess(0x100000 | 0x1000 | 0x1, 0, pid) if pid else None  # ждать, узнать код, завершить

    def poll(self) -> int | None:
        import ctypes
        if not self.h:  # прежняя версия без номера процесса: следим только за портом, авария неотличима от закрытия
            return None if is_up() else 0
        if self._k.WaitForSingleObject(self.h, 0) == 0x102:
            return None
        code = ctypes.c_uint32()
        self._k.GetExitCodeProcess(self.h, ctypes.byref(code))
        return code.value

    def kill(self) -> None:
        if self.h:
            self._k.TerminateProcess(self.h, 1)


def _follow(p) -> int:
    """Ждать завершения сервера. Не отвечающий дольше HANG_S (замер по нашим часам, сон компьютера не в счёт) завершается."""
    bad, last = 0.0, time.monotonic()
    while (code := p.poll()) is None:
        time.sleep(2)
        if stop_asked():  # попросили закрыть, пока сервер ещё поднимался
            st, tok = page()
            if st == "ours":
                _shutdown(tok)
        now, step = time.monotonic(), min(15.0, HANG_S / 4)
        if now - last < step:
            continue
        last = now
        st = page(timeout=step, watch=True)[0]
        bad = bad + (time.monotonic() - now) + step if st == "hung" else 0.0
        if bad >= HANG_S:
            _note(hung_at=time.time())
            p.kill()
    return code


def watch() -> int:
    with SingleInstance(f"Local\\EEGStudioWatch-{PORT}", 0) as one:
        if not one.mine:
            return 0  # сторож уже есть
        DATA.mkdir(parents=True, exist_ok=True)
        times: list[float] = []
        log = DATA / "server-crash.log"
        _note(pid=os.getpid(), started=time.time(), gave_up=False)
        while not stop_asked():
            if page()[0] in ("ours", "hung"):
                code = _follow(_Running())
            else:
                if log.exists() and log.stat().st_size > 1_000_000:
                    log.replace(log.with_suffix(".log.1"))
                with open(log, "ab") as err:
                    code = _follow(_spawn("-m", "eeg_studio.app", stderr=err, EEG_STUDIO_SUPERVISED="1"))
            if code == 0:
                return 0
            if code == EXIT_REFUSED:
                try:
                    why = (DATA / "start_error.txt").read_text("utf-8")
                except OSError:
                    why = "Студия не может работать с этими данными."
                say(why)
                return 1
            now = time.monotonic()
            times = [x for x in times if now - x < RESTART_WINDOW_S] + [now]
            _note(restarts=len(times), last_restart=time.time(), last_code=code)
            if len(times) > RESTARTS:
                _note(gave_up=True)
                say(f"Студия несколько раз подряд закрылась с ошибкой, автоматический запуск остановлен.\n\nЗаписи сохранены. Подробности: {log}\n"
                    "Можно вернуть предыдущую версию: EEG-Rollback.bat.")
                return 1
            time.sleep(min(20, 2 ** (len(times) - 1)))
        return 0


def stop() -> int:
    """Обычное завершение: сервер сам дописывает файлы. Во время записи или расчёта отказывается."""
    mark = DATA / "stop_asked"
    if DATA.is_dir():
        mark.write_text(str(time.time()))
    st, tok = page()
    if st in ("foreign", "hung"):
        mark.unlink(missing_ok=True)
        say("Студия не отвечает." if st == "hung" else f"Порт {PORT} занят другой программой: студия не запущена.")
        return 1
    if st == "ours" and (why := _shutdown(tok)):
        mark.unlink(missing_ok=True)  # отказ окончательный: после записи студия сама не закроется
        say(f"Студия не закрыта: {why}.")
        return 1
    end = time.monotonic() + START_WAIT_S  # студия могла ещё запускаться: ждём, пока уйдут и лаунчер, и сторож
    while time.monotonic() < end:
        if not is_up() and not _starting_or_guarded():
            return 0
        time.sleep(0.2)
    say("Студия так и не закрылась.")
    return 1


def main() -> int:
    if "--watch" in sys.argv:
        return watch()
    if "--stop" in sys.argv:
        return stop()
    with SingleInstance():  # проверка порта и запуск — под мьютексом, гонки двух лаунчеров нет
        if stop_asked():
            return 0
        st = page()[0]
        if st == "foreign":
            say(f"Порт {PORT} занят другой программой. Закройте её и запустите студию снова.")
            return 1
        w = _spawn(str(ROOT / "launch.py"), "--watch", EEG_STUDIO_ASKED=str(ASKED))  # второй сторож сразу выходит сам
        end = time.monotonic() + START_WAIT_S  # холодный старт Windows бывает >20 с
        while time.monotonic() < end:
            if page()[0] == "ours":
                break
            if w.poll() == 1:  # сторож уже объяснил причину
                return 1
            if stop_asked():
                return 0
            if w.poll() == 0 and not is_up():  # прежний сторож ещё уходил вместе с закрытой студией
                time.sleep(0.5)
                w = _spawn(str(ROOT / "launch.py"), "--watch", EEG_STUDIO_ASKED=str(ASKED))
            time.sleep(0.2)
        else:
            say("Студия так и не ответила. Подождите немного и щёлкните по ярлыку ещё раз.")
            return 1
        if not NO_WINDOW:
            open_window()
    return 0


if __name__ == "__main__":
    sys.exit(main())
