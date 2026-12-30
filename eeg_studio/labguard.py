"""Защита реальной записи от собственных тяжёлых проверок.

Рабочая студия (только app.main) во время записи с платы держит файл-метку и повышает свой приоритет.
Тесты и сценарии проекта вызывают protect(): при живой метке они не запускаются, а уже идущие завершают себя и свои дочерние процессы.
Чужие программы это не останавливает."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

STALE_S = 15.0  # студия закрылась аварийно: метка перестаёт действовать сама
_on = False


def lock_path() -> Path:
    p = os.environ.get("EEG_STUDIO_LAB_LOCK")
    return Path(p) if p else Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "EEG-Studio" / "recording.lock"


def busy(path: Path | None = None) -> bool:
    """Идёт запись с платы: метка есть и обновлялась недавно."""
    try:
        return abs(time.time() - (path or lock_path()).stat().st_mtime) < STALE_S
    except OSError:
        return False


# ---------------------------------------------------------------- сторона студии
def _priority(high: bool) -> None:
    if os.name != "nt":
        return
    import ctypes
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k.SetPriorityClass(k.GetCurrentProcess(), 0x8000 if high else 0x20)  # выше обычного / обычный; только свой процесс


class Beacon:
    """Обновляет метку, пока идёт запись с физической платы."""

    def __init__(self, hub, path: Path | None = None):
        self.hub, self.path, self.held = hub, path or lock_path(), False

    def tick(self) -> None:
        on = bool(self.hub.recorder) and self.hub.on_board
        if on:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"pid": os.getpid()}), "utf-8")
        elif self.held:
            self.path.unlink(missing_ok=True)
        if on != self.held:
            self.held = on
            _priority(on)

    def start(self) -> "Beacon":
        def loop():
            while True:
                try:
                    self.tick()
                except OSError:
                    pass  # метка вспомогательная: запись из-за неё не прерывается
                time.sleep(1.0)
        threading.Thread(target=loop, daemon=True, name="labguard").start()
        return self


# ---------------------------------------------------------------- сторона тестов
def _die() -> None:
    print("Остановлено: началась запись с платы. Повторите после записи.", file=sys.stderr, flush=True)
    if os.name == "nt":  # только собственный процесс и его потомки: сервер проверки и её браузер
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(os.getpid())], capture_output=True)
    os._exit(75)


def protect(every_s: float = 1.0) -> None:
    """Вызывается в начале каждой тяжёлой проверки."""
    global _on
    if _on:
        return
    path = lock_path()
    if busy(path):
        raise SystemExit("Идёт запись с платы: тяжёлая проверка не запущена. Повторите после записи.")
    _on = True

    def watch():
        while not busy(path):
            time.sleep(every_s)
        _die()
    threading.Thread(target=watch, daemon=True, name="labguard-watch").start()
