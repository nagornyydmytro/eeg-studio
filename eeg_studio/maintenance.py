"""Надёжность студии: версия данных и миграции, единственный хозяин папки данных, восстановление после сбоя, ежедневные копии,
журнал с ротацией, понятные ошибки, диагностика, завершение и смена версии.

Маршруты /api/maintenance* отдают готовые сведения для раздела «Оборудование и настройки». В сеть модуль не ходит."""
from __future__ import annotations

import asyncio
import http
import importlib.util
import json
import logging
import logging.handlers
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import backup as BK
from . import config, i18n_server, profiles, recfmt

log = logging.getLogger("eeg_studio")
EXIT_REFUSED = 78  # то же число в launch.py: перезапуск не поможет


class DataRefused(RuntimeError):
    """С этой папкой данных работать нельзя; текст показывается пользователю."""


# ---------------------------------------------------------------- версия данных
SCHEMA = 2  # 1 — записи прямо в data/; 2 — у каждого участника своя папка
# номер исходной версии -> (что делает, какие пути меняет, функция). Выполняются по порядку; функция обязана переживать повтор после сбоя
MIGRATIONS: dict[int, tuple] = {
    1: ("записи и модели переходят в папку участника «По умолчанию»", ("sessions", "models", "settings.json"), lambda: profiles.migrate_legacy_if_needed()),
}


def _schema_file() -> Path:
    return config.DATA_DIR / "schema.json"


def data_schema() -> int | None:
    """Версия раскладки данных; None — папка ещё пуста."""
    f = _schema_file()
    if f.exists():
        try:
            return int(json.loads(f.read_text("utf-8"))["schema"])
        except (ValueError, KeyError, TypeError) as e:
            raise DataRefused(f"Файл версии данных повреждён: {f}. Данные не тронуты.") from e
    if config.PROFILES_INDEX.exists():
        return 2
    return 1 if any((config.DATA_DIR / n).exists() for n in ("sessions", "models", "settings.json")) else None


def prepare_data() -> list[int]:
    """Привести папку данных к нынешней версии. Перед каждым шагом делается проверенная копия всего, что он меняет."""
    v = data_schema()
    if v is None:
        v = SCHEMA
    if v > SCHEMA:
        raise DataRefused(f"Данные записаны более новой версией студии (данные {v}, программа {SCHEMA}). Данные не тронуты: верните последнюю версию программы.")
    done = []
    while v < SCHEMA:
        what, paths, fn = MIGRATIONS[v]
        files = [p for n in paths for r in [config.DATA_DIR / n] for p in ([r] if r.is_file() else BK._files(r) if r.is_dir() else [])]
        try:
            if files:
                BK.archive(config.DATA_DIR, files, BK.backups_dir() / f"before-schema-{v + 1}-{time.strftime('%Y%m%d-%H%M%S')}.zip",
                           {"profile_id": profiles.DEFAULT_ID, "profile_name": profiles.DEFAULT_NAME, "label": f"перед обновлением данных {v}→{v + 1}"})
            fn()
        except (BK.BackupError, OSError) as e:
            raise DataRefused(f"Обновить данные не удалось ({what}): {e}. Исходные данные на месте.") from e
        v += 1
        done.append(v)
        _stamp(v)
    if not _schema_file().exists():
        _stamp(v)
    return done


def _stamp(v: int) -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    recfmt.atomic_write_json(_schema_file(), {"schema": v, "at": time.time()})


class DataLock:
    """Одна папка данных — одна студия. Номер процесса в файле нужен сторожу; сам замок Windows снимает при любой смерти процесса."""

    def __init__(self) -> None:
        self.f = None

    def acquire(self) -> "DataLock":
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.f = open(config.DATA_DIR / "server.pid", "a+")
        if os.name == "nt":
            import msvcrt
            try:
                self.f.seek(1 << 30)  # далеко за концом файла: номер процесса остаётся читаемым
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as e:
                self.f.close()
                raise DataRefused("С этой папкой данных уже работает другая запущенная студия.") from e
        self.f.seek(0)
        self.f.truncate()
        self.f.write(str(os.getpid()))
        self.f.flush()
        return self

    def release(self) -> None:
        if self.f:
            self.f.close()
            self.f = None


# ---------------------------------------------------------------- после сбоя
def _recovered_file() -> Path:
    return config.DATA_DIR / "recovered.json"


def recovered() -> list[dict]:
    try:
        return json.loads(_recovered_file().read_text("utf-8"))
    except (OSError, ValueError):
        return []


def _acked() -> list[str]:
    """Невосстановимые записи, о которых пользователь уже прочитал."""
    try:
        return json.loads((config.DATA_DIR / "recovered_acked.json").read_text("utf-8"))
    except (OSError, ValueError):
        return []


def ack_recovered() -> None:
    if (bad := [f"{r['profile_id']}/{r['id']}" for r in recovered() if r.get("failed")]):
        recfmt.atomic_write_json(config.DATA_DIR / "recovered_acked.json", sorted({*_acked(), *bad}))
    _recovered_file().unlink(missing_ok=True)


def _dur(s: float) -> str:
    return f"{int(s // 3600)} ч {int(s % 3600 // 60)} мин" if s >= 3600 else f"{int(s // 60)} мин {int(s % 60)} с" if s >= 60 else f"{s:.0f} с"


def recover_interrupted() -> list[dict]:
    """Записи, оборванные вместе с программой: подтверждённая часть открывается, остальное перечислено в recovery_report.json.
    Вызывается только хозяином папки данных: у живой записи другого процесса тот же статус."""
    out, told = [], {*_acked(), *(f"{r['profile_id']}/{r['id']}" for r in recovered() if r.get("failed"))}
    for p in profiles.personal():
        for mp in sorted((config.PROFILES_DIR / p["id"] / "sessions").glob("*/meta.json")):
            d = mp.parent
            try:
                m = json.loads(mp.read_text("utf-8"))
                if m.get("status") != "recording" or not recfmt.is_v2(d) or str(d.resolve()) in recfmt.ACTIVE_DIRS:
                    continue
                r = recfmt.recover(d)
                sec = r["committed_samples"] / float(m.get("fs") or config.DEFAULT_FS)
                text = (f"Запись «{m.get('title') or 'Запись'}» прервалась вместе с программой. Сохранено {_dur(sec)}. "
                        f"Последние секунды перед сбоем (до {recfmt.DEFAULT_CHUNK_S:.0f} с) могли не сохраниться."
                        if sec else f"Запись «{m.get('title') or 'Запись'}» прервалась в самом начале: данных в ней нет.")
                out.append({"id": d.name, "profile_id": p["id"], "profile": p["name"], "seconds": round(sec, 1), "at": time.time(), "text": text})
            except Exception as e:  # одна испорченная запись не мешает запуску и остаётся на диске как есть
                log.warning("запись %s не восстановлена: %s", d.name, e)
                if f"{p['id']}/{d.name}" in told:  # попытка повторяется при каждом запуске, сообщение — нет
                    continue
                out.append({"id": d.name, "profile_id": p["id"], "profile": p["name"], "seconds": 0, "at": time.time(), "failed": True,
                            "text": f"Запись {d.name} повреждена и автоматически не восстановлена. Файлы не тронуты."})
    if out:
        new = {(r["profile_id"], r["id"]) for r in out}
        recfmt.atomic_write_json(_recovered_file(), ([r for r in recovered() if (r["profile_id"], r["id"]) not in new] + out)[-20:])
    return out


def clean_trash() -> None:
    """Остатки удалённых пользователем записей и участников, которые не удалось стереть сразу, и недописанные копии."""
    BK.clean_parts()
    profiles.finish_deletions()
    for d in config.PROFILES_DIR.glob("*/.trash"):
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- ежедневные копии
AUTO_EVERY_S = 20 * 3600.0
KEEP_AUTO = 7


def _auto_file() -> Path:
    return BK.backups_dir() / "auto.json"


def auto_state() -> dict:
    try:
        return json.loads(_auto_file().read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def backup_due(pid: str) -> bool:
    a = auto_state().get(pid) or {}
    return a.get("state") not in ("ok", "unchanged") or abs(time.time() - a.get("at", 0)) >= AUTO_EVERY_S


def auto_backup(pid: str, stop=lambda: False) -> dict:
    """Одна автоматическая копия участника: без изменений новая не создаётся, хранится KEEP_AUTO последних."""
    prev, res = auto_state().get(pid) or {}, {"at": time.time(), "message": ""}
    try:
        root = config.PROFILES_DIR / pid
        last = BK.backups_dir() / str(prev.get("file") or "")
        if not BK._files(root):
            res.update(state="unchanged", message="данных пока нет")
        elif prev.get("file") and last.is_file() and prev.get("content") == BK.state_of(root):
            res.update(state="unchanged", file=prev["file"], content=prev["content"], ok_at=prev.get("ok_at"), message="с прошлой копии ничего не изменилось")
        else:
            b = BK.create("автоматически", pid, auto=True, stop=stop)
            BK.drop_auto(pid, KEEP_AUTO)
            res.update(state="ok", file=b["name"], content=b["state"], ok_at=time.time(), bytes=b["bytes"])
    except BK.BackupStopped as e:
        res.update({k: prev[k] for k in ("file", "content", "ok_at", "bytes") if k in prev}, state="postponed", message=str(e))
    except (BK.BackupError, OSError) as e:
        log.warning("автоматическая копия не создана: %s", e)
        res.update({k: prev[k] for k in ("file", "content", "ok_at", "bytes") if k in prev}, state="error",
                   message=str(e) if isinstance(e, BK.BackupError) else "не удалось прочитать или записать файл: повтор через 10 минут")
    recfmt.atomic_write_json(_auto_file(), {**auto_state(), pid: res})
    return res


def quiet(hub) -> bool:
    """Ни записи, ни эксперимента, ни расчёта."""
    return not (hub.recorder or hub.activity or hub._bg or hub.train_state.get("running"))


def busy_reason(hub) -> str | None:
    if getattr(getattr(hub, "firmware", None), "writing", False):
        return "идёт запись программы на плату: дождитесь конца и не трогайте кабель"
    if hub.hw.active:
        return "идёт проверка платы: сначала завершите её"
    if hub.recorder:
        return "идёт запись: сначала завершите её"
    if hub.activity:
        return "идёт эксперимент: сначала завершите его"
    if hub._bg or hub.train_state.get("running"):
        return "идёт расчёт: дождитесь его окончания"
    return "идёт резервное копирование: повторите через минуту" if BK.busy() else None


def closing_reason(hub) -> str | None:
    """Почему студию сейчас нельзя закрыть (в том числе ради смены версии)."""
    if getattr(hub, "voice_job", {}).get("running"):
        return "идёт озвучка фраз: дождитесь её окончания"
    return busy_reason(hub)


IDLE_EXIT_S = 2 * 3600.0


class Keeper:
    """Фоновая забота рабочей студии (только app.main): ежедневные копии и завершение забытого сервера."""

    def __init__(self, app, supervised: bool = False):
        self.app, self.hub, self.supervised = app, app.state.hub, supervised
        self.idle = 0.0

    def backups(self) -> None:
        if not quiet(self.hub):
            return
        known = {p["id"] for p in profiles.personal()}
        for pid in sorted(known):
            if self.hub.recorder:
                return
            if backup_due(pid):
                auto_backup(pid, stop=lambda: bool(self.hub.recorder))

    def tick_idle(self, dt: float) -> bool:
        """Окон нет, никто не обращается, плата не подключена, работы нет — два часа подряд. Время сна компьютера не считается."""
        used = self.hub.clients or self.hub.on_board or closing_reason(self.hub) or time.monotonic() - self.app.state.last_request < 60
        self.idle = 0.0 if used else self.idle + min(dt, 60.0)
        return self.idle >= IDLE_EXIT_S

    def start(self) -> "Keeper":
        def loop():
            next_backup, last = time.monotonic() + 60, time.monotonic()
            while True:
                time.sleep(30)
                now = time.monotonic()
                try:
                    if self.supervised and self.tick_idle(now - last):
                        log.warning("студия закрыта: два часа без окон, записи и расчётов")
                        self.app.state.stop()
                        return
                    if now >= next_backup:
                        next_backup = now + 600
                        self.backups()
                except Exception:  # забота вспомогательная: сервер из-за неё не падает
                    log.exception("фоновое обслуживание")
                last = now
        threading.Thread(target=loop, daemon=True, name="keeper").start()
        return self


# ---------------------------------------------------------------- журнал
ERRORS: deque[dict] = deque(maxlen=30)
NOISE = {"closed_connections": 0}
_TOKEN_RE = re.compile(r"(token[=:]\s*|x-eeg-token['\"]?[:,]\s*b?['\"]?)[\w-]{16,}", re.I)


class _Safe(logging.Formatter):
    """Ключ страницы в журнал не попадает."""

    def format(self, record) -> str:
        return _TOKEN_RE.sub(r"\1***", super().format(record))


class _Memory(logging.Handler):
    def emit(self, record) -> None:
        ERRORS.append({"at": record.created, "level": record.levelname, "text": self.format(record).splitlines()[0][:300]})


def setup_logging() -> None:
    """Журнал data/server.log: предупреждения и ошибки, 2 МБ и три прежних файла."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    f = logging.handlers.RotatingFileHandler(config.DATA_DIR / "server.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8", delay=True)
    f.setFormatter(_Safe("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    m = _Memory(logging.WARNING)
    m.setFormatter(_Safe("%(name)s: %(message)s"))
    root.setLevel(logging.WARNING)
    root.handlers[:] = [f, m]


def quiet_loop(loop) -> None:
    """Обрыв соединения закрытой вкладкой Windows сообщает как ConnectionResetError при уборке сокета. Это не ошибка: считаем, но не пишем.
    Всё остальное идёт в журнал как обычно."""
    def handler(lp, ctx: dict) -> None:
        if isinstance(ctx.get("exception"), (ConnectionResetError, ConnectionAbortedError)) and "connection_lost" in f"{ctx.get('message')} {ctx.get('handle')}":
            NOISE["closed_connections"] += 1
            return
        lp.default_exception_handler(ctx)
    loop.set_exception_handler(handler)


# ---------------------------------------------------------------- понятные ошибки
HTTP_TEXT = {400: "запрос не понят", 403: "доступ запрещён", 404: "не найдено", 405: "такое действие не поддерживается", 413: "слишком большой файл"}


def plain(e: BaseException, fallback: str) -> str:
    """Текст ошибки для пользователя: свой русский — как есть, технический — только в журнал."""
    if re.search("[а-яё]", str(e), re.I) and not isinstance(e, (KeyError, OSError)):
        return str(e)
    log.warning("%s (%s: %s)", fallback, type(e).__name__, e)
    return fallback


def install_errors(app) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, e: StarletteHTTPException):
        d = e.detail
        try:
            if d == http.HTTPStatus(e.status_code).phrase:
                d = HTTP_TEXT.get(e.status_code, "действие не выполнено")
        except ValueError:
            pass
        return JSONResponse(i18n_server.error(d), status_code=e.status_code, headers=e.headers)

    @app.exception_handler(RequestValidationError)
    async def _params(request: Request, e: RequestValidationError):
        return JSONResponse(i18n_server.error("неверное значение: " + ", ".join(sorted({str(x["loc"][-1]) for x in e.errors()}))), status_code=422)

    async def _bad_value(request: Request, e: Exception):
        # чаще всего это неверный тип в теле запроса; полный след остаётся в журнале, чтобы настоящая ошибка не потерялась
        log.error("%s %s", request.method, request.url.path, exc_info=e)
        own = isinstance(e, ValueError) and re.search("[а-яё]", str(e), re.I)
        return JSONResponse(i18n_server.error(str(e) if own else "неверные данные в запросе: действие не выполнено"), status_code=400)
    for k in (ValueError, TypeError):
        app.add_exception_handler(k, _bad_value)

    @app.exception_handler(Exception)
    async def _any(request: Request, e: Exception):  # след пишет сам сервер
        return JSONResponse(i18n_server.error("внутренняя ошибка студии: действие не выполнено. Подробности в журнале data/server.log"), status_code=500)


MAX_BODY = 64 * 1024 * 1024  # самое большое законное тело — картинка 8 МБ в base64


class Touch:
    """Время последнего обращения (для завершения забытого сервера) и предел размера запроса."""

    def __init__(self, app, state):
        self.app, self.state = app, state

    async def __call__(self, scope, receive, send):
        if not (scope.get("path") == "/" and any(k.lower() == b"x-eeg-watch" for k, _ in scope["headers"])):  # опрос сторожа — не использование
            self.state.last_request = time.monotonic()
        if scope["type"] == "http":
            n = next((v for k, v in scope["headers"] if k.lower() == b"content-length"), b"0")
            if not n.isdigit() or int(n) > MAX_BODY:  # до чтения тела в память
                return await JSONResponse(i18n_server.error("слишком большой запрос: файл не принят"), status_code=413)(scope, receive, send)
        await self.app(scope, receive, send)


# ---------------------------------------------------------------- сведения
_T0 = time.time()
_cpu = [time.monotonic(), time.process_time()]


def _memory_mb() -> float | None:
    if os.name != "nt":
        return None
    import ctypes
    import ctypes.wintypes as w

    class C(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("faults", w.DWORD), *[(f"f{i}", ctypes.c_size_t) for i in range(8)], ("private", ctypes.c_size_t)]
    c = C(cb=ctypes.sizeof(C))
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, w.DWORD]
    return round(c.private / 2 ** 20, 1) if k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb) else None


def diagnostics(hub) -> dict:
    """Технические сведения без имён участников и без сигнала."""
    now, cpu = time.monotonic(), time.process_time()
    pct = 100 * (cpu - _cpu[1]) / max(1e-3, now - _cpu[0])
    _cpu[:] = [now, cpu]
    ver = {}
    from importlib import metadata
    for n in ("fastapi", "uvicorn", "numpy", "scipy", "scikit-learn", "bleak"):
        try:
            ver[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            ver[n] = None
    logs = [p for p in config.DATA_DIR.glob("server*.log*") if p.is_file()]
    src = hub.source
    return {"pid": os.getpid(), "uptime_s": round(time.time() - _T0), "memory_mb": _memory_mb(), "cpu_pct_since_last": round(pct, 1),
            "threads": threading.active_count(), "clients": len(hub.clients), "client_queue_max": max((q.qsize() for q in hub.clients), default=0),
            "buffer_samples": int(len(hub.raw_buf)), "python": platform.python_version(), "windows": platform.version(), "packages": ver,
            "source": {"kind": src.info.kind, "live": hub.live, "lost": hub.lost_total, "malformed": int(getattr(src, "malformed", 0) or 0),
                       "queue_overflow": int(getattr(src, "queue_overflow", 0) or 0)} if src else None,
            "log_bytes": sum(p.stat().st_size for p in logs), "closed_connections_ignored": NOISE["closed_connections"], "errors": list(ERRORS)}


def _tool():
    """scripts/version_tool.py: самостоятельная программа, поэтому подключается по пути."""
    spec = importlib.util.spec_from_file_location("eeg_version_tool", config.ROOT / "scripts" / "version_tool.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def register(app, hub, body, bad, version: str) -> None:
    app.state.stop = None  # завершение доступно только студии, запущенной как программа (app.main)
    app.state.last_request = time.monotonic()
    install_errors(app)
    app.add_middleware(Touch, state=app.state)

    def _watchdog() -> dict:
        try:
            w = json.loads((config.DATA_DIR / "watchdog.json").read_text("utf-8"))
        except (OSError, ValueError):
            w = {}
        return {"on": bool(os.environ.get("EEG_STUDIO_SUPERVISED")), "restarts": w.get("restarts", 0), "last_restart": w.get("last_restart"), "gave_up": bool(w.get("gave_up"))}

    @app.get("/api/maintenance")
    async def maintenance():
        def work():
            ps, a = {p["id"]: p["name"] for p in profiles.list_profiles()}, auto_state()
            bs, free = BK.list_backups(), BK.free_bytes()
            oks = [v["ok_at"] for k, v in a.items() if k in ps and v.get("ok_at")]
            return {"version": version, "schema": data_schema(), "started": _T0, "busy": busy_reason(hub), "recovered": [] if profiles.in_demo() else recovered(), "watchdog": _watchdog(),
                    "can_shutdown": app.state.stop is not None, "idle_exit_s": IDLE_EXIT_S,
                    "disk": {"free_gb": round(free / 2 ** 30, 1), "min_gb": BK.MIN_FREE // 2 ** 30, "low": free < BK.MIN_FREE,
                             "message": f"На диске мало места (свободно {free / 2 ** 30:.1f} ГБ): резервные копии не создаются" if free < BK.MIN_FREE else ""},
                    "backups": {"running": BK.busy(), "every_h": AUTO_EVERY_S / 3600, "keep": KEEP_AUTO, "count": len(bs), "bytes": sum(b["bytes"] for b in bs), "last_ok": max(oks, default=None),
                                "folder": str(BK.backups_dir()),
                                "people": [{"id": k, "name": n, **{x: (a.get(k) or {}).get(x) for x in ("state", "message", "at", "ok_at", "file")}} for k, n in ps.items()]}}
        return await asyncio.to_thread(work)

    @app.post("/api/maintenance/backup")
    async def backup_now():
        """Копии всех участников сейчас (в том же порядке, что и ежедневные)."""
        if (r := busy_reason(hub)):
            bad(r, 409)
        return {"people": await asyncio.to_thread(lambda: {p["id"]: auto_backup(p["id"], stop=lambda: bool(hub.recorder)) for p in profiles.personal()})}

    @app.post("/api/maintenance/recovered/ack")
    async def recovered_ack():
        ack_recovered()
        return {"ok": True}

    @app.get("/api/maintenance/diagnostics")
    async def diag():
        return diagnostics(hub)

    @app.get("/api/maintenance/versions")
    async def versions():
        i = await asyncio.to_thread(lambda: _tool().info(config.ROOT))
        return {**i, "version": version, "busy": closing_reason(hub)}

    @app.post("/api/maintenance/version")
    async def version_set(request: Request):
        """Сменить версию: отдельная программа остановит студию, скопирует данные, переключит файлы и запустит снова."""
        d = await body(request)
        ref = str(d.get("ref", ""))
        if d.get("confirm") is not True:
            bad("нужно подтверждение")
        if app.state.stop is None:
            bad("студия запущена не как программа: смена версии недоступна", 409)
        if (r := closing_reason(hub)):
            bad(r, 409)
        i, other = await asyncio.to_thread(lambda: ((t := _tool()).info(config.ROOT), t.switching(config.ROOT)))
        run = getattr(app.state, "version_tool", None)
        if other or (run and run.poll() is None):
            bad("смена версии уже идёт: дождитесь её окончания", 409)
        ok = {t["ref"]: t["problem"] for t in [*i["targets"], *([i["latest"]] if i["latest"] else [])]}
        if not i["available"]:
            bad(i["reason"], 409)
        if ref not in ok:
            bad("такой версии нет в списке", 404)
        if ok[ref]:
            bad(ok[ref], 409)
        app.state.version_tool = subprocess.Popen([sys.executable, str(config.ROOT / "scripts" / "version_tool.py"), "--to", ref], cwd=config.ROOT, close_fds=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=(subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS) if os.name == "nt" else 0)
        return {"started": True, "ref": ref}

    @app.post("/api/maintenance/shutdown")
    async def shutdown():
        if app.state.stop is None:
            bad("студия запущена не как программа: закройте её там, где она запущена", 409)
        if (r := closing_reason(hub)):
            bad(r, 409)
        asyncio.get_running_loop().call_later(0.3, app.state.stop)  # ответ успевает уйти
        return {"ok": True}


def refuse(e: DataRefused) -> int:
    """Отказ запуска: причину показывает сторож."""
    try:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        (config.DATA_DIR / "start_error.txt").write_text(str(e), "utf-8")
    except OSError:
        pass
    log.error("%s", e)
    return EXIT_REFUSED


def main() -> int:
    """python -m eeg_studio.maintenance backup — копии всех участников при остановленной студии."""
    if sys.argv[1:] != ["backup"]:
        print(main.__doc__, file=sys.stderr)
        return 2
    try:
        lock = DataLock().acquire()
        clean_trash()  # недописанные копии занимают место, нужное новой
        prepare_data()
        bad = [r["message"] for r in (auto_backup(p["id"]) for p in profiles.personal()) if r["state"] not in ("ok", "unchanged")]
        lock.release()
    except DataRefused as e:
        bad = [str(e)]
    print("; ".join(bad), file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
