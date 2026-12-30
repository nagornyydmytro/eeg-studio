"""Файлы отчётов: где лежит PNG, свежий ли он, очередь рисования, таблицы для выгрузки.

Рисует отдельная программа (report_image.py) с пониженным приоритетом: цикл событий и расчёты студии она не занимает. Одновременно идёт один рисунок.
Во время записи ничего не рисуется; начатое рисование при старте записи прерывается и повторяется после неё."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import analysis as A
from . import config, i18n, i18n_server, labguard, storage

RENDERER = 4  # версия рисовальщика: после её увеличения прежние изображения создаются заново
MARK = b"EEG-Studio-Report"  # ключ текстовой метки внутри PNG
AUTOSTART = True
START_S, SETTLE_S, PAUSE_S, IDLE_S, TIMEOUT_S = 15.0, 3.0, 2.0, 60.0, 180.0
DONE = ("done", "closed", "recovered_incomplete")


class Busy(RuntimeError):
    """Рисовать сейчас нельзя."""


class DrawError(RuntimeError):
    pass


# ---------------------------------------------------------------- файл и его свежесть
def _sigdiag_version() -> int:
    """Когда появляется или меняется модуль качества по времени (sigdiag), прежние изображения создаются заново."""
    try:
        from . import sigdiag
        return int(sigdiag.VERSION)
    except (ImportError, AttributeError, ValueError):
        return 0


def stamp(digest: str, name: str) -> str:
    """Из чего нарисовано: версия рисовальщика, отпечаток отчёта, имя участника на картинке и её язык."""
    lang = i18n.language()
    return f"r{RENDERER}.{_sigdiag_version()}-{digest}-{hashlib.sha256(name.encode()).hexdigest()[:8]}" + ("" if lang == i18n.SOURCE else f"-{lang}")


def png_path(profile_dir: Path, sid: str, method: str, version: int | None = None) -> Path:
    return profile_dir / "results" / f"{sid}.{method}.v{version or A.METHODS[method]}.png"


def stamp_of(png: Path) -> str | None:
    """Метка из начала файла: картинку для этого не распаковываем."""
    try:
        with png.open("rb") as f:
            head = f.read(4096)
    except OSError:
        return None
    i = head.find(b"tEXt" + MARK + b"\0")
    if i < 4:
        return None
    n = int.from_bytes(head[i - 4:i], "big")
    return head[i + 4 + len(MARK) + 1:i + 4 + n].decode("latin-1")


_digests: dict[Path, tuple[int, str]] = {}


def _digest(js: Path) -> str | None:
    try:
        t = js.stat().st_mtime_ns
        if _digests.get(js, (0, ""))[0] != t:
            _digests[js] = (t, json.loads(js.read_text("utf-8"))["digest"])
        return _digests[js][1]
    except (OSError, ValueError, KeyError):
        return None


def _name(pid: str) -> str:
    from . import profiles
    try:
        return profiles.shown_name(pid)
    except KeyError:
        return ""


def fresh(profile_dir: Path, sid: str, method: str, name: str) -> Path | None:
    """Готовое изображение, если оно нарисовано по нынешнему отчёту нынешним рисовальщиком."""
    png = png_path(profile_dir, sid, method)
    dg = _digest(png.with_suffix(".json"))
    return png if dg and stamp_of(png) == stamp(dg, name) else None


# ---------------------------------------------------------------- программа рисования
def spawn(args: list[str], module: str = "eeg_studio.report_image", low: bool = True) -> subprocess.Popen:
    """Запуск рисования (или другой тяжёлой программы студии) настоящим интерпретатором. python.exe из venv в Windows — оболочка: она создаёт настоящий процесс замороженным, и kill() в этот миг
    убил бы только её, а замороженный остался бы навсегда. __PYVENV_LAUNCHER__ сохраняет пакеты venv (так же делает multiprocessing)."""
    env = {**os.environ, "EEG_STUDIO_DATA": str(config.DATA_DIR), "PYTHONUTF8": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    exe = sys.executable
    if sys.platform == "win32" and getattr(sys, "_base_executable", exe) != exe:
        env["__PYVENV_LAUNCHER__"], exe = exe, sys._base_executable
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | (getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if low else 0)
    return subprocess.Popen([exe, "-m", module, *args], cwd=config.ROOT, env=env, creationflags=flags,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")


# ---------------------------------------------------------------- очередь
class Images:
    def __init__(self, hub):
        self.hub, self.lock, self.task, self.woken, self.closing = hub, asyncio.Lock(), None, False, False
        self.asked = 0  # сколько PDF ждёт человек: очередь изображений уступает и продолжает после них
        self.failed: dict[tuple[str, str], str] = {}  # что не получилось: повторяется только по кнопке или после перезапуска

    def busy(self) -> bool:
        return bool(self.hub.recorder or self.hub.activity) or labguard.busy()

    def wake(self) -> None:
        self.woken = True

    def start(self) -> None:
        self.closing = False
        if AUTOSTART:
            self.task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        """Закрытие студии: прерывается и рисование из очереди, и начатое кнопкой."""
        self.closing = True
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
        async with self.lock:  # дождаться остановки рисования, начатого кнопкой
            pass

    async def _loop(self) -> None:
        due, was, pid = time.monotonic() + START_S, False, config.ACTIVE_PROFILE_ID
        while True:
            await asyncio.sleep(1.0)
            now = time.monotonic()
            if self.busy() or self.asked:
                was = True
                continue
            if was or pid != config.ACTIVE_PROFILE_ID:  # запись закончилась или сменился участник: сначала пусть отработает сам экран
                was, pid, due = False, config.ACTIVE_PROFILE_ID, now + SETTLE_S
            if not self.woken and now < due:
                continue
            self.woken = False
            sid = None
            try:
                sid = await asyncio.to_thread(self.missing)
                if sid:
                    await self.make(sid, auto=True)
            except Busy:
                was = True
            except Exception as e:  # одна испорченная запись не останавливает остальные
                if sid:
                    self.failed[pid, sid] = str(e)[:300]
            due = time.monotonic() + (PAUSE_S if sid else IDLE_S)

    def missing(self) -> str | None:
        """Самая новая завершённая запись активного участника без свежего изображения. Заодно убираются изображения удалённых записей."""
        pid, root = config.ACTIVE_PROFILE_ID, config.PROFILE_DIR
        for f in (root / "results").glob("*.png"):
            if not (root / "sessions" / f.name.split(".")[0]).is_dir():
                f.unlink(missing_ok=True)
        name = _name(pid)
        for m in storage.list_sessions():
            if not m.get("has_raw") or m.get("status") not in DONE or (pid, m["id"]) in self.failed or (k := A.method_for(m)) is None:
                continue
            if fresh(root, m["id"], k, name) is None:
                return m["id"]
        return None

    async def make(self, sid: str, force: bool = False, auto: bool = False) -> Path:
        """Свежее изображение отчёта: готовое либо нарисованное сейчас."""
        pid, root = config.ACTIVE_PROFILE_ID, config.PROFILE_DIR
        k = A.method_for(await asyncio.to_thread(lambda: storage.open_session(sid).meta))
        if k is None:
            raise A.AnalysisError("это свободная запись без этапов: автоматического отчёта для неё нет")
        ready = lambda: fresh(root, sid, k, _name(pid))
        if not force and (f := ready()):
            return f
        if self.busy():
            raise Busy("Идёт запись. Изображение сформируется после неё.")
        async with self.lock:
            if not force and (f := ready()):
                return f
            await self._draw(pid, sid, "png", png_path(root, sid, k), auto)
        self.failed.pop((pid, sid), None)
        await self.hub.broadcast({"type": "report_image", "session": sid})
        return png_path(root, sid, k)

    async def pdf(self, sid: str) -> bytes:
        if self.busy():
            raise Busy("Идёт запись. Сохранить PDF можно будет после неё.")
        self.asked += 1
        try:
            with tempfile.TemporaryDirectory(prefix="eeg-pdf-", ignore_cleanup_errors=True) as td:
                async with self.lock:
                    await self._draw(config.ACTIVE_PROFILE_ID, sid, "pdf", Path(td) / "report.pdf")
                return (Path(td) / "report.pdf").read_bytes()
        finally:
            self.asked -= 1

    async def _draw(self, pid: str, sid: str, fmt: str, out: Path, auto: bool = False) -> None:
        off = {"stop": False, "auto": auto}
        try:
            await asyncio.shield(t := asyncio.create_task(asyncio.to_thread(self._run, pid, sid, fmt, out, off)))
        except asyncio.CancelledError:  # студия закрывается: своя программа рисования не остаётся работать
            off["stop"] = True
            await asyncio.gather(t, return_exceptions=True)
            raise

    def _run(self, pid: str, sid: str, fmt: str, out: Path, off: dict) -> None:
        if self.closing or off["stop"]:
            raise Busy("Студия закрывается.")
        p = spawn([pid, sid, fmt, str(out)], low=fmt != "pdf")  # PDF человек ждёт у экрана; изображения рисуются заранее и уступают остальным программам
        t = time.monotonic()
        while True:
            try:
                o, e = p.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                why = "Идёт запись. Изображение сформируется после неё." if self.busy() else "Участник сменился." if config.ACTIVE_PROFILE_ID != pid else "Студия закрывается." if off["stop"] or self.closing else "Сначала PDF." if off["auto"] and self.asked else None
                if why or time.monotonic() - t > TIMEOUT_S:
                    p.kill()
                    p.communicate()
                    if why:
                        raise Busy(why)
                    raise DrawError("рисование заняло слишком много времени")
        if p.returncode == 3:
            raise A.AnalysisError(o.strip() or "отчёт не получился")
        if p.returncode or not out.exists():
            raise DrawError("изображение не получилось: " + ((e.strip().splitlines() or ["причина неизвестна"])[-1])[:200])


# ---------------------------------------------------------------- таблицы
def _csv(rows: list[list]) -> bytes:
    """Для Excel, на языке приложения; без формул из чужих строк."""
    return i18n_server.csv(rows).encode("utf-8")


def metrics_csv(r: dict, who: str) -> bytes:
    from .report_stats import intervals
    ci = intervals(r)
    kind = {"simulator": "синтетика", "device": "устройство", "dataset": "импорт"}.get(r["source_kind"], r["source_kind"])
    head = [["Участник", i18n_server.Own(who)], ["Эксперимент", r["title"]], ["Запись", r["session"]], ["Дата", time.strftime("%Y-%m-%d %H:%M", time.localtime(r["started"] or 0))],
            ["Источник", kind], ["Методика", f"{r['method']} v{r['version']}"], ["Вывод", r["verdict"]["title"]], []]
    rows = [["Показатель", "Значение", "Единица", "95 % от", "95 % до", "Как посчитан интервал"]]
    for k, v in r["metrics"].items():
        lo, hi, how = ci.get(k, (None, None, ""))
        rows.append([A.METRICS[k][0], v, A.unit_text(r, A.METRICS[k][1]), A._r(lo), A._r(hi), how])
    return _csv(head + rows)


def trials(sid: str, r: dict) -> list[list]:
    """Испытания: у мышц и пульса — собственный ряд отчёта, у остальных — все задания записи с решением и пригодностью."""
    if r.get("trials"):
        return [[A.unit_text(r, h) for h in ["Пара", "Сжатие, АЦП", "Расслабление, АЦП"]], *[[t["trial"], t["grip"], t["relax"]] for t in r["trials"]]]
    if a := r.get("answers"):
        return [["Испытание", "Блок", "Условие", "Ответ", "Время ответа, мс", "Верно"], *[[*x[:5], "да" if x[5] else "нет"] for x in a]]
    if r.get("rr"):
        ok = r.get("rr_ok")
        return [["Интервал", "Секунды", *(["Пригоден"] if ok else [])], *[[i + 1, v, *(["да" if ok[i] else "нет"] if ok else [])] for i, v in enumerate(r["rr"])]]
    if r.get("levels"):
        return [[A.unit_text(r, h) for h in ["Цикл", "Полное усилие, АЦП", "Вполсилы, АЦП", "Расслабление, АЦП", "Вполсилы, % от полного"]], *[[q["cycle"], q["effort_max"], q["effort_half"], q["relax"], q["share"]] for q in r["levels"]]]
    if r.get("holds"):
        return [[A.unit_text(r, h) for h in ["Удержание", "Секунда", "Медианная частота, Гц", "Сила сигнала, АЦП", "Усилие удержано"]],
                *[[i + 1, t, f, a, "да" if q["held"] else "нет"] for i, q in enumerate(r["holds"]) for t, f, a in zip(q["t"], q["mdf"], q["rms"])]]
    if r.get("nf_trials"):
        return [["Задание", "Команда", "Лампа видна", "Решение", "Показатель", "Окон пригодно", "Окон всего"],
                *[[t["trial"] + 1, "зажечь" if t["cls"] == "nf_up" else "погасить", "нет" if t["hidden"] else "да", None if t["on"] is None else "горела" if t["on"] else "не горела", t["score"], t["clean"], t["total"]] for t in r["nf_trials"]]]
    if r.get("nf_levels"):
        return [["Состояние", "Тройка заданий", "Показатель, личных разбросов"], *[[q["label"], i + 1, v] for q in r["nf_levels"] for i, v in enumerate(q["z"])]]
    if r.get("pairs"):
        return [["Пара", "Испытаний первого", "Испытаний второго", "Верно, %", "p", "p с поправкой", "По одним помехам, %", "p по помехам", "Ожидаемый рисунок", "Итог"],
                *[[q["title"], *((q.get("n") or {}).get(k) for k in ("on", "off")), *(q.get(k) for k in ("acc", "p", "p_holm", "art_acc", "art_p")),
                   None if q.get("acc") is None else "есть" if q["pattern"] else "нет", q.get("why") or ("различается" if q["ok"] else "не подтверждено")] for q in r["pairs"]]]
    d = A._load(sid)
    fs, sat = d["fs"], A._saturated(d["x"], d["adc"])
    score, lamp = ({x["trial"]: x for x in r.get(k) or []} for k in ("scores", "lamp"))
    tl = r.get("timeline") or []
    head = ["Задание", "Этап", "Условие", "Начало, с", "Длительность, с", "Связь и предел измерения"]
    head += (["Окон пригодно", "Окон всего"] if tl else []) + (["Решение модели"] if score else []) + (["Лампа"] if lamp else [])
    out = [head]
    phase = {"cue": "задание", "rest": "отдых", "imagine": "мысль", "think": "мысль"}
    for s in d["segs"]:
        a, b = s["a"], s["b"]
        why = "остаток после паузы не учтён" if s.get("cut") else "разрыв связи" if any(a < k < b for k in d["breaks"]) else "предел измерения" if b > a and sat[a:b].mean(axis=0).max() > 0.005 else "без замечаний"
        row = [s["trial"] + 1, phase.get(s["phase"], s["phase"]), d["labels"].get(s["cls"]) or s["cls"], round(a / fs, 2), round((b - a) / fs, 2), why]
        if tl:
            w = [t for t in tl if a / fs <= t["t"] < b / fs] if s["phase"] == "cue" else []
            row += [sum(t["why"] is None for t in w), len(w)]
        cue = s["phase"] == "cue"
        if score:
            row.append(score[s["trial"]]["score"] if cue and s["trial"] in score else None)
        if lamp:
            row.append(("зажглась" if lamp[s["trial"]]["lit"] else "не горела") if cue and s["trial"] in lamp else None)
        out.append(row)
    return out


def trials_csv(sid: str, r: dict) -> bytes:
    return _csv(trials(sid, r))
