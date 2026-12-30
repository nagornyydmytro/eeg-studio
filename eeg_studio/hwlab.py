"""Проверка платы в студии: входы, A5P, связь, длительный тест, история. Правила и отчёты — hwcheck.py (общие со служебная диагностика).

Проверка живёт в студии, а не на странице: окно можно закрыть. Всё время проверки идёт техническая запись в data/hw_records (не к участнику),
поэтому опыт, обычная запись и смена источника одновременно с ней невозможны. Ход хранится в data/hw_reports/active.json: после сбоя
или выключения компьютера следующий запуск сохраняет частичный отчёт."""
from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from collections import deque

import numpy as np
from fastapi import Request
from fastapi.responses import FileResponse

from . import config, hwcheck as H, prep, recfmt

log = logging.getLogger("eeg.hw")
LONG_H = 4.0
LINK_S, RELINK_S, TRAIN_S = 120.0, 20.0, 20.0
BASE_S, WIN_S, MEASURE_S, REACT_S, RELEASE_S = 4.0, 1.0, 5.0, 1.0, 5.0
EVERY_S = 0.25
IDLE_S = 600.0  # мастер ждёт человека дольше — проверка заканчивается сама
NO_LINK_S = 600.0  # связь не возвращается: плата разряжена или выключена
JUMP_S = 10.0  # студия не работала дольше: компьютер спал или завис
POINT_S = 60.0
MIN_FREE = 2 ** 30
KINDS = {"inputs": "Проверка входов", "a5p": "Проверка входа A5P", "link": "Проверка связи", "stability": "Длительный тест"}
CONFIRM = {"no_usb": "Плата работает от аккумулятора, кабель USB отсоединён", "no_body": "Электродов на теле нет"}
STATUS = {"complete": "", "stopped": "Остановлен вручную.", "interrupted": "Прерван: студия или компьютер выключились.", "no_link": "Связь с платой не вернулась за 10 минут.",
          "no_space": "Остановлен: на диске кончается место.", "writer": "Остановлен: запись на диск не удалась.", "idle": "Не закончен: 10 минут никто не продолжал."}
PREP = {"lever", "reseat"}  # шаги, перед которыми человек что-то делает с платой


class HwLab:
    def __init__(self, hub):
        self.hub = hub
        self.run: dict | None = None
        self.last: dict | None = None  # {id, error} последней законченной проверки
        self.rec = None
        self.win: deque = deque()
        self._at = 0.0
        self._task: asyncio.Task | None = None
        self.recovering = False

    # ---------------------------------------------------------------- допуск
    @property
    def active(self) -> bool:
        return self.run is not None or self.recovering

    def guard(self) -> None:
        """Проверка платы и любая другая работа с сигналом исключают друг друга."""
        if self.active:
            raise RuntimeError("идёт проверка платы: завершите её в разделе «Оборудование»")

    @staticmethod
    def file():
        return H.reports_dir() / "active.json"

    @staticmethod
    def raw_dir():
        return config.DATA_DIR / "hw_records"

    def start(self, kind: str, confirm: dict, pins: list[int] | None = None) -> None:
        hub, src = self.hub, self.hub.source
        if kind not in KINDS:
            raise ValueError("нет такой проверки")
        self.guard()
        if hub.recorder or hub.activity:
            raise RuntimeError("идёт запись или опыт: сначала завершите")
        if src is None or src.info.kind not in ("npg", "simulator"):
            raise RuntimeError("подключите плату")
        if not hub.live:
            raise RuntimeError("нет сигнала: подключите плату")
        if hub.paused:
            raise RuntimeError("сигнал на паузе: снимите паузу на экране «Сигнал»")
        train = bool(src.info.simulated)
        if src.info.n_channels != 6 and kind in ("inputs", "a5p"):
            raise RuntimeError(f"проверка рассчитана на 6 каналов, у платы {src.info.n_channels}")
        if not train:
            if (miss := [t for k, t in CONFIRM.items() if confirm.get(k) is not True]):
                raise ValueError("не подтверждено: " + "; ".join(miss))
            if (pw := prep.power_problems()):
                raise RuntimeError(" ".join(pw))
        hours = min(LONG_H, 1 / 60) if train else LONG_H
        total = {"stability": hours * 3600, "link": TRAIN_S if train else LINK_S}.get(kind, 0.0)
        need = H.disk_need(total, src.info.fs, src.info.n_channels, np.dtype(src.info.raw_dtype).itemsize)
        if (d := H.disk_problem(need, config.DATA_DIR)):
            raise RuntimeError(d)
        hub.prep = None  # электроды сняты: прежнее подтверждение подготовки больше не действует
        now = time.monotonic()
        self.last, self._at = None, now
        self.run = {"kind": kind, "training": train, "status": "running", "phase": "measure", "started_at": time.time(), "t0": now, "phase_at": now, "touched_at": now, "total_s": total, "hours": hours,
                    "emulated": bool(getattr(src, "emulated", False)),
                    "device": {"name": getattr(src, "device_name", None) or src.info.name, "battery": self._battery()}, "battery_start": self._battery(), "sessions": [],
                    "breaks": 0, "offline_s": 0.0, "off_at": None, "events": [], "counts": dict.fromkeys(("samples", "lost", "gaps", "uncertain", "dup", "ooo", "mal"), 0),
                    "timeline": [], "mark": [0, 0.0], "usb": False}
        if kind in ("inputs", "a5p"):
            todo = sorted({int(p) for p in pins if 0 <= int(p) < 6}) if pins and kind == "inputs" else list(range(6))
            self.run.update(todo=todo, results={}, base=None, base0=None, held=0.0, live_ch=None, wrong=None, attempts={}, fake_until=0.0)
            self._step(now)
        try:
            self._record(KINDS[kind])
        except Exception:
            self.run = None
            raise
        if kind == "stability":
            H.keep_awake(True)
        self._persist()

    def _battery(self):
        return getattr(self.hub.source, "battery_percent", None)

    def _record(self, title: str) -> None:
        self.rec = self.hub.start_recording(title=title, diagnostic=True, hw_root=self.raw_dir())
        self.run["sessions"].append(self.rec.id)

    def _persist(self) -> None:
        keep = ("kind", "training", "emulated", "started_at", "hours", "total_s", "device", "battery_start", "sessions", "breaks", "offline_s", "events", "timeline", "usb", "todo", "results", "base0")
        try:
            H.reports_dir().mkdir(parents=True, exist_ok=True)
            recfmt.atomic_write_json(self.file(), {**{k: self.run[k] for k in keep if k in self.run}, "battery": self._battery(), "at": time.time()})
        except (OSError, recfmt.WriterError):
            log.warning("ход проверки платы не сохранён")

    # ---------------------------------------------------------------- шаги касаний
    def _step(self, now: float) -> None:
        """Следующий вход или шаг; больше нечего проверять — сохранение."""
        r = self.run
        if r["kind"] == "inputs":
            left = [p for p in r["todo"] if str(p) not in r["results"]]
            step, pin = (str(left[0]), left[0]) if left else (None, None)
        else:
            step = H.a5p_next({k: v["verdict"] for k, v in r["results"].items()})
            pin = H.A5P_PIN.get(step, 5)
        if step is None and r["kind"] == "inputs" and any(not v["responds"] for v in r["results"].values()):
            return self._phase("review", now)  # можно повторить любой вход; отчёт сохранится и сам
        r["step"], r["pin"] = step, pin
        if step is None:
            return self._end("complete")
        self._phase("ready" if step in PREP else "touch" if r["base"] else "base", now)

    def _phase(self, name: str, now: float) -> None:
        r = self.run
        r.update(phase=name, phase_at=now, held=0.0, wrong=None)
        if name == "base":
            self.win.clear()

    def _judge(self, seconds: float, now: float) -> None:
        r = self.run
        x = self._window(seconds)
        if x is None:  # был разрыв: окно ещё набирается
            return
        v = H.judge_touch(r["base"], H.measure(x, self.hub.source.info.fs, self.hub.source.info.adc_max), r["pin"])
        k = r["step"]
        r["attempts"][k] = r["attempts"].get(k, 0) + 1
        r["results"][k] = {**v, "step": k, "attempts": r["attempts"][k]}
        r["touched_at"] = now
        self._phase("release", now)
        self._persist()

    def act(self, do: str, pin: int | None = None) -> None:
        r, now = self.run, time.monotonic()
        if r is None or r["phase"] == "saving":
            raise RuntimeError("проверка уже закончена")
        r["touched_at"] = now
        touch = r["kind"] in ("inputs", "a5p")
        if do == "no_reaction" and touch and r["phase"] == "touch":
            self._phase("measure", now)
        elif do == "ready" and touch and r["phase"] == "ready":
            if not self.hub.live:
                raise RuntimeError("плата ещё не на связи: подождите")
            self._phase("base", now)
        elif do == "skip" and touch and r["phase"] in ("touch", "ready", "base", "measure") and (r["kind"] == "inputs" or r["step"] in PREP):
            r["results"][r["step"]] = {"channel": r["pin"] + 1, "pin": H.PINS[r["pin"]], "step": r["step"], "verdict": "skipped", "result": H.VERDICT["skipped"], "responds": False, "note": ""}
            self._step(now)
        elif do == "repeat" and r["kind"] == "inputs" and pin is not None and str(pin) in r["results"]:
            del r["results"][str(pin)]
            r["step"], r["pin"] = str(pin), pin
            self._phase("touch" if r["base"] else "base", now)
        elif do == "repeat" and r["kind"] == "a5p" and r["results"]:
            r["results"].popitem()
            self._step(now)
        elif do == "save" and r["phase"] == "review":
            self._end("complete")
        elif do == "fake" and touch and r["training"]:
            r["fake_until"] = now + 3.0
        elif do == "skip" and r["kind"] == "link" and r["phase"] in ("off", "on"):
            self._end("complete")
        else:
            raise RuntimeError("сейчас это действие недоступно")

    def stop(self) -> None:
        if self.run is None:
            raise RuntimeError("проверка не идёт")
        if self.run["phase"] != "saving":
            self._end("stopped")

    # ---------------------------------------------------------------- поток (вызывает хаб)
    def on_pull(self, res, now: float) -> None:
        r = self.run
        if r is None or r["phase"] == "saving":
            return
        c = r["counts"]
        c["lost"] += res.lost
        c["dup"] += res.duplicates
        c["ooo"] += res.out_of_order
        c["mal"] += res.malformed
        c["gaps"] += len(res.gaps)
        c["uncertain"] += sum(not g.certain for g in res.gaps)
        c["samples"] += res.samples.shape[0]
        if "base" not in r or not len(res.samples):
            return
        x = res.samples
        if now < r["fake_until"]:  # учебная проверка: изображённое касание
            x = np.array(x, float)
            k = np.arange(c["samples"] - len(x), c["samples"])
            x[:, r["pin"]] += 300 * np.sin(2 * np.pi * 50 * k / self.hub.source.info.fs)
        if res.gaps:
            self.win.clear()  # окно не пересекает разрыв
        self.win.append(x)
        n = sum(len(b) for b in self.win)
        while n - len(self.win[0]) >= BASE_S * self.hub.source.info.fs:
            n -= len(self.win.popleft())

    def _window(self, seconds: float):
        need = int(seconds * self.hub.source.info.fs)
        x = np.concatenate(self.win) if self.win else np.zeros((0, 6))
        return x[-need:] if len(x) >= need else None

    async def tick(self, now: float) -> None:
        r = self.run
        if r is None or r["phase"] == "saving" or now - self._at < EVERY_S:
            return
        dt, self._at = now - self._at, now
        if dt > JUMP_S:
            r["events"].append({"at_s": round(now - r["t0"] - dt, 1), "kind": "sleep", "s": round(dt, 1)})
        self._track_link(now, dt)
        if self.rec is not None and self.hub.recorder is not self.rec:
            return self._end("writer")
        {"stability": self._tick_long, "link": self._tick_link}.get(r["kind"], self._tick_touch)(now)
        if self.run is not None:
            slow = r["kind"] in ("stability", "link")
            if not slow or now - r.get("sent", 0) >= 1 or r["phase"] == "saving":
                r["sent"] = now
                await self.hub.broadcast({"type": "hw", **self.public(slim=True)})

    def _track_link(self, now: float, dt: float) -> None:
        r = self.run
        if not self.hub.live:
            if r["off_at"] is None:
                r["off_at"] = max(self.hub.last_data, r["phase_at"] if r["phase"] in ("off", "on") else r["t0"])
                if r["phase"] not in ("off", "on", "ready"):  # там плату выключают по просьбе студии
                    r["breaks"] += 1
                r["events"].append({"at_s": round(r["off_at"] - r["t0"], 1), "kind": "lost", "battery": self._battery()})
                r["_off0"] = r["offline_s"]
                self._persist()
            r["offline_s"] = r["_off0"] + now - r["off_at"]
        elif r["off_at"] is not None:
            r["events"].append({"at_s": round(now - r["t0"], 1), "kind": "restored", "s": round(now - r["off_at"], 1)})
            r["offline_s"] = r["_off0"] + now - r["off_at"]
            r["off_at"] = None
            self._persist()

    def _tick_touch(self, now: float) -> None:
        r, fs = self.run, self.hub.source.info.fs
        if now - r["touched_at"] > IDLE_S:
            return self._end("complete" if r["phase"] == "review" else "idle")
        p, t = r["phase"], now - r["phase_at"]
        if not self.hub.live:
            r["live_ch"] = None
            if p in ("touch", "measure", "release", "base"):  # после перерыва всё измеряется заново
                self._phase("base", now)
            return
        x = self._window(WIN_S)
        if x is None:
            return
        cur = H.measure(x, fs, self.hub.source.info.adc_max)
        base = r["base"]
        r["live_ch"] = [{"x": H.touch_ratio(base[c], cur[c]) if base else None, "rail": cur[c]["rail_pct"] >= H.TOUCH_RAIL, "hit": bool(base) and H.reacts(base[c], cur[c])} for c in range(6)]
        if p == "base":
            if (b := self._window(BASE_S)) is not None and t >= BASE_S:
                r["base"] = H.measure(b, fs, self.hub.source.info.adc_max)
                r["base0"] = r["base0"] or r["base"]
                self._phase("touch", now)
        elif p == "touch":
            hit = r["live_ch"][r["pin"]]["hit"]
            r["held"] = r["held"] + EVERY_S if hit else 0.0
            others = [H.PINS[c] for c in range(6) if c != r["pin"] and r["live_ch"][c]["hit"]]
            r["wrong"] = others[0] if others and not hit else None
            if r["held"] >= REACT_S:
                self._judge(WIN_S, now)
        elif p == "measure" and t >= MEASURE_S:
            self._judge(BASE_S, now)
        elif p == "release":
            if t >= 1 and (not r["live_ch"][r["pin"]]["hit"] or t >= RELEASE_S):
                self._step(now)

    def _tick_link(self, now: float) -> None:
        r = self.run
        p, t = r["phase"], now - r["phase_at"]
        if p == "measure" and t >= r["total_s"] + 1:
            self._close_rec()
            if r["training"]:  # у симулятора нет выключателя
                return self._end("complete")
            r["touched_at"] = now
            self._phase("off", now)
        elif p == "off" and not self.hub.live:
            self._phase("on", now)
        elif p == "on" and self.hub.live:
            try:
                self._record("Связь после переподключения")
            except RuntimeError:
                return
            self._phase("measure2", now)
        elif p == "measure2" and t >= RELINK_S + 1:
            self._end("complete")
        elif p in ("off", "on") and now - r["touched_at"] > IDLE_S:
            self._end("idle")

    def _tick_long(self, now: float) -> None:
        r = self.run
        t = now - r["t0"]
        m0, off0 = r["mark"]
        if t // POINT_S > len(r["timeline"]) or t >= r["total_s"]:
            span = max(1e-3, t - (r["timeline"][-1]["t_s"] if r["timeline"] else 0.0))
            fs, lost = self.hub.source.info.fs, r["counts"]["lost"] - m0
            off = min(span, r["offline_s"] - off0)
            r["timeline"].append({"t_s": round(t, 1), "loss_pct": round(min(100.0, 100 * (lost + off * fs) / (span * fs)), 3), "offline_s": round(off, 1), "battery": self._battery()})
            r["mark"] = [r["counts"]["lost"], r["offline_s"]]
            while len(r["timeline"]) < t // POINT_S:  # компьютер спал: пропущенные минуты остаются пустыми, а не нулевыми
                r["timeline"].insert(-1, {"t_s": round(len(r["timeline"]) * POINT_S, 1), "loss_pct": None, "offline_s": None, "battery": None})
            self._persist()
            if not r["training"] and prep.board_on_usb():
                r["usb"] = True
            if shutil.disk_usage(config.DATA_DIR).free < MIN_FREE:
                return self._end("no_space")
        if t >= r["total_s"]:
            self._end("complete")
        elif r["off_at"] is not None and now - r["off_at"] >= NO_LINK_S:
            self._end("no_link")

    # ---------------------------------------------------------------- завершение
    def _close_rec(self) -> None:
        if self.rec is not None and self.hub.recorder is self.rec:
            self.hub.stop_recording()
        self.rec = None

    def _end(self, status: str) -> None:
        r = self.run
        r.update(status=status, phase="saving", battery_end=self._battery(), elapsed=time.monotonic() - r["t0"])
        self._task = asyncio.get_running_loop().create_task(self._finish(r))

    async def _finish(self, r: dict) -> None:
        done = self.hub.background_begin()
        try:
            await self.hub.broadcast({"type": "hw", **self.public(slim=True)})
            self._close_rec()
            p = await asyncio.to_thread(build_report, r)
            self.last = {"id": p.stem, "error": None}
            self.file().unlink(missing_ok=True)
        except Exception as e:  # отчёт не построен: ход и запись остаются, следующий запуск попробует снова
            log.exception("отчёт о проверке платы не сохранён")
            self.last = {"id": None, "error": str(e) if isinstance(e, H.NotReady) else "отчёт не сохранён: подробности в журнале data/server.log"}
        finally:
            done()
            if r["kind"] == "stability":
                H.keep_awake(False)
            self.hub.prep = None
            self.run = None
            await self.hub.broadcast({"type": "hw", **self.public()})

    def recover(self) -> None:
        """Проверка, оборванная вместе со студией: частичный отчёт с честной пометкой. Вызывается при запуске, в фоне."""
        self.recovering = True
        try:
            r = json.loads(self.file().read_text("utf-8"))
            for sid in r["sessions"]:
                d = self.raw_dir() / sid
                if d.is_dir() and json.loads((d / "meta.json").read_text("utf-8")).get("status") == "recording":
                    recfmt.recover(d)
            p = build_report({**r, "status": "interrupted", "battery_end": r.get("battery")})
            self.last = {"id": p.stem, "error": None}
            self.file().unlink(missing_ok=True)
        except Exception:
            log.exception("прерванная проверка платы не восстановлена")
            try:
                recfmt.replace_retry(self.file(), H.reports_dir() / f"broken-{int(time.time())}.txt")  # не повторять при каждом запуске, но сохранить
            except OSError:
                pass
        finally:
            self.recovering = False

    # ---------------------------------------------------------------- для страницы
    def public(self, slim: bool = False) -> dict:
        r = self.run
        if r is None:
            return {"run": None, "last": self.last, "recovering": self.recovering}
        now = time.monotonic()
        keep = ("kind", "training", "status", "phase", "total_s", "started_at", "device", "battery_start", "breaks", "counts", "step", "pin", "wrong", "live_ch", "results", "todo", "usb")
        out = {k: r[k] for k in keep if k in r}
        out.update(elapsed_s=round(r.get("elapsed", now - r["t0"]), 1), phase_s=round(now - r["phase_at"], 1), offline_s=round(r["offline_s"], 1), live=self.hub.live, battery=self._battery(), points=len(r["timeline"]))
        if "held" in r:
            out["held"] = min(1.0, r["held"] / REACT_S)
        if not slim:
            out.update(timeline=r["timeline"], events=r["events"][-20:])
        return {"run": out, "last": self.last}


# ---------------------------------------------------------------- отчёт
def build_report(r: dict):
    """Отчёт того же вида, что пишет служебная диагностика, с добавлением хода проверки и контрольных сумм."""
    train, kind = bool(r["training"]), r["kind"]
    dirs = [HwLab.raw_dir() / s for s in r["sessions"]]
    a = [H.analyse(d, training=train) for d in dirs if (d / "meta.json").is_file()]
    full = r["status"] == "complete"
    head = {"device": r["device"], "status": r["status"], "status_text": STATUS[r["status"]], "complete": full, "units": "отсчёты АЦП; мкВ и усиление не измерялись",
            "confirmed": None if train else list(CONFIRM.values()), "recordings": [H.recording_hash(d) for d in dirs if d.is_dir()]}
    if kind == "inputs":
        rows = [r["results"][k] for k in sorted(r.get("results") or {}) if r["results"][k]["verdict"] != "skipped"]
        data = {"gates": ["HW-00", "HW-03"], "base": r.get("base0") or [], "inputs": rows, "tested_pins": [H.PINS[p] for p in r.get("todo", range(6))],
                "thresholds": {"yes_x50hz": H.TOUCH_YES, "no_x50hz": H.TOUCH_NO, "min_mains_adc": H.TOUCH_MIN, "rail_pct": H.TOUCH_RAIL}, "stream": a}
        if full and len(rows) < len(data["tested_pins"]):
            data.update(complete=False, status_text="Проверены не все входы.")
    elif kind == "a5p":
        res, base = r.get("results") or {}, r.get("base0") or []
        free = None
        if base:
            med = lambda k: round(float(np.median([c[k] for c in base[:5]])), 2)  # noqa: E731
            free = {"a5p": base[5], "neighbours_median": {"rms_adc": med("rms_adc"), "mains_adc": med("mains_adc")}, "quiet": 6 in H.quiet_channels({"channels": base})}
        data = {"gates": ["HW-00", "HW-03"], "base": base, "free_input": free, "steps": list(res.values()),
                "conclusion": H.a5p_conclusion({k: v["verdict"] for k, v in res.items()}) if full else {"verdict": "unclear", "title": "Проверка A5P не закончена", "can": [], "cannot": ["Исправен ли A5P."], "next": "Повторите проверку."}, "stream": a}
    elif kind == "link":
        first, again = (a + [None, None])[:2]
        checks = H.check_stream(first, r["total_s"]) if first else {}
        if again:
            checks.update({"обрыв связи замечен приложением": True, "после переподключения поток идёт": again["n_samples"] > 0 and again["malformed"] == 0})
        data = {"gates": ["HW-00", "HW-01"], "first": first, "after_reconnect": again, "reconnect_tested": bool(again), "checks": checks, "quiet_channels": H.quiet_channels(first) if first and first["channels"][0]["rms_adc"] is not None and len(first["channels"]) > 1 else []}
    else:
        got = sum(min(x["duration_s"], x["signal_s"]) for x in a)
        checks = {**H.check_stability(a, r["hours"], r["breaks"]), "USB не подключали": not r["usb"]}
        data = {"gates": ["HW-02"], "hours_requested": round(r["hours"], 4), "hours_recorded": round(got / 3600, 3), "parts": a, "checks": checks, "breaks": r["breaks"], "offline_s": round(r["offline_s"], 1)}
    if train:
        data.pop("checks", None)
    tail = {"battery_start": r["battery_start"], "battery_end": r.get("battery_end"), "breaks": r["breaks"], "events": r["events"], "timeline": r["timeline"]}
    return H.save_report(kind, {**head, **data, **{k: v for k, v in tail.items() if k not in data}}, training=train, emulated=bool(r.get("emulated")))


def register(app, hub, body, bad) -> None:
    hw = hub.hw

    def start_recovery() -> None:
        hw.recovering = hw.file().is_file()  # до первого запроса: новая проверка затёрла бы ход прерванной
        if hw.recovering:
            app.state.hw_task = asyncio.get_running_loop().create_task(asyncio.to_thread(hw.recover))
    app.state.hw_start = start_recovery

    def _reports() -> list[dict]:
        return [{"id": i, **H.describe(d)} for i, d in H.load_reports()]

    @app.get("/api/hw")
    async def hw_state():
        def work():
            reps = H.load_reports()
            return {"reports": [{"id": i, **H.describe(d)} for i, d in reps], "forecast": H.battery_forecast(hw._battery(), LONG_H, [d for _, d in reps]),
                    "disk": H.disk_problem(H.disk_need(LONG_H * 3600, 500, 6, 2), config.DATA_DIR), "usb": prep.board_on_usb(), "power": prep.laptop_power()}
        config.ensure_dirs()
        return {**await asyncio.to_thread(work), **hw.public(), "confirm": [{"id": k, "text": t} for k, t in CONFIRM.items()], "long_h": LONG_H, "yes": H.TOUCH_YES, "no": H.TOUCH_NO}

    def _do(fn):
        try:
            fn()
        except ValueError as e:
            bad(str(e))
        except RuntimeError as e:
            bad(str(e)[:1].upper() + str(e)[1:], 409)
        return hw.public()

    @app.post("/api/hw/start")
    async def hw_start(request: Request):
        d = await body(request)
        c, pins = d.get("confirm"), d.get("pins")
        if pins is not None and not (isinstance(pins, list) and pins and all(isinstance(p, int) and 0 <= p < 6 for p in pins)):
            bad("входы: числа от 0 до 5")
        return _do(lambda: hw.start(str(d.get("kind", "")), c if isinstance(c, dict) else {}, pins))

    @app.post("/api/hw/act")
    async def hw_act(request: Request):
        d = await body(request)
        return _do(lambda: hw.act(str(d.get("do", "")), d.get("pin") if isinstance(d.get("pin"), int) else None))

    @app.post("/api/hw/stop")
    async def hw_stop():
        return _do(hw.stop)

    def _find(rid: str) -> dict:
        d = next((d for i, d in H.load_reports() if i == rid), None)
        if d is None:
            bad("нет такого отчёта", 404)
        return d

    @app.get("/api/hw/reports/{rid}")
    async def hw_report(rid: str):
        d = await asyncio.to_thread(_find, rid)
        ok = None if "content_sha256" not in d else H.content_hash(d) == d["content_sha256"]
        return {"id": rid, "report": d, "line": H.describe(d), "intact": ok}

    @app.get("/api/hw/reports/{rid}/file")
    async def hw_report_file(rid: str):
        await asyncio.to_thread(_find, rid)  # только имя из списка: путь наружу не передать
        return FileResponse(H.reports_dir() / f"{rid}.json", media_type="application/json", filename=f"{rid}.json")
