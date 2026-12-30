"""Нейрофидбэк вживую: демонстрация без записи и онлайн-решения проверки. Лампа — рисунок в студии: ни полигон, ни действия Windows отсюда не вызываются."""
from __future__ import annotations

import asyncio
import time
import uuid

import numpy as np
from fastapi import Request

from . import config, nf_lab, prep, storage, voice
from . import neurofeedback as N
from .sources.simulator import Simulator

DEMO_S, LEAD_S = 600, 15.0
MODES = ("own", *N.PRESETS)


class NfLive:
    def __init__(self, hub):
        self.hub, self.clock = hub, time.monotonic
        self.reset()

    def reset(self) -> None:
        self.mode, self.live, self.preset, self.stamp = None, None, None, None  # mode: None | demo | check
        self.why, self.last, self.level_sent = "", 0, False
        self.trial: dict | None = None
        self.base: tuple | None = None
        self.lead: list[dict] = []
        self.out: dict = {}
        self.w = self.lim = None

    # ---------- демонстрация ----------
    async def demo(self, what: str) -> dict:
        from .hub import PrepRequired
        hub = self.hub
        if what not in MODES:
            raise ValueError("нет такого варианта")
        if hub.activity or hub.recorder or hub.mi:
            raise RuntimeError("сначала завершите опыт или запись")
        if hub.source is not None and hub.source.info.device_id and hub.source.info.kind != "npg":
            raise RuntimeError("Живая лампа пока работает только с платой NPG Lite или симулятором.")
        if hub.source is None or hub.source.info.kind == "replay" or not hub.live:
            raise RuntimeError("нужен живой сигнал")
        p = nf_lab.protocol(nf_lab.CALIB)
        setup = hub.require_prep(p)
        if setup is None:
            raise PrepRequired("Сначала подключите электроды.", p.id)
        model = None
        if what == "own":
            s = await asyncio.to_thread(nf_lab.state, setup["montage_id"], hub.playground.kind())
            if not s["calib"]:
                raise ValueError(s["why"])
            model = s["calib"]["model"]
        if hub.activity or hub.recorder:
            raise RuntimeError("сначала завершите опыт или запись")
        hub.playground.stop()
        self.reset()
        self.mode, self.what, self.model, self.ch, self.names = "demo", what, model, list(setup["channels"]), list(setup["names"])
        self.key, self.ends, self.from_total = (hub.source, config.ACTIVE_PROFILE_ID), self.clock() + DEMO_S, hub.total
        if model:
            self.live = N.Live(model, True)
        else:
            self.preset = N.Preset(what)
        return self.state()

    def stop(self, why: str = "") -> None:
        if self.mode == "demo" and isinstance(self.hub.source, Simulator):
            self.hub.source.set_task(None)
        self.reset()
        self.why = why

    def sim(self, on: bool) -> None:
        """Синтетика: симулятор «выполняет» задание, найденное в калибровке."""
        if self.mode != "demo" or not isinstance(self.hub.source, Simulator):
            raise RuntimeError("это доступно только на симуляторе")
        self.hub.source.set_task((self.model["on"] if on else self.model["off"]) if self.model else (N.COUNT if on else None))

    # ---------- проверка ----------
    def run(self, stamp: dict, exp: dict, setup: dict) -> None:
        """Начало записи проверки. Модель берётся только из паспорта."""
        self.reset()
        m = stamp["model"]
        self.mode, self.stamp, self.model, self.ch, self.names = "check", stamp, m, list(setup["channels"]), list(setup["names"])
        self.settle = max(N.REACT_S, voice.skip_s(exp, 0.0))
        self.live, self.from_total, self.ends_at = N.Live(m, False), self.hub.total, []

    def hidden(self) -> bool:
        return bool(self.trial and self.trial["trial"] >= self.stamp["feedback"])

    def on_event(self, ev: dict) -> None:
        """Событие движка опыта. Ошибка записи поднимается наверх: hub останавливает опыт."""
        if self.mode != "check":
            return
        if ev["kind"] == "segment_start" and ev["phase"] == "cue":
            self._level()
            self.live.begin()
            self.trial = {"trial": ev["trial"], "cls": ev["class_id"], "at": self.hub.total, "cut": False}
            if isinstance(self.hub.source, Simulator):
                self.hub.source.set_task(self.model["on"] if ev["class_id"] == N.UP else self.model["off"])
        elif ev["kind"] == "segment_end" and ev["phase"] == "cue" and self.trial:
            out = None if self.trial["cut"] else self.live.decide()
            self._note("decision", self.trial["trial"], {"log": [list(q) for q in self.live.log], "out": out, "hidden": self.hidden(), "broken": self.trial["cut"]})
            self.trial = None
            self.live.begin()
        elif ev["kind"] in ("finished", "aborted"):
            self.reset()

    def _level(self) -> None:
        if not self.level_sent:
            self.live.freeze_level()
            self.level_sent = True
            self._note("level", -1, {"level": self.live.level, "ends": self.ends_at})

    def _note(self, phase: str, trial: int, payload: dict) -> None:
        if self.hub.recorder:
            self.hub.recorder.add_event({"kind": "nf", "phase": phase, "trial": trial, "class_id": None, "label": "", "event_id": uuid.uuid4().hex, "run_id": self.hub.run_id,
                                         "schema_version": 2, "provenance": "decoder", "label_source": "system", "payload": payload})

    # ---------- шаг ----------
    def _trouble(self, n: int) -> str | None:
        hub = self.hub
        if not hub.live:
            return "нет связи"
        if hub.paused:
            return "пауза"
        if hub._fresh < n:
            return "жду непрерывный сигнал"
        x, top = hub.raw_buf[-n:, self.ch], hub.source.info.adc_max
        if np.ptp(x, axis=0).min() < 1e-9:
            return "канал молчит, проверьте провод"
        if top and ((x <= 2) | (x >= top - 2)).mean(axis=0).max() > 0.01:
            return "сигнал упирается в предел, прижмите электроды"
        if hub.on_board and any(prep.is_empty(hub.raw_buf[-n:, c], hub.source.info.fs) for c in self.ch):
            return "электрод не чувствует тело, прижмите его"
        return None

    def _own_level(self, w: dict) -> bool:
        """Первые секунды: обычный уровень полос и помех именно сейчас. True — ещё копится."""
        if self.base is None:
            self.lead.append(w)
            if len(self.lead) * N.STEP_S < LEAD_S:
                return True
            s = {k: np.stack([q[k] for q in self.lead]) for k in w}
            self.base = (np.median(s["feat"], axis=0), np.maximum(s["feat"].std(axis=0), 0.2))
            self.lim = self.model["limits"] if self.model else N.limits(s, self.names)
            if self.mode == "demo" and self.live:
                self.live.freeze_level()
        return False

    def advance(self) -> bool:
        """Один шаг. False — передавать нечего."""
        hub = self.hub
        if self.mode is None:
            return False
        if self.mode == "demo":
            if self.key != (hub.source, config.ACTIVE_PROFILE_ID):
                return self.stop("Источник или участник сменился.") or True
            if hub.activity or hub.recorder:
                return self.stop("Начался опыт или запись.") or True
            if hub.on_board and hub.prep_montage() is None:
                return self.stop("Подготовка больше не действует: проверьте подключение.") or True
            if self.clock() > self.ends:
                return self.stop("Прошло десять минут. Отдохните и начните снова.") or True
        fs = hub.source.info.fs
        n = int(N.WIN_S * fs)
        if (bad := self._trouble(n)):
            if self.trial:  # что делал человек во время обрыва, неизвестно
                self.trial["cut"] = True
            self.out = self.live.lost(bad) if self.live else {"state": "lost", "bad": bad, "lamp": False, "bright": 0.0, "z": None}
            return True
        if hub.total - self.last < N.STEP_S * fs * 0.9:
            return False
        self.last = hub.total
        x = hub.raw_buf[-n:, self.ch].astype(float)
        w = {k: v[0] for k, v in N.measure(x[None], fs).items()}
        if self.mode == "check":
            at = hub.recorder.n if hub.recorder else hub.total  # номер отсчёта в записи: по нему отчёт повторит решение
            lead = not self.level_sent
            if lead and hub.total - n < self.from_total:
                return False
            k = len(self.live.lead or [])
            self.out = self.live.step(w, at, bool(self.trial) and hub.total - n >= self.trial["at"] + self.settle * fs)
            if lead and len(self.live.lead) > k:
                self.ends_at.append(at)
            if lead:
                self._own_level(w)
            self.w = w
            return True
        self.w = w
        if self._own_level(w):
            self.out = {"state": "wait", "bad": None, "lamp": False, "bright": 0.0, "z": None}
        elif self.live:
            self.out = self.live.step(w, hub.total)
        else:
            c = N.controlled(self.names)[0]
            self.out = self.preset.step(x[:, c], fs, hub.total / fs, N.why(w, self.lim, self.names))
        return True

    def state(self) -> dict:
        """Для экрана. В заданиях без обратной связи показатель и лампа на страницу не уходят совсем."""
        if self.mode is None:
            return {"mode": None, "why": self.why}
        o, m = self.out or {"state": "wait", "bad": None, "lamp": False, "bright": 0.0, "z": None}, self.model
        out = {"mode": self.mode, "state": o["state"], "bad": o["bad"], "simulated": isinstance(self.hub.source, Simulator), "names": self.names}
        lim = self.model["limits"] if self.model else self.lim
        if self.w and lim:
            out["guard"] = {k: None if (v := N.gauge(self.w, lim, self.names, q)) is None else round(v, 2) for k, q in (("muscle", "hf"), ("move", "slow"), ("eyes", "fa"))}
        if self.mode == "check":
            out["hidden"] = self.hidden() or bool(self.trial is None and self.level_sent and self.last_trial_hidden())
            if out["hidden"] or not self.trial:
                return out
        if self.base is not None:
            out["bands"] = np.round(np.clip((self.w["feat"] - self.base[0]) / self.base[1], -4, 4), 2)[:, :len(N.BANDS)].tolist()
        elif self.mode == "demo":
            out["left"] = round(max(0.0, LEAD_S - len(self.lead) * N.STEP_S), 1)
        out.update(lamp=o["lamp"], bright=round(o["bright"], 3), z=None if o["z"] is None else round(o["z"], 3))
        if self.live:
            g = m["gap"]
            out.update(what="own", name=N.NAMES[m["feat"]], channel=m["channel"], up=m["sign"] > 0, on=N.TASKS[m["on"]], off=N.TASKS[m["off"]],
                       cut=round(self.live.cut, 3), lo=round(self.live.cut - g, 3), hi=round(self.live.cut + g, 3))
        else:
            q = N.PRESETS[self.what]
            out.update(what=self.what, name="Доля 12–30 Гц", channel=self.names[N.controlled(self.names)[0]], cut=q["cut"], lo=0.0, hi=round(2 * q["cut"], 2), author=q["author"], about=q["about"], warn=N.PRESET_WARN)
        return out

    def last_trial_hidden(self) -> bool:
        r = self.hub.runner
        return bool(r and not r.finished and r.segments[min(r.idx, len(r.segments) - 1)].trial >= self.stamp["feedback"])

    async def tick(self) -> None:
        if self.advance():
            await self.hub.broadcast({"type": "nf", **self.state()})


def register(app, hub, body, bad, bg) -> None:
    async def run(fn):
        try:
            r = fn()
            r = await r if asyncio.iscoroutine(r) else r
        except ValueError as e:
            bad(str(e))
        except RuntimeError as e:
            bad(str(e), 409)
        await hub.broadcast({"type": "nf", **hub.nf.state()})
        return r

    @app.get("/api/nf/state")
    async def nf_state(montage: str = ""):
        p = nf_lab.protocol(nf_lab.CALIB)
        ms = nf_lab.guides.montages_for(p)
        now = hub.prep_montage()
        m = montage or (now.id if now and now.id in {x.id for x in ms} else "")
        if m and m not in {x.id for x in ms}:
            bad("нет такой схемы подключения", 404)
        kind, mid = hub.playground.kind(), m or ms[0].id
        s = await bg(lambda: nf_lab.state(mid, kind))
        if kind == "simulator" and now is None:  # плату ещё не включили, работает фоновый симулятор: пройденное с платой остаётся видно
            real = await bg(lambda: nf_lab.state(mid, "device"))
            s = real if real["calib"] or real["checks"] else s
        return {**s, "ready": bool(now and now.id == s["montage"]), "live": hub.nf.state(), "names": N.NAMES, "tasks": N.TASKS, "calib_protocol": p.id, "check_protocol": nf_lab.protocol(nf_lab.CHECK).id,
                "presets": [{"id": k, **{q: v[q] for q in ("title", "author", "url", "about")}} for k, v in N.PRESETS.items()], "warn": N.PRESET_WARN}

    @app.post("/api/nf/demo")
    async def nf_demo(request: Request):
        d = await body(request)
        return await run(lambda: hub.nf.demo(str(d.get("what", ""))))

    @app.post("/api/nf/stop")
    async def nf_stop():
        if hub.nf.mode == "check":
            bad("идёт проверка: завершите её кнопкой на экране опыта", 409)
        return await run(lambda: hub.nf.stop() or {"ok": True})

    @app.post("/api/nf/sim")
    async def nf_sim(request: Request):
        d = await body(request)
        return await run(lambda: hub.nf.sim(bool(d.get("on"))) or {"ok": True})
