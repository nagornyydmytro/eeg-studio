"""Единый движок экспериментов: план испытаний, таймлайн, метки, пауза.

Любой протокол из library.PROTOCOLS исполняется одним и тем же кодом.
Время сегментов — монотонные часы сервера; в запись и разметку окон метка фазы
привязывается к номеру отсчёта потока в хабе в момент segment_start/end.
Задержка BLE (АЦП→уведомление) и задержка отрисовки стимула в браузере здесь не компенсируются
(на плате не измерены); при первом подключении сверять поток с официальным Chords-Web.
"""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from . import tasks
from .library import SPEECH_LOCK, BY_ID, Protocol

# Фазы, в которых выполняется анализируемая задача (метка класса идёт в обучающие окна).
# cue — классические протоколы; imagine — парадигма «мысленные образы». show и delay в окна не попадают никогда.
TASK_PHASES = ("cue", "imagine")
HIDDEN_PHASES = ("delay", "imagine")  # здесь участнику (и любому клиенту) метка класса не раскрывается


@dataclass
class Segment:
    phase: str  # prep | cue | rest | show | delay | imagine | break | done
    dur: float
    trial: int = -1
    class_id: str | None = None
    label: str = ""
    cue: str = ""
    shown: str | None = None  # какой образ разрешено рисовать на экране в эту фазу (None — только крестик)
    item: dict | None = None  # испытание задания (tasks.py): стимул, верный ответ, блок


def balanced_order(class_ids: list[str], per_class: int, rng: random.Random) -> list[str]:
    """Случайный сбалансированный порядок: блоки, где каждый класс по одному разу, без длинных повторов."""
    order: list[str] = []
    for _ in range(per_class):
        block = list(class_ids)
        rng.shuffle(block)
        # запрет повтора на стыке только при трёх и более классах: для двух классов он делает порядок строгим ABAB
        tries = 0
        while order and len(class_ids) > 2 and block[0] == order[-1] and tries < 10:
            rng.shuffle(block)
            tries += 1
        order.extend(block)
    return order


def rare_order(class_ids: list[str], rare: dict, total: int, rng: random.Random) -> list[str]:
    """Редкий стимул среди частых: доля rare от total, ряд начинается с частых, между редкими не меньше двух частых (если хватает)."""
    common = [c for c in class_ids if c not in rare]
    odd = [c for c, share in rare.items() for _ in range(max(1, round(total * share)))]
    rng.shuffle(odd)
    n = max(0, total - len(odd))
    gap = min(2, n // len(odd))
    before = [gap] * len(odd) + [0]  # сколько частых перед каждым редким и в конце
    for _ in range(n - gap * len(odd)):
        before[rng.randrange(len(before))] += 1
    out: list[str] = []
    for i, k in enumerate(before):
        out += [rng.choice(common) if len(common) > 1 else common[0] for _ in range(k)] + odd[i:i + 1]
    return out


def _imagery_timeline(p: Protocol, rng: random.Random, o: dict) -> list[Segment]:
    """Отдых -> подсказка (show) -> случайная пауза (delay) -> представление (imagine) -> отдых.

    Экран в паузе и в представлении одинаков для всех классов (крестик); только у класса с task=perception
    образ остаётся на экране. Подсказка и пауза в обучающие окна не входят.
    """
    per_class = int(o.get("trials_per_class", p.trials_per_class))
    task_s = float(o.get("cue_s", p.cue_s))
    rest_s = float(o.get("rest_s", p.rest_s))
    jitter = float(o.get("rest_jitter", p.rest_jitter))
    show_s = float(o.get("show_s", p.show_s))
    delay_s = float(o.get("delay_s", p.delay_s))
    djit = float(o.get("delay_jitter", p.delay_jitter))
    prep = float(o.get("prep_s", p.prep_s))
    by = {c.id: c for c in p.classes}
    order = balanced_order(list(by), per_class, rng)
    segs = [Segment("prep", prep, label="Приготовьтесь", cue="Приготовьтесь")]
    for i, cid in enumerate(order):
        c = by[cid]
        segs.append(Segment("rest", max(0.5, rest_s + rng.uniform(-jitter, jitter)), trial=i, label="Отдых", cue="Отдых"))
        segs.append(Segment("show", show_s, trial=i, class_id=cid, label=c.label, cue=c.cue, shown=cid))
        segs.append(Segment("delay", max(0.3, delay_s + rng.uniform(-djit, djit)), trial=i, class_id=cid, label="Крестик", cue="+"))
        segs.append(Segment("imagine", task_s, trial=i, class_id=cid, label="Крестик", cue="+",
                            shown=cid if c.task == "perception" else None))
    segs.append(Segment("rest", 1.5, trial=len(order), label="Отдых", cue="Отдых"))
    segs.append(Segment("done", 0.0, label="Готово", cue="Готово"))
    return segs


LIMITS = {"trials_per_class": (1, 400), "cue_s": (0.05, 600), "rest_s": (0, 600), "rest_jitter": (0, 60), "show_s": (0.05, 60), "delay_s": (0, 60),
          "delay_jitter": (0, 60), "prep_s": (0, 600), "break_s": (0, 120), "practice": (0, 1)}


def check_overrides(o: dict) -> dict:
    """Числа вне пределов (в том числе NaN/inf) отклоняются до создания эксперимента."""
    for k, (lo, hi) in LIMITS.items():
        if k in o:
            try:
                v = float(o[k])
            except (TypeError, ValueError):
                raise ValueError(f"{k}: нужно число") from None
            if not lo <= v <= hi:  # NaN не проходит сравнение
                raise ValueError(f"{k}: допустимо от {lo} до {hi}")
    return o


def build_timeline(p: Protocol, rng: random.Random, overrides: dict | None = None) -> list[Segment]:
    o = check_overrides(overrides or {})
    if p.paradigm == "imagery":
        return _imagery_timeline(p, rng, o)
    if p.task:
        return [Segment(**s) for s in tasks.plan(p, rng, o)]
    per_class = int(o.get("trials_per_class", p.trials_per_class))
    cue_s = float(o.get("cue_s", p.cue_s))
    rest_s = float(o.get("rest_s", p.rest_s))
    jitter = float(o.get("rest_jitter", p.rest_jitter))
    prep = float(o.get("prep_s", p.prep_s))
    by = {c.id: c for c in p.classes}
    order = list(by) * per_class if p.order == "fixed" else rare_order(list(by), p.rare, per_class * len(by), rng) if p.rare else balanced_order(list(by), per_class, rng)
    segs = [Segment("prep", prep, label="Приготовьтесь", cue="Приготовьтесь")]
    if p.continuous:  # длина команды своя у каждого состояния, время действия после неё одинаковое
        lead = o.get("lead") or {}
        segs += [Segment("cue", cue_s + float(lead.get(cid, 0)) + rng.uniform(0, jitter), trial=i, class_id=cid, label=by[cid].label, cue=by[cid].cue) for i, cid in enumerate(order)]
        return [*segs, Segment("done", 0.0, label="Готово", cue="Готово")]
    for i, cid in enumerate(order):
        c = by[cid]
        segs.append(Segment("rest", max(0.5, rest_s + rng.uniform(-jitter, jitter)), trial=i, label="Отдых", cue="+"))
        segs.append(Segment("cue", cue_s, trial=i, class_id=cid, label=c.label, cue=c.cue))
    segs.append(Segment("rest", 1.5, trial=len(order), label="Отдых", cue="+"))
    segs.append(Segment("done", 0.0, label="Готово", cue="Готово"))
    return segs


class _Mean(random.Random):
    """Вместо случайной паузы — её среднее: длительность опыта до запуска."""

    def uniform(self, a: float, b: float) -> float:
        return (a + b) / 2


def expected_s(p: Protocol, overrides: dict | None = None) -> float:
    """Сколько продлится запись: сумма тех же этапов, которые выполнит движок."""
    return sum(s.dur for s in build_timeline(p, _Mean(0), overrides))


EventCb = Callable[[dict], Awaitable[None] | None]


class Runner:
    def __init__(self, protocol_id: "str | Protocol", on_event: EventCb, seed: int | None = None, overrides: dict | None = None):
        self.p = protocol_id if isinstance(protocol_id, Protocol) else BY_ID[protocol_id]
        if self.p.blocked:
            raise PermissionError(self.p.blocked_reason or "протокол заблокирован")
        if any(str(c.glyph).startswith("speech:") for c in self.p.classes):  # и любой другой путь к словам на слух
            raise PermissionError(SPEECH_LOCK)
        self.rng = random.Random(seed)
        self.segments = build_timeline(self.p, self.rng, overrides)
        self.total = sum(s.dur for s in self.segments)
        self.on_event = on_event
        self.idx = 0
        self.t_in = 0.0
        self.elapsed = 0.0
        self.paused = False
        self.finished = False
        self.aborted = False
        self.n_trials = sum(1 for s in self.segments if s.phase in TASK_PHASES)
        self._task: asyncio.Task | None = None

    # --- состояние для интерфейса ---
    def snapshot(self) -> dict:
        s = self.segments[min(self.idx, len(self.segments) - 1)]
        hide = self.p.paradigm == "imagery" and s.phase in HIDDEN_PHASES  # состояние для клиентов не раскрывает класс
        return {
            "protocol": self.p.id, "phase": s.phase, "label": "" if hide else s.label, "cue": s.cue,
            "class_id": None if hide else s.class_id, "shown": s.shown, "paradigm": self.p.paradigm,
            "trial": s.trial, "n_trials": self.n_trials,
            "remaining": max(0.0, s.dur - self.t_in), "phase_dur": s.dur,
            "progress": min(1.0, self.elapsed / self.total) if self.total else 1.0,
            "elapsed": self.elapsed, "total": self.total,
            "paused": self.paused, "finished": self.finished, "aborted": self.aborted,
        }

    async def _emit(self, kind: str, seg: Segment, **extra) -> None:
        ev = {"type": "exp_event", "kind": kind, "phase": seg.phase, "trial": seg.trial, "class_id": seg.class_id,
              "label": seg.label, "protocol": self.p.id, "shown": seg.shown, "cue": seg.cue, "paradigm": self.p.paradigm,
              "dur": seg.dur, **({"item": seg.item} if seg.item else {}), **extra}
        r = self.on_event(ev)
        if asyncio.iscoroutine(r):
            await r

    def pause(self, value: bool = True) -> None:
        self.paused = value

    def stop(self) -> None:
        self.aborted = True

    def start(self) -> asyncio.Task:
        self._task = asyncio.create_task(self._run())
        return self._task

    async def _run(self) -> None:
        last = time.perf_counter()
        started_idx = -1
        try:
            while self.idx < len(self.segments) and not self.aborted:
                seg = self.segments[self.idx]
                if started_idx != self.idx:
                    started_idx = self.idx
                    self.t_in = 0.0
                    await self._emit("segment_start", seg, stimulus=self.p.stimulus if seg.phase in TASK_PHASES else None)
                    if seg.phase == "done":
                        break
                await asyncio.sleep(0.02)
                now = time.perf_counter()
                dt = now - last
                last = now
                if self.paused:
                    continue
                self.t_in += dt
                self.elapsed += dt
                if self.t_in >= seg.dur:
                    self.elapsed = sum(s.dur for s in self.segments[: self.idx + 1])
                    await self._emit("segment_end", seg)
                    self.idx += 1
            self.finished = not self.aborted
            await self._emit("finished" if not self.aborted else "aborted", self.segments[-1])
        except asyncio.CancelledError:
            self.aborted = True
            raise
