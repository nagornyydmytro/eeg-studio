"""P4: непрерывные задачи (громкость — 1 ось, курсор — 2 оси). Целевая траектория ЗАДАЁТСЯ инструкцией и записывается событиями
`target_update`; участник мысленно следует за целью. Это инструкция, а не доказанное содержимое мысли. Декодеру цель не передаётся.
Сеанс — серверный автомат того же вида, что TypingSession (единый путь записи событий P1, пауза/завершение)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass

from . import config

TICK_S = 0.2  # шаг траектории: 5 Гц


@dataclass(frozen=True)
class TrackMode:
    id: str
    study_id: str
    title: str
    summary: str
    dims: int
    viz: str
    montage: tuple
    task_human: str


MODES = {m.id: m for m in [
    TrackMode("volume", "ctl_volume", "Громкость: ползунок", "Плавное слежение за целевым уровнем громкости (регрессия, 1 ось).", 1, "slider",
              ("C3", "Cz", "C4", "F3", "F4", "Pz"), "Мысленно «двигайте» ползунок к цели: влево — меньше, вправо — больше. Не двигайтесь."),
    TrackMode("cursor", "ctl_cursor", "Курсор: плавное движение", "Слежение за целью на плоскости (регрессия, 2 оси).", 2, "cursor",
              ("C3", "Cz", "C4", "F3", "F4", "Pz"), "Мысленно «ведите» курсор к цели: влево/вправо и вверх/вниз. Не двигайтесь."),
]}


def trajectory(seed: int, seconds: float, dims: int, *, hold_s=(3.0, 6.0), amp: float = 0.9) -> list[tuple[float, float]]:
    """Гладкая траектория: случайные цели, переход smoothstep. Возвращает точки через TICK_S; значения в [-1, 1]."""
    rng = random.Random(f"traj:{seed}:{dims}")
    n = int(seconds / TICK_S)
    pts, cur = [], (0.0, 0.0)
    while len(pts) < n:
        tgt = (rng.uniform(-amp, amp), rng.uniform(-amp, amp) if dims == 2 else 0.0)
        move = rng.uniform(*hold_s)
        steps = max(2, int(move / TICK_S))
        for k in range(steps):
            u = (k + 1) / steps
            s = u * u * (3 - 2 * u)
            pts.append((cur[0] + (tgt[0] - cur[0]) * s, cur[1] + (tgt[1] - cur[1]) * s))
        cur = tgt
    return pts[:n]


def make_stamp(mode: TrackMode, spec, cfg: dict, resume_of=None) -> dict:
    return {"id": mode.study_id, "title": mode.title, "classes": [], "category": "control", "overrides": {}, "paradigm": "tracking", "task_kind": "tracking",
            "custom": None, "label_source": spec.label_source, "label_method": spec.label_method, "spec_digest": spec.digest(), "study_id": mode.study_id,
            "spec_version": spec.version, "direction": "control", "montage": list(spec.montage), "tracking": {"dims": mode.dims, "blocks": cfg["blocks"],
            "track_s": cfg["track_s"], "rest_s": cfg["rest_s"], "seed": cfg["seed"], "tick_s": TICK_S}, "closed_loop": bool(cfg.get("feedback")),
            "store_text": False, "microphone": False, "resume_of": resume_of}


class TrackingSession:
    kind = "tracking"

    def __init__(self, hub, mode: TrackMode, spec, cfg: dict, run_id: str):
        self.hub, self.mode, self.spec, self.cfg, self.run_id = hub, mode, spec, cfg, run_id
        self.store_text = False
        self.mic = False
        self.resume_of = None
        self.status, self.phase, self.paused = "starting", "prep", False
        self.stop_reason: str | None = None
        self._stop = False
        self.item = 0
        self.n = int(cfg["blocks"])
        self.target = (0.0, 0.0)
        self.stats = {"items_done": 0, "updates": 0, "chars": 0, "errors": 0, "backspaces": 0, "stray_keys": 0, "words": 0, "invalid_items": 0}
        self.task: asyncio.Task | None = None
        self.last_stimulus_event = None
        self.plan_digest = hashlib.sha256(f"{cfg['seed']}:{self.n}:{cfg['track_s']}".encode()).hexdigest()[:12]

    @property
    def cur(self):
        return {"item_id": f"blk{self.item}"}

    def snapshot(self) -> dict:
        return {"run_id": self.run_id, "kind": "tracking", "mode": self.mode.id, "study_id": self.mode.study_id, "status": self.status, "phase": self.phase,
                "phase_title": {"prep": "Подготовка", "track": "Следуйте за целью", "rest": "Пауза"}.get(self.phase, self.phase), "item": self.item, "n_items": self.n,
                "paused": self.paused, "progress": min(1.0, self.item / max(1, self.n)), "dims": self.mode.dims, "viz": self.mode.viz, "target": list(self.target),
                "feedback": bool(self.cfg.get("feedback")), "stats": dict(self.stats), "typing": False, "text": None, "stop_reason": self.stop_reason,
                "store_text": False, "microphone": False, "unit": "track", "invalid": None, "demo": False}

    async def _push(self):
        await self.hub.broadcast({"type": "typing_state", **self.snapshot()})

    def on_key(self, *a, **k):
        return  # клавиатура в этих исследованиях не используется

    def pause(self, on: bool):
        self.paused = bool(on)

    def finish(self, aborted: bool = False):
        self.stop_reason = "aborted" if aborted else "finished_by_user"
        self._stop = True

    async def _sleep(self, secs: float):
        end = time.monotonic() + secs
        while not self._stop and time.monotonic() < end:
            await asyncio.sleep(min(0.05, max(0.001, end - time.monotonic())))

    async def _hold(self):
        if self.paused and not self._stop:
            self.hub.emit_typing_event(self, "typing_pause", "rest", self.item, None, "", "system")
            self.status = "paused"
            self.hub.set_paused(True)  # отсчёты паузы не записываются: у них нет верной цели
            await self._push()
            while self.paused and not self._stop:
                await asyncio.sleep(0.05)
            self.hub.set_paused(False)
            if not self._stop:
                self.status = "running"
                self.hub.emit_typing_event(self, "typing_resume", "rest", self.item, None, "", "system")

    async def run(self):
        h, em = self.hub, self.hub.emit_typing_event
        try:
            self.status = "running"
            await self._push()
            em(self, "segment_start", "prep", -1, None, "", "system", segment=True)
            await self._sleep(float(self.cfg.get("prep_s", 3.0)))
            em(self, "segment_end", "prep", -1, None, "", "system", segment=True)
            for b in range(self.n):
                if self._stop:
                    break
                self.item = b
                await self._hold()
                traj = trajectory(int(self.cfg["seed"]) * 1000 + b, float(self.cfg["track_s"]), self.mode.dims)
                self.phase = "track"
                em(self, "segment_start", "track", b, None, "", "instructed_mental", segment=True)
                t0 = time.monotonic()
                for k, (x, y) in enumerate(traj):
                    if self._stop:
                        break
                    if self.paused:
                        held = time.monotonic()
                        await self._hold()
                        t0 += time.monotonic() - held  # траектория продолжается с места остановки
                    self.target = (round(x, 3), round(y, 3))
                    h.set_sim_task(f"cont:{x:.3f}:{y:.3f}")
                    em(self, "target_update", "track", b, None, "", "instructed_mental", payload={"x": self.target[0], "y": self.target[1], "k": k})
                    self.stats["updates"] += 1
                    if k % 5 == 0:
                        await self._push()
                    await self._sleep(max(0.0, t0 + (k + 1) * TICK_S - time.monotonic()))
                em(self, "segment_end", "track", b, None, "", "instructed_mental", segment=True)
                h.set_sim_task(None)
                self.phase, self.target = "rest", (0.0, 0.0)
                em(self, "segment_start", "rest", b, None, "", "system", segment=True)
                await self._push()
                await self._sleep(float(self.cfg["rest_s"]))
                em(self, "segment_end", "rest", b, None, "", "system", segment=True)
                self.stats["items_done"] = b + 1
            self.status = "aborted" if self.stop_reason == "aborted" else "finished"
        except asyncio.CancelledError:
            self.status = "aborted"
            raise
        except Exception as e:
            self.status, self.stop_reason = "aborted", f"{type(e).__name__}: {e}"
        finally:
            self.phase = "done"
            h.set_sim_task(None)
            await h.typing_finished(self)
