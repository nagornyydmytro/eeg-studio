"""Песочница управления (P4): виртуальные курсор, ползунок громкости и кнопки. НИКОГДА не обращается к Windows.

Решения распознавателя (дискретные) и предсказания регрессии (непрерывные) применяются только к этой модели.
Защитные правила (проверяются тестами): мёртвая зона и «покой» не двигают курсор; ограничение скорости; сторож — нет свежего
предсказания дольше WATCHDOG_S → остановка; kill/потеря сигнала → остановка и блокировка до сброса; значения всегда в [0, 1]."""
from __future__ import annotations

import time

from .actions import REGISTRY

DEADZONE = 0.2
WATCHDOG_S = 1.0
MAX_SPEED = 0.5  # доля поля в секунду
VOLUME_RATE = 0.25  # доля шкалы в секунду
BUTTONS = ("a", "b", "c", "d")

# какие агрегированные действия допустимы для каждого исследования управления (шлюз привязок)
ALLOWED = {
    "ctl_buttons": {"click_left", "double_click", "key"},
    "ctl_volume_cmd": {"volume_up", "volume_down", "mute", "play_pause"},
    "ctl_volume": {"volume_up", "volume_down", "mute"},
    "ctl_cursor4": {"cursor_up", "cursor_down", "cursor_left", "cursor_right", "click_left"},
    "ctl_cursor8": {"cursor_up", "cursor_down", "cursor_left", "cursor_right", "click_left", "click_right", "scroll_up", "scroll_down"},
    "ctl_cursor": {"cursor_up", "cursor_down", "cursor_left", "cursor_right"},
    "ctl_inner": {"cursor_up", "cursor_down", "cursor_left", "cursor_right", "click_left", "key"},
}


def allowed_actions(study_id: str) -> list[str]:
    return sorted(a for a in ALLOWED.get(study_id, set()) if a in REGISTRY)


def check_binding(study_id: str, action: str) -> str | None:
    """None если действие допустимо для исследования, иначе причина отказа."""
    if study_id not in ALLOWED:
        return "для этого исследования привязки не предусмотрены"
    if action not in ALLOWED[study_id]:
        return f"действие «{action}» не разрешено для исследования {study_id}"
    return None


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


class Sandbox:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.reset()

    def reset(self) -> None:
        self.x, self.y, self.volume = 0.5, 0.5, 0.5
        self.pressed: str | None = None
        self.muted = False
        self.playing = True
        self.killed: str | None = None
        self.stopped_reason: str | None = None
        self.last_update: float | None = None
        self.log: list[dict] = []
        self.moves_at_rest = 0
        self.n_updates = 0

    def kill(self, reason: str) -> None:
        self.killed = reason
        self.stopped_reason = reason
        self._log("kill", reason=reason)

    def _log(self, kind: str, **kw) -> None:
        self.log.append({"t": self.clock(), "kind": kind, **kw})
        del self.log[:-200]

    def watchdog(self) -> bool:
        """True, если сторож остановил управление (нет свежих предсказаний)."""
        if self.last_update is not None and self.clock() - self.last_update > WATCHDOG_S:
            self.stopped_reason = "watchdog"
            return True
        return False

    # --- дискретные команды ---
    def apply_action(self, action: str, params: dict | None = None) -> bool:
        if self.killed or self.stopped_reason == "watchdog" or action not in REGISTRY:
            return False
        step = float((params or {}).get("step", 40)) / 400.0
        if action.startswith("cursor_"):
            d = action[7:]
            self.x = _clamp(self.x + (step if d == "right" else -step if d == "left" else 0.0))
            self.y = _clamp(self.y + (step if d == "down" else -step if d == "up" else 0.0))
        elif action in ("click_left", "double_click", "click_right", "click_middle"):
            self.pressed = action
        elif action == "volume_up":
            self.volume = _clamp(self.volume + 0.1)
        elif action == "volume_down":
            self.volume = _clamp(self.volume - 0.1)
        elif action == "mute":
            self.muted = not self.muted
        elif action == "play_pause":
            self.playing = not self.playing
        self._log("action", action=action)
        return True

    # --- непрерывные предсказания: x, y в [-1, 1] ---
    def apply_continuous(self, pred, *, live: bool = True, rest: bool = False, dt: float | None = None) -> dict:
        now = self.clock()
        if self.killed:
            return self.state()
        if not live:
            self.kill("потеря сигнала")
            return self.state()
        if dt is None:
            dt = min(0.5, now - self.last_update) if self.last_update is not None else 0.0
        self.last_update = now
        self.n_updates += 1
        self.stopped_reason = None
        vals = [float(v) for v in pred]
        px = vals[0] if vals else 0.0
        py = vals[1] if len(vals) > 1 else 0.0
        moved = False
        if not rest:
            if abs(px) > DEADZONE:
                self.x = _clamp(self.x + max(-1, min(1, px)) * MAX_SPEED * dt)
                moved = True
            if len(vals) > 1 and abs(py) > DEADZONE:
                self.y = _clamp(self.y + max(-1, min(1, py)) * MAX_SPEED * dt)
                moved = True
        elif abs(px) > DEADZONE or abs(py) > DEADZONE:
            self.moves_at_rest += 1  # предсказание в покое подавлено, но учтено как ложное
        return self.state()

    def apply_volume_target(self, pred_x: float, *, live: bool = True, rest: bool = False, dt: float | None = None) -> dict:
        """Громкость — позиционное управление: уровень стремится к (x+1)/2 не быстрее VOLUME_RATE."""
        now = self.clock()
        if self.killed:
            return self.state()
        if not live:
            self.kill("потеря сигнала")
            return self.state()
        if dt is None:
            dt = min(0.5, now - self.last_update) if self.last_update is not None else 0.0
        self.last_update = now
        self.n_updates += 1
        self.stopped_reason = None
        if rest:
            if abs(pred_x) > DEADZONE:
                self.moves_at_rest += 1
            return self.state()
        tgt = _clamp((max(-1.0, min(1.0, float(pred_x))) + 1) / 2)
        step = VOLUME_RATE * dt
        self.volume = _clamp(self.volume + max(-step, min(step, tgt - self.volume)))
        return self.state()

    def state(self) -> dict:
        return {"x": round(self.x, 4), "y": round(self.y, 4), "volume": round(self.volume, 4), "muted": self.muted, "playing": self.playing,
                "pressed": self.pressed, "killed": self.killed, "stopped": self.stopped_reason, "moves_at_rest": self.moves_at_rest,
                "updates": self.n_updates, "real": False}
