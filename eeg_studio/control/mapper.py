"""Привязка распознанных команд к действиям с защитой от ложных срабатываний.

Правила безопасности (все проверяются в одном месте — `decide`):
  * реальное исполнение выключено по умолчанию; тестовый режим только показывает намерения;
  * источник-симулятор НИКОГДА не приводит к реальным действиям;
  * модель, обученная на синтетике, не может управлять реально;
  * класс «нет команды» ничего не вызывает;
  * порог уверенности, debounce (N подряд), cooldown, подавление повторов (re-arm);
  * потеря сигнала или аварийная клавиша сразу выключают управление.
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from dataclasses import dataclass, field

from ..config import KILL_HOTKEY_LABEL, NO_COMMAND
from .actions import DryBackend, REGISTRY, WindowsBackend, validate_action


@dataclass
class Binding:
    class_id: str
    action: str
    params: dict = field(default_factory=dict)
    threshold: float = 0.7
    debounce: int = 3  # подряд предсказаний
    cooldown_s: float = 1.5

    def as_dict(self) -> dict:
        return {"class_id": self.class_id, "action": self.action, "params": self.params, "threshold": self.threshold,
                "debounce": self.debounce, "cooldown_s": self.cooldown_s}


class ControlMapper:
    def __init__(self, backend_factory=None):
        self.bindings: dict[str, Binding] = {}
        self.real_enabled = False  # реальное управление, по умолчанию выключено
        self.test_mode = True  # показывать намерения
        self._last_fire: dict[str, float] = {}
        self._streak_class: str | None = None
        self._streak = 0
        self._armed: dict[str, bool] = {}
        self.backend_factory = backend_factory or WindowsBackend
        self._backend = None
        self.dry = DryBackend()
        self.log: list[dict] = []
        self.kill_reason: str | None = None
        # аварийная остановка обязательна для реального управления; по умолчанию «закрыто»
        self.emergency_ok = lambda: False

    # --- настройка ---
    def set_binding(self, class_id: str, action: str, params: dict | None = None, threshold: float = 0.7,
                    debounce: int = 3, cooldown_s: float = 1.5) -> Binding:
        if class_id == NO_COMMAND:
            raise ValueError("класс «нет команды» нельзя привязывать")
        clean = validate_action(action, params)
        b = Binding(class_id, action, clean, float(min(0.99, max(0.34, threshold))), int(min(20, max(1, debounce))),
                    float(min(60.0, max(0.2, cooldown_s))))
        self.bindings[class_id] = b
        self._armed[class_id] = True
        return b

    def remove_binding(self, class_id: str) -> None:
        self.bindings.pop(class_id, None)

    def enable_real(self, value: bool) -> None:
        if value:
            self.kill_reason = None
        self.real_enabled = bool(value)

    def reset_state(self) -> None:
        """Сброс накопленного debounce/повторов: решения не переносятся через смену конфигурации."""
        self._streak_class, self._streak = None, 0
        self._last_fire.clear()
        for cid in self.bindings:
            self._armed[cid] = True

    def kill(self, reason: str) -> None:
        self.real_enabled = False
        self.kill_reason = reason
        self._log({"event": "kill", "reason": reason})

    def _log(self, item: dict) -> None:
        item["t"] = time.time()
        self.log.append(item)
        del self.log[:-200]

    # --- основное правило ---
    def decide(self, proba: dict[str, float], *, source_simulated: bool, source_live: bool, model_label: str,
               now: float | None = None, source_kind: str = "simulator", hardware_verified: bool = False,
               model_validated: bool = False, model_source_kind: str = "") -> list[dict]:
        now = time.monotonic() if now is None else now
        decisions: list[dict] = []
        if not proba:
            return decisions
        top = max(proba, key=proba.get)
        conf = proba[top]
        bound = self.bindings.get(top)
        # серия считается только по решениям не ниже порога этой привязки; слабый сигнал серию сбрасывает
        if bound is None or conf < bound.threshold or top == NO_COMMAND:
            self._streak_class, self._streak = None, 0
        elif top == self._streak_class:
            self._streak += 1
        else:
            self._streak_class, self._streak = top, 1
        # re-arm: класс снова можно сработать после смены топ-класса или падения уверенности
        for cid, b in self.bindings.items():
            if cid != top or conf < b.threshold * 0.8:
                self._armed[cid] = True
        if top == NO_COMMAND or top not in self.bindings:
            return decisions
        b = self.bindings[top]
        d = {"class_id": top, "action": b.action, "params": b.params, "confidence": round(conf, 3), "executed": False, "reason": ""}
        if conf < b.threshold:
            return decisions  # недостаточно уверенно — молча
        if self._streak < b.debounce:
            return decisions
        if not self._armed.get(top, True):
            return decisions  # повтор подавлен
        if now - self._last_fire.get(top, -1e9) < b.cooldown_s:
            return decisions
        self._armed[top] = False
        self._last_fire[top] = now
        want_real = self.real_enabled and not self.test_mode
        if want_real:
            if not self.emergency_ok():
                d["reason"] = "блок: аварийная клавиша не работает"
                self.kill("аварийная клавиша недоступна")
            elif source_simulated:
                d["reason"] = "блок: источник — симулятор"
            elif source_kind != "npg":
                d["reason"] = f"блок: источник «{source_kind}» не физическая плата (replay, импорт и симулятор — только тест)"
            elif not hardware_verified:
                d["reason"] = "блок: совместимость с платой не подтверждена"
            elif not source_live:
                d["reason"] = "блок: нет живого сигнала"
                self.kill("потеря сигнала")
            elif model_label == "СИНТЕТИКА":
                d["reason"] = "блок: модель обучена на синтетике"
            elif model_source_kind != "device" or not model_validated:
                d["reason"] = "блок: модель не обучена и не проверена на личных записях с платы"
            else:
                try:
                    if self._backend is None:
                        self._backend = self.backend_factory()
                    self._backend.run(b.action, b.params)
                    d["executed"] = True
                    d["reason"] = "выполнено"
                except Exception as e:
                    d["reason"] = f"ошибка: {e}"
        else:
            d["reason"] = "тест: " + REGISTRY[b.action].label
            self.dry.run(b.action, b.params)
        decisions.append(d)
        self._log({"event": "decision", **d})
        return decisions

    def state(self) -> dict:
        return {"bindings": [b.as_dict() for b in self.bindings.values()], "real_enabled": self.real_enabled,
                "test_mode": self.test_mode, "emergency_ok": bool(self.emergency_ok()), "kill_reason": self.kill_reason, "kill_hotkey": KILL_HOTKEY_LABEL,
                "log": self.log[-30:]}


class KillSwitch:
    """Глобальная горячая клавиша Ctrl+Alt+Shift+X (RegisterHotKey, только Windows)."""

    MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_NOREPEAT = 0x1, 0x2, 0x4, 0x4000
    VK_X = 0x58
    WM_HOTKEY = 0x0312

    def __init__(self, on_kill) -> None:
        self.on_kill = on_kill
        self.active = False
        self._thread: threading.Thread | None = None
        self._tid = 0
        self.error: str | None = None

    def start(self) -> None:
        if sys.platform != "win32" or self._thread:
            return
        ready = threading.Event()

        def loop():
            from ctypes import wintypes
            u = ctypes.windll.user32
            k = ctypes.windll.kernel32
            self._tid = k.GetCurrentThreadId()
            ok = u.RegisterHotKey(None, 1, self.MOD_CONTROL | self.MOD_ALT | self.MOD_SHIFT | self.MOD_NOREPEAT, self.VK_X)
            if not ok:
                self.error = "не удалось зарегистрировать аварийную клавишу (занята?)"
            self.active = bool(ok)
            ready.set()
            if not ok:
                return
            msg = wintypes.MSG()
            while u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == self.WM_HOTKEY:
                    self.on_kill("аварийная клавиша")
            u.UnregisterHotKey(None, 1)

        self._thread = threading.Thread(target=loop, daemon=True, name="kill-switch")
        self._thread.start()
        ready.wait(2.0)

    def stop(self) -> None:
        if self._thread and self._tid:
            ctypes.windll.user32.PostThreadMessageW(self._tid, 0x0012, 0, 0)  # WM_QUIT
        self._thread = None
        self.active = False
