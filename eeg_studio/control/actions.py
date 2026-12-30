"""Реестр действий Windows. Только перечисленные действия, никаких shell-команд."""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable

# --- виртуальные клавиши ---
VK = {
    "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "esc": 0x1B, "space": 0x20, "pageup": 0x21, "pagedown": 0x22,
    "end": 0x23, "home": 0x24, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, "delete": 0x2E,
    "vol_mute": 0xAD, "vol_down": 0xAE, "vol_up": 0xAF, "next_track": 0xB0, "prev_track": 0xB1, "play_pause": 0xB3,
}
for _i in range(1, 13):
    VK[f"f{_i}"] = 0x6F + _i
for _c in "abcdefghijklmnopqrstuvwxyz":
    VK[_c] = ord(_c.upper())
for _d in "0123456789":
    VK[_d] = ord(_d)
MODS = {"ctrl": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B}

# запрещённые сочетания: нельзя привязать к мысленной команде
FORBIDDEN_COMBOS = [{"ctrl", "alt", "delete"}, {"alt", "f4"}, {"win", "l"}, {"win", "r"}, {"ctrl", "shift", "esc"}]


@dataclass(frozen=True)
class ActionDef:
    id: str
    label: str
    group: str
    params: dict  # допустимые параметры и значения по умолчанию


REGISTRY: dict[str, ActionDef] = {a.id: a for a in [
    ActionDef("cursor_up", "Курсор вверх", "Мышь", {"step": 40}),
    ActionDef("cursor_down", "Курсор вниз", "Мышь", {"step": 40}),
    ActionDef("cursor_left", "Курсор влево", "Мышь", {"step": 40}),
    ActionDef("cursor_right", "Курсор вправо", "Мышь", {"step": 40}),
    ActionDef("click_left", "Левая кнопка", "Мышь", {}),
    ActionDef("click_right", "Правая кнопка", "Мышь", {}),
    ActionDef("click_middle", "Средняя кнопка", "Мышь", {}),
    ActionDef("double_click", "Двойной клик", "Мышь", {}),
    ActionDef("scroll_up", "Прокрутка вверх", "Мышь", {"amount": 3}),
    ActionDef("scroll_down", "Прокрутка вниз", "Мышь", {"amount": 3}),
    ActionDef("volume_up", "Громкость +", "Медиа", {}),
    ActionDef("volume_down", "Громкость −", "Медиа", {}),
    ActionDef("mute", "Без звука", "Медиа", {}),
    ActionDef("play_pause", "Пауза / воспроизведение", "Медиа", {}),
    ActionDef("next_track", "Следующий трек", "Медиа", {}),
    ActionDef("prev_track", "Предыдущий трек", "Медиа", {}),
    ActionDef("key", "Клавиша или сочетание", "Клавиатура", {"key": "space", "modifiers": []}),
]}


def validate_action(action_id: str, params: dict | None) -> dict:
    """Проверка и нормализация параметров. Бросает ValueError на всё лишнее."""
    if action_id not in REGISTRY:
        raise ValueError(f"неизвестное действие: {action_id}")
    spec = REGISTRY[action_id]
    params = dict(params or {})
    clean: dict = {}
    for k, default in spec.params.items():
        v = params.get(k, default)
        if k in ("step", "amount"):
            v = int(v)
            if not (1 <= v <= 400):
                raise ValueError(f"{k}: допустимо 1..400")
        if k == "key":
            v = str(v).lower()
            if v not in VK:
                raise ValueError(f"клавиша не разрешена: {v}")
        if k == "modifiers":
            v = [str(m).lower() for m in v]
            if any(m not in MODS for m in v):
                raise ValueError("недопустимый модификатор")
        clean[k] = v
    extra = set(params) - set(spec.params)
    if extra:
        raise ValueError(f"лишние параметры: {sorted(extra)}")
    if action_id == "key":
        combo = set(clean["modifiers"]) | {clean["key"]}
        for bad in FORBIDDEN_COMBOS:
            if bad <= combo:
                raise ValueError("это сочетание запрещено для привязки")
    return clean


# --- реализация через SendInput (только Windows) ---
class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_void_p)]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_void_p)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


_MOUSEEVENTF = {"move": 0x0001, "left_down": 0x0002, "left_up": 0x0004, "right_down": 0x0008, "right_up": 0x0010,
                "middle_down": 0x0020, "middle_up": 0x0040, "wheel": 0x0800}
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_EXTENDEDKEY = 0x0001


class WindowsBackend:
    """Настоящее исполнение. Создаётся только когда управление явно включено."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("доступно только в Windows")
        self.user32 = ctypes.windll.user32

    def _send(self, *inputs: _INPUT) -> None:
        arr = (_INPUT * len(inputs))(*inputs)
        self.user32.SendInput(len(inputs), arr, ctypes.sizeof(_INPUT))

    def _mouse(self, flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> _INPUT:
        i = _INPUT(type=0)
        i.u.mi = _MOUSEINPUT(dx, dy, data & 0xFFFFFFFF, flags, 0, None)
        return i

    def _key(self, vk: int, up: bool) -> _INPUT:
        i = _INPUT(type=1)
        flags = _KEYEVENTF_KEYUP if up else 0
        if vk in (0x25, 0x26, 0x27, 0x28, 0x2E, 0x21, 0x22, 0x23, 0x24) or vk >= 0xAD:
            flags |= _KEYEVENTF_EXTENDEDKEY
        i.u.ki = _KEYBDINPUT(vk, 0, flags, 0, None)
        return i

    def tap(self, vk: int, mods: list[int] | None = None) -> None:
        seq = [self._key(m, False) for m in (mods or [])] + [self._key(vk, False), self._key(vk, True)] + [self._key(m, True) for m in reversed(mods or [])]
        self._send(*seq)

    def run(self, action_id: str, p: dict) -> None:
        M = _MOUSEEVENTF
        if action_id.startswith("cursor_"):
            s = p["step"]
            dx, dy = {"cursor_up": (0, -s), "cursor_down": (0, s), "cursor_left": (-s, 0), "cursor_right": (s, 0)}[action_id]
            self._send(self._mouse(M["move"], dx, dy))
        elif action_id == "click_left":
            self._send(self._mouse(M["left_down"]), self._mouse(M["left_up"]))
        elif action_id == "click_right":
            self._send(self._mouse(M["right_down"]), self._mouse(M["right_up"]))
        elif action_id == "click_middle":
            self._send(self._mouse(M["middle_down"]), self._mouse(M["middle_up"]))
        elif action_id == "double_click":
            for _ in range(2):
                self._send(self._mouse(M["left_down"]), self._mouse(M["left_up"]))
        elif action_id in ("scroll_up", "scroll_down"):
            d = 120 * p["amount"] * (1 if action_id == "scroll_up" else -1)
            self._send(self._mouse(M["wheel"], data=d))
        elif action_id in ("volume_up", "volume_down", "mute", "play_pause", "next_track", "prev_track"):
            self.tap(VK[{"volume_up": "vol_up", "volume_down": "vol_down", "mute": "vol_mute"}.get(action_id, action_id)])
        elif action_id == "key":
            self.tap(VK[p["key"]], [MODS[m] for m in p["modifiers"]])


class DryBackend:
    """Не делает ничего, только запоминает вызовы (тесты и тестовый режим)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def run(self, action_id: str, p: dict) -> None:
        self.calls.append((action_id, p))
