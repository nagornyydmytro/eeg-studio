"""Виртуальный полигон: лампа, кнопка, переключатель, предмет, направление, выбор и простая игра. Всё это рисунки в студии:
к привязкам и действиям Windows (control/mapper.py) модуль не обращается и ничего не записывает.

Источник управления всегда назван:
  muscle — мышцы: сила сигнала ЭМГ выше личного порога, порог из короткой калибровки, включение и выключение на разных уровнях (гистерезис);
  eyes   — глаза: взгляд влево и вправо, моргание (нужен второй канал ЭОГ), образцы из калибровки;
  blink  — двойное моргание с одного электрода на лбу; одиночное, в том числе непроизвольное, командой не считается;
  mind   — воображение: только модель, прошедшая независимую проверку лампы (mi_lab.allowed). Нет такой модели — закрыто.
При плохом сигнале или потере связи полигон стоит, команда не выполняется, и новая возможна только после возврата в исходное состояние."""
from __future__ import annotations

import asyncio
import time

import numpy as np
from fastapi import Request
from scipy import signal

from . import config, mi_lab, prep, profiles
from .loop_delay import LoopDelay
from . import mi_switch as M
from .experiments import guides, library
from .sources.simulator import Simulator

SOURCES = {
    "muscle": {"title": "Мышцы", "label": "Управляют мышцы, а не мысль", "signal": "emg", "protocols": ("emg_grip", "emg_jaw"), "scan_s": 1.6},
    "eyes": {"title": "Глаза", "label": "Управляют движения глаз, а не мысль", "signal": "eog", "protocols": ("eog_h",), "scan_s": 0.0},
    "blink": {"title": "Моргание", "label": "Управляет двойное моргание, а не мысль", "signal": "eeg", "protocols": ("blink",), "scan_s": 2.5},
    "mind": {"title": "Воображение", "label": "Управляет команда лампы, прошедшая независимую проверку", "signal": "eeg", "protocols": (), "scan_s": 6.0},
}
SCENES = {"lamp": "Лампа", "button": "Кнопка", "toggle": "Переключатель", "move": "Предмет", "direction": "Направление", "select": "Выбор", "needs": "Просьба", "game": "Игра"}
DIRECTIONS, ITEMS = ["Вверх", "Вправо", "Вниз", "Влево"], ["Чай", "Музыка", "Свет", "Книга", "Окно", "Отдых"]
NEEDS = ["Пить", "Есть", "Помогите", "Холодно", "Отдохнуть", "Поговорить"]  # меню потребностей: идея M2W (Upside Down Labs), код свой
MARK = (0.3, 0.9)  # пределы ручной настройки порога мышц
CELLS, LANES, ROWS = 10, 3, 7
GAZE = ("eyes", "blink")  # команды отдельными событиями, без удержания
SESSION_S = 600.0  # потом полигон останавливается: калибровка стареет
DWELL_S = 3.0  # без канала моргания выбор подтверждает взгляд, который столько не двигался
SETTLE_S = 1.0  # столько хорошего сигнала нужно после сбоя


# ---------------------------------------------------------------- распознаватели
class Muscle:
    """Сила ЭМГ с двумя порогами. Уровни в логарифме, пороги между медианами «расслаблено» и «сжато» этого человека."""
    window_s = 1.5
    on_at, off_at = 0.6, 0.35  # доля пути от расслабления к сжатию
    min_ratio = 2.0

    def __init__(self, fs: float):
        self.fs = fs
        self.sos = np.vstack([signal.butter(4, [20, min(200, fs / 2 * 0.95)], "bandpass", fs=fs, output="sos"), signal.tf2sos(*signal.iirnotch(50, 10, fs))])
        self.got: dict[str, list[float]] = {"off": [], "on": []}
        self.hi = self.lo = self.top = None
        self.up, self.held = 0, False

    def level(self, x: np.ndarray) -> float:
        y = signal.sosfilt(self.sos, x[:, 0] - x[:, 0].mean())
        return float(np.log(np.sqrt(np.mean(y[-int(0.25 * self.fs):] ** 2)) + 1e-6))

    def learn(self, cue: str, x: np.ndarray, t_in: float) -> None:
        if t_in > 1.8:  # команда отзвучала и человек успел её выполнить
            self.got[cue].append(self.level(x))

    def ready(self) -> str | None:
        """Порог по калибровке или причина отказа."""
        a, b = (np.array(self.got[k]) for k in ("off", "on"))
        if min(len(a), len(b)) < 8:
            return "За время калибровки набралось мало чистого сигнала. Проверьте электроды и повторите."
        lo, hi = np.median(a), np.median(b)
        if hi - lo < np.log(self.min_ratio) or np.quantile(a, 0.9) >= np.quantile(b, 0.2):
            return "Сжатие почти не отличается от расслабления. Сдвиньте электроды на самую выпуклую часть мышцы и повторите."
        self.hi, self.lo, self.top = lo + self.on_at * (hi - lo), lo + self.off_at * (hi - lo), hi
        self.base = lo
        return None

    def set_mark(self, v: float) -> None:
        """Порог вручную: доля пути от личного расслабления к личному сжатию. Выключение всегда ниже включения."""
        self.on_at = float(np.clip(v, *MARK))
        self.off_at = self.on_at - 0.25
        self.hi, self.lo = (self.base + k * (self.top - self.base) for k in (self.on_at, self.off_at))

    def step(self, x: np.ndarray, now: float) -> dict:
        v = self.level(x)
        if v > self.top + np.log(6):
            self.up, self.held = 0, False
            return {"bad": "Слишком сильный всплеск: похоже на помеху от провода."}
        self.up = self.up + 1 if v > self.hi else 0
        self.held = (self.held or self.up >= 2) and v > self.lo  # один щелчок провода короче двух шагов
        return {"hold": self.held, "level": float(np.clip((v - self.base) / (self.top - self.base), 0, 1)), "mark": self.on_at}


class Eyes:
    """Отклонение ЭОГ от уровня до движения. Взгляд нужно вернуть в центр: обратное движение командой не считается."""
    window_s = 1.2
    lock_s = 1.6

    def __init__(self, fs: float, blink: bool):
        self.fs, self.blink = fs, blink
        self.got: dict[str, list] = {"left": [], "right": [], "blink": []}
        self.t: dict[str, float] = {}
        self.until = 0.0

    def dev(self, x: np.ndarray) -> np.ndarray:
        k = int(0.04 * self.fs)  # два периода сети: 50 Гц исчезает
        y = np.stack([np.convolve(c, np.ones(k) / k, "valid") for c in x.T], 1)
        return y - np.median(y[:int(0.3 * self.fs)], axis=0)

    @staticmethod
    def first(y: np.ndarray, thr: float) -> int | None:
        """Первый отсчёт, где |y| держится выше порога не меньше 12 отсчётов."""
        on = np.convolve(np.abs(y) > thr, np.ones(12), "valid") >= 12
        return int(np.argmax(on)) if on.any() else None

    def learn(self, cue: str, x: np.ndarray, t_in: float) -> None:
        """x — весь отрезок одной команды."""
        y = self.dev(x)
        out = []
        for c in range(y.shape[1]):
            i = self.first(y[:, c], 0.4 * np.abs(y[:, c]).max())
            out.append(0.0 if i is None else float(max(y[i:i + int(0.3 * self.fs), c], key=abs)))
        noise = 1.4826 * np.median(np.abs(y[:int(0.3 * self.fs)]), axis=0)
        self.got[cue].append((out, noise))

    def ready(self) -> str | None:
        need = ["left", "right"] + (["blink"] if self.blink else [])
        if min(len(self.got[k]) for k in need) < 2:
            return "За время калибровки набралось мало чистого сигнала. Проверьте электроды и повторите."
        med = {k: np.median([o for o, _ in self.got[k]], axis=0) for k in need}
        noise = np.median([n for k in need for _, n in self.got[k]], axis=0) + 1e-9
        l, r = med["left"][0], med["right"][0]
        if l * r >= 0 or min(abs(l), abs(r)) < 5 * noise[0]:
            return "Взгляд влево и вправо пока не различается. Держите голову неподвижно, переводите взгляд резко до края экрана и повторите."
        self.t = {"left": float(l), "right": float(r)}
        if self.blink:
            b = med["blink"][1]
            if abs(b) < 5 * noise[1]:
                return "Моргание не видно. Проверьте электроды над глазом и под ним и повторите."
            self.t["blink"] = float(b)
        return None

    def step(self, x: np.ndarray, now: float) -> dict:
        y, side = self.dev(x), min(abs(self.t["left"]), abs(self.t["right"]))
        top = max(map(abs, self.t.values()))
        if np.abs(y).max() > 6 * top:
            self.until = now + self.lock_s
            return {"bad": "Сигнал скачет: проверьте электроды и не двигайте головой."}
        tail = y[-int(0.4 * self.fs):]
        if now < self.until:
            return {"wait": True}
        if self.until and (np.ptp(tail[:, 0]) > 0.5 * side or self.blink and np.ptp(tail[:, 1]) > 0.5 * abs(self.t["blink"])):
            return {"wait": True}
        if self.until:  # глаза успокоились: прошлое движение не должно остаться в окне
            self.until = 0.0
            self.clear = now + self.window_s
        if now < getattr(self, "clear", 0.0):
            return {"wait": True}
        end = len(y) - int(0.3 * self.fs)  # движение должно успеть закончиться, иначе моргание не отличить от взгляда
        cmd = None
        i = self.first(y[:, 0], 0.5 * side)
        if i is not None and i < end:
            v = max(y[i:i + int(0.3 * self.fs), 0], key=abs)
            cmd = "left" if (v < 0) == (self.t["left"] < 0) else "right"
        elif self.blink and (j := self.first(y[:, 1], 0.5 * abs(self.t["blink"]))) is not None and j < end:
            v = max(y[j:j + int(0.3 * self.fs), 1], key=abs)
            if (v < 0) == (self.t["blink"] < 0) and abs(np.median(tail[:, 1])) < 0.4 * abs(self.t["blink"]):  # веко вернулось, а взгляд вверх остался бы
                cmd = "ok"
        if cmd:
            self.until = now + self.lock_s
        return {"cmd": cmd}


class Blink:
    """Двойное моргание на лобном электроде. Размер моргания — личный, из калибровки. Одиночное командой не считается: непроизвольные случаются каждые несколько секунд."""
    window_s = 2.4
    gap_s, width_s, quiet_s, lock_s = (0.15, 0.8), (0.05, 0.5), 0.25, 1.2
    calm_s = 0.8

    def __init__(self, fs: float):
        self.fs, self.got, self.size, self.used = fs, [], 0.0, 0.0
        self.seen: list[tuple[float, float]] = []

    def dev(self, x: np.ndarray) -> np.ndarray:
        k = int(0.04 * self.fs)
        y = np.convolve(x[:, 0], np.ones(k) / k, "valid")
        return y - np.median(y)

    def learn(self, cue: str, x: np.ndarray, t_in: float) -> None:
        y = self.dev(x)
        self.got.append((float(max(y, key=abs)), float(1.4826 * np.median(np.abs(y)))))

    def ready(self) -> str | None:
        if len(self.got) < 3:
            return "За время калибровки набралось мало чистого сигнала. Проверьте электрод на лбу и повторите."
        a = np.array([v for v, _ in self.got])
        m = float(np.median(a))
        if abs(m) < 5 * np.median([n for _, n in self.got]) + 1e-9 or np.mean((a * np.sign(m) > 0.4 * abs(m)) & (a * np.sign(m) < 2.5 * abs(m))) < 0.6:
            return "Моргание не видно или каждый раз разное. Прижмите электрод на лбу и по команде моргайте один раз, чётко."
        self.size = m
        return None

    def step(self, x: np.ndarray, now: float) -> dict:
        y = self.dev(x) / self.size
        if np.abs(y).max() > 6:
            self.used = now
            return {"bad": "Сигнал скачет: проверьте электрод на лбу и не двигайте головой."}
        d = np.diff(np.r_[0, (y > 0.5).astype(int), 0])
        t = [(now - (len(y) - a) / self.fs, now - (len(y) - b) / self.fs) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]
        for a, b in t:  # частое моргание и зажмуривание — не команда: перед парой должна быть пауза
            if b - a >= self.width_s[0] and not any(abs(b - e) < 0.05 for _, e in self.seen):
                self.seen.append((a, b))
        self.seen = [q for q in self.seen if q[1] > now - 5]
        if now < self.used + self.lock_s or len(self.seen) < 2:
            return {"wait": now < self.used + self.lock_s}
        p, q = self.seen[-2:]
        before = [e for _, e in self.seen[:-2]]
        if p[0] > self.used and all(b - a <= self.width_s[1] for a, b in (p, q)) and self.gap_s[0] <= q[0] - p[0] <= self.gap_s[1] and now - q[1] >= self.quiet_s \
                and (not before or p[0] - before[-1] >= self.calm_s) and abs(y[-1]) < 0.5:
            self.used = now
            return {"cmd": "press"}
        return {}


class Mind:
    """Модель лампы без изменений. Калибровка здесь только настраивает уровень отсчёта: пороги и веса не меняются."""
    window_s = M.WIN_S

    def __init__(self, model: dict):
        self.live, self.k = M.Live(model), 0

    def learn(self, cue: str, x: np.ndarray, t: float) -> None:
        self.live.step(x, t)

    def ready(self) -> str | None:
        if self.live.norm.mean() is None:
            return "Чистого сигнала не хватило, чтобы настроиться. Расслабьте лицо, реже моргайте и повторите."
        self.live.norm.freeze()
        self.live.interrupt()
        return None

    def step(self, x: np.ndarray, now: float) -> dict:
        s = self.live.step(x, now)
        return {"freeze": "Помеха: моргание, движение или мышцы"} if s["state"] == "artifact" else {"hold": s["lamp"], "level": s["level"], "mark": 0.5}


# ---------------------------------------------------------------- сцены
class World:
    """Состояние сцены. Источники с удержанием дают press и hold, глаза — left, right и ok."""

    def __init__(self, scene: str, source: str, blink: bool = False, seed: int | None = None):
        self.scene, self.source, self.blink = scene, source, blink
        self.scan_s, self.rng = SOURCES[source]["scan_s"], np.random.default_rng(seed)
        self.s: dict = {"on": False, "count": 0, "x": 0, "at": 0, "picked": None, "lane": 1, "star": [1, 0], "score": 0, "missed": 0}
        self.acc, self.dir, self.still, self.moved = 0.0, 1, 0.0, False

    @property
    def options(self) -> list[str]:
        return DIRECTIONS if self.scene == "direction" else ITEMS if self.scene == "select" else NEEDS if self.scene == "needs" else []

    def command(self, c: str) -> None:
        s, side = self.s, {"left": -1, "right": 1}.get(c, 0)
        self.still, self.moved = 0.0, self.moved or bool(side)
        if self.scene in ("lamp", "toggle"):
            s["on"] = side > 0 if side else not s["on"] if c == "ok" or self.scene == "toggle" or self.source == "blink" else s["on"]
        elif self.scene == "button":
            s["count"] += 1
        elif self.scene == "move" and side:
            s["x"] = min(CELLS - 1, max(0, s["x"] + side))
        elif self.scene == "move" and self.source == "blink":
            self._go()
        elif self.options:
            if side:
                s["at"] = (s["at"] + side) % len(self.options)
            else:
                s["picked"], self.moved = s["at"], False
        elif self.scene == "game":
            s["lane"] = min(LANES - 1, max(0, s["lane"] + side)) if side else (s["lane"] + 1) % LANES if c == "press" else s["lane"]

    def _go(self) -> None:
        s = self.s
        self.dir = -1 if s["x"] >= CELLS - 1 else 1 if s["x"] <= 0 else self.dir
        s["x"] += self.dir

    def tick(self, dt: float, hold: bool) -> None:
        """Только при хорошем сигнале: на паузе время сцены стоит."""
        s = self.s
        if self.scene == "lamp" and self.source not in GAZE:
            s["on"] = hold
        self.acc += dt
        if self.scene == "move" and self.source not in GAZE:
            if not hold:
                self.acc = 0.0
            while self.acc >= 0.5:  # пока удерживаете, предмет едет и у края поворачивает
                self.acc -= 0.5
                self._go()
        elif self.options and self.scan_s:
            if self.acc >= self.scan_s:  # одна команда: варианты подсвечиваются по очереди
                self.acc = 0.0
                s["at"] = (s["at"] + 1) % len(self.options)
        elif self.options and not self.blink:
            self.still += dt
            if self.moved and self.still >= DWELL_S:
                s["picked"], self.moved = s["at"], False
        elif self.scene == "game" and self.acc >= (1.8 if self.source == "mind" else 0.9):
            self.acc = 0.0
            lane, row = s["star"]
            if row + 1 >= ROWS:
                s["score" if lane == s["lane"] else "missed"] += 1
                s["star"] = [int(self.rng.integers(LANES)), 0]
            else:
                s["star"] = [lane, row + 1]


# ---------------------------------------------------------------- полигон
class Playground:
    def __init__(self, hub, clock=time.monotonic):
        self.hub, self.clock = hub, clock
        self.det = self.world = None
        self.source: str | None = None
        self.phase = "off"  # off | calib | play | fail
        self.why = ""
        self.sim_hold, self.sim_eye = False, []
        self.delay = LoopDelay(hub)

    # ---------- допуск ----------
    def protocol(self, source: str):
        """Опыт, по которому подготовлено подключение: от него берутся слова команд."""
        m = self.hub.prep_montage()
        ps = mi_lab.lamps() if source == "mind" else [library.BY_ID[i] for i in SOURCES[source]["protocols"]]
        return next((p for p in ps if m and m.id in {x.id for x in guides.montages_for(p)}), None), ps[0]

    def kind(self) -> str:
        i = self.hub.source.info if self.hub.source else None
        return "simulator" if i is None or i.simulated else "dataset" if i.kind == "dataset" else "device"

    def options(self) -> dict:
        out = []
        for k, v in SOURCES.items():
            p, first = self.protocol(k)
            why = "" if p else "Нужно подключение для этого источника: электроды и проверка сигнала."
            if k == "mind":
                m = self.hub.prep_montage()
                why = mi_lab.allowed(m.id, self.kind()).get("why", "") if p else "Нужна модель, прошедшая независимую проверку в опыте «Лампа воображения»."
            out.append({"id": k, "title": v["title"], "label": v["label"], "ready": not why, "why": why, "locked": k == "mind" and bool(why), "protocol": (p or first).id})
        return {"sources": out, "scenes": [{"id": k, "title": t} for k, t in SCENES.items()], "now": self.state()}

    async def start(self, source: str, scene: str) -> dict:
        from .hub import PrepRequired
        hub = self.hub
        if source not in SOURCES or scene not in SCENES:
            raise ValueError("нет такого источника или сцены")
        if hub.activity or hub.recorder or hub.mi:
            raise RuntimeError("сначала завершите опыт или запись")
        if hub.source is None or hub.source.info.kind == "replay":
            raise RuntimeError("полигону нужен живой сигнал: повтор записи не подходит")
        if source == "mind" and getattr(hub.source.info, "device_id", "") and hub.source.info.kind != "npg":
            raise RuntimeError("Управление по воображению пока работает только с платой NPG Lite или симулятором.")
        p, first = self.protocol(source)
        model = None
        if source == "mind":
            m = hub.prep_montage()
            ok = await asyncio.to_thread(mi_lab.allowed, m.id, self.kind()) if p else {"why": "Управление по воображению закрыто: сначала пройдите обучение и независимую проверку в опыте «Лампа воображения»."}
            if "why" in ok:
                raise PermissionError(ok["why"])
            p, model = library.BY_ID[ok["protocol"]], ok["model"]
        if p is None:
            raise PrepRequired("Сначала подключите электроды для этого источника.", first.id)
        setup = hub.require_prep(p)
        if hub.activity or hub.recorder:  # пока проверялся допуск, начался опыт
            raise RuntimeError("сначала завершите опыт или запись")
        self.stop()
        fs, ch = hub.source.info.fs, list(setup["channels"])
        if source == "muscle":
            self.det = Muscle(fs)
            cues = {"off": p.classes[1].cue, "on": p.classes[0].cue}
            self.plan = [("off", cues["off"], 4.5), ("on", cues["on"], 4.5)] * 3
        elif source == "eyes":
            blink = len(ch) > 1
            self.det = Eyes(fs, blink)
            say = {c.id.removeprefix("eye_"): c.cue for c in p.classes}
            self.plan = [(k, t, 4.0) for k, t in [*say.items(), *([("blink", library.BY_ID["blink"].classes[0].cue)] if blink else [])]] * 3
        elif source == "blink":
            self.det = Blink(fs)
            self.plan = [("blink", p.classes[0].cue, 3.0)] * 5
        else:
            self.det = Mind(model)
            say = {c.id: c.cue for c in p.classes}
            self.plan = [("off", say[p.pair.off], 7.0), ("on", say[p.pair.on], 7.0)] * 3
            self.task = p.pair.on
        self.source, self.ch, self.title, self.setup = source, ch, p.title, setup
        self.key = (hub.source, config.ACTIVE_PROFILE_ID)
        self.phase, self.why, self.i, self.t0 = "calib", "", 0, self.clock()
        self.from_total, self.ends = hub.total, self.clock() + SESSION_S
        self.world, self.last = World(scene, source, len(ch) > 1), self.clock()
        self.out: dict = {}
        self.bad: str | None = None
        self.armed, self.good_at, self.hold, self.flash = False, self.clock(), False, None
        self._sim_cue()
        return self.state()

    def scene(self, scene: str) -> dict:
        if scene not in SCENES:
            raise ValueError("нет такой сцены")
        if self.phase == "off":
            raise RuntimeError("полигон не запущен")
        self.delay.stop()
        self.world, self.armed = World(scene, self.source, len(self.ch) > 1), False
        return self.state()

    def mark(self, v: float) -> dict:
        if self.phase != "play" or self.source != "muscle":
            raise RuntimeError("порог настраивается после калибровки мышц")
        if not np.isfinite(v):
            raise ValueError("нет такого порога")
        self.det.set_mark(v)
        self.armed = False  # новый порог не должен сам дать команду
        return self.state()

    def stop(self, why: str = "") -> None:
        if self.phase != "off" and isinstance(self.hub.source, Simulator) and self.source == "mind":
            self.hub.source.set_task(None)
        self.delay.stop()
        self.phase, self.why, self.det, self.world = "off", why, None, None
        self.sim_hold, self.sim_eye = False, []

    # ---------- синтетика: только на симуляторе и всегда с пометкой ----------
    def sim(self, act: str, on: bool = True) -> None:
        if not isinstance(self.hub.source, Simulator) or self.phase == "off":
            raise RuntimeError("это доступно только на симуляторе")
        if act == "hold":
            self.sim_hold = on
            if self.source == "mind":
                self.hub.source.set_task(self.task if on else None)
        elif act in ("left", "right", "blink", "double"):
            t = self.hub.total
            new = [(t, "blink"), (t + int(0.4 * self.hub.source.info.fs), "blink")] if act == "double" else [(t, act)]
            self.sim_eye = [*self.sim_eye[-5:], *new]
        else:
            raise ValueError("нет такого действия")

    def _sim_cue(self) -> None:
        if isinstance(self.hub.source, Simulator) and self.phase == "calib":
            k = self.plan[self.i][0]
            self.sim(k if self.source in GAZE else "hold", k == "on")

    def _raw(self, n: int) -> np.ndarray:
        x = self.hub.raw_buf[-n:, self.ch].astype(float)
        if isinstance(self.hub.source, Simulator) and self.source != "mind":
            if self.sim_hold and self.source == "muscle":
                x = x + np.random.default_rng(self.hub.total).normal(0, 80, x.shape)
            t = (np.arange(self.hub.total - n, self.hub.total)[:, None] - np.array([[s for s, _ in self.sim_eye]])) / self.hub.source.info.fs if self.sim_eye else None
            for j, (_, a) in enumerate(self.sim_eye):
                u = t[:, j] - 0.6
                if a == "blink":
                    x[:, -1] += 500 * np.where((u > 0) & (u < 0.3), np.sin(np.pi * np.clip(u, 0, 0.3) / 0.3) ** 2, 0)
                else:
                    x[:, 0] += (400 if a == "right" else -400) * (np.clip(u / 0.05, 0, 1) - np.clip((u - 0.8) / 0.05, 0, 1))
        return x

    # ---------- шаг ----------
    def _trouble(self, n: int) -> str | None:
        hub = self.hub
        if not hub.live:
            return "Нет связи. Полигон на паузе."
        if hub.paused:
            return "Поток на паузе."
        if hub._fresh < n:
            return "Жду непрерывный сигнал."
        x, top = hub.raw_buf[-n:, self.ch], hub.source.info.adc_max
        if np.ptp(x, axis=0).min() < 1e-9:
            return "Канал молчит: проверьте провод."
        if top and ((x <= 2) | (x >= top - 2)).mean(axis=0).max() > 0.01:
            return "Сигнал упирается в предел: прижмите электроды."
        if self.source == "mind" and hub.on_board and any(prep.is_empty(hub.raw_buf[-n:, c], hub.source.info.fs) for c in self.ch):
            return "Электрод не чувствует тело: прижмите его."
        return None

    def advance(self) -> bool:
        """Один шаг. False — полигон выключен."""
        if self.phase == "off":
            return False
        hub, now = self.hub, self.clock()
        if self.key != (hub.source, config.ACTIVE_PROFILE_ID):
            self.stop("Источник или участник сменился: калибровка больше не подходит.")
        elif hub.activity or hub.recorder:
            self.stop("Начался опыт или запись.")
        elif hub.on_board and not (hub.prep_montage() and profiles.consent_ok()):
            self.stop("Подготовка больше не действует: проверьте подключение заново.")
        elif now > self.ends:
            self.stop("Прошло десять минут. Для продолжения откалибруйтесь заново.")
        if self.phase in ("off", "fail"):
            return True
        dt, self.last = min(now - self.last, 1.0), now
        fs = hub.source.info.fs
        n = int(self.det.window_s * fs)
        bad = self._trouble(n)
        if self.phase == "calib":
            self._calibrate(bad, now, dt, n, fs)
            return True
        self.out = {} if bad else self.det.step(self._raw(n), now if self.source != "mind" else hub.total / fs)
        bad = bad or self.out.get("bad")
        if bad:
            self.bad, self.good_at, self.armed, self.hold = bad, now, False, False
            if self.source == "mind":
                self.det.live.interrupt()
            return True
        if now - self.good_at < SETTLE_S:
            return True
        self.bad = self.out.get("freeze")
        if self.bad:
            return True
        hold = bool(self.out.get("hold"))
        if self.source in GAZE:
            if self.out.get("cmd"):
                self._do(self.out["cmd"], now)
        elif not self.armed:  # после калибровки и после сбоя сначала исходное состояние
            self.armed, hold = not hold, False
        elif hold and not self.hold:
            self._do("press", now)
        self.hold = hold
        self.world.tick(dt, hold)
        return True

    def _do(self, c: str, now: float) -> None:
        self.flash = (c, now)
        self.world.command(c)

    def _calibrate(self, bad: str | None, now: float, dt: float, n: int, fs: float) -> None:
        self.bad = bad
        if bad:  # команда начнётся заново: неполный отрезок в калибровку не идёт
            self.t0, self.from_total = now, self.hub.total
            self.ends += dt
            return
        k, _, dur = self.plan[self.i]
        t_in = now - self.t0
        if self.source == "muscle":
            self.det.learn(k, self._raw(n), t_in)
        elif self.source == "mind" and self.hub.total - self.det.live.last >= M.STEP_S * fs * 0.9:
            self.det.live.last = self.hub.total
            self.det.learn(k, self._raw(n), self.hub.total / fs)
        if t_in < dur:
            return
        if self.source in GAZE:
            m = min(self.hub.total - self.from_total, int(dur * fs), len(self.hub.raw_buf), self.hub._fresh)
            if m > 2 * fs:
                self.det.learn(k, self._raw(m), t_in)
        self.i, self.t0, self.from_total = self.i + 1, now, self.hub.total
        if self.i < len(self.plan):
            return self._sim_cue()
        self.why = self.det.ready() or ""
        self.phase = "fail" if self.why else "play"
        if isinstance(self.hub.source, Simulator) and self.source not in GAZE:
            self.sim("hold", False)
        self.sim_eye, self.good_at = [], now

    async def tick(self) -> None:
        if self.advance():
            k = self.delay.issue(self.source) if self.phase == "play" and self.world.scene == "lamp" else None
            await self.hub.broadcast({"type": "playground", **self.state(), **({} if k is None else {"seen": k})})

    def state(self) -> dict:
        out = {"phase": self.phase, "why": self.why, "source": self.source if self.phase != "off" else None}
        if self.phase == "off":
            return out
        v, now = SOURCES[self.source], self.clock()
        out.update(title=v["title"], label=v["label"], opened_by=self.title, simulated=isinstance(self.hub.source, Simulator) or bool(self.hub.source and self.hub.source.info.simulated), bad=self.bad,
                   scene=self.world.scene, blink=self.source == "eyes" and len(self.ch) > 1)
        if self.phase == "calib":
            k, cue, dur = self.plan[self.i]
            total = sum(p[2] for p in self.plan)
            out.update(cue=cue, cue_id=f"{self.i}:{k}", left=round(max(0.0, sum(p[2] for p in self.plan[self.i:]) - (now - self.t0)), 1), total=total)
        elif self.phase == "play":
            out.update(hold=self.hold, level=round(self.out.get("level") or 0.0, 3), mark=self.out.get("mark"), wait=bool(self.out.get("wait")) or not self.armed and self.source not in GAZE,
                       flash=self.flash[0] if self.flash and now - self.flash[1] < 0.8 else None, world=self.world.s, options=self.world.options, cells=CELLS, lanes=LANES, rows=ROWS)
        return out


def register(app, hub, body, bad, bg) -> None:
    async def run(fn):
        try:
            r = fn()
            r = await r if asyncio.iscoroutine(r) else r
            await hub.broadcast({"type": "playground", **hub.playground.state()})
            return r
        except PermissionError as e:
            bad(str(e), 403)
        except ValueError as e:
            bad(str(e))
        except RuntimeError as e:
            bad(str(e), 409)

    @app.get("/api/playground")
    async def playground_state():
        return await bg(hub.playground.options)

    @app.post("/api/playground/start")
    async def playground_start(request: Request):
        d = await body(request)
        return await run(lambda: hub.playground.start(str(d.get("source", "")), str(d.get("scene", "lamp"))))

    @app.post("/api/playground/scene")
    async def playground_scene(request: Request):
        d = await body(request)
        return await run(lambda: hub.playground.scene(str(d.get("scene", ""))))

    @app.post("/api/playground/mark")
    async def playground_mark(request: Request):
        """Порог мышц вручную: доля пути от расслабления к сжатию."""
        d = await body(request)
        v = d.get("value")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            bad("нет такого порога")
        return await run(lambda: hub.playground.mark(float(v)))

    @app.post("/api/playground/seen")
    async def playground_seen(request: Request):
        """Страница отрисовала обновление лампы: измерение задержки контура (HW-06a)."""
        d = await body(request)
        return {"ok": hub.playground.delay.ack(d.get("k"), d.get("perf_ms"), d.get("sync"))}

    @app.post("/api/playground/stop")
    async def playground_stop():
        return await run(lambda: hub.playground.stop() or hub.playground.state())

    @app.post("/api/playground/sim")
    async def playground_sim(request: Request):
        d = await body(request)
        return await run(lambda: hub.playground.sim(str(d.get("act", "")), bool(d.get("on", True))) or {"ok": True})
