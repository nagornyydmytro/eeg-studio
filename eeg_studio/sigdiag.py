"""Диагностика сигнала по каналам: до записи (prep.signal_check), во время (Monitor) и после неё (summary).

Всё считается по самому сигналу. Сопротивление электродов плата не измеряет, и здесь оно не оценивается.
Числа в отсчётах АЦП измерены на одной плате (NPG Lite Beast с VibZ+, 500 Гц, 12 бит, 24.12.2026) и действуют только для источника-платы:
  * вход без контакта даёт линии 66,65 / 133,3 / 199,9 / 16,65 / 8,3 Гц. На 66,65 Гц (окно 2 с, СКЗ) — от 26 до 100 отсчётов, при контакте 0,2–1,7 в покое
    и до 13 при движениях головы. Природа линии не установлена, поэтому человеку говорится только «вход похож на неподключённый»;
  * бывает и тихий пустой вход (около 2 отсчётов), его находит уровень 1–13 Гц (is_empty). На другой плате или прошивке линии может не быть: тогда работает только он;
  * сеть 50 Гц при контакте 12–20 отсчётов, на некоторых пустых входах 250. Сеть лежит вне полос мю и бета и запись не запрещает.
Пороги движения, мышц и моргания относительные (от обычного уровня этой же записи): абсолютных чисел для них нет."""
from __future__ import annotations

from collections import deque

import numpy as np

from . import dsp, voice
from .experiments.guides import SIGNALS, SITES

VERSION = 1
WIN_S, HOP_S = 2.0, 1.0
FREE_HZ, FREE_RMS, FREE_CLEAR = 66.65, 18.0, 13.0  # порог — середина (геометрическая) между 13 и 26; контакт вернулся, когда ниже 13
FREE_NARROW = 6.0  # линия мощнее соседних частот: напряжение мышц широкополосное и под признак не попадает
MAINS_HZ, MAINS_HIGH = 50.0, 70.0  # середина между обычными 20 и 250 отсчётами пустого входа: только предупреждение
JUMP = 300.0  # отсчётов за 20 мс; рабочее значение, на людях не измерялось
SAT_SHARE, SAT_PAUSE = 0.01, 0.2  # доля отсчётов на пределе АЦП: перед записью и для паузы
OUTLIER = 10.0  # канал громче медианы остальных во столько раз
MAD_K, MIN_RISE = 5.0, 2.0  # движение и мышцы: медиана + 5 MAD обычного уровня и не меньше чем вдвое выше него
# Собственный шум платы. Измерено на одной плате: на пустом входе и без контакта до 2,3 отсчёта АЦП в полосе 1–13 Гц за 5 с; лоб с контактом: обычно от 4,7.
EMPTY_HZ, EMPTY_RMS, EMPTY_S = (1.0, 13.0), 3.0, 5.0
ALIVE_RMS = 15.0  # 20–95 Гц без сети: стиснутые зубы дают десятки отсчётов, шум платы около 3

# Правила паузы заданы до записи, одинаковы для всех заданий и попадают в журнал записи
RULES = {"version": VERSION, "hold_s": 8.0, "share": 0.5, "share_s": 30.0, "restore_s": 3.0, "states": ["free", "quiet", "flat", "saturated"],
         "free_rms": FREE_RMS, "free_clear": FREE_CLEAR, "empty_rms": EMPTY_RMS, "saturated_share": SAT_PAUSE}
CONTACT = ("flat", "saturated", "free", "quiet")  # контакта нет: такие секунды непригодны целиком
TITLES = {"ok": "Сигнал в норме", "wait": "Проверяю", "flat": "Канал молчит", "saturated": "Сигнал упирается в предел", "free": "Вход похож на неподключённый",
          "quiet": "Электрод не чувствует тело", "unstable": "Контакт прерывается", "jump": "Скачок: шевельнулся электрод или провод", "settling": "Контакт появился, проверяю",
          "faint": "Намного тише остальных", "loud": "Намного громче остальных", "drift": "Сигнал плывёт", "mains": "Сильная помеха от электросети",
          "motion": "Движение", "muscle": "Мышцы", "blink": "Моргание"}


# ---------------------------------------------------------------- один канал: пустой вход
def slow_rms(x: np.ndarray, fs: float) -> float:
    """Размах медленной части сигнала (EMPTY_HZ), среднеквадратичный: медиана по окнам 5 с."""
    w = min(len(x), int(5 * fs))
    out = []
    for i in range(0, len(x) - w + 1, w or 1):
        y = np.asarray(x[i:i + w], float)
        m = np.median(y)
        lim = 5 * 1.4826 * np.median(np.abs(y - m)) + 1
        y = np.clip(y, m - lim, m + lim)  # щелчок провода не должен выглядеть как медленные волны
        F = np.fft.rfft((y - np.polyval(np.polyfit(np.arange(w), y, 1), np.arange(w))) * np.hanning(w))
        f = np.fft.rfftfreq(w, 1 / fs)
        F[(f < EMPTY_HZ[0]) | (f >= EMPTY_HZ[1])] = 0
        z = np.fft.irfft(F, w) / np.sqrt(0.375)  # 0,375 — средний квадрат окна Ханна
        k = max(1, int(fs / 4))
        q = np.array([np.mean(z[j:j + k] ** 2) for j in range(0, w - k + 1, k)])
        out.append(np.sqrt(np.mean(np.sort(q)[:max(1, int(len(q) * 0.8))])))  # пятая часть самых громких четвертей секунды отброшена: щелчок провода не похож на контакт
    return float(np.median(out)) if out else 0.0


def is_empty(x: np.ndarray, fs: float) -> bool:
    return slow_rms(x, fs) < EMPTY_RMS


def body_response(x: np.ndarray, fs: float) -> bool:
    """Стиснутые зубы: не меньше трёх четвертей секунды сильных быстрых колебаний. Одиночный щелчок провода не считается."""
    from scipy import signal
    if len(x) < fs:
        return False
    y = signal.sosfilt(signal.butter(4, [20, 95], "bandpass", fs=fs, output="sos"), x - np.mean(x))
    y = signal.sosfilt(signal.butter(2, [45, 55], "bandstop", fs=fs, output="sos"), y)[int(0.3 * fs):]
    w = int(0.25 * fs)
    r = [np.sqrt(np.mean(y[i:i + w] ** 2)) for i in range(0, len(y) - w + 1, w)]
    return min(r) < ALIVE_RMS / 2 and any(min(q) > ALIVE_RMS for q in zip(r, r[1:], r[2:]))  # всплеск на тихом фоне, а не постоянный шум висящего провода


# ---------------------------------------------------------------- окно
def features(x: np.ndarray, fs: float, adc: float | None = None) -> dict:
    """Измерения одного окна (n, каналы), каждое — массив по каналам. СКЗ в единицах источника."""
    x = np.asarray(x, float)
    n = len(x)
    t = np.linspace(-1, 1, n)[:, None]
    y = x - x.mean(axis=0)
    y = y - t * (t * y).sum(axis=0) / (t ** 2).sum()
    w = np.hanning(n)[:, None]
    f = np.fft.rfftfreq(n, 1 / fs)
    p = 2 * np.abs(np.fft.rfft(y * w, axis=0)) ** 2 / (n * (w ** 2).sum())  # сумма по частотам = дисперсия
    rms = lambda m: np.sqrt(p[m].sum(axis=0))

    def line(f0):
        near, side = np.abs(f - f0) <= 1.5, (np.abs(f - f0) >= 3) & (np.abs(f - f0) <= 6)
        if f0 + 6 >= fs / 2 or not near.any() or not side.any():
            return np.zeros(x.shape[1]), np.zeros(x.shape[1])
        base = p[side].mean(axis=0) * near.sum()
        pw = p[near].sum(axis=0)
        return np.sqrt(np.maximum(pw - base, 0)), pw / (base + 1e-12)
    free, narrow = line(FREE_HZ)
    F = np.fft.rfft(y, axis=0)
    F[(f < 1) | (f > 6)] = 0
    slow = np.fft.irfft(F, n, axis=0)
    i = np.abs(slow).argmax(axis=0)
    half = np.abs(slow) > np.abs(slow).max(axis=0) / 2
    return {"free": np.where(narrow >= FREE_NARROW, free, 0.0), "mains": line(MAINS_HZ)[0], "eeg": rms((f >= 1) & (f < 45)),
            "hf": rms((f >= 55) & (f < 95) & (np.abs(f - FREE_HZ) > 1.5)), "slow": np.ptp(slow, axis=0),
            "width": np.array([_run(half[:, c], i[c]) for c in range(x.shape[1])]) / fs, "flat": np.ptp(x, axis=0) < 1e-9,
            "saturated": dsp.at_rail(x, adc).mean(axis=0)}


def _run(m: np.ndarray, i: int) -> int:
    """Длина непрерывного участка True вокруг i."""
    out = np.flatnonzero(~m)
    k = np.searchsorted(out, i)
    return int((out[k] if k < len(out) else len(m)) - (out[k - 1] if k else -1) - 1)


def jumps(v: np.ndarray, fs: float) -> list[int]:
    """Резкие скачки уровня одного канала. Среднее за период сети убирает 50 Гц; моргание нарастает плавнее и сюда не попадает."""
    k = max(1, round(fs / MAINS_HZ))
    if len(v) < 4 * k:
        return []
    c = np.cumsum(np.r_[0.0, v])
    s = (c[k:] - c[:-k]) / k
    d = np.abs(s[k:] - s[:-k])
    out: list[int] = []
    r, near = int(0.1 * fs), int(0.25 * fs)
    for i in np.flatnonzero(d >= JUMP):
        if out and i - out[-1] < 0.3 * fs:
            continue
        i = int(i + d[i:i + k].argmax())
        # скачок одиночный: в соседние четверть секунды уровень спокоен. При стиснутых зубах вокруг такие же колебания
        if d[i] >= 0.5 * np.ptp(s[max(0, i - r):i + r + k]) and d[i] >= 8 * np.median(d[max(0, i - near):i + near]):
            out.append(i)
    return out


def _limit(v: list[float]) -> float:
    """Верхняя граница обычного уровня этой записи; мало данных — границы нет."""
    if len(v) < 10:
        return float("inf")
    q = np.log(np.asarray(v) + 1e-9)
    m = np.median(q)
    return float(np.exp(m + max(MAD_K * 1.4826 * np.median(np.abs(q - m)), np.log(MIN_RISE))))


def contact(f: dict, c: int, *, eeg: bool, board: bool, empty: bool = False, was_free: bool = False) -> str | None:
    """Есть ли контакт в этом окне. Отсчёты АЦП сравнимы с порогами только у платы, «не чувствует тело» и свободный вход измерены только для ЭЭГ."""
    if f["flat"][c]:
        return "flat"
    if f["saturated"][c] > SAT_PAUSE:
        return "saturated"
    if board and eeg and f["free"][c] >= (FREE_CLEAR if was_free else FREE_RMS):
        return "free"
    return "quiet" if board and eeg and empty else None


def minor(f: dict, c: int, name: str, sig: str, lim: tuple[float, float], jump: bool) -> str:
    """Помеха при имеющемся контакте. Мышцы — помеха только для ЭЭГ: в ЭМГ это и есть сигнал; у ЭКГ и ЭОГ большие медленные волны — тоже сигнал."""
    if jump:
        return "jump"
    if sig != "eeg":
        return "ok"
    if f["slow"][c] > lim[0]:
        return "blink" if name.startswith(("Fp", "AF")) and f["width"][c] <= 0.4 else "motion"
    return "muscle" if f["hf"][c] > lim[1] else "ok"


def mains_text(rms: float, sig: str) -> str:
    lo, hi = SIGNALS.get(sig, SIGNALS["eeg"])["band"]
    why = "Она попадает в полосу этого сигнала." if lo <= MAINS_HZ <= hi else "На измеряемые ритмы она не влияет." if sig == "eeg" else "Анализ её отфильтрует."
    return f"Сеть 50 Гц: {rms:.0f} отсч., {'намного выше обычного' if rms >= MAINS_HIGH else 'это не мешает' if rms > 25 else 'обычный уровень'}. {why}"


# ---------------------------------------------------------------- что сделать: ровно одно действие
def _place(e: dict) -> str:
    s = SITES[e["site"]]["label"].split(" (")[0]
    return s[0].lower() + s[1:]


def spoken_place(m, c: int) -> str:
    """Место электрода словами, без букв и цифр: так его читает голос."""
    return next((_place(e) for e in m.electrodes if e["role"] == "plus" and e.get("channel") == c), "") if m else ""


def steps(m, c: int | None, state: str, alone: bool = False) -> list[str]:
    """Действия от простого к сложному; показывается одно, следующее — если прежнее не помогло. c=None — плохи все каналы, причина общая."""
    common = [e for e in m.electrodes if e["role"] in ("cn", "minus", "ref")] if m else []
    ears = " и ".join(f"{_place(e)} (гнездо {e['pin']})" for e in common)
    if c is None or m is None:
        clench = " Затем на 2 секунды стисните зубы." if state == "quiet" else ""
        return [f"Прижмите общие электроды: {ears}. Плохи сразу все каналы, значит дело в них.{clench}",
                f"Вытащите и снова вставьте до упора провода общих электродов: гнёзда {' и '.join(e['pin'] for e in common)}.",
                "Выключите плату на 5 секунд и включите снова."] if common else ["Проверьте провода платы."]
    name, pin = m.names[m.channels.index(c)], f"A{c}P"
    lever = f"рычажок канала {c + 1} к надписи «{'A%dN' % c if m.switches.get(c) == 'A' else 'CN'}»"
    if state in ("jump", "settling", "drift"):
        return ["Посидите спокойно 5 секунд: проверка закончится сама."]
    if state == "mains":
        return ["Отойдите от розеток и блоков питания."]
    clench = ". Затем на 2 секунды стисните зубы: если контакт есть, отметка станет зелёной" if state == "quiet" else ""
    out = [f"Прижмите электрод {name} к коже: гнездо {pin}, {lever}{clench}."]
    if alone and common:  # один канал: общие электроды могут быть причиной с той же вероятностью
        out.append(f"Прижмите общие электроды: {ears}.")
    out.append(f"Вытащите и снова вставьте до упора провод {name} в гнездо {pin}; {lever}.")
    out.append(f"Замените электрод {name}" + ("." if alone else ": остальные каналы работают, значит дело в нём."))
    return out


# ---------------------------------------------------------------- во время записи
class Monitor:
    """Раз в секунду оценивает каналы записи и решает, пора ли ставить опыт на паузу (RULES). Окна не пересекают разрывы.
    quiet_ok — каналы, чей контакт перед записью доказан только стиснутыми зубами: тишина для них не повод для паузы."""

    def __init__(self, fs: float, channels: list[int], names: list[str], *, sig: str = "eeg", board: bool = True, adc: float | None = None, montage=None, quiet_ok=()):
        self.fs, self.ch, self.names, self.sig, self.board, self.adc, self.m = fs, list(channels), list(names), sig, board, adc, montage
        self.eeg = sig == "eeg"
        self.quiet_ok = set(quiet_ok)
        k = len(self.ch)
        self.buf = np.zeros((0, k))
        self.at: float | None = None
        self.states = ["wait"] * k
        self.held = [0.0] * k
        self.good_s = 0.0
        self.window_ok = False  # последние WIN_S секунд с контактом на всех каналах
        self.recent: list[deque] = [deque() for _ in range(k)]  # (секунды, плохо) за share_s
        self.hist = [(deque(maxlen=120), deque(maxlen=120)) for _ in range(k)]
        self.waived: dict[int, str] = {}  # человек продолжил, несмотря на предупреждение: повторно по той же причине не останавливаем
        self.loss: deque = deque()

    def push(self, raw: np.ndarray, gap_at: int | None = None, lost: int = 0) -> None:
        if gap_at is not None:
            self.buf, raw = self.buf[:0], raw[gap_at:]
        self.buf = np.vstack([self.buf, raw[:, self.ch]])[-int(EMPTY_S * self.fs):]
        self.loss.append((len(raw), lost))
        while sum(a for a, _ in self.loss) > 10 * self.fs and len(self.loss) > 1:
            self.loss.popleft()

    def tick(self, now: float) -> bool:
        """True — появилась новая оценка."""
        if self.at is not None and now - self.at < HOP_S:
            return False
        dt = min(2.0, now - self.at) if self.at is not None else HOP_S
        self.at = now
        n = int(WIN_S * self.fs)
        if len(self.buf) < n:
            self.states, self.window_ok = ["wait"] * len(self.ch), False
            return True
        x = self.buf[-n:]
        f = features(x, self.fs, self.adc)
        full = self.board and self.eeg and len(self.buf) >= int(EMPTY_S * self.fs)
        for c, name in enumerate(self.names):
            v = self.buf[:, c]
            empty = full and c not in self.quiet_ok and is_empty(v, self.fs) and not body_response(v, self.fs)
            bad = contact(f, c, eeg=self.eeg, board=self.board, empty=empty, was_free=self.states[c] == "free")
            slow, hf = self.hist[c]
            if bad is None:
                self.states[c] = minor(f, c, name, self.sig, (_limit(slow), _limit(hf)), self.board and bool(jumps(x[:, c], self.fs)))
                slow.append(f["slow"][c])
                hf.append(f["hf"][c])
                if self.states[c] == "ok" and self.board and f["mains"][c] >= MAINS_HIGH:
                    self.states[c] = "mains"
                self.waived.pop(c, None)
            else:
                self.states[c] = bad
            self.held[c] = self.held[c] + dt if bad else 0.0
            q = self.recent[c]
            q.append((dt, bool(bad)))
            while sum(a for a, _ in q) > RULES["share_s"]:
                q.popleft()
        self.good_s = 0.0 if any(s in CONTACT for s in self.states) else self.good_s + dt
        # «не чувствует тело» считается по 5 с и отпускает позже; для подсчёта пригодных секунд важны только последние две
        self.window_ok = not any(s in CONTACT and not (s == "quiet" and not is_empty(x[:, c], self.fs)) for c, s in enumerate(self.states))
        return True

    @property
    def restored(self) -> bool:
        return self.good_s >= RULES["restore_s"]

    def trip(self) -> dict | None:
        """Пора ли ставить паузу. Правило не зависит от задания: 8 с подряд без контакта или половина последних 30 с."""
        if not self.board:
            return None
        hit = []
        for c, s in enumerate(self.states):
            if s not in CONTACT or c in self.waived:
                continue
            part = sum(a for a, b in self.recent[c] if b)
            if self.held[c] >= RULES["hold_s"] or part >= RULES["share"] * RULES["share_s"]:
                hit.append(c)
        if not hit:
            return None
        every = len(self.ch) > 1 and all(s in CONTACT for s in self.states)
        c = hit[0]
        place = spoken_place(self.m, self.ch[c])
        act = steps(self.m, None if every else self.ch[c], self.states[c], len(self.ch) == 1)[0] if self.m else f"Проверьте электрод {self.names[c]}."
        return {"channel": None if every else self.names[c], "state": self.states[c], "held_s": round(self.held[c], 1), "action": act,
                "reason": "Пропал контакт у всех электродов сразу" if every else f"Электрод {self.names[c]}: {TITLES[self.states[c]][0].lower() + TITLES[self.states[c]][1:]}",
                "say": [voice.SYSTEM["contact_all"]] if every else [t for t in (voice.SYSTEM["contact"], voice.press(place)) if t]}

    def resume(self, warned: bool = True) -> bool:
        """Человек продолжил. Возвращает, восстановлен ли сигнал. Если пауза была из-за контакта (warned), а он не вернулся,
        та же причина больше не останавливает, пока контакт не вернётся: решение человека. После обычной паузы правило действует как прежде."""
        ok = self.restored
        if warned:
            self.waived = {c: s for c, s in enumerate(self.states) if s in CONTACT}
        for c in range(len(self.ch)):
            self.held[c] = 0.0
            self.recent[c].clear()
        return ok

    def as_dict(self, blind: bool = False) -> dict:
        """blind — слепой режим: показывается только наличие контакта, без движения и мышц (иначе это обратная связь по заданию)."""
        rows = []
        for n, s in zip(self.names, self.states):
            s = "ok" if blind and s not in CONTACT and s != "wait" else s
            rows.append({"name": n, "state": s, "level": "bad" if s in CONTACT else s if s in ("ok", "wait") else "warn", "title": TITLES[s]})
        got, lost = sum(a for a, _ in self.loss), sum(b for _, b in self.loss)
        return {"channels": rows, "lost_pct": round(100 * lost / max(1, got + lost), 1), "board": self.board}


class ClockCheck:
    """Скрытые потери: при переполнении буфера плата выбрасывает отсчёты, а счётчик не увеличивает. Их видно только по часам компьютера на длинном отрезке.
    Опоздание потока = время приёма минус время, которое занимают принятые отсчёты. Bluetooth может только задержать пакет, поэтому сравниваются НАИМЕНЬШИЕ
    опоздания за блок: дрожание их не сдвигает, а потеря сдвигает навсегда. Только сведения: запись по этому признаку не останавливается."""
    FS, BLOCK_S, MIN_S = 500.2, 10.0, 60.0  # частота расчётная (делитель АЦП), в разных измерениях 499,8–500,7
    TOL_S, TOL_RATE = 0.1, 5e-4  # запас на дрожание и на неточность самой частоты (1,8 с за час)

    def __init__(self) -> None:
        self.done = 0  # найдено на прежних непрерывных отрезках
        self.restart()

    def restart(self) -> None:
        """Разрыв с неизвестным числом потерь: сравнивать с тем, что было до него, нельзя."""
        self.t0: int | None = None
        self.n, self.base, self.cur, self.block, self.found = 0, None, None, 0, 0
        self.elapsed = 0.0

    def observe(self, host_ns: int | None, n: int, broken: bool = False) -> None:
        """n — принято отсчётов вместе с потерями, известными по счётчику."""
        if host_ns is None:
            return
        if broken:
            self.done += self.found
            self.restart()
        if self.t0 is None:
            self.t0 = host_ns
            return
        self.n += n
        self.elapsed = (host_ns - self.t0) / 1e9
        lag, b = self.elapsed - self.n / self.FS, int(self.elapsed / self.BLOCK_S)
        if b > self.block:
            if self.base is None:
                self.base = self.cur
            elif self.elapsed >= self.MIN_S:
                late = self.cur - self.base
                self.found = round(late * self.FS) if late > self.TOL_S + self.TOL_RATE * self.elapsed else 0
            self.block, self.cur = b, None
        self.cur = lag if self.cur is None else min(self.cur, lag)

    @property
    def hidden(self) -> int:
        """Оценка скрытых потерь, отсчётов; 0 — в пределах допуска."""
        return self.done + self.found

    def as_dict(self) -> dict:
        return {"hidden_lost": self.hidden, "assumed_fs": self.FS, "checked_s": round(self.elapsed, 1), "tolerance_s": round(self.TOL_S + self.TOL_RATE * self.elapsed, 2)}


class Tally:
    """Хватит ли пригодных испытаний. Испытание потеряно, только если в нём точно не набралось чистого контакта; остальное решает отчёт.
    need — сколько нужно каждого задания, on_s — когда в этапе начинаются окна, good_s — сколько чистых секунд нужно одному испытанию."""

    def __init__(self, total: dict[str, int], need: int, on_s: dict[str, float], good_s: float = 0.0):
        self.total, self.need, self.on_s, self.good_s = dict(total), need, on_s, good_s
        self.lost = dict.fromkeys(total, 0)
        self.cur: int | None = None
        self.good, self.prev = 0.0, None
        self.closed: set[int] = set()

    def tick(self, trial: int, cls: str, t_in: float, ok: bool) -> None:
        if trial != self.cur:
            self.cur, self.good, self.prev = trial, 0.0, None
        if ok and trial not in self.closed and t_in - WIN_S >= self.on_s.get(cls, 0.0):
            self.good += WIN_S if self.prev is None else min(WIN_S, t_in - self.prev)
            self.prev = t_in
        else:
            self.prev = None

    def close(self, trial: int, cls: str) -> None:
        """Конец испытания или пауза внутри него: остаток после паузы в расчёт не входит."""
        if trial in self.closed or cls not in self.total:
            return
        self.closed.add(trial)
        got = self.good if trial == self.cur else 0.0
        if got <= 0 or got + 2 * HOP_S < self.good_s:  # до секунды с каждого края могло остаться незамеченным
            self.lost[cls] += 1

    def shortage(self) -> dict | None:
        """Уже гарантированно не хватит. Какого задания — не сообщается."""
        best = min(self.total[c] - self.lost[c] for c in self.total)
        return {"possible": best, "need": self.need} if best < self.need else None


# ---------------------------------------------------------------- после записи
def _spans(codes: list[str]) -> list[dict]:
    out: list[dict] = []
    for i, s in enumerate(codes):
        if out and out[-1]["state"] == s:
            out[-1]["b"] = (i + 1) * HOP_S
        else:
            out.append({"a": i * HOP_S, "b": (i + 1) * HOP_S, "state": s})
    return out


def summary(x: np.ndarray, fs: float, names: list[str], breaks: list[int] = (), *, adc: float | None = 4095.0, sig: str = "eeg", board: bool = True) -> dict:
    """Качество записи по времени для отчёта. x: (отсчёты, каналы) сырые, names — их имена, breaks — номера отсчётов, перед которыми разрыв.
    sig — eeg|emg|ecg|eog (guides.SIGNALS). board=False для симулятора и открытых наборов: там отсчёты не сравнимы с порогами платы.

    Возвращает JSON (новые поля могут добавляться, эти не меняются):
      version, seconds, step_s
      channels: [{name, good_pct, no_contact_pct, shares: {состояние: %}, spans: [{a, b, state}] в секундах подряд без пропусков,
                  contact_from_s: с какой секунды контакт держится не меньше 10 с подряд (None — ни разу), mains_rms, free_rms: медианы}]
      all_good_pct: доля секунд, когда хороши все каналы; no_contact_pct: когда хотя бы один канал без контакта
      common: True, если без контакта все каналы (их больше одного) не меньше 10 % времени: причина в общих электродах
      titles: подписи состояний. good = состояние ok; «gap» — рядом разрыв, не оценивается."""
    x = np.asarray(x, float)
    x = x[:, None] if x.ndim == 1 else x
    n, w, h, k = len(x), int(WIN_S * fs), int(HOP_S * fs), x.shape[1]
    br, eeg = np.array(sorted(int(b) for b in breaks)), sig == "eeg"
    m5 = int(EMPTY_S * fs)
    starts = range(0, max(0, n - w) + 1, h) if n >= w else []
    cut = lambda a, b: bool(len(br) and ((br > a) & (br < b)).any())
    rows: list[tuple[int, dict | None]] = [(i, None if cut(i, i + w) else features(x[i:i + w], fs, adc)) for i in starts]
    empty: dict[tuple[int, int], bool] = {}
    if board and eeg:
        for j in range(0, n - m5 + 1, m5):
            if not cut(j, j + m5):
                for c in range(k):
                    empty[j // m5, c] = is_empty(x[j:j + m5, c], fs) and not body_response(x[j:j + m5, c], fs)
    chans, table = [], []
    for c in range(k):
        bad, was = [], False
        for i, f in rows:
            s = "gap" if f is None else contact(f, c, eeg=eeg, board=board, empty=empty.get(((i + w // 2) // m5, c), False), was_free=was)
            was = s == "free"
            bad.append(s)
        ok = [f for (_, f), s in zip(rows, bad) if s is None]
        lim = tuple(_limit([f[q][c] for f in ok]) for q in ("slow", "hf"))
        codes = [s or minor(f, c, names[c], sig, lim, board and bool(jumps(x[i:i + w, c], fs))) for (i, f), s in zip(rows, bad)]
        table.append(codes)
        share = {s: round(100 * codes.count(s) / len(codes), 1) for s in dict.fromkeys(codes)} if codes else {}
        lost = np.array([s in CONTACT or s == "gap" for s in codes], bool)
        start = next((i for i in range(len(codes) - 9) if not lost[i:i + 10].any()), None)
        med = lambda q: round(float(np.median([f[q][c] for _, f in rows if f is not None])), 1) if any(f is not None for _, f in rows) else None
        chans.append({"name": names[c], "good_pct": share.get("ok", 0.0), "no_contact_pct": round(sum(share.get(s, 0.0) for s in CONTACT), 1), "shares": share,
                      "spans": _spans(codes), "contact_from_s": None if start is None else start * HOP_S, "mains_rms": med("mains"), "free_rms": med("free")})
    cols = list(zip(*table))
    pct = lambda q: round(100 * sum(map(q, cols)) / len(cols), 1) if cols else 0.0
    return {"version": VERSION, "seconds": round(n / fs, 1), "step_s": HOP_S, "channels": chans, "all_good_pct": pct(lambda q: all(s == "ok" for s in q)),
            "no_contact_pct": pct(lambda q: any(s in CONTACT for s in q)), "common": k > 1 and pct(lambda q: all(s in CONTACT for s in q)) >= 10, "titles": {**TITLES, "gap": "Разрыв связи"}}
