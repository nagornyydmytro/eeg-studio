"""Подготовка к записи с человека: питание, проверка сигнала, допуск. Программа проверяет только то, что можно измерить:
зарядку ноутбука, USB-порт платы, связь и сам сигнал. Импеданс и положение переключателей не измеряются — их подтверждает человек."""
from __future__ import annotations

import sys

import numpy as np

from . import dsp, sigdiag
from .sigdiag import ALIVE_RMS, EMPTY_HZ, EMPTY_RMS, body_response, is_empty, slow_rms  # noqa: F401  (прежние имена: ими пользуются отчёты и тесты)

CHECK_S = 5.0  # окно проверки сигнала
MIN_BATTERY = 15  # %, ниже запись может оборваться; прошивка сама засыпает ниже 10 %
QUIET_RATIO = 0.1  # канал тише медианы остальных в 10 раз — вероятно, не подключён


def laptop_power() -> dict:
    """{'on_ac': bool|None, 'has_battery': bool|None} из Windows. None — узнать не удалось."""
    if sys.platform != "win32":
        return {"on_ac": None, "has_battery": None}
    import ctypes

    class S(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("pct", ctypes.c_ubyte), ("sys", ctypes.c_ubyte),
                    ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
    s = S()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return {"on_ac": None, "has_battery": None}
    return {"on_ac": {0: False, 1: True}.get(s.ac), "has_battery": None if s.flag == 255 else not s.flag & 128}


def board_on_usb() -> bool | None:
    """Плата подключена к компьютеру кабелем. None — узнать нельзя."""
    p = board_ports()
    return None if p is None else bool(p)


def board_ports() -> list[str] | None:
    """Активные COM-порты с USB-кодом ESP32-C6 (303A:1001). Только чтение реестра: порт не открывается, плата не перезагружается."""
    if sys.platform != "win32":
        return None
    import winreg as w

    def values(key):
        i = 0
        while True:
            try:
                yield w.EnumValue(key, i)[1]
            except OSError:
                return
            i += 1

    def subkeys(key):
        i = 0
        while True:
            try:
                yield w.EnumKey(key, i)
            except OSError:
                return
            i += 1
    try:
        with w.OpenKey(w.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as k:
            live = {str(v).upper() for v in values(k)}
    except OSError:
        return []  # активных последовательных портов нет
    out = []
    try:
        base = r"SYSTEM\CurrentControlSet\Enum\USB"
        with w.OpenKey(w.HKEY_LOCAL_MACHINE, base) as root:
            for dev in [d for d in subkeys(root) if d.upper().startswith("VID_303A&PID_1001")]:
                with w.OpenKey(root, dev) as dk:
                    for inst in list(subkeys(dk)):
                        try:
                            with w.OpenKey(dk, inst + r"\Device Parameters") as pk:
                                if (name := str(w.QueryValueEx(pk, "PortName")[0]).upper()) in live and name not in out:
                                    out.append(name)
                        except OSError:
                            continue
        return out
    except OSError:
        return None


def power_problems(usb: bool | None = None) -> list[str]:
    """Обязательное: плата без USB. Зарядка ноутбука записи не мешает: связь только по Bluetooth, требования производителя для NPG Lite нет."""
    usb = board_on_usb() if usb is None else usb
    out = []
    if usb:
        out.append("Плата подключена кабелем USB. Отсоедините его: с электродами на теле плата работает только от аккумулятора.")
    return out


def serial_power_problems(power: dict | None = None) -> list[str]:
    """Плата с потоком по USB: человек соединён с компьютером проводом, поэтому компьютер должен работать от аккумулятора."""
    if (laptop_power() if power is None else power)["on_ac"]:
        return ["Плата соединена с компьютером кабелем USB. Отключите зарядку ноутбука: с электродами на теле компьютер должен работать от аккумулятора."]
    return []


def signal_check(raw: np.ndarray, fs: float, adc_max: float | None, montage, *, live: bool, lost: int, battery: int | None, simulated: bool, disorder: int = 0, gaps: int = 0, calibrated: bool = True) -> dict:
    """Проверка последних CHECK_S секунд. level: ok | warn | wait | bad; wait и bad не дают начать запись. Прошлое дольше CHECK_S не помнится:
    отметка держится только на сигнале, который есть сейчас.
    calibrated=False — чужое устройство: пороги, измеренные в отсчётах NPG Lite, к нему не применяются. action — одно самое важное действие (steps — что делать, если оно не помогло)."""
    items: list[dict] = []

    def add(id_, level, title, text=""):
        items.append({"id": id_, "level": level, "title": title, "text": text})

    def act(key, steps, title="Что сделать"):
        return {"key": key, "title": title, "text": steps[0], "steps": steps}
    out = {"ready": False, "items": items, "channels": [], "progress": 0, "source": "simulator" if simulated else "board", "action": None}
    if not live and not calibrated:
        t = "Устройство не присылает данные. Проверьте его и подключите заново в «Оборудовании»."
        add("link", "bad", "Нет данных от устройства", t)
        return {**out, "action": act("link", [t])}
    if not live:
        add("link", "bad", "Нет данных от платы", "Включите плату и подождите подключения. Если не помогло, выключите её на 5 секунд и включите снова.")
        return {**out, "action": act("link", ["Включите плату и подождите подключения.", "Выключите плату на 5 секунд и включите снова."])}
    n = int(CHECK_S * fs)
    x = raw[-n:]
    prog = min(1.0, len(x) / n)
    if gaps >= 2:  # каждый разрыв начинает проверку заново: без объяснения она выглядела бы зависшей
        add("link", "bad", "Связь прерывается", f"Разрывов за полминуты: {gaps}. Поднесите плату ближе к компьютеру.")
    if prog < 1:
        if gaps < 2:
            add("wait", "wait", "Слушаю сигнал", "Сидите спокойно несколько секунд.")
        return {**out, "progress": round(prog, 2), "action": act("link", ["Поднесите плату ближе к компьютеру."]) if gaps >= 2 else None}
    share = lost / max(1, lost + n)
    if gaps < 2:
        add("link", "bad" if share > 0.05 else "warn" if share > 0.01 or disorder else "ok", "Источник: симулятор" if simulated else "Связь по Bluetooth" if calibrated else "Связь с устройством",
            "Много пропусков: поднесите плату ближе к компьютеру." if share > 0.01 else f"Пакеты приходят не по порядку: {disorder}. Они отброшены." if disorder else "")
    if battery is not None:
        add("battery", "bad" if battery < MIN_BATTERY else "warn" if battery < 30 else "ok", f"Заряд платы {battery} %",
            "Снимите электроды и зарядите плату." if battery < MIN_BATTERY else "Может не хватить на длинную запись." if battery < 30 else "")
    sig = montage.signal
    board, eeg = not simulated and calibrated, sig == "eeg"
    v = np.stack([x[:, c] if c < x.shape[1] else np.zeros(n) for c in montage.channels], axis=1).astype(float)
    w, h = int(sigdiag.WIN_S * fs), int(sigdiag.HOP_S * fs)
    wins = [sigdiag.features(v[i:i + w], fs, adc_max) for i in range(n - w, -1, -h)][::-1]  # последнее окно — самое свежее
    chans, rms = [], []
    for k, c in enumerate(montage.channels):
        y = v[:, k]
        q = dsp.channel_quality(y, fs, adc_max, rail=True)
        y0 = y - y.mean()
        rms.append(float(np.sqrt(np.mean((y0 - np.convolve(y0, np.ones(5) / 5, "same")) ** 2)) + q.rms) if q.level != "flat" else 0.0)
        free = [f["free"][k] >= sigdiag.FREE_RMS for f in wins] if board else [False]
        flat = q.level == "flat" or bool(wins[-1]["flat"][k])
        sat = float(dsp.at_rail(y, adc_max).mean())
        chans.append({"channel": c + 1, "name": montage.names[k], "pin": f"A{c}P" if calibrated else f"канал {c + 1}", "rms": round(q.rms, 1), "line_share": round(q.line_ratio, 2), "saturated": round(100 * sat, 1),
                      "mains": round(float(np.median([f["mains"][k] for f in wins])), 1) if board else None, "free": round(float(np.median([f["free"][k] for f in wins])), 1) if board else None})
        n_jump = len(sigdiag.jumps(y, fs)) if board and eeg else 0
        # порядок важен: выше — причина, ниже — возможное следствие
        chans[-1]["state"] = ("flat" if flat else "saturated" if sat > sigdiag.SAT_SHARE else "free" if eeg and (free[-1] or all(free)) else "unstable" if n_jump > 1
                              else "settling" if eeg and any(free) else "quiet" if board and eeg and is_empty(y, fs) and not body_response(y, fs)  # только по последним секундам: электрод мог отойти после удачной проверки
                              else "jump" if n_jump else "loose" if any(free) else "ok")
        chans[-1]["_drift"] = abs(y[:n // 2].mean() - y[n // 2:].mean()) / (adc_max or np.inf) > 0.1
    med = float(np.median(rms)) if len(chans) >= 3 else None
    wide = [float(np.median([f["eeg"][k] for f in wins])) for k in range(len(chans))]
    alive = [c["name"] for c in chans if c["state"] not in (*sigdiag.CONTACT, "unstable")]
    for k, c in enumerate(chans):
        name, pin = c["name"], c["pin"]
        if c["state"] == "ok":
            others = [z for j, z in enumerate(wide) if j != k and chans[j]["name"] in alive]  # с пустыми входами не сравнивать
            high = board and c["mains"] >= sigdiag.MAINS_HIGH or not board and c["line_share"] > 0.9
            c["state"] = ("faint" if med and rms[k] < QUIET_RATIO * med else "drift" if c["_drift"] else "loud" if len(others) > 1 and wide[k] > sigdiag.OUTLIER * np.median(others)
                          else "mains" if high else "ok")
        s = c["state"]
        c["level"] = "bad" if s in (*sigdiag.CONTACT, "unstable", "faint") else "wait" if s in ("jump", "settling") else "ok" if s == "ok" else "warn"
        c["title"] = sigdiag.TITLES.get(s, "Вход похож на неподключённый")
        if s == "quiet" and alive:  # минус и REF у каналов общие: раз соседний чувствует тело, дело в этом электроде, его контакте или переключателе
            t = f"Электрод {name} не чувствует тело, а {alive[0]} чувствует, значит электроды за ушами работают. Прижмите {name}, проверьте {pin} и его переключатель, затем стисните зубы на 2 секунды. Не помогло — замените чашечку {name}"
        elif s == "quiet":
            t = f"Электрод {name} пока не чувствует тело: уровень как у пустого входа. Проверьте {pin}, минус, REF и переключатель. Затем стисните зубы на 2 секунды: если контакт есть, отметка станет зелёной"
        elif s in ("ok", "mains"):
            t = sigdiag.mains_text(c["mains"], sig) if board else sigdiag.TITLES[s]
        else:
            t = {"flat": f"Канал молчит: проверьте провод и контакт {pin}", "saturated": "Сигнал упирается в предел: прижмите электрод", "faint": f"Канал намного тише остальных: электрод {name} или контакт {pin} не подключён",
                 "free": f"Вход {pin} похож на неподключённый: электрод {name} не касается кожи или провод не вставлен", "unstable": f"Контакт {name} прерывается: закрепите электрод и провод",
                 "settling": "Контакт только что появился, проверяю ещё несколько секунд", "jump": "Электрод или провод только что шевельнулся, проверяю ещё несколько секунд",
                 "drift": "Сигнал плывёт: подождите полминуты или прижмите электрод", "loud": "Сигнал намного сильнее остальных: проверьте, не шевелится ли провод"}.get(s, f"Вход похож на неподключённый: проверьте электрод {name} и провод {pin}")
        c["text"] = t
        c.pop("_drift")
    out.update(channels=chans, progress=1.0, ready=all(i["level"] not in ("bad", "wait") for i in [*items, *chans]),
               note="Качество контакта оценивается по самому сигналу. Сопротивление электродов и положение переключателей плата не измеряет.")
    out["action"] = _first_action(items, chans, montage, act) if calibrated else _plain_action(items, chans, act)
    return out


def _plain_action(items: list[dict], chans: list[dict], act) -> dict | None:
    """Чужое устройство: гнёзд и переключателей NPG Lite у него нет."""
    if (it := next((i for i in items if i["level"] == "bad"), None)):
        return act(it["id"], [it["text"] or it["title"]])
    c = next((c for lv in ("bad", "wait", "warn") for c in chans if c["level"] == lv), None)
    if c is None:
        return None
    return act(f"{c['name']}:{c['state']}", [f"Проверьте электрод {c['name']} и его провод ({c['pin']})."], "Что сделать" if c["level"] == "bad" else "Подождите" if c["level"] == "wait" else "Можно улучшить")


def _first_action(items: list[dict], chans: list[dict], m, act) -> dict | None:
    """Самое важное одно действие: связь и заряд, затем общая причина, затем первый плохой канал."""
    it = next((i for i in items if i["level"] == "bad"), None)
    if it:
        return act(it["id"], ["Снимите электроды и зарядите плату." if it["id"] == "battery" else "Поднесите плату ближе к компьютеру."])
    lost = [c for c in chans if c["level"] == "bad"]
    if len(chans) > 1 and len(lost) == len(chans):
        return act("common", sigdiag.steps(m, None, lost[0]["state"]))
    order = [*sigdiag.CONTACT, "unstable", "faint", "settling", "jump", "loose", "mains", "drift", "loud"]
    c = min((c for c in chans if c["state"] != "ok"), key=lambda c: order.index(c["state"]), default=None)
    if c is None:
        return None
    return act(f"{c['name']}:{c['state']}", sigdiag.steps(m, c["channel"] - 1, c["state"], len(chans) == 1), "Что сделать" if c["level"] == "bad" else "Подождите" if c["level"] == "wait" else "Можно улучшить")
