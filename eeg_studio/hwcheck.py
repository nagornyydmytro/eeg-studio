"""Правила проверки платы NPG Lite Beast: измерения, решения, отчёты. Один модуль для студии (hwlab.py) и служебная диагностика.

Модуль измеряет и записывает числа. Итог гейта и hardware_verified он не меняет: решает архитектор.
Отчёты: data/hw_reports/*.json, без сигнала и без сведений об участниках. Единицы — отсчёты АЦП."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config, dsp, recfmt, sigdiag

PINS = [f"A{i}P" for i in range(6)]
INPUT_RESPONSE = 1.5  # размах при касании, если 50 Гц не измерены (прежние отчёты)
# Касание входа, измерено на одной плате: 50 Гц выросли в 11,7–34 раза на отвечающих входах и в 1,0 на молчащем.
TOUCH_YES, TOUCH_NO = 5.0, 2.0  # между ними — «неясно»
TOUCH_MIN = 10.0  # отсчётов 50 Гц: рост с 0,2 до 1 отсчёта — шум, а не касание
TOUCH_FLOOR = 1.0  # свободный вход тише одного отсчёта считается за один
TOUCH_RAIL = 5.0  # % отсчётов на пределе: касание, которое упёрлось в предел измерения (так было у A0P)
QUIET_RATIO = 0.1  # канал тише медианы остальных в 10 раз без электродов: вход проверяется касанием
MAX_LOSS_PCT = 1.0  # предварительный порог диагностики (не критерий гейта): утверждает архитектор
VERDICT = {"responds": "отвечает", "none": "не отвечает", "unclear": "неясно", "skipped": "не проверен"}

# docs/HARDWARE_CAPABILITIES.md: 400 мА·ч [S10]; около 70 мА по словам разработчика [S7, №25], измерений производителя нет; ниже 5 % поток прекращается [S4]
BATTERY_MAH, BOARD_MA, BATTERY_EMPTY = 400.0, 70.0, 5
FREE_AFTER = 2 * 2 ** 30  # столько места на диске должно остаться после длительного теста


class NotReady(RuntimeError):
    pass


def keep_awake(on: bool) -> None:
    """Просит Windows не засыпать, пока работает этот процесс. Настройки питания не меняются, действие кончается вместе с процессом.
    Просьба принадлежит потоку: включать и выключать её должен один и тот же."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


# ---------------------------------------------------------------- измерения
def measure(x: np.ndarray, fs: float, adc_max: float | None) -> list[dict]:
    """Короткое окно живого сигнала теми же величинами, что и analyse()."""
    x = np.asarray(x, float)
    f = sigdiag.features(x, fs, adc_max)
    return [{"channel": c + 1, "rms_adc": round(float(x[:, c].std()), 2), "mains_adc": round(float(f["mains"][c]), 2), "rail_pct": round(100 * float(f["saturated"][c]), 2)}
            for c in range(x.shape[1])]


def hidden_loss(t_ns: np.ndarray, n: np.ndarray, fs: float, win_s: float = 5.0, step_s: float = 0.1) -> list[dict]:
    """Скачки отставания «принято отсчётов» от часов ПК. Плата увеличивает счётчик только у упакованных отсчётов, поэтому потеря
    внутри платы по счётчику не видна, но сдвигает минимальную задержку навсегда (обычная задержка Bluetooth - временно).
    t_ns, n - время и число отсчётов (с учётом известных потерь) каждого пакета."""
    if len(t_ns) < 2:
        return []
    t = (t_ns - t_ns[0]) / 1e9
    late = t - (np.cumsum(n) - n[0]) / fs
    k = (t // win_s).astype(int)
    low = [(i * win_s, float(late[k == i].min())) for i in np.unique(k)]
    return [{"at_s": round(b[0], 1), "samples": int(round((b[1] - a[1]) * fs))} for a, b in zip(low, low[1:]) if b[1] - a[1] > step_s]


def analyse(rec_dir: Path, training: bool = False) -> dict:
    """Числа по записи с реальной платы. Запись не с платы отклоняется; training — учебная проверка на симуляторе, доказательством не считается."""
    r = recfmt.RecordingReader(rec_dir)
    if not training and (r.meta.get("source_kind") != "device" or r.meta.get("simulated")):
        raise NotReady(f"источник записи «{r.meta.get('source_kind')}»: это не измерение платы")
    fs, adc_max = float(r.meta["fs"]), r.meta.get("adc_max")
    spans = [a for _, a in r.iter_span_arrays()]
    t = np.concatenate([a["t"] for a in spans] or [np.zeros(0, "i8")]).astype(np.int64)
    n = np.concatenate([a["n"] for a in spans] or [np.zeros(0, "u4")]).astype(np.int64)
    cnt = {k: int(sum(int(a[k].sum()) for a in spans)) for k in ("dup", "ooo", "mal")}
    st, gaps = r.stats(), r.gaps()
    dur = float(t[-1] - t[0]) / 1e9 if len(t) > 1 else 0.0
    dt = np.diff(t) / 1e6
    lost = st["lost_samples"]
    # частота считается без пауз, во время которых неизвестно, сколько отсчётов потеряно
    first = np.cumsum(n) - n
    broken = np.zeros(len(n), bool)
    for g in gaps:
        if not g.get("certain") and len(n):
            broken[max(0, int(np.searchsorted(first, int(g["sample"]), "right")) - 1)] = True
    on_s, got = float(dt[~broken[1:]].sum()) / 1e3, int(n[1:][~broken[1:]].sum())
    wins, mains = [], []
    lo, hi, sat = np.full(r.n_channels, np.inf), np.full(r.n_channels, -np.inf), np.zeros(r.n_channels)
    for _, block in r.iter_blocks(int(fs * 10)):
        x = np.asarray(block, dtype=np.float64)
        lo, hi = np.minimum(lo, x.min(axis=0)), np.maximum(hi, x.max(axis=0))
        if adc_max:
            sat += ((x <= 2) | (x >= adc_max - 2)).sum(axis=0)
        if len(x) >= fs * 5:
            wins.append([dsp.channel_quality(x[:, c], fs, adc_max) for c in range(r.n_channels)])
            mains.append(measure(x, fs, adc_max))
    pos = r.meta.get("positions") or []
    chans = []
    for c in range(r.n_channels):
        q, m = [w[c] for w in wins], [w[c] for w in mains]
        lv = [x.level for x in q]
        chans.append({"channel": c + 1, "position": pos[c] if c < len(pos) else None, "min": float(lo[c]) if r.n_samples else None, "max": float(hi[c]) if r.n_samples else None,
                      "saturated_pct": round(100 * sat[c] / max(1, r.n_samples), 3),
                      "rms_adc": round(float(np.median([x.rms for x in q])), 2) if q else None,
                      "line50_ratio": round(float(np.median([x.line_ratio for x in q])), 3) if q else None,
                      "mains_adc": round(float(np.median([x["mains_adc"] for x in m])), 2) if m else None,
                      "rail_pct": round(float(np.median([x["rail_pct"] for x in m])), 2) if m else None,
                      "level": max(set(lv), key=lv.count) if lv else "нет данных"})
    return {"session": rec_dir.name, "duration_s": round(dur, 1), "signal_s": round((r.n_samples + lost) / fs, 1), "n_samples": r.n_samples, "fs_nominal": fs,
            "fs_by_host_clock": round((got + lost) / on_s, 2) if on_s else None, "lost_samples": lost,
            "lost_pct": round(100 * lost / max(1, r.n_samples + lost), 4), "gaps": st["gaps"], "uncertain_gaps": st["uncertain_gaps"],
            "duplicates": cnt["dup"], "out_of_order": cnt["ooo"], "malformed": cnt["mal"],
            "batch_interval_ms": ({"p50": round(float(np.percentile(dt, 50)), 1), "p95": round(float(np.percentile(dt, 95)), 1), "max": round(float(dt.max()), 1)} if len(dt) else None),
            "hidden_loss": hidden_loss(t, n, fs) if not st["gaps"] else None,  # при разрывах отставание уже объяснено счётчиком
            "integrity": {"status": r.status, "bad_chunks": r.verify(), "problems": r.notes}, "unit": r.meta.get("unit"), "channels": chans}


# ---------------------------------------------------------------- решения
def quiet_channels(a: dict) -> list[int]:
    """Каналы, которые без электродов почти не ловят наводку, в отличие от остальных: перемычка, кабель или неисправный вход."""
    rms = [c["rms_adc"] or 0.0 for c in a["channels"]]
    return [i + 1 for i, v in enumerate(rms) if v < QUIET_RATIO * float(np.median(rms[:i] + rms[i + 1:]))]


def touch_ratio(free: dict, now: dict) -> float:
    return round(max(now["mains_adc"], TOUCH_FLOOR) / max(free["mains_adc"], TOUCH_FLOOR), 1)


def reacts(free: dict, now: dict) -> bool:
    """Вход отозвался на касание: 50 Гц выросли, или сигнал упёрся в предел, чего без касания не было."""
    rail = now.get("rail_pct") or 0.0
    return touch_ratio(free, now) >= TOUCH_YES and now["mains_adc"] >= TOUCH_MIN or rail >= TOUCH_RAIL > 5 * (free.get("rail_pct") or 0.0)


def judge_touch(free: list[dict], now: list[dict], i: int) -> dict:
    """Решение о входе канала i+1 по окнам «без касания» и «касание»."""
    b, r = max(free[i]["rms_adc"], 0.1), max(now[i]["rms_adc"], 0.1)
    out = {"channel": i + 1, "pin": PINS[i], "rms_free": b, "rms_touched": r, "change": round(max(r / b, b / r), 2)}
    if now[i].get("mains_adc") is None or free[i].get("mains_adc") is None:
        v, note = "responds" if out["change"] >= INPUT_RESPONSE else "none", "50 Гц не измерены, решение по размаху"
    else:
        x = touch_ratio(free[i], now[i])
        other = [PINS[k] for k in range(len(now)) if k != i and reacts(free[k], now[k])]
        out.update(mains_free=free[i]["mains_adc"], mains_touched=now[i]["mains_adc"], x50hz=x, rail_pct=now[i].get("rail_pct"), others=other)
        if reacts(free[i], now[i]):
            v, note = "responds", "" if x >= TOUCH_YES else "сигнал упёрся в предел измерения"
        elif x >= TOUCH_NO:
            v, note = "unclear", "реакция слабее, чем у исправного входа"
        elif x <= 1 / TOUCH_NO:
            v, note = "unclear", "помеха при касании уменьшилась"
        elif other:
            v, note = "unclear", f"вместо него отозвался {', '.join(other)}: возможно, палец на соседнем выводе"
        else:
            v, note = "none", "реакции на касание нет"
    return {**out, "verdict": v, "result": VERDICT[v], "note": note, "responds": v == "responds"}


def input_response(base: dict, touched: list[dict]) -> list[dict]:
    """touched[i] - запись при касании входа канала i+1. Судится только этот канал."""
    return [judge_touch(base["channels"], a["channels"], i) for i, a in enumerate(touched)]


# ---- A5P. Шаги: сосед (способ работает?), два касания, рычажок, разъём VibZ+; удача после правки подтверждается вторым касанием
A5P_PIN = {"neighbour": 4}


def a5p_next(res: dict[str, str]) -> str | None:
    """Следующий шаг по уже полученным решениям {шаг: решение}; None — выводов достаточно."""
    yes = lambda k: res.get(k) == "responds"  # noqa: E731
    for k in ("neighbour", "touch1", "touch2"):
        if k not in res:
            return k
        if k == "neighbour" and not yes(k):
            return None
    if yes("touch1") and yes("touch2"):
        return None
    for k in ("lever", "reseat"):
        if k not in res:
            return k
        if yes(k):
            if k + "2" not in res:
                return k + "2"
            if yes(k + "2"):
                return None
    return None


def a5p_conclusion(res: dict[str, str]) -> dict:
    """Что можно и чего нельзя сказать о входе A5P."""
    yes = lambda *k: all(res.get(q) == "responds" for q in k)  # noqa: E731
    cannot = ["Подходит ли канал 6 для ЭЭГ: касание не проверяет усиление, шум и сравнимость с другими каналами."]
    if not yes("neighbour"):
        return {"verdict": "unclear", "title": "Проверка не удалась", "can": ["Соседний вход A4P не отозвался, хотя раньше был исправен. Значит, касание в этот раз не сработало."],
                "cannot": ["Исправен ли A5P: по этой проверке о нём сказать нельзя."], "next": "Повторите: касайтесь голого металла вывода, плата от аккумулятора."}
    if yes("touch1", "touch2"):
        return {"verdict": "responds", "title": "A5P отвечает", "can": ["Сигнал с вывода A5P доходит до компьютера: два касания подряд дали реакцию."], "cannot": cannot, "next": "Каналом 6 можно пользоваться после обычной проверки сигнала с электродом."}
    for k, title, why in (("lever", "Похоже, дело в рычажке A5", "Вход заработал, когда рычажок A5 переставили. Причина, вероятно, в положении рычажка или его контакте."),
                          ("reseat", "Похоже, дело в разъёме VibZ+", "Вход заработал, когда VibZ+ вставили заново и плату перезапустили. Причина, вероятно, в контакте между платами.")):
        if yes(k, k + "2"):
            return {"verdict": "contact", "title": title, "can": [why], "cannot": ["Не пропадёт ли контакт снова: проверьте вход ещё раз в другой день.", *cannot], "next": "Повторите проверку A5P завтра. До этого пользуйтесь каналами 1–5."}
    if any(v == "responds" for k, v in res.items() if k != "neighbour"):
        return {"verdict": "unclear", "title": "A5P отвечает через раз", "can": ["Хотя бы раз сигнал с A5P дошёл до компьютера, но реакция не повторилась."],
                "cannot": ["Где пропадает контакт: под пальцем, в рычажке или в разъёме.", *cannot], "next": "Канал 6 пока не используйте. Повторите проверку."}
    if any(res.get(k) == "unclear" for k in ("touch1", "touch2", "lever", "reseat")):
        return {"verdict": "unclear", "title": "Об A5P вывода нет", "can": ["Реакция была слабее, чем у исправного входа, или отзывался сосед."], "cannot": ["Исправен ли A5P.", *cannot], "next": "Повторите проверку, касаясь только вывода A5P."}
    skipped = [n for k, n in (("lever", "рычажок"), ("reseat", "разъём VibZ+")) if res.get(k, "skipped") == "skipped"]
    return {"verdict": "none", "title": "A5P не отвечает", "can": ["Соседний вход отзывается, а A5P нет: касание вывода A5P не доходит до компьютера.", *([] if skipped else ["Перестановка рычажка и VibZ+ не помогла."])],
            "cannot": [*([f"Не помогает ли {' и '.join(skipped)}: этот шаг пропущен."] if skipped else []), "Где обрыв: в штырьке, рычажке, разъёме, усилителе или в самой плате. Для этого нужны приборы.", "Окончательно ли вход неисправен."],
            "next": "Канал 6 не используйте. Для опытов хватает каналов 1–5."}


# ---- поток
def _intact(a: dict) -> bool:
    return a["integrity"]["status"] == "closed" and not a["integrity"]["bad_chunks"] and not a["integrity"]["problems"]


def hidden_check(parts: list[dict]) -> dict[str, bool]:
    """Скрытые потери видны только по ряду без разрывов. Не измерено — не значит «нет»: такого пункта в отчёте не будет, а describe() скажет об этом словами."""
    if any(p["hidden_loss"] is None for p in parts):
        return {}
    return {"нет скрытых потерь внутри платы": not any(p["hidden_loss"] for p in parts)}


def check_stream(a: dict, need_s: float) -> dict[str, bool]:
    """Технические проверки разбора пакетов (HW-00). Не решение о гейте."""
    return {"длительность достаточна": a["duration_s"] >= 0.95 * need_s, "частота по часам ПК 500 Гц ±2 %": bool(a["fs_by_host_clock"]) and abs(a["fs_by_host_clock"] / a["fs_nominal"] - 1) <= 0.02,
            "6 каналов": len(a["channels"]) == 6, "нет нераспознанных пакетов": a["malformed"] == 0,
            f"потери не больше {MAX_LOSS_PCT:g} %": a["lost_pct"] <= MAX_LOSS_PCT, "нет разрывов с неизвестной потерей": a["uncertain_gaps"] == 0,
            **hidden_check([a]),
            "значения в пределах 12 бит": all(c["min"] is not None and 0 <= c["min"] and c["max"] <= 4095 for c in a["channels"]),
            "запись целостна": _intact(a)}


def check_stability(parts: list[dict], hours: float, breaks: int = 0) -> dict[str, bool]:
    """Длительный тест (HW-02). Перерывы связи не прячутся: время без сигнала в длительность не входит. Не решение о гейте."""
    got = sum(min(p["duration_s"], p.get("signal_s", p["duration_s"])) for p in parts)
    return {"длительность достаточна": got >= 0.99 * hours * 3600, "без обрывов связи": len(parts) == 1 and not breaks,
            f"потери не больше {MAX_LOSS_PCT:g} %": bool(parts) and all(p["lost_pct"] <= MAX_LOSS_PCT for p in parts),
            "нет разрывов с неизвестной потерей": bool(parts) and all(p["uncertain_gaps"] == 0 for p in parts), **hidden_check(parts),
            "записи целостны": bool(parts) and all(_intact(p) for p in parts)}


# ---- аккумулятор и диск
def battery_forecast(pct: int | None, hours: float, reports: list[dict] = ()) -> dict:
    """Хватит ли заряда. Собственные прежние тесты точнее слов разработчика; без них это только оценка."""
    rate = None
    for d in reports:
        h = d.get("hours_recorded") or 0
        drop = (d.get("battery_start") or 0) - (d.get("battery_end") if d.get("battery_end") is not None else 1e9)
        if d.get("stage") == "stability" and d.get("evidence", True) and h >= 0.5 and drop >= 5:
            rate = drop / h
            break
    per_h, by = (rate, "по прошлому тесту этой студии") if rate else (100 * BOARD_MA / BATTERY_MAH, "по словам разработчика платы она потребляет около 70 мА, аккумулятор 400 мА·ч; измерений производителя нет")
    out = {"battery": pct, "pct_per_hour": round(per_h, 1), "measured": bool(rate), "basis": by}
    if pct is None:
        return {**out, "hours": None, "level": "warn", "text": f"Заряд платы неизвестен. Зарядите её полностью: на {hours:g} ч нужно не меньше {min(100, round(per_h * hours + BATTERY_EMPTY))} % ({by})."}
    h = max(0.0, (pct - BATTERY_EMPTY) / per_h)
    level = "bad" if h < hours else "warn" if h < 1.25 * hours else "ok"
    ru = f"{h:.1f}".replace(".", ",")
    tail = {"bad": f"На {hours:g} ч, скорее всего, не хватит: сначала зарядите плату.", "warn": "Запас небольшой, лучше сначала зарядить.", "ok": "Должно хватить."}[level]
    return {**out, "hours": round(h, 1), "level": level, "text": f"Заряд {pct} %, примерно на {ru} ч. {tail} Это оценка: {by}."}


def disk_need(seconds: float, fs: float, channels: int, sample_bytes: int) -> int:
    return int(seconds * (fs * (channels * sample_bytes + 1) + 40 * 60) * 1.1)  # отсчёты, счётчик и служебные строки приёма


def disk_problem(need: int, path: Path) -> str | None:
    free = shutil.disk_usage(path).free
    return None if free >= need + FREE_AFTER else f"На диске мало места: свободно {free / 2 ** 30:.1f} ГБ, нужно {(need + FREE_AFTER) / 2 ** 30:.1f} ГБ."


# ---------------------------------------------------------------- отчёты
def reports_dir() -> Path:
    return config.DATA_DIR / "hw_reports"


def code_sha() -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(config.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def recording_hash(d: Path) -> dict:
    """Одна контрольная сумма на все файлы записи: по ней видно, что отчёт относится именно к этим данным."""
    files = sorted(p for p in d.rglob("*") if p.is_file())
    h = hashlib.sha256("\n".join(f"{p.relative_to(d).as_posix()} {recfmt.sha256_file(p)}" for p in files).encode())
    return {"session": d.name, "files": len(files), "bytes": sum(p.stat().st_size for p in files), "sha256": h.hexdigest()}


def content_hash(rep: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in rep.items() if k != "content_sha256"}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def save_report(stage: str, data: dict, training: bool = False, emulated: bool = False) -> Path:
    from .app import VERSION
    d = reports_dir()
    d.mkdir(parents=True, exist_ok=True)
    rep = {"stage": stage, "measured_at": datetime.now().astimezone().isoformat(timespec="seconds"), "code_sha": code_sha(), "app_version": VERSION,
           "source": "эмулятор платы (проверка программы)" if emulated else "симулятор (учебная проверка)" if training else "реальная плата", "evidence": not (training or emulated),
           "gate_outcome": "не присвоен: учебная проверка не является доказательством" if training or emulated else "не присвоен: решает архитектор", **data}
    if training or emulated:
        rep["gates"] = []
    rep = json.loads(json.dumps(rep, ensure_ascii=False))  # сумма считается по тому, что действительно записано
    rep["content_sha256"] = content_hash(rep)
    base = f"{datetime.now():%Y%m%d-%H%M%S}_{stage}" + ("_training" if training else "")
    p, k = d / f"{base}.json", 1
    while p.exists():
        k += 1
        p = d / f"{base.replace('_', f'-{k}_', 1)}.json"
    recfmt.atomic_write_bytes(p, json.dumps(rep, ensure_ascii=False, indent=1).encode())
    return p


TITLES = {"link": "Связь", "inputs": "Входы", "a5p": "Вход A5P", "stability": "Длительный тест", "contacts": "Контакты электродов", "loop": "Задержка виртуальной лампы"}
ru_num = lambda v, k=2: f"{v:.{k}f}".rstrip("0").rstrip(".").replace(".", ",")  # noqa: E731


def describe(d: dict) -> dict:
    """Строка истории: название, итог (ok | issues | partial) и пояснение. Понимает и отчёты служебная диагностика."""
    stage, bad = str(d.get("stage", "")), [k for k, v in (d.get("checks") or {}).items() if not v]
    out = "issues" if bad else "ok"
    if stage == "inputs":
        rows = d.get("inputs") or []
        g = {v: [r["pin"] for r in rows if r.get("verdict", "responds" if r.get("responds") else "none") == v] for v in VERDICT}
        out = "ok" if rows and len(g["responds"]) == len(rows) else "issues"
        text = "; ".join(f"{VERDICT[v]}: {', '.join(p)}" for v, p in g.items() if p) or "ни один вход не проверен"
        text = text[0].upper() + text[1:]
    elif stage == "a5p":
        c = d.get("conclusion") or {}
        text, out = c.get("title", ""), "ok" if c.get("verdict") == "responds" else "issues"
    elif stage == "stability":
        parts = d.get("parts") or []
        n, lost = sum(p["n_samples"] for p in parts), sum(p["lost_samples"] for p in parts)
        text = f"{ru_num(d.get('hours_recorded') or 0)} ч из {ru_num(d.get('hours_requested') or 0)} ч, потеряно {ru_num(100 * lost / max(1, n + lost))} %, перерывов связи: {d.get('breaks', max(0, len(parts) - 1))}"
    elif stage == "loop":
        q = d["loop_ms"]["longest_wait"]
        text = f"медиана {ru_num(q['median'], 0)} мс, 95 % не дольше {ru_num(q['p95'], 0)} мс, максимум {ru_num(q['max'], 0)} мс; измерений: {q['n']}, зависаний: {d['stalls'] + d['page_stalls']}, потеряно {ru_num(d['lost_pct'])} %"
    elif d.get("first") or d.get("analysis"):
        a = d.get("first") or d["analysis"]
        text = f"{ru_num(a['fs_by_host_clock'] or 0, 1)} Гц, потеряно {ru_num(a['lost_pct'])} %, разрывов: {a['gaps']}"
    else:
        text = ""
    if any(p and "hidden_loss" in p and p["hidden_loss"] is None for p in (d.get("parts") or [d.get("first") or d.get("analysis")])):
        text += ". Скрытые потери внутри платы не измерены: мешают разрывы"
    if d.get("complete") is False:
        out = "partial"
        text = " ".join(x for x in (d.get("status_text"), text) if x)
    return {"stage": stage, "title": TITLES.get(stage, "Научный сбор" if stage.startswith("research") else stage), "at": d.get("measured_at"), "outcome": out, "text": text, "bad": bad, "training": d.get("evidence") is False}


def load_reports() -> list[tuple[str, dict]]:
    """Все отчёты, новые первыми. Испорченный файл пропускается и остаётся на диске."""
    out = []
    for p in sorted(reports_dir().glob("*_*.json"), reverse=True) if reports_dir().is_dir() else []:
        try:
            d = json.loads(p.read_text("utf-8"))
            if isinstance(d, dict) and d.get("stage"):
                out.append((p.stem, d))
        except (OSError, ValueError):
            continue
    return out
