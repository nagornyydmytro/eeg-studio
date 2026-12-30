"""Автоматические отчёты по записям. Методика версионируется: результат = файл results/<запись>.<метод>.v<версия>.json, старые версии не перезаписываются.

Правила фиксированы ДО новых записей и одинаковы для всех условий и участников; порог артефактов один для обоих условий.
alpha v1 считала его по всем окнам вместе: если окон с открытыми глазами больше (потерян этап), сильный альфа-ритм мог целиком отбрасываться как помеха.
alpha v2 считает порог размаха по каждому условию и берёт больший для всех окон; порог высоких частот, множитель и остальное прежние. v1 остаётся пересчитываемой. Методика alpha v1 выбрана после просмотра одной записи, поэтому для неё результат
разведочный (exploratory_sessions). Единицы — отсчёты АЦП: абсолютные величины разных людей и дней не сравниваются как физические.
Никаких диагнозов: отчёт описывает сигнал."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.stats import mannwhitneyu, theilslopes

from . import body_methods, cog_methods, config, dsp, mi_broad, mi_models, mi_switch, neuro_methods, nf_report, prep, storage, voice
from .experiments import guides, library, library_bio  # noqa: F401  (регистрирует сценарии)
from .ml.physiology import sign_flip_p

METHODS = {"alpha": 2, "alpha_short": 2, "bands": 2, "blink": 1, "emg": 1, "ecg": 1, "eog": 1, "erp": 1, "mi": 4, "hand": 2,
           "mi_pair": 2, "screen": 1, "effort": 1, "fatigue": 1, "hrv": 1, "iaf": 1, "nf_calib": 1, "nf_check": 1}
PARAMS = {
    "alpha": {"skip_s": 3.0, "epoch_s": 2.0, "mad_k": 3.0, "alpha_hz": [8, 13], "total_hz": [1, 45], "narrow_hz": [4, 30], "min_epochs": 5, "min_cycles": 2,
              "peak_hz": [7, 14], "peak_over_background": 1.5, "clear_ratio": 1.5},
    # Блоки по 10 с дают только три окна: нужно меньше окон в блоке, но больше циклов. Чистых данных требуется столько же (10 окон на условие).
    "alpha_short": {"skip_s": 3.0, "epoch_s": 2.0, "mad_k": 3.0, "alpha_hz": [8, 13], "total_hz": [1, 45], "narrow_hz": [4, 30], "min_epochs": 2, "min_cycles": 5,
                    "peak_hz": [7, 14], "peak_over_background": 1.5, "clear_ratio": 1.5},
    "bands": {"skip_s": 0.5, "epoch_s": 1.0, "mad_k": 3.0, "min_epochs": 5},
    "blink": {"band_hz": [1, 10], "mad_k": 6.0, "after_s": 2.2},
    "emg": {"band_hz": [20, 200], "skip_s": 0.7},
    "ecg": {"band_hz": [5, 25], "bpm": [40, 180], "refractory_s": 0.33, "max_rr_jump": 0.4},
    "eog": {"band_hz": [0.3, 10], "base_s": 0.4, "after_s": 2.3},
    "erp": {"band_hz": [1, 20], "pre_s": 0.2, "post_s": 0.8, "mad_k": 3.0, "min_trials": 10},
    "mi": {"win_s": mi_switch.WIN_S, "step_s": mi_switch.STEP_S, "skip_s": mi_switch.SKIP_S, "bands_hz": {k: list(v) for k, v in mi_switch.BANDS.items()}, "norm_s": mi_switch.NORM_S,
           "min_trials": mi_switch.MIN_TRIALS, "alpha": mi_switch.ALPHA, "artifact_mad_k": 5.0, "react_s": mi_switch.REACT_S, "lag_s": mi_switch.LAG_S, "empty_rms": prep.EMPTY_RMS, "empty_hz": list(prep.EMPTY_HZ)},
}
# настоящее сжатие: те же окна и ритмы, что у воображения; вывод по мю и бете над C3, порог 0,05 поделён на две проверки
PARAMS["hand"] = {**PARAMS["mi"], "alpha": 0.05 / 2, "side": "beta C3-C4, Mann-Whitney", "side_alpha": 0.05}
for _k in ("alpha", "alpha_short", "bands"):  # bands v2: при общем пороге условие с сильным ритмом целиком уходило в помехи
    PARAMS[_k]["threshold"] = "ptp_max_by_condition"
OLD_PARAMS = {(k, 1): {a: b for a, b in PARAMS[k].items() if a != "threshold"} for k in ("alpha", "alpha_short", "bands")}
OLD_PARAMS["mi", 1] = {a: b for a, b in PARAMS["mi"].items() if a not in ("react_s", "lag_s", "empty_rms", "empty_hz")}
OLD_PARAMS["hand", 1] = {a: b for a, b in PARAMS["hand"].items() if a not in ("side", "side_alpha")}
OLD_PARAMS["mi", 2] = dict(PARAMS["mi"])
PARAMS["mi"]["model_choice"] = {"from_motor_channels": 2, "candidates": mi_models.available(["C3", "C4"]), "folds": mi_models.FOLDS, "rule": "simplest_within_1se"}
PARAMS["mi"]["pace"] = "false_on_per_rest_min; delay_from_action"  # v3: темп управления лампой
# другие пары состояний: тот же расчёт, что у первой (методика mi v3); полосы и электроды пары лежат в самом отчёте
PARAMS["mi_pair"] = {**{k: v for k, v in PARAMS["mi"].items() if k != "bands_hz"}, "engine": "mi v3"}
# подбор состояния: короткий скрининг, наборы проверяются по циклам, вывод с поправкой Холма на число пар
PARAMS["screen"] = {**{k: v for k, v in PARAMS["mi"].items() if k in ("win_s", "step_s", "skip_s", "norm_s", "artifact_mad_k", "react_s")},
                    "folds": 6, "permutations": 499, "alpha": 0.05, "correction": "holm", "min_trials": 8, "min_acc": 0.6}
OLD_PARAMS["mi", 3], OLD_PARAMS["mi_pair", 1] = dict(PARAMS["mi"]), dict(PARAMS["mi_pair"])
for _k in ("mi", "mi_pair"):  # v4: без видящего глаза лобного электрода и при любом сомнении в помехах проверка не пройдена
    PARAMS[_k]["guard"] = {"p": mi_switch.GUARD_P, "blink_p": mi_switch.BLINK_P, "min_blinks": mi_switch.MIN_BLINKS, "max_blinks_min": mi_switch.MAX_BLINKS_MIN, "fall_db": mi_switch.FALL_DB, "pattern": "per_trial_p"}
PARAMS["mi_pair"]["engine"] = "mi v4"
PARAMS["effort"] = {"band_hz": [20, 200], "skip_s": 1.0, "win_s": 0.5, "min_trials": 3, "steady_cv": 0.25}
PARAMS["fatigue"] = {"band_hz": [20, 200], "skip_s": 1.0, "win_s": 1.0, "min_s": 30, "min_share": 0.8, "drop_level": 0.5, "skip_hz": [66.65, 133.3, 199.9]}
PARAMS["hrv"] = {**PARAMS["ecg"], "min_clean_s": 300.0, "min_share": 0.95, "local_jump": 0.2, "local_n": 5, "refine_s": 0.05}
PARAMS["iaf"] = {"skip_s": 5.0, "epoch_s": 4.0, "mad_k": 3.0, "min_epochs": 10, "peak_hz": [7, 14], "cog_hz": [7, 13], "peak_over_background": 1.5, "halves_hz": 1.0}
PARAMS.update(nf_report.PARAMS)
EXPLORATORY = {("alpha", v): {"a59a35224cd72483"} for v in (1, 2)}  # отпечаток номера записи: сам номер в код не пишем


def params_of(method: str, version: int | None = None) -> dict:
    return PARAMS[method] if version in (None, METHODS[method]) else OLD_PARAMS[method, version]


OPEN, CLOSED = "eyes_open", "eyes_closed"


class AnalysisError(ValueError):
    pass


# ---------------------------------------------------------------- данные записи
def _results_dir() -> Path:
    d = config.PROFILE_DIR / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _setup_file(sid: str) -> Path:
    return _results_dir() / f"{sid}.setup.json"


def setup_of(meta: dict, results: Path | None = None) -> dict | None:
    """Подключение из паспорта записи, иначе внесённое позже отдельным файлом (сама запись не меняется)."""
    s = (meta.get("experiment") or {}).get("setup")
    if s:
        return s
    p = (results or _results_dir()) / f"{meta.get('id')}.setup.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else None


def add_setup(sid: str, montage_id: str, note: str = "") -> dict:
    meta = storage.open_session(sid).meta
    if (meta.get("experiment") or {}).get("setup"):
        raise AnalysisError("подключение уже записано вместе с сигналом и не меняется")
    p = library.BY_ID.get((meta.get("experiment") or {}).get("id") or "")
    m = next((m for q in ([p] if p else []) + [library.BY_ID["alpha_eyes"]] for m in guides.montages_for(q) if m.id == montage_id), None)
    if m is None:
        raise AnalysisError("нет такой схемы подключения")
    s = {**m.stamp(), "added_later": True, "added_at": time.time(), "note": str(note)[:200]}
    _setup_file(sid).write_text(json.dumps(s, ensure_ascii=False, indent=1), "utf-8")
    return s


def _segments(events: list[dict], n: int) -> list[dict]:
    """Интервалы задания с исходным class_id (покой не сворачивается в «нет команды», как при обучении)."""
    start, out = {}, []
    for e in events:
        k = (e.get("trial"), e.get("phase"))
        if e.get("kind") == "segment_start":
            start[k] = e
        elif e.get("kind") == "segment_end" and k in start:
            s = start.pop(k)
            out.append({"phase": s["phase"], "trial": int(s.get("trial", -1)), "cls": s.get("class_id"), "a": int(s["sample"]), "b": min(int(e["sample"]), n), "id": s.get("event_id")})
    return out


def _onsets(segs: list[dict], events: list[dict], exp: dict, fs: float) -> list[dict]:
    """Начало действия = фактический конец голосовой команды. Конец считается по журналу озвучки: план + опоздание + длительность;
    момент прихода отметки на сервер ограничивает его сверху. Нет отметки (звук выключен) — берётся длина команды из паспорта."""
    ends = (exp.get("voice") or {}).get("cue_ends")
    if not ends:
        return segs
    ack = {e.get("ref_event_id"): e for e in events if e.get("kind") == "voice_ack" and (e.get("payload") or {}).get("status") in ("played", "fallback")}
    for s in segs:
        if s["phase"] != "cue":
            continue
        e = ack.get(s["id"])
        if e:
            q = e["payload"]
            t = s["a"] + int(((q.get("planned_ms") or 0) + (q.get("late_ms") or 0) + (q.get("dur_ms") or 0)) / 1000 * fs)
            s["on"], s["heard"] = int(np.clip(int(e["sample"]), t, t + 0.5 * fs)), True
        else:
            s["on"], s["heard"] = s["a"] + int(float(ends.get(s["cls"], 0)) * fs), False
    return segs


def _cut_after_pause(segs: list[dict], gaps: list[dict]) -> list[dict]:
    """После паузы или потери связи внутри этапа неизвестно, что делал человек: остаток этапа в расчёт не входит."""
    stops = sorted(int(g["sample"]) for g in gaps if g.get("reason") in ("pause", "reconnect", "disconnect"))
    for s in segs:
        k = next((x for x in stops if s["a"] < x < s["b"]), None)
        if k is not None:
            s["b"], s["cut"] = k, True
    return segs


def _filt(x: np.ndarray, fs: float, lo: float, hi: float, breaks: list[int], order: int = 4) -> np.ndarray:
    """Фильтр без сдвига фазы отдельно на каждом непрерывном куске: разрыв не размазывается на соседние данные."""
    hi = min(hi, fs / 2 * 0.95)
    sos = signal.butter(order, [lo, hi], "bandpass", fs=fs, output="sos")
    out = np.zeros(x.shape)
    cuts = [0, *sorted({b for b in breaks if 0 < b < len(x)}), len(x)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a > 60:
            out[a:b] = signal.sosfiltfilt(sos, x[a:b] - x[a:b].mean(axis=0), axis=0, padlen=min(b - a - 1, int(3 * fs)))
    return out


def clip_threshold(v: np.ndarray, k: float) -> float:
    """Верхний порог: медиана + k·1,4826·MAD, повторяется без уже отброшенных до сходимости. Все условия вместе."""
    v = np.asarray(v, dtype=float)
    keep, thr = np.ones(len(v), bool), float("inf")
    for _ in range(20):
        m = np.median(v[keep])
        thr = float(m + k * 1.4826 * np.median(np.abs(v[keep] - m)) + 1e-9)
        new = v <= thr
        if (new == keep).all():
            break
        keep = new
    return thr


def limit_by_condition(m: np.ndarray, who: list, k: float, least: int = 1) -> np.ndarray:
    """Порог по каналам для испытаний (n×каналы): больший из порогов отдельных условий, чтобы сильный ритм одного из них не считался помехой."""
    who = np.asarray(who)
    gs = [m[who == c] for c in dict.fromkeys(who.tolist()) if (who == c).sum() >= least] or [m]
    return np.max([[clip_threshold(v, k) for v in g.T] for g in gs], axis=0)


def _saturated(x: np.ndarray, adc: float | None) -> np.ndarray:
    return ((x <= 2) | (x >= adc - 2)) if adc else np.zeros(x.shape, bool)


def _limits(ep: list[dict], k: float, by_cls: bool) -> tuple[np.ndarray, np.ndarray]:
    """Пороги размаха и высоких частот по каналам, общие для всех окон. by_cls: для размаха больший из порогов отдельных условий
    (в 1–45 Гц входит сама альфа); высокие частоты от альфы не зависят, их порог всегда общий."""
    groups = [[e for e in ep if e["cls"] == c] for c in sorted({e["cls"] for e in ep})] if by_cls else [ep]
    lim = lambda gs, key: np.max([[clip_threshold(v, k) for v in np.array([e[key] for e in g]).T] for g in gs], axis=0)
    return lim(groups, "ptp"), lim([ep], "hf")


def _epochs(d: dict, segs: list[dict], skip_s, ep_s: float, k: float, by_cls: bool = False) -> tuple[list[dict], dict]:
    """Окна внутри интервалов и единая отметка пригодности: предел АЦП, разрыв, большой размах 1–45 Гц (моргание, движение), высокие частоты (мышцы)."""
    fs, x, br = d["fs"], d["x"], d["breaks"]
    w = int(ep_s * fs)
    y, h, sat = _filt(x, fs, 1, 45, br), _filt(x, fs, 55, 95, br), _saturated(x, d["adc"])
    ep = []
    for si, s in enumerate(segs):
        for i in range(int(s["a"] + (skip_s(s) if callable(skip_s) else skip_s) * fs), s["b"] - w + 1, w):
            ep.append({"seg": si, "cls": s["cls"], "i": i, "ptp": np.ptp(y[i:i + w], axis=0), "hf": h[i:i + w].std(axis=0),
                       "why": "разрыв связи" if any(i < b < i + w for b in br) else "предел измерения" if sat[i:i + w].mean(axis=0).max() > 0.005
                       else "нет сигнала" if np.ptp(x[i:i + w], axis=0).min() < 1e-9 else None})
    ok = [e for e in ep if e["why"] is None]
    thr = {}
    if ok:
        tp, th = _limits(ok, k, by_cls)
        thr = {"ptp": tp.round(2).tolist(), "hf": th.round(3).tolist()}
        for e in ok:
            e["why"] = "моргание или движение" if (e["ptp"] > tp).any() else "мышцы или шум" if (e["hf"] > th).any() else None
    return ep, thr


def _psd(x: np.ndarray, fs: float) -> np.ndarray:
    w = np.hanning(len(x))[:, None]
    return (2 * np.abs(np.fft.rfft(signal.detrend(x, axis=0) * w, axis=0)) ** 2 / (fs * (w ** 2).sum())).T  # (каналы, частоты)


def _band(p: np.ndarray, f: np.ndarray, lo: float, hi: float, inclusive: bool = False) -> float:
    m = (f >= lo) & ((f <= hi) if inclusive else (f < hi))
    return float(p[..., m].sum(axis=-1).mean() * (f[1] - f[0]))


def _reject_summary(ep: list[dict]) -> dict:
    why: dict[str, int] = {}
    for e in ep:
        if e["why"]:
            why[e["why"]] = why.get(e["why"], 0) + 1
    n, ok = len(ep), sum(1 for e in ep if e["why"] is None)
    return {"total": n, "clean": ok, "rejected": n - ok, "reasons": why}


def ru(v: float, nd: int = 1) -> str:
    return f"{v:.{nd}f}".rstrip("0").rstrip(".").replace(".", ",") if nd else f"{v:.0f}"


def _r(v, n=4):
    return None if v is None or not np.isfinite(v) else float(f"{float(v):.{n}g}")


# ---------------------------------------------------------------- методы
def _alpha(d: dict, params: str = "alpha") -> dict:
    q = params_of(params, d.get("version"))
    segs = [s for s in d["segs"] if s["phase"] == "cue" and s["cls"] in (OPEN, CLOSED)]
    pairs = []
    for i in range(0, len(segs) - 1, 2):
        c = {segs[i]["cls"]: i, segs[i + 1]["cls"]: i + 1}
        if len(c) == 2:
            pairs.append((c[OPEN], c[CLOSED]))
    if not pairs:
        raise AnalysisError("в записи нет ни одной пары «открыты / закрыты»: эксперимент остановлен слишком рано")
    ep, thr = _epochs(d, segs, q["skip_s"], q["epoch_s"], q["mad_k"], "threshold" in q)
    fs, w = d["fs"], int(q["epoch_s"] * d["fs"])
    f = np.fft.rfftfreq(w, 1 / fs)
    for e in ep:
        e["p"] = _psd(d["x"][e["i"]:e["i"] + w], fs)

    def cycles(ok, need):
        out = []
        for n, (o, c) in enumerate(pairs):
            row = {"cycle": n + 1, "valid": True}
            for key, si in (("open", o), ("closed", c)):
                all_, good = [e for e in ep if e["seg"] == si], [e for e in ep if e["seg"] == si and ok(e)]
                row[key] = {"kept": len(good), "total": len(all_)}
                if len(good) < need:
                    row["valid"] = False
                if good:
                    m = np.mean([e["p"] for e in good], axis=0)
                    a = _band(m, f, *q["alpha_hz"], True)
                    row[key].update(abs=a, rel=a / _band(m, f, *q["total_hz"]), rel_narrow=a / _band(m, f, *q["narrow_hz"]), psd=m)
            if row["valid"]:
                row["ratio"] = row["closed"]["abs"] / max(row["open"]["abs"], 1e-12)
                row["rel_ratio"] = row["closed"]["rel"] / max(row["open"]["rel"], 1e-12)
                row["narrow_ratio"] = row["closed"]["rel_narrow"] / max(row["open"]["rel_narrow"], 1e-12)
            out.append(row)
        return out

    rows = cycles(lambda e: e["why"] is None, q["min_epochs"])
    good = [r for r in rows if r["valid"]]
    gm = lambda rs, k: float(np.exp(np.mean([np.log(max(r[k], 1e-12)) for r in rs]))) if rs else None
    # чувствительность: тот же расчёт без отбраковки и с более строгим порогом; на вывод не влияет, показывает устойчивость
    sens = []
    for name, k in (("без исключения помех", None), ("основной порог", q["mad_k"]), ("строгий порог", 2.0)):
        base = [e for e in ep if e["why"] not in ("разрыв связи", "предел измерения", "нет сигнала")]
        if k is None:
            keep = {id(e) for e in base}
        elif k == q["mad_k"]:
            keep = {id(e) for e in ep if e["why"] is None}
        else:
            tp, th = _limits(base, k, "threshold" in q) if base else ([], [])
            keep = {id(e) for e in base if (e["ptp"] <= tp).all() and (e["hf"] <= th).all()}
        rs = [r for r in cycles(lambda e: id(e) in keep, min(3, q["min_epochs"])) if r["valid"]]
        sens.append({"name": name, "epochs": len(keep), "cycles": len(rs), "ratio": _r(gm(rs, "ratio"))})
    m: dict = {}
    spectra, peak = None, None
    if good:
        po, pc = (np.mean([r[k]["psd"].mean(axis=0) for r in good], axis=0) for k in ("open", "closed"))
        show = (f >= 1) & (f <= 45)
        spectra = {"freqs": f[show].tolist(), "open": [_r(v) for v in po[show]], "closed": [_r(v) for v in pc[show]]}
        # фон 1/f по соседним частотам; пик засчитывается, только если выше фона и не на краю диапазона
        bg = ((f >= 3) & (f < 7)) | ((f > 14) & (f <= 30))
        co = np.polyfit(np.log(f[bg]), np.log(pc[bg] + 1e-12), 1)
        pk = (f >= q["peak_hz"][0]) & (f <= q["peak_hz"][1])
        over = pc[pk] / np.exp(np.polyval(co, np.log(f[pk])))
        j = int(np.argmax(over))
        if 0 < j < pk.sum() - 1 and over[j] >= q["peak_over_background"]:
            peak = float(f[pk][j])
        mean = lambda k, key: float(np.mean([r[k][key] for r in good]))
        m = {"alpha_ratio": gm(good, "ratio"), "alpha_rel_ratio": gm(good, "rel_ratio"), "alpha_narrow_ratio": gm(good, "narrow_ratio"), "peak_hz": peak,
             "abs_open": mean("open", "abs"), "abs_closed": mean("closed", "abs"), "rel_open": 100 * mean("open", "rel"), "rel_closed": 100 * mean("closed", "rel")}
    p_val = sign_flip_p(np.log([r["ratio"] for r in good])) if good else None
    up = sum(r["ratio"] > 1 for r in good)
    notes = []
    if len(good) < q["min_cycles"]:
        v = ("insufficient", "Данных недостаточно", f"После исключения помех пригодны {len(good)} из {len(rows)} циклов. Поправьте электроды, старайтесь реже моргать и повторите.")
    elif up == len(good) and len(good) >= 3 and m["alpha_ratio"] >= q["clear_ratio"] and m["alpha_narrow_ratio"] > 1 and peak:
        v = ("clear", "Альфа-ритм усиливается при закрытых глазах", f"Мощность 8–13 Гц выше в {ru(m['alpha_ratio'])} раза, рост есть во всех циклах, виден пик на {ru(peak)} Гц.")
    elif up == len(good) and len(good) < 3 and m["alpha_ratio"] >= q["clear_ratio"]:
        v = ("weak", "Усиление видно, но пригодных циклов мало", f"Мощность 8–13 Гц выше в {ru(m['alpha_ratio'])} раза в {len(good)} пригодных циклах из {len(rows)}. Для уверенного вывода нужны все три: расслабьте лоб и веки и повторите.")
    elif m["alpha_ratio"] > 1 and up * 2 > len(good):
        v = ("weak", "Слабое или неустойчивое усиление", "Рост есть не везде, он невелик, либо отдельный пик не найден. Повторите запись или поставьте электрод на затылок.")
    else:
        v = ("absent", "Усиления альфа-ритма не видно", "Это допустимый результат: у части людей альфа слабая, а на лбу она ниже, чем на затылке. Это не признак болезни.")
    if good and p_val is not None:
        notes.append(f"Циклов: {len(good)}. Точный тест даёт p = {ru(p_val, 3)}; меньше {ru(0.5 ** len(good), 3)} при таком числе циклов получить нельзя." + (" Для статистического вывода нужно не меньше пяти циклов." if len(good) < 5 else ""))
    kept = {k: sum(r[k]["kept"] for r in rows) / max(1, sum(r[k]["total"] for r in rows)) for k in ("open", "closed")}
    if min(kept.values()) < 0.5:
        notes.append("В одном из условий исключено больше половины данных: результат менее надёжен.")
    if "O1" not in d["names"] and "Oz" not in d["names"] and "O2" not in d["names"]:
        notes.append("Электрод не на затылке: альфа-ритм здесь слабее, а источник по одному электроду определить нельзя.")
    order = [s["cls"] for s in segs]
    if order == [OPEN, CLOSED] * len(pairs):
        notes.append("Порядок условий постоянный: постепенное расслабление могло добавить к разнице.")
    strip = [{k: (v2 if not isinstance(v2, dict) else {a: (_r(b) if isinstance(b, float) else b) for a, b in v2.items() if a != "psd"}) if not isinstance(v2, float) else _r(v2) for k, v2 in r.items()} for r in rows]
    return {"metrics": m, "verdict": v, "notes": notes, "p_value": _r(p_val), "cycles": strip, "sensitivity": sens, "spectra": spectra, "threshold": thr,
            "epochs": _reject_summary(ep), "timeline": [{"t": round(e["i"] / fs, 1), "cls": e["cls"], "why": e["why"]} for e in ep]}


def _bands(d: dict) -> dict:
    q = params_of("bands", d.get("version"))
    phases = ("imagine",) if d["paradigm"] == "imagery" else ("cue",)
    segs = [s for s in d["segs"] if s["phase"] in phases or (s["phase"] == "rest" and d["include_none"])]
    for s in segs:
        if s["phase"] == "rest":
            s["cls"] = "none"
    if not segs:
        raise AnalysisError("в записи нет размеченных этапов")
    ep, thr = _epochs(d, segs, lambda s: max(q["skip_s"], voice.skip_s(d["exp"], 2.0, s["phase"])), q["epoch_s"], q["mad_k"], "threshold" in q)
    fs, w = d["fs"], int(q["epoch_s"] * d["fs"])
    f = np.fft.rfftfreq(w, 1 / fs)
    table = []
    for c in dict.fromkeys(s["cls"] for s in segs):
        all_, good = [e for e in ep if e["cls"] == c], [e for e in ep if e["cls"] == c and e["why"] is None]
        row = {"cls": c, "label": d["labels"].get(c, "Отдых" if c == "none" else c), "kept": len(good), "total": len(all_)}
        if len(good) >= q["min_epochs"]:
            p = np.mean([_psd(d["x"][e["i"]:e["i"] + w], fs) for e in good], axis=0)
            tot = _band(p, f, 1, 45)
            row["rel"] = {b: _r(100 * _band(p, f, lo, hi) / tot) for b, (lo, hi) in config.BANDS.items()}
        table.append(row)
    s = _reject_summary(ep)
    ok = [r for r in table if "rel" in r]
    m = {"clean_share": 100 * s["clean"] / max(1, s["total"])}
    v = (("described", "Запись обработана", "Показана доля каждого диапазона по условиям. Это описание сигнала: различие между строками само по себе не доказывает, что задание распознаётся. Проверка распознавания — в разделе «Модели».")
         if len(ok) == len(table) else ("insufficient", "Данных недостаточно", "В части условий после исключения помех почти ничего не осталось. Проверьте электроды и повторите."))
    return {"metrics": m, "verdict": v, "notes": [], "table": table, "epochs": s, "threshold": thr}


def _blink(d: dict) -> dict:
    q, fs = PARAMS["blink"], d["fs"]
    y = np.abs(_filt(d["x"], fs, *q["band_hz"], d["breaks"])).max(axis=1)
    med = np.median(y)
    thr = med + q["mad_k"] * 1.4826 * np.median(np.abs(y - med))
    cue, rest, amp = [], [], []
    n = int(q["after_s"] * fs)
    for s in d["segs"]:
        if s["phase"] not in ("cue", "rest") or s["b"] - s["a"] < fs * 0.5:
            continue
        if s["phase"] == "cue" and any(s["a"] < k < s["a"] + n for k in d["breaks"]):
            continue  # ответ прерван разрывом
        a = s["a"] + (0 if s["phase"] == "cue" else int(0.8 * fs))  # после подсказки моргание может закончиться уже в отдыхе
        w = y[a:min(a + n, len(y)) if s["phase"] == "cue" else s["b"]]
        if not len(w):
            continue
        (cue if s["phase"] == "cue" else rest).append(bool(w.max() > thr))
        if s["phase"] == "cue":
            amp.append(w.max())
    if not cue:
        raise AnalysisError("в записи нет подсказок моргания")
    hit, fa = 100 * np.mean(cue), 100 * np.mean(rest) if rest else 0.0
    ok = hit >= 80 and fa <= 40
    return {"metrics": {"blink_hit": hit, "blink_false": fa, "blink_snr": float(np.median(amp) / (med + 1e-9))}, "notes": [], "threshold": {"amp": _r(thr)},
            "verdict": ("clear", "Моргания хорошо видны", "Электрод на лбу снимает сигнал.") if ok else
            ("weak", "Моргания видны нечётко", "Проверьте, что электрод на лбу плотно прилегает, и моргайте по команде сильнее.")}


def _emg(d: dict) -> dict:
    q, fs = PARAMS["emg"], d["fs"]
    y = _filt(d["x"][:, :1], fs, *q["band_hz"], d["breaks"])[:, 0]
    nt = signal.iirnotch(50, 30, fs)
    y = signal.filtfilt(*nt, y)
    rms = {"grip": [], "relax": []}
    skip = max(q["skip_s"], voice.skip_s(d["exp"], 1.5))
    for s in d["segs"]:
        if s["cls"] in rms and s["phase"] == "cue" and s["b"] - s["a"] > (skip + 0.5) * fs and not s.get("cut"):
            rms[s["cls"]].append(float(np.sqrt(np.mean(y[int(s["a"] + skip * fs):s["b"]] ** 2))))
    n = min(map(len, rms.values()))
    if n < 3:
        raise AnalysisError("нужно не меньше трёх сжатий и трёх расслаблений")
    r = np.array(rms["grip"][:n]) / (np.array(rms["relax"][:n]) + 1e-9)
    ratio = float(np.exp(np.mean(np.log(r))))
    ok = ratio >= 2 and (r > 1).all()
    return {"metrics": {"emg_ratio": ratio}, "notes": [], "trials": [{"trial": i + 1, "grip": _r(a), "relax": _r(b)} for i, (a, b) in enumerate(zip(rms["grip"], rms["relax"]))],
            "verdict": ("clear", "Напряжение мышцы хорошо видно", f"При сжатии сигнал сильнее в {ru(ratio)} раза.") if ok else
            ("weak", "Разница мала", "Сдвиньте оба электрода на самую выпуклую часть мышцы и повторите.")}


def beats(y: np.ndarray, fs: float) -> np.ndarray:
    """Индексы R-зубцов: энергия наклона + адаптивный порог. y — сигнал 5–25 Гц."""
    q = PARAMS["ecg"]
    e = np.convolve(np.gradient(y) ** 2, np.ones(int(0.1 * fs)) / int(0.1 * fs), "same")
    w = int(2 * fs)
    top = np.median([e[i:i + w].max() for i in range(0, max(1, len(e) - w), w)] or [e.max()])
    pk, _ = signal.find_peaks(e, height=0.3 * top, distance=int(q["refractory_s"] * fs))
    return pk


def _ecg(d: dict) -> dict:
    q, fs = PARAMS["ecg"], d["fs"]
    segs = [s for s in d["segs"] if s["phase"] == "cue"]
    if not segs or segs[0]["b"] - segs[0]["a"] < 20 * fs:
        raise AnalysisError("для пульса нужно не меньше 20 секунд")
    a, b = segs[0]["a"], segs[0]["b"]
    y = _filt(d["x"][:, :1], fs, *q["band_hz"], d["breaks"])[:, 0]
    pk = beats(y[a:b], fs) + a
    rr, keep = np.diff(pk) / fs, []
    for i, v in enumerate(rr):
        gap = any(pk[i] < k <= pk[i + 1] for k in d["breaks"])
        keep.append(not gap and 60 / q["bpm"][1] <= v <= 60 / q["bpm"][0])
    ok = rr[np.array(keep, bool)] if len(rr) else rr
    med = np.median(ok) if len(ok) else np.nan
    steady = ok[np.abs(ok - med) <= q["max_rr_jump"] * med] if len(ok) else ok
    share = len(steady) / max(1, len(rr))
    if len(steady) < 15 or share < 0.8:
        return {"metrics": {}, "notes": [], "verdict": ("insufficient", "Пульс не определён", "Удары сердца не выделяются уверенно. Проверьте электроды на груди, сидите неподвижно и повторите.")}
    return {"metrics": {"hr_bpm": 60 / float(np.mean(steady)), "rr_ms": 1000 * float(np.mean(steady)), "rr_sd_ms": 1000 * float(np.std(steady, ddof=1))},
            "notes": [f"Удары сердца: {len(pk)}; пригодных интервалов {100 * share:.0f} %.", "Одно нестандартное отведение. Ритм сердца и здоровье по этой записи не оцениваются."],
            "rr": [_r(v) for v in rr], "verdict": ("described", "Пульс измерен", "Частота посчитана по интервалам между ударами.")}


def _eog(d: dict) -> dict:
    q, fs = PARAMS["eog"], d["fs"]
    y = _filt(d["x"][:, :1], fs, *q["band_hz"], d["breaks"])[:, 0]
    tr = []
    for s in d["segs"]:
        a = s["a"]
        if s["phase"] != "cue" or a < q["base_s"] * fs or a + q["after_s"] * fs > len(y) or any(a - q["base_s"] * fs < k < a + q["after_s"] * fs for k in d["breaks"]):
            continue
        w = y[a:a + int(q["after_s"] * fs)] - y[a - int(q["base_s"] * fs):a].mean()
        tr.append((s["cls"], float(w[np.argmax(np.abs(w))])))
    cls = list(dict.fromkeys(c for c, _ in tr))
    if len(cls) != 2 or min(sum(c == k for c, _ in tr) for k in cls) < 4:
        raise AnalysisError("нужно не меньше четырёх движений в каждую сторону")
    # честная проверка: знак для испытания определяется по остальным испытаниям
    hit = 0
    for i, (c, v) in enumerate(tr):
        rest = [(k, u) for j, (k, u) in enumerate(tr) if j != i]
        m = {k: np.median([u for kk, u in rest if kk == k]) for k in cls}
        hit += min(cls, key=lambda k: abs(v - m[k])) == c
    acc = 100 * hit / len(tr)
    med = {k: float(np.median([u for c, u in tr if c == k])) for k in cls}
    opp = med[cls[0]] * med[cls[1]] < 0
    return {"metrics": {"eog_correct": acc}, "notes": ["50 % — уровень случайного угадывания."], "table_eog": [{"label": d["labels"].get(k, k), "median": _r(v)} for k, v in med.items()],
            "verdict": ("clear", "Направление взгляда различается", "Отклонения в две стороны имеют разный знак.") if acc >= 80 and opp else
            ("weak", "Направления различаются плохо", "Держите голову неподвижно, переводите взгляд резче и проверьте электроды.")}


def _erp(d: dict) -> dict:
    q, fs = PARAMS["erp"], d["fs"]
    y = _filt(d["x"], fs, *q["band_hz"], d["breaks"])
    a0, b0 = int(q["pre_s"] * fs), int(q["post_s"] * fs)
    tr = [(s["cls"], y[s["a"] - a0:s["a"] + b0]) for s in d["segs"] if s["phase"] == "cue" and s["a"] >= a0 and s["a"] + b0 <= len(y)
          and not any(s["a"] - a0 < k < s["a"] + b0 for k in d["breaks"])]
    if not tr:
        raise AnalysisError("в записи нет звуковых стимулов")
    amp = np.array([np.ptp(w, axis=0).max() for _, w in tr])
    rare = d["exp"].get("rare")  # редкий стимул (в прежних записях тоны шли поровну: они считаются как раньше)
    # сильный ответ на редкий тон не должен целиком уйти в помехи: порог по каждому тону отдельно, для всех действует больший (как в D-019)
    groups = [np.array([c == k for c, _ in tr]) for k in {c for c, _ in tr}] if rare else [np.ones(len(tr), bool)]
    ok = amp <= max(clip_threshold(amp[g], q["mad_k"]) for g in groups)
    waves = []
    for c in dict.fromkeys(c for c, _ in tr):
        w = [w - w[:a0].mean(axis=0) for (k, w), o in zip(tr, ok) if k == c and o]
        if len(w) >= q["min_trials"]:
            waves.append({"cls": c, "label": d["labels"].get(c, c), "n": len(w), "mean": [_r(v) for v in np.mean(w, axis=0).mean(axis=1)[::4]]})
    notes = []
    if rare and len(waves) == 2:
        odd, std = sorted(waves, key=lambda q: q["cls"] not in rare)
        waves.append({"cls": "difference", "label": f"Разность: {odd['label'].lower()} минус {std['label'].lower()}", "n": odd["n"], "mean": [_r(a - b) for a, b in zip(odd["mean"], std["mean"])]})
        notes.append(f"Редких тонов в расчёте {odd['n']}, обычных {std['n']}. Разность показана для просмотра: статистически она не проверялась.")
    v = ("described", "Средний ответ построен", "Показано среднее по каналам. Время звука известно неточно, поэтому задержки волн не измеряются.") if waves else ("insufficient", "Данных недостаточно", "После исключения помех осталось слишком мало стимулов.")
    return {"metrics": {"clean_share": 100 * float(ok.mean())}, "notes": notes, "waves": waves, "times": [round((i - a0) / fs, 3) for i in range(0, a0 + b0, 4)],
            "epochs": {"total": len(tr), "clean": int(ok.sum()), "rejected": int((~ok).sum()), "reasons": {"моргание или движение": int((~ok).sum())} if (~ok).any() else {}}, "verdict": v}


EMPTY_TITLE = "Электрод не снимал сигнал с тела"


def pair_of(exp: dict) -> library.Pair:
    """Пара состояний записи: из паспорта, где она сохранена до начала, иначе из протокола; прежние записи — правая рука и покой."""
    p = (exp.get("mi") or {}).get("pair")
    q = library.BY_ID.get(exp.get("id") or "")
    return mi_switch.as_pair(p or (q.pair if q else None))


def _empty(d: dict) -> str | None:
    """Двигательный канал с платы не отличается от собственного шума её пустого входа. Только методика v2 и новее, только настоящая плата."""
    if d["meta"].get("source_kind") != "device" or d["meta"].get("simulated") or (d["setup"] or {}).get("contact_proven"):
        return None
    bad = [d["names"][c] for c in mi_switch.motor(d["names"], d.get("pair")) if prep.is_empty(d["x"][:, c], d["fs"])]
    return f"{', '.join(bad)}: уровень такой же, как у пустого входа платы. Мозговой активности в записи нет, поэтому распознавать было нечего. Дело не в участнике. Проверьте A0P, A0N, REF и переключатель, затем повторите." if bad else None


def _heard(d: dict) -> str:
    c = [s for s in d["segs"] if "on" in s]
    n = sum(s["heard"] for s in c)
    return f"Начало действия отсчитано от конца голосовой команды: по журналу озвучки в {n} из {len(c)} заданий." if c else ""


def _side(ts: list[dict], names: list[str]) -> dict | None:
    """Разница беты C3 − C4 при сжатии против покоя. Помеха, одинаковая на обоих электродах, из неё вычитается."""
    if not {"C3", "C4"} <= set(names):
        return None
    a, b = names.index("C3"), names.index("C4")
    g = {c: [np.mean([w["beta"][a] - w["beta"][b] for w in t["w"]]) for t in ts if t["cls"] == c] for c in (mi_switch.MOVE, mi_switch.REST)}
    if min(map(len, g.values())) < 3:
        return None
    mv, rs = g[mi_switch.MOVE], g[mi_switch.REST]
    return {"change": float(100 * (np.exp(np.median(mv) - np.median(rs)) - 1)), "p": float(mannwhitneyu(mv, rs)[1])}


def _hand(d: dict) -> dict:
    """Настоящее сжатие кисти: видит ли C3 ослабление мю и беты. Записи в модель управления по воображению не входят."""
    M = mi_switch
    d = {**d, "skip_s": voice.skip_s(d["exp"], 0.0), "segs": [{**s, "cls": {"hand_right": M.MOVE, "hand_rest": M.REST}.get(s["cls"], s["cls"])} for s in d["segs"]]}
    if not any(s["phase"] == "cue" for s in d["segs"]):
        raise AnalysisError("запись остановлена до первого задания")
    p = M.trials(d)
    ts = [t for t in p["trials"] if t["v"]]
    n = {c: sum(t["cls"] == c for t in ts) for c in (M.MOVE, M.REST)}
    er = [{**x, "change": _r(x["change"]), "p": _r(x["p"])} for x in M.erd(ts, d["names"])]
    c3 = {x["band"]: x for x in er if x["channel"] == "C3"}
    why: dict[str, int] = {}
    for t in p["trials"]:
        for w in t["why"]:
            why[w] = why.get(w, 0) + 1
    tot, ok = sum(t["total"] for t in p["trials"]), sum(len(t["v"]) for t in p["trials"])
    m = {"hand_mu": c3.get("mu", {}).get("change"), "hand_beta": c3.get("beta", {}).get("change")}
    notes = [x for x in (_heard(d),) if x]
    lo = min(n.values())
    side = _side(ts, d["names"]) if d["version"] > 1 else None
    if (e := _empty(d)):
        v = ("insufficient", EMPTY_TITLE, e)
    elif lo < M.MIN_TRIALS:
        v = ("insufficient", "Данных недостаточно", f"Пригодных заданий: сжатие {n[M.MOVE]}, покой {n[M.REST]}. Нужно не меньше {M.MIN_TRIALS} каждого.")
    else:
        hit = [x for x in c3.values() if x["change"] < 0 and x["p"] < PARAMS["hand"]["alpha"]]
        hf = {c: [np.mean([w["hf"].mean() for w in t["w"]]) for t in ts if t["cls"] == c] for c in (M.MOVE, M.REST)}
        muscle = np.median(hf[M.MOVE]) > np.median(hf[M.REST]) and float(mannwhitneyu(hf[M.MOVE], hf[M.REST])[1]) < 0.05
        if hit:
            t = " и ".join(f"{ {'mu': 'мю', 'beta': 'бета'}[x['band']]} на {ru(-x['change'], 0)} %" for x in hit)
            v = ("clear", "C3 видит движение руки", f"При сжатии ритмы ослабли: {t}. Электрод, подключение и расчёт работают. Можно переходить к мысленному движению.")
        else:
            v = ("absent", "Ослабления ритмов не видно", "Сигнал с тела есть, но мю и бета над C3 при сжатии достоверно не ослабли. Возможно, электрод стоит не над областью руки. Проверьте место C3 и повторите.")
        if side:  # вторичная проверка, назначена до первой записи с C4; на вывод о C3 не влияет
            m["hand_side"] = _r(side["change"])
            if side["change"] < 0 and side["p"] < PARAMS["hand"]["side_alpha"]:
                notes.append(f"Бета над C3 ослабла сильнее, чем над C4 (p = {ru(side['p'], 3)}). Так и должно быть при движении правой руки; общее напряжение мышц головы так не выглядит.")
            else:
                notes.append(f"Разницы между C3 и C4 не доказано (p = {ru(side['p'], 3)}). Изменение ритма могло быть общим для обеих сторон, в том числе из-за мышц.")
        if d["version"] > 1 and np.median(hf[M.MOVE]) < np.median(hf[M.REST]) and float(mannwhitneyu(hf[M.MOVE], hf[M.REST])[1]) < 0.05:
            notes.append("Вместе с ритмами ослабли и высокие частоты 55–95 Гц. Значит, в покое мышцы головы были напряжены сильнее, и часть ослабления беты может быть от них.")
        if muscle:
            notes.append("Во время сжатия выросли высокие частоты: в канал попадает напряжение мышц. Мышцы ритм усиливают, а не ослабляют, но могут скрыть его ослабление.")
    notes.append("Здесь рука двигалась на самом деле. Эти записи не участвуют в обучении управлению по воображению.")
    return {"epochs": {"total": tot, "clean": ok, "rejected": tot - ok, "reasons": why}, "erd": er, "course": M.course(d, p["limits"]), "metrics": m, "verdict": v, "notes": notes}


def _mi(d: dict) -> dict:
    """Три этапа «лампы»: обучение, независимая проверка, управление. Правила — в mi_switch."""
    M = mi_switch
    pr = d.get("pair") or library.HAND
    e = d["exp"].get("mi") or {"stage": "train", "params": M.STAGES["train"]}
    stage, d["skip_s"] = e["stage"], voice.skip_s(d["exp"], 0.0)
    cues = [s for s in d["segs"] if s["phase"] == "cue" and s["cls"] in (M.MOVE, M.REST)]
    if not cues:
        raise AnalysisError("запись остановлена до первого задания")
    full = len(cues) == 2 * int(e["params"]["trials_per_class"])
    p = M.trials(d, e["model"]["limits"] if stage == "test" else None)
    ts = [t for t in p["trials"] if t["v"]]
    n = {c: sum(t["cls"] == c for t in ts) for c in (M.MOVE, M.REST)}
    er = M.erd(ts, d["names"], d.get("pair"))
    of = lambda b: next((x["change"] for x in er if x["channel"] == "C3" and x["band"] == b), None)
    m = {"mi_correct": None, "mi_hit": None, "mi_false": None, "erd_mu": of("mu"), "erd_beta": of("beta"), "mi_cv": None}
    mi = {"stage": stage, "complete": full, "usable": min(n.values()) >= M.MIN_TRIALS, "n": {"move": n[M.MOVE], "rest": n[M.REST]}}
    if e.get("rule"):
        mi["shown"] = len(cues)
    why: dict[str, int] = {}
    for t in p["trials"]:
        for w in t["why"]:
            why[w] = why.get(w, 0) + 1
    tot, ok = sum(t["total"] for t in p["trials"]), sum(len(t["v"]) for t in p["trials"])
    out = {"epochs": {"total": tot, "clean": ok, "rejected": tot - ok, "reasons": why}, "erd": [{**x, "change": _r(x["change"]), "p": _r(x["p"])} for x in er], "course": M.course(d, p["limits"])}
    notes = [pr.watch]
    if any(x.startswith("Fp") for x in d["names"]):
        notes.append("Лобный электрод показывает моргания и часть изменений от закрытых глаз, но полностью закрытие глаз и взгляд не исключает: за этим следит помощник.")
    else:
        notes.append(f"Отдельного электрода для глаз не было. Крупные моргания исключаются по самому {d['names'][M.lead(d['names'], d.get('pair'))]}, но закрытие глаз и взгляд отдельно не проверены.")
    notes += [t for c, t in pr.lacks.items() if c not in d["names"]]
    if _heard(d):
        notes.append(_heard(d))
    empty = _empty(d) if d["version"] > 1 else None
    if empty:
        mi.update(usable=False, empty=True, **({"passed": False, "reason": "few", "attempt": e["attempt"]} if stage == "test" else {}))
        v = ("insufficient", EMPTY_TITLE, empty)
    elif stage == "train":
        few = min(n.values()) < M.RESUME_FROM
        if not full:
            v = ("insufficient", "Обучение прервано", "Пригодных испытаний слишком мало, блок лучше начать заново." if few else
                 f"Сохранено пригодных испытаний: {pr.a} {n[M.MOVE]}, {pr.b} {n[M.REST]}. Блок можно продолжить сегодня или в другой день: в обучении испытания складываются. Если вы остановили запись из-за ошибки участника, начните блок заново.")
        elif e.get("continues") and not mi["usable"]:
            v = ("described", "Обучение продолжено", "Эти испытания складываются с прерванным блоком. Что дальше, покажет мастер.")
        elif not mi["usable"]:
            v = ("insufficient", "Данных для обучения мало", f"После исключения помех осталось испытаний: {pr.a} {n[M.MOVE]}, {pr.b} {n[M.REST]}. Нужно не меньше {M.MIN_TRIALS} каждого.")
        else:
            fm = M.fit([d], choose=d["version"] > 2 and M.personal(d["names"], d.get("pair")))
            m["mi_cv"] = 100 * fm["cv"]
            notes += filter(None, [mi_broad.note(mi_broad.changes(ts, d["names"], M.motor(d["names"], d.get("pair")), M.MOVE, M.REST), pr.kind)])
            if "kind" in fm:
                mi["model_kind"] = fm["kind"]
                notes.append(f"Вид модели выбран только по этим испытаниям: {mi_models.TITLE[fm['kind']]}. Точность посчитана на испытаниях, которых не видел и сам выбор.")
            v = ("described", "Обучающие данные собраны", "По ним построена личная модель. Работает ли она, покажет только независимая проверка на новых испытаниях.")
        notes.append("Точность на обучении не доказывает распознавание: те же данные использованы для построения модели.")
    elif stage == "test":
        if not full:
            used = bool(e.get("rule")) and len(cues) >= e["rule"]["used_after"]
            if used:
                mi.update(used=True, passed=False, reason="stopped", attempt=e["attempt"], alpha=_r(e["alpha"]), model=e["model"]["digest"])
            v = ("insufficient", "Проверка не закончена", f"Показано заданий: {len(cues)}. Точность не считалась. Попытка использована: иначе неудачную проверку можно было бы остановить и начать новую с прежним порогом. Продолжить её нельзя, следующая проверка начнётся с начала."
                 if used else "Запись остановлена раньше времени, поэтому точность не считалась. Попытка не потрачена.")
        else:
            r = M.evaluate(d, e["model"], e["alpha"], (e.get("rule") or {}).get("eyes"), old=d["version"] < 4)
            mi.update(passed=r["passed"], reason=r["reason"], attempt=e["attempt"], alpha=_r(e["alpha"]), model=e["model"]["digest"])
            limit = (e.get("rule") or {}).get("eyes")
            if limit is not None and r["eyes"] and r["eyes"]["p"] <= limit:
                mi["eyes"] = True  # отказ мог получить другую причину (помехи, случайность), но след закрытых глаз есть
            if "blinks" in r:
                mi["blinks"] = r["blinks"]
            if r["reason"] == "blind":
                v = ("insufficient", "Глаза не проверены", f"{M.sight_text(r['sight'])} Закрытых глаз такой электрод не покажет. Точность не считалась, попытка не потрачена. Прижмите электрод на лбу, моргайте как обычно и повторите.")
            elif r["reason"] == "few":
                v = ("insufficient", "Данных недостаточно", f"После исключения помех осталось испытаний: {pr.a} {n[M.MOVE]}, {pr.b} {n[M.REST]}. Нужно не меньше {M.MIN_TRIALS} каждого. Попытка не потрачена.")
            else:
                q, a = r["eeg"], r["artifact"]
                m.update(mi_correct=100 * q["correct"] / q["n"], mi_hit=100 * q["hit"], mi_false=100 * q["false"])
                mi.update(p=_r(q["p"]), artifact_p=_r(a["p"]), artifact_correct=_r(100 * a["correct"] / a["n"]))
                out["scores"] = r["scores"]
                got = f"Верно {q['correct']} из {q['n']} новых испытаний, угадывание дало бы около половины."
                v = {None: ("clear", "Заданные задачи различены на новых испытаниях", got + " Модель была готова до проверки. Управление лампой открыто. " + ("Движение тела и закрытые глаза прибор сам не исключает: важно, чтобы помощник их не заметил." if d["version"] < 4 else "Явных признаков, что это сделали глаза или помехи, не найдено, но слабое влияние исключить нельзя. Мышцы рук и ног не измерялись, поэтому научным доказательством управления одним воображением это ещё не считается.")),
                     "eyes": ("weak", "Результат нельзя отделить от закрытых глаз", got + f" Но {pr.b} и {pr.a} различаются и по тому, что видит электрод на лбу: по альфа-ритму или морганиям. То и другое меняется, когда глаза закрываются или прикрываются. Управлением по воображению это считать нельзя."),
                     "chance": ("absent", "Распознавание не подтверждено", got + " Это нельзя отличить от случайности, поэтому лампа не включается. Такой результат нормален для первых сеансов."),
                     "artifact": ("weak", "Результат нельзя отделить от помех", got + f" Но {pr.b} и {pr.a} различаются и по одним лишь помехам: морганию, движению или мышцам. Управлением по воображению это считать нельзя."),
                     "unseen": ("weak", "Глаза не проверены", got + " Но электрода на лбу не было или его проверка не была назначена заранее, поэтому закрытые глаза нельзя отличить от воображения движения. Управление по воображению не подтверждено, лампа закрыта."),
                     "pattern": ("weak", "Различие есть, но не то, которое ожидалось", got + f" При этом {pr.miss}. Причина различия неизвестна, поэтому лампа закрыта.")}[r["reason"]]
                notes.insert(0, f"Точный тест Фишера: p {pv(q['p'])}, порог для попытки {e['attempt']} равен {ru(e['alpha'], 4)}. Та же проверка по одним помехам: p {pv(a['p'])}." + (f" Альфа-ритм на {r['eyes']['channel']}: разница {ru(r['eyes']['change'], 0)} %, p {pv(r['eyes']['p'])}." if r["eyes"] else ""))
    else:
        r = M.control_result(cues, d["lamp"], d["fs"])
        out["lamp"] = r["rows"]
        q = r.get("stat")
        if not full or not q:
            v = ("insufficient", "Управление не закончено", "Запись остановлена раньше времени.")
        else:
            m.update(mi_correct=100 * q["correct"] / q["n"], mi_hit=100 * q["hit"], mi_false=100 * q["false"])
            h = sum(x["lit"] for x in r["rows"] if x["cls"] == M.MOVE)
            f = sum(x["lit"] for x in r["rows"] if x["cls"] == M.REST)
            v = ("described", "Управление лампой записано", f"Лампа зажглась в {h} из {n_of(r['rows'], M.MOVE)} заданий «{pr.a}» и ложно в {f} из {n_of(r['rows'], M.REST)} заданий «{pr.b}».")
            if d["version"] > 2:
                pc = M.control_pace(cues, d["lamp"], d["fs"])
                m.update(mi_fpm=pc["per_min"], mi_delay=pc["delay_s"])
                mi["pace"] = {k: _r(x) if isinstance(x, float) else x for k, x in pc.items() if k != "delays_s"}
                if pc["per_min"] is not None:
                    notes.append(f"Ложных включений: {pc['false_on']} за {ru(pc['rest_s'], 0)} с {'покоя' if pr.b == 'покой' else f'заданий «{pr.b}»'}. Записано мало, поэтому настоящая частота может доходить до {ru(pc['per_min_max'], 1)} в минуту (граница 95 %).")
                if pc["delay_s"] is not None:
                    notes.append(f"Лампа зажигалась через {ru(pc['delay_s'], 1)} с после {'конца голосовой команды' if any('on' in s for s in cues) else 'начала команды'}: медиана по заданиям, их {len(pc['delays_s'])}.")
            notes.append(f"Заданий мало, это наблюдение, а не доказательство (p {pv(q['p'])}). Доказательством служит независимая проверка.")
    return {**out, "metrics": m, "verdict": v, "notes": notes, "mi": mi}


def _mi_pair(d: dict) -> dict:
    """Лампа с другой парой состояний: тот же расчёт, другие электроды, полосы и слова."""
    pair = pair_of(d["exp"])
    r = _mi({**mi_switch.canon(d, pair), "version": d["version"] + 2})  # mi_pair v1 считала методика mi v3, v2 — mi v4
    back = {mi_switch.MOVE: pair.on, mi_switch.REST: pair.off}
    for k in ("scores", "lamp"):
        for x in r.get(k) or []:
            x["cls"] = back[x["cls"]]
    drop = {"erd_mu", "erd_beta"} | (set() if pair.rest else {"mi_hit", "mi_false", "mi_fpm"})  # их подписи говорят о C3 и о покое
    r["metrics"] = {k: v for k, v in r["metrics"].items() if k not in drop}
    if pair.kind == "cognitive":
        r["notes"].append("Это мысленная задача, а не представление движения: выводов о двигательной области здесь нет.")
    return {**r, "pair": {"id": pair.id, "on": pair.on, "off": pair.off, "a": pair.a, "b": pair.b, "kind": pair.kind, "mode": pair.mode, "channels": list(pair.channels),
                          "bands_hz": {k: list(v) for k, v in pair.bands.items()}, "expect": [list(g) for g in pair.expect]}}


# ---------------------------------------------------------------- подбор состояния
def _ridge_acc(X: np.ndarray, Y: np.ndarray, fold: np.ndarray, lam: float = 0.2) -> np.ndarray:
    """Сбалансированная точность линейного дискриминанта на отложенных циклах. Y: (варианты меток, испытания) из 0 и 1; все варианты считаются сразу."""
    hit = np.zeros(Y.shape)
    for f in np.unique(fold):
        a, b = X[fold != f], X[fold == f]
        mu, sd = a.mean(0), a.std(0) + 1e-9
        a, b, y = (a - mu) / sd, (b - mu) / sd, Y[:, fold != f].astype(float)
        n1, n0 = y.sum(1), (1 - y).sum(1)
        m1, m0 = y @ a / n1[:, None], (1 - y) @ a / n0[:, None]
        S = a.T @ a - n1[:, None, None] * m1[:, :, None] * m1[:, None, :] - n0[:, None, None] * m0[:, :, None] * m0[:, None, :]
        S /= (n1 + n0 - 2)[:, None, None]
        k = X.shape[1]
        S = (1 - lam) * S + lam * np.trace(S, axis1=1, axis2=2)[:, None, None] / k * np.eye(k)
        w = np.linalg.solve(S, (m1 - m0)[:, :, None])[:, :, 0]
        hit[:, fold == f] = ((w @ b.T - ((m1 + m0) / 2 * w).sum(1)[:, None]) > 0) == (Y[:, fold == f] > 0)
    return ((hit * Y).sum(1) / Y.sum(1) + (hit * (1 - Y)).sum(1) / (1 - Y).sum(1)) / 2


def holm(p: list[float]) -> list[float]:
    """Поправка Холма на число сравнений."""
    out, top = [0.0] * len(p), 0.0
    for k, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        top = max(top, min(1.0, (len(p) - k) * p[i]))
        out[i] = top
    return out


def _screen(d: dict) -> dict:
    """Скрининг мысленных задач. Каждая пара судится по отложенным циклам, случайность — перестановкой меток внутри цикла.
    Это рекомендация, что обучать дальше: модель отсюда не сохраняется и лампу не открывает."""
    M, q = mi_switch, PARAMS["screen"]
    pairs = library.BY_ID[d["exp"]["id"]].screen
    d["skip_s"] = voice.skip_s(d["exp"], 0.0)
    order = [s for s in d["segs"] if s["phase"] == "cue"]
    if not order:
        raise AnalysisError("запись остановлена до первого задания")
    seen: dict[str, int] = {}
    cycle = {}
    for s in order:  # цикл — номер повторения своей задачи: порядок внутри цикла случайный
        cycle[s["trial"]] = seen[s["cls"]] = seen.get(s["cls"], -1) + 1
    rows, epochs, erd_ = [], None, []
    for pr in pairs:
        r = {"pair": pr.id, "title": f"{pr.a} и {pr.b}", "kind": pr.kind}
        if not any(all(e["ch"] in d["names"] and (not e.get("minus") or e["minus"] in d["names"]) for e in g) for g in pr.expect):
            rows.append({**r, "why": "нет нужных электродов"})
            continue
        # норма считается по чистым окнам всей записи, а не только этой пары: так же, как вживую
        p = M.trials(M.canon(d, pr))
        ts = [t for t in p["trials"] if t["v"]]
        n = {c: sum(t["cls"] == c for t in ts) for c in (M.MOVE, M.REST)}
        r["n"] = {"on": n[M.MOVE], "off": n[M.REST]}
        if min(n.values()) < q["min_trials"]:
            rows.append({**r, "why": "мало чистых испытаний"})
            continue
        X, y = np.array([np.mean(t["v"], axis=0) for t in ts]), np.array([t["cls"] == M.MOVE for t in ts], dtype=float)
        cyc = np.array([cycle[t["trial"]] for t in ts])
        fold = cyc * q["folds"] // (cyc.max() + 1)
        rng = np.random.default_rng(int(hashlib.sha256(f"{d['meta']['id']}:{pr.id}".encode()).hexdigest()[:8], 16))
        Y = np.repeat(y[None], q["permutations"] + 1, axis=0)
        for c in np.unique(cyc):
            at = np.flatnonzero(cyc == c)
            if len(at) == 2:
                flip = rng.random(q["permutations"]) < 0.5
                Y[1:, at] = np.where(flip[:, None], y[at][::-1], y[at])
        acc = {k: _ridge_acc(X[:, cut], Y, fold) for k, cut in (("eeg", slice(0, p["n_eeg"])), ("art", slice(p["n_eeg"], None)))}
        pval = {k: float((1 + (v[1:] >= v[0] - 1e-12).sum()) / len(v)) for k, v in acc.items()}
        er = M.erd(ts, d["names"], pr)
        rows.append({**r, "acc": _r(100 * acc["eeg"][0]), "p": pval["eeg"], "art_acc": _r(100 * acc["art"][0]), "art_p": pval["art"], "pattern": M.expected(er, d["names"], pr)})
        erd_ += [{**x, "pair": pr.id, "change": _r(x["change"]), "p": _r(x["p"])} for x in er]
    done = [r for r in rows if "acc" in r]
    if not done:
        return {"metrics": {}, "notes": [], "pairs": rows, "verdict": ("insufficient", "Данных недостаточно", "Ни для одной пары не хватило чистых испытаний. Прижмите электроды, расслабьте лицо и повторите.")}
    for r, p in zip(done, holm([r["p"] for r in done])):
        r["p_holm"] = _r(p)
        r["ok"] = p <= q["alpha"] and r["acc"] >= 100 * q["min_acc"] and r["art_p"] > q["alpha"] and r["pattern"]
        r["p"], r["art_p"] = _r(r["p"]), _r(r["art_p"])
    good = sorted((r for r in done if r["ok"]), key=lambda r: -r["acc"])
    best = good[0] if good else max(done, key=lambda r: r["acc"])
    lamp = {p.pair.id: p.id for p in library_bio.CATALOG if p.pair and p.staged}
    notes = [f"Сравнений: {len(done)}, вероятности случайного результата увеличены с учётом этого (поправка Холма).",
             "Процент лучшей пары завышен: её выбрали как лучшую на этих же данных. Настоящую точность покажет только независимая проверка лампы.",
             "Подбор состояния не открывает управление и не передаёт лампе модель: обучение начнётся с новых записей."]
    if not any(n.startswith("Fp") for n in d["names"]):
        notes.append("Электрода на лбу здесь нет: закрытые глаза могли дать такое же различие. Лампа проверит это отдельно.")
    if any(r["art_p"] <= q["alpha"] for r in done):
        notes.append("Пары, которые различаются и по одним помехам (моргание, движение, мышцы), не рекомендуются: " + ", ".join(r["title"] for r in done if r["art_p"] <= q["alpha"]) + ".")
    v = (("clear", f"Лучше всего различаются {best['title']}", f"Верно {ru(best['acc'], 0)} % при угадывании 50 %, p {pv(best['p_holm'])} с поправкой. Эту пару стоит обучать первой.") if good else
         ("absent", "Надёжно различимой пары нет", f"Лучший результат: {best['title']}, {ru(best['acc'], 0)} % при угадывании 50 %. Он не прошёл поправку, условие помех или ожидаемый рисунок ритмов. Запись короткая, поэтому это не доказывает, что пары неразличимы."))
    return {"metrics": {"screen_best": best["acc"]}, "notes": notes, "pairs": rows, "pair_erd": erd_, "verdict": v, **({"recommend": lamp[best["pair"]]} if good else {})}


# ---------------------------------------------------------------- мышцы: усилие и утомление
def _emg_y(d: dict, band: list) -> np.ndarray:
    y = _filt(d["x"][:, :1], d["fs"], *band, d["breaks"])[:, 0]
    return signal.filtfilt(*signal.iirnotch(50, 30, d["fs"]), y)


def _effort(d: dict) -> dict:
    q, fs = PARAMS["effort"], d["fs"]
    y, w = _emg_y(d, q["band_hz"]), int(q["win_s"] * d["fs"])
    skip = max(q["skip_s"], voice.skip_s(d["exp"], q["skip_s"]))
    got: dict[str, list] = {"effort_max": [], "effort_half": [], "relax": []}
    for s in d["segs"]:
        a = int(s["a"] + skip * fs)
        if s["phase"] != "cue" or s["cls"] not in got or s.get("cut") or s["b"] - a < 4 * w or any(a < k < s["b"] for k in d["breaks"]):
            continue
        r = np.array([np.sqrt(np.mean(y[i:i + w] ** 2)) for i in range(a, s["b"] - w + 1, w)])
        got[s["cls"]].append((float(np.sqrt(np.mean(r ** 2))), float(r.std() / (r.mean() + 1e-9))))
    n = min(map(len, got.values()))
    if n < q["min_trials"]:
        raise AnalysisError("нужно не меньше трёх сильных сжатий, трёх сжатий вполсилы и трёх расслаблений")
    lv = {k: np.array([v for v, _ in x[:n]]) for k, x in got.items()}
    net = {k: np.sqrt(np.maximum(lv[k] ** 2 - np.median(lv["relax"]) ** 2, 0)) for k in ("effort_max", "effort_half")}  # уровень покоя — шум входа, он к усилию не относится
    share = 100 * net["effort_half"] / (net["effort_max"] + 1e-9)
    cv = 100 * float(np.median([c for _, c in got["effort_half"][:n]]))
    apart = (lv["relax"] < lv["effort_half"]).all() and (lv["effort_half"] < lv["effort_max"]).all() and np.median(lv["effort_max"]) >= 2 * np.median(lv["relax"])
    v = (("clear", "Уровни усилия различаются", f"Вполсилы сигнал составил {ru(float(np.median(share)), 0)} % от полного усилия. Неровность удержания {ru(cv, 0)} %.") if apart else
         ("weak", "Уровни усилия перекрываются", "Сделайте разницу между сильным сжатием и сжатием вполсилы заметнее и проверьте, что электроды на самой выпуклой части мышцы."))
    return {"metrics": {"effort_half": float(np.median(share)), "effort_cv": cv}, "verdict": v,
            "levels": [{"cycle": i + 1, **{k: _r(lv[k][i]) for k in lv}, "share": _r(share[i])} for i in range(n)],
            "notes": ["Процент относится к силе электрического сигнала, а не к силе в килограммах: связь между ними у каждой мышцы своя.", "Полное усилие измерено в этой же записи. Между днями и людьми его величину сравнивать нельзя."]}


def _fatigue(d: dict) -> dict:
    """Медианная частота спектра ЭМГ по секундам удержания. Исследовательский показатель: утомлением его называют только при ровном усилии."""
    q, fs = PARAMS["fatigue"], d["fs"]
    y, w = _emg_y(d, q["band_hz"]), int(q["win_s"] * d["fs"])
    f = np.fft.rfftfreq(w, 1 / fs)
    use = (f >= q["band_hz"][0]) & (f <= q["band_hz"][1]) & (np.abs((f + 25) % 50 - 25) > 2) & np.all([np.abs(f - v) > 1 for v in q["skip_hz"]], axis=0)  # без сети, её гармоник и узких помех платы
    relax = [s for s in d["segs"] if s["phase"] in ("rest", "prep")]
    floor = np.median([np.sqrt(np.mean(y[s["a"]:s["b"]] ** 2)) for s in relax if s["b"] - s["a"] > fs]) if any(s["b"] - s["a"] > fs for s in relax) else 0.0
    skip, holds = max(q["skip_s"], voice.skip_s(d["exp"], q["skip_s"])), []
    for s in d["segs"]:
        a = int(s["a"] + skip * fs)
        if s["phase"] != "cue" or s["b"] - a < q["min_s"] * fs:
            continue
        t, mdf, rms = [], [], []
        for i in range(a, s["b"] - w + 1, w):
            if any(i < k < i + w for k in d["breaks"]):
                continue
            r = float(np.sqrt(np.mean(y[i:i + w] ** 2)))
            c = np.cumsum((np.abs(np.fft.rfft(y[i:i + w] * np.hanning(w))) ** 2)[use])
            t.append((i + w / 2 - a) / fs)
            rms.append(r)
            mdf.append(float(f[use][np.searchsorted(c, c[-1] / 2)]))
        t, mdf, rms = map(np.array, (t, mdf, rms))
        if len(t) < q["min_share"] * (s["b"] - a) / w or np.median(rms) < 2 * floor:
            continue
        lm, lr = theilslopes(mdf, t), theilslopes(rms, t)
        end = float(np.median(rms[-max(5, len(rms) // 6):]) / np.median(rms[:max(5, len(rms) // 6)]))
        holds.append({"t": [round(float(v), 1) for v in t], "mdf": [_r(v) for v in mdf], "rms": [_r(v) for v in rms], "start": lm[1], "slope": 6000 * lm[0] / lm[1], "lo": 6000 * lm[2] / lm[1],
                      "hi": 6000 * lm[3] / lm[1], "rms_slope": 6000 * lr[0] / max(lr[1], 1e-9), "end": end, "held": end >= q["drop_level"]})
    if not holds:
        raise AnalysisError("нет ни одного удержания не короче 30 секунд, где мышца заметно сильнее покоя")
    ok = [h for h in holds if h["held"]]
    mean = lambda k: float(np.mean([h[k] for h in ok or holds]))
    down = bool(ok) and all(h["hi"] < 0 for h in ok)
    v = (("insufficient", "Усилие не удержано", "К концу сила сигнала упала больше чем вдвое. Изменение частоты в таком случае говорит об ослаблении усилия, а не об утомлении.") if not ok else
         ("described", "Медианная частота снижалась", f"За минуту она изменилась на {ru(mean('slope'), 0)} %. " + ("Так обычно бывает при утомлении мышцы, но это исследовательский показатель, а не оценка выносливости." if mean("end") >= 0.8 else f"Но и сила сигнала к концу упала на {ru(100 - 100 * mean('end'), 0)} %, поэтому утомление нельзя отделить от ослабления усилия.")) if down else
         ("described", "Сдвига частоты не видно", "За время удержания медианная частота устойчиво не снизилась. При лёгком усилии это обычно."))
    return {"metrics": {"mdf_slope": mean("slope"), "mdf_start": mean("start"), "rms_slope": mean("rms_slope")}, "verdict": v,
            "holds": [{k: _r(x) if isinstance(x, float) else x for k, x in h.items() if k != "end"} for h in holds],
            "notes": ["Исследовательский расчёт: частота зависит ещё и от силы, температуры мышцы и места электродов.", "Плата измеряет до 250 Гц, поэтому самые быстрые составляющие ЭМГ в расчёт не входят."]}


# ---------------------------------------------------------------- вариабельность пульса и личный пик
def _hrv(d: dict) -> dict:
    """RMSSD и SDNN только по пяти минутам чистых интервалов. Меньше — показывается один пульс, вариабельность не считается вовсе."""
    q, fs = PARAMS["hrv"], d["fs"]
    segs = [s for s in d["segs"] if s["phase"] == "cue"]
    if not segs or segs[0]["b"] - segs[0]["a"] < 20 * fs:
        raise AnalysisError("для пульса нужно не меньше 20 секунд")
    a, b = segs[0]["a"], segs[0]["b"]
    y = _filt(d["x"][:, :1], fs, *q["band_hz"], d["breaks"])[:, 0]
    pk, h = beats(y[a:b], fs) + a, int(q["refine_s"] * fs)
    loc = [y[max(0, i - h):i + h + 1] for i in pk]
    sign = 1 if np.median([v.max() for v in loc]) >= np.median([-v.min() for v in loc]) else -1 if len(loc) else 1  # зубец может быть перевёрнут
    at = []
    for i in pk:  # точное место зубца: вершина и парабола по трём отсчётам
        k = max(0, i - h) + int(np.argmax(sign * y[max(0, i - h):i + h + 1]))
        k = min(max(k, 1), len(y) - 2)
        l, m, r = sign * y[k - 1:k + 2]
        at.append(k + (0.5 * (l - r) / (l - 2 * m + r) if l - 2 * m + r < 0 else 0.0))
    at = np.array(at)
    rr = np.diff(at) / fs
    gap = np.array([any(at[i] < k <= at[i + 1] for k in d["breaks"]) for i in range(len(rr))], bool)
    ok = ~gap & (rr >= 60 / q["bpm"][1]) & (rr <= 60 / q["bpm"][0])
    for i in range(len(rr)):  # интервал сравнивается с соседями: пропущенный или лишний зубец даёт скачок
        near = [rr[j] for j in range(max(0, i - q["local_n"]), min(len(rr), i + q["local_n"] + 1)) if j != i]
        ok[i] &= bool(near) and abs(rr[i] - np.median(near)) <= q["local_jump"] * np.median(near)
    share, clean = float(ok.mean()) if len(ok) else 0.0, float(rr[ok].sum())
    fair = ~gap & (rr >= 60 / q["bpm"][1]) & (rr <= 60 / q["bpm"][0])
    jump = len(rr) >= 15 and fair.mean() >= 0.95 and "Зубцы видны, но интервалы между ними резко меняются, поэтому расчёт отклонён. Так бывает при плохом контакте, лишних ударах и очень глубоком медленном дыхании. Дышите обычно, проверьте электроды и повторите."
    if ok.sum() < 15 or share < 0.8:
        return {"metrics": {}, "notes": [], "verdict": ("insufficient", "Пульс не определён", jump or "Удары сердца не выделяются уверенно. Проверьте электроды на груди, сидите неподвижно и повторите.")}
    both = ok[1:] & ok[:-1]  # разности берутся только между соседними чистыми интервалами
    m = {"hr_bpm": 60 / float(rr[ok].mean()), "rr_ms": 1000 * float(rr[ok].mean())}
    enough = clean >= q["min_clean_s"] and share >= q["min_share"]
    if enough:
        m.update(rmssd=1000 * float(np.sqrt(np.mean(np.diff(rr)[both] ** 2))), sdnn=1000 * float(rr[ok].std(ddof=1)))
    v = (("described", "Вариабельность пульса измерена", f"RMSSD {ru(m['rmssd'], 0)} мс, SDNN {ru(m['sdnn'], 0)} мс за {ru(clean / 60)} минуты чистых интервалов.") if enough else
         ("weak", "Измерен только пульс", f"Чистых интервалов набралось {ru(clean / 60)} минуты, пригодных {ru(100 * share, 0)} %. Для RMSSD и SDNN нужно не меньше пяти минут и {ru(100 * q['min_share'], 0)} % пригодных интервалов, поэтому они не посчитаны."))
    return {"metrics": m, "verdict": v, "rr": [_r(x) for x in rr], "rr_ok": [bool(x) for x in ok],
            "notes": [f"Удары сердца: {len(pk)}; исключено интервалов: {int((~ok).sum())}. Исключённые интервалы не заменяются выдуманными.",
                      "Сравнивайте только записи одной длины, позы и времени суток. Дыхание, кофе и нагрузка сильно меняют эти числа.", "Одно нестандартное отведение. Ритм сердца и здоровье по этой записи не оцениваются."]}


def alpha_peak(p: np.ndarray, f: np.ndarray, q: dict) -> float | None:
    """Пик альфа-ритма над фоном 1/f, Гц; None — отдельного пика нет."""
    bg = ((f >= 3) & (f < 7)) | ((f > 14) & (f <= 30) & (np.abs(f - 25) > 1))
    co = np.polyfit(np.log(f[bg]), np.log(p[bg] + 1e-12), 1)
    at = np.flatnonzero((f >= q["peak_hz"][0]) & (f <= q["peak_hz"][1]))
    over = np.log(p[at] + 1e-12) - np.polyval(co, np.log(f[at]))
    over = np.convolve(np.pad(over, 1, "edge"), [0.25, 0.5, 0.25], "valid")
    j = int(np.argmax(over))
    if not 0 < j < len(at) - 1 or over[j] < np.log(q["peak_over_background"]):
        return None
    l, m, r = over[j - 1:j + 2]
    return float(f[at[j]] + 0.5 * (l - r) / (l - 2 * m + r) * (f[1] - f[0]))


def _iaf(d: dict) -> dict:
    """Личный пик альфа-ритма при закрытых глазах: пик над фоном 1/f, центр тяжести и совпадение двух половин записи."""
    q, fs = PARAMS["iaf"], d["fs"]
    segs = [s for s in d["segs"] if s["phase"] == "cue" and s["cls"] == CLOSED]
    if not segs:
        raise AnalysisError("в записи нет этапа с закрытыми глазами")
    ep, thr = _epochs(d, segs, q["skip_s"], q["epoch_s"], q["mad_k"])
    good, w = [e for e in ep if e["why"] is None], int(q["epoch_s"] * fs)
    out = {"epochs": _reject_summary(ep), "threshold": thr}
    if len(good) < q["min_epochs"]:
        return {**out, "metrics": {}, "notes": [], "verdict": ("insufficient", "Данных недостаточно", f"Чистых окон {len(good)}, нужно не меньше {q['min_epochs']}. Расслабьте лицо и повторите.")}
    f = np.fft.rfftfreq(w, 1 / fs)
    psd = lambda es: np.mean([_psd(d["x"][e["i"]:e["i"] + w], fs) for e in es], axis=0).mean(axis=0)

    peak = lambda p: alpha_peak(p, f, q)
    p = psd(good)
    pk, half = peak(p), [peak(psd(good[:len(good) // 2])), peak(psd(good[len(good) // 2:]))]
    show, c = (f >= 1) & (f <= 45), (f >= q["cog_hz"][0]) & (f <= q["cog_hz"][1])
    same = pk is not None and None not in half and abs(half[0] - half[1]) <= q["halves_hz"]
    m = {"iaf_peak": pk if same else None, "iaf_cog": float((f[c] * p[c]).sum() / p[c].sum()) if same else None}
    v = (("clear", f"Ваш альфа-ритм около {ru(pk)} Гц", f"Пик найден в обеих половинах записи: {ru(half[0])} и {ru(half[1])} Гц.") if same else
         ("absent", "Отдельного пика не видно", "Пик не поднимается над фоном или в двух половинах записи стоит в разных местах. Так бывает у здоровых людей, особенно с электродом на лбу.") if pk is None or None in half else
         ("weak", "Пик непостоянный", f"В первой половине {ru(half[0])} Гц, во второй {ru(half[1])} Гц. Повторите запись, не засыпая."))
    return {**out, "metrics": m, "verdict": v, "spectrum": {"freqs": f[show].tolist(), "power": [_r(x) for x in p[show]]},
            "notes": ["Частота пика у людей разная и меняется с возрастом и усталостью. О способностях и здоровье она не говорит.", "Иногда за пик принимается случайный выступ шума. Повторите запись в другой день: если пик окажется там же, это довод в его пользу.", "В обучении лампы личный пик не используется: её полосы выбираются отдельно."]}


def pv(p: float) -> str:
    return "< 0,001" if p < 0.001 else "= " + ru(p, 3)


def n_of(rows: list[dict], cls: str) -> int:
    return sum(r["cls"] == cls for r in rows)


_FN = {"nf_calib": nf_report.calib, "nf_check": nf_report.check, "mi": _mi, "mi_pair": _mi_pair, "screen": lambda d: _screen(d), "effort": lambda d: _effort(d), "fatigue": lambda d: _fatigue(d), "hrv": lambda d: _hrv(d), "iaf": lambda d: _iaf(d),
       "hand": _hand, "alpha": _alpha, "alpha_short": lambda d: _alpha(d, "alpha_short"), "bands": _bands, "blink": _blink, "emg": _emg, "ecg": _ecg, "eog": _eog, "erp": _erp}
# Показатели: подпись, единица, сравнимы ли между людьми (отсчёты АЦП зависят от контакта и усиления — не сравнимы)
METRICS = {
    "alpha_ratio": ("Альфа: закрыты / открыты", "раз", True), "alpha_rel_ratio": ("Доля альфы: закрыты / открыты", "раз", True),
    "alpha_narrow_ratio": ("Доля альфы в 4–30 Гц: закрыты / открыты", "раз", True), "peak_hz": ("Пик альфа-ритма", "Гц", True),
    "rel_open": ("Доля альфы, глаза открыты", "%", True), "rel_closed": ("Доля альфы, глаза закрыты", "%", True),
    "abs_open": ("Мощность альфы, открыты", "АЦП²", False), "abs_closed": ("Мощность альфы, закрыты", "АЦП²", False),
    "clean_share": ("Пригодные данные", "%", True), "blink_hit": ("Замечено морганий по команде", "%", True), "blink_false": ("Моргания вне команды", "%", True),
    "blink_snr": ("Моргание относительно фона", "раз", True), "emg_ratio": ("Сжатие / расслабление", "раз", True), "hr_bpm": ("Пульс", "уд/мин", True),
    "rr_ms": ("Интервал между ударами", "мс", True), "rr_sd_ms": ("Разброс интервалов", "мс", True), "eog_correct": ("Верно определено направление", "%", True),
    "hand_mu": ("Мю над C3: сжатие против покоя", "%", True), "hand_beta": ("Бета над C3: сжатие против покоя", "%", True), "hand_side": ("Бета: C3 относительно C4", "%", True),
    "mi_correct": ("Верных решений", "%", True), "mi_hit": ("Намерение замечено", "%", True), "mi_false": ("Ложные срабатывания в покое", "%", True),
    "erd_mu": ("Мю над C3: воображение против покоя", "%", True), "erd_beta": ("Бета над C3: воображение против покоя", "%", True), "mi_cv": ("Точность на обучении", "%", True),
    "mi_fpm": ("Ложные включения лампы в покое", "в минуту", True), "mi_delay": ("Задержка включения лампы", "с", True),
    "screen_best": ("Лучшая пара: верно", "%", True), "effort_half": ("Усилие вполсилы", "% от полного", True), "effort_cv": ("Неровность удержания", "%", True),
    "mdf_slope": ("Изменение медианной частоты", "% в минуту", True), "mdf_start": ("Медианная частота в начале", "Гц", True), "rms_slope": ("Изменение силы сигнала", "% в минуту", True),
    "rmssd": ("RMSSD", "мс", True), "sdnn": ("SDNN", "мс", True), "iaf_peak": ("Личный пик альфа-ритма", "Гц", True), "iaf_cog": ("Центр тяжести альфа-ритма", "Гц", True),
}
METRICS.update(nf_report.METRICS)
MAIN = {"nf_calib": "nf_acc", "nf_check": "nf_correct", "mi": "mi_correct", "mi_pair": "mi_correct", "screen": "screen_best", "effort": "effort_half", "fatigue": "mdf_slope", "hrv": "rmssd", "iaf": "iaf_peak", "hand": "hand_mu", "alpha": "alpha_ratio", "alpha_short": "alpha_ratio", "bands": "clean_share", "blink": "blink_hit", "emg": "emg_ratio", "ecg": "hr_bpm", "eog": "eog_correct", "erp": "clean_share"}


body_methods.upgrade(PARAMS, OLD_PARAMS)
for _m in (neuro_methods, cog_methods, body_methods):  # методики новых направлений живут в своих файлах, правила отчёта общие
    METHODS.update(_m.METHODS)
    PARAMS.update(_m.PARAMS)
    _FN.update(_m.FN)
    METRICS.update(_m.METRICS)
    MAIN.update(_m.MAIN)
    guides.REPORTS.update(_m.REPORTS)


def _load(sid: str) -> dict:
    r = storage.open_session(sid)
    meta = dict(r.meta)
    exp = meta.get("experiment") or {}
    raw = r.read().astype(np.float64)
    setup = setup_of(meta)
    ch = [c for c in (setup or {}).get("channels", []) if c < raw.shape[1]] or list(range(raw.shape[1]))
    p = library.BY_ID.get(exp.get("id") or "")
    pos = meta.get("positions") or [f"Ch{i + 1}" for i in range(raw.shape[1])]
    names = list((setup or {}).get("names") or [pos[c] for c in ch])
    return {"meta": meta, "exp": exp, "fs": float(meta["fs"]), "x": raw[:, ch], "names": names, "setup": setup, "adc": meta.get("adc_max"),
            "breaks": [int(b) for b in r.segment_bounds()], "segs": _onsets(_cut_after_pause(_segments(r.events(), len(raw)), r.gaps()), r.events(), exp, float(meta["fs"])), "paradigm": exp.get("paradigm"), "gaps": len(r.gaps()),
            "lamp": [(int(e["sample"]), bool(e["payload"]["on"])) for e in r.events(["lamp"])],
            "nf": [{"phase": e["phase"], "trial": e["trial"], **e["payload"]} for e in r.events(["nf"])],
            "answers": {e["trial"] - 1: e["payload"]["value"] for e in r.events(["user_confirm"]) if e.get("phase") == "rest" and e.get("trial")},  # ответ дан в отдыхе после задания
            **({"task_events": r.events(["segment_start", "render_ack", "response", "display_timing"])} if exp.get("task") else {}),
            "include_none": bool(p.include_none) if p else True, "labels": {c.id: c.label for c in p.classes} if p else {}}


def _quality(d: dict) -> dict:
    fs, x, rows = d["fs"], d["x"], []
    w = int(4 * fs)
    for c, name in enumerate(d["names"]):
        qs = [dsp.channel_quality(x[i:i + w, c], fs, d["adc"]) for i in range(0, max(1, len(x) - w), max(w, len(x) // 30))]
        sat = float(_saturated(x[:, c], d["adc"]).mean())
        rows.append({"name": name, "score": round(float(np.median([v.score for v in qs])), 2), "line_share": round(float(np.median([v.line_ratio for v in qs])), 3),
                     "saturated": round(100 * sat, 2), "flat": bool(np.ptp(x[:, c]) < 1e-9)})
    m = d["meta"]
    lost, n = int(m.get("lost_samples") or 0), int(m.get("n_samples") or len(x))
    return {"channels": rows, "lost_pct": round(100 * lost / max(1, n + lost), 2), "gaps": d["gaps"], "duration_s": round(len(x) / fs, 1)}


def method_for(meta: dict) -> str | None:
    pid = (meta.get("experiment") or {}).get("id")
    p = library.BY_ID.get(pid)
    m = (p.method if p else "bands") if pid else None
    if m in ("alpha", "alpha_short"):  # решает фактическая длина блока, а не название протокола: её можно менять в параметрах
        ov = meta["experiment"].get("overrides") or {}
        cue = float(ov.get("cue_s") or (p.cue_s if p else 30))
        q = PARAMS["alpha"]
        m = "alpha" if cue >= q["skip_s"] + q["epoch_s"] * q["min_epochs"] else "alpha_short"
    return m


def result_path(sid: str, method: str, version: int | None = None) -> Path:
    return _results_dir() / f"{sid}.{method}.v{version or METHODS[method]}.json"


def fingerprint(r: dict) -> str:
    """Отпечаток расчёта: числа, пороги, отброшенные окна и уровень вывода. Формулировки не входят: их можно уточнять без новой версии методики."""
    d = {k: v for k, v in json.loads(json.dumps(r, ensure_ascii=False)).items() if k not in ("digest", "computed_at", "notes", "title", "unit")}
    if d.get("method") in body_methods.EXTRA:  # пояснения к методикам, версии которых не менялись
        d.pop("stats", None), d.pop("figures", None)
    d["verdict"] = d["verdict"]["level"]
    return hashlib.sha256(json.dumps(d, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def analyse(sid: str, force: bool = False, save: bool = True, version: int | None = None) -> dict:
    """Отчёт по записи. save=False только считает (сверка не должна заменять исходный отчёт). Повторный вызов возвращает сохранённый; force пересчитывает той же версией (digest должен совпасть)."""
    meta = storage.open_session(sid).meta
    if sid in {Path(d).name for d in storage.recfmt.ACTIVE_DIRS}:
        raise AnalysisError("запись ещё идёт")
    method = method_for(meta)
    if method is None:
        raise AnalysisError("это свободная запись без этапов: автоматического отчёта для неё нет")
    version = version or METHODS[method]
    f = result_path(sid, method, version)
    if f.exists() and not force:
        return json.loads(f.read_text("utf-8"))
    d = _load(sid)
    d["version"] = version
    if len(d["x"]) < d["fs"] * 4:
        raise AnalysisError("запись слишком короткая")
    try:
        core = _FN[method](d)
    except AnalysisError as e:
        core = {"metrics": {}, "notes": [], "verdict": ("insufficient", "Данных недостаточно", str(e)[:1].upper() + str(e)[1:] + ".")}
    core["metrics"] = {k: _r(v) for k, v in core["metrics"].items()}
    lv, title, text = core.pop("verdict")
    notes = core.pop("notes")
    sim = bool(meta.get("simulated"))
    if sim:
        notes.insert(0, "Это синтетический сигнал симулятора, а не измерение человека.")
    if hashlib.sha256(sid.encode()).hexdigest()[:16] in EXPLORATORY.get((method, version), ()):
        notes.insert(0, "Разведочный результат: методика выбрана после просмотра именно этой записи. Проверять её нужно на новых записях.")
    if d["setup"] is None:
        notes.append("Схема подключения не записана: расчёт сделан по всем каналам.")
    elif d["setup"].get("added_later"):
        notes.append("Схема подключения внесена после записи.")
    for v in range(1, version):
        if (o := result_path(sid, method, v)).exists():
            r0 = json.loads(o.read_text("utf-8"))
            x0 = r0["metrics"].get(r0["main"])
            notes.append(f"Прежний расчёт по методике v{v} сохранён: «{r0['verdict']['title']}»" + (f", {METRICS[r0['main']][0].lower()} {ru(x0, 2)} {METRICS[r0['main']][1]}." if x0 else "."))
    q = _quality(d)
    if q["gaps"]:
        notes.append(f"Во время записи были разрывы или паузы: {q['gaps']}. Окна с разрывом исключены.")
    if any(x.get("cut") for x in d["segs"]):
        notes.append("Остаток этапа после паузы в расчёт не вошёл.")
    out = {"session": sid, "protocol": d["exp"].get("id"), "title": meta.get("title"), "method": method, "version": version, "params": params_of(method, version),
           "started": meta.get("started"), "source_kind": meta.get("source_kind"), "simulated": sim, "status": meta.get("status"), "setup": d["setup"], "channels": d["names"],
           "main": MAIN[method], "verdict": {"level": lv, "title": title, "text": text}, "notes": notes, "quality": q, **core}
    out["digest"] = hashlib.sha256(json.dumps(out, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    out["computed_at"] = time.time()
    out["unit"] = unit_name(meta)  # подпись, а не результат: в контрольную сумму отчёта не входит
    if method in body_methods.EXTRA:
        out.update(body_methods.describe(method, out, d))
    if not save:
        return out
    tmp = f.with_name(f"{f.name}.{os.getpid()}-{threading.get_ident()}.tmp")  # отчёт может одновременно считать и программа рисования (report_image.py)
    tmp.write_text(json.dumps(out, ensure_ascii=False), "utf-8")
    tmp.replace(f)
    return out


# ---------------------------------------------------------------- история и сравнение
_KEYS = ("session", "protocol", "title", "method", "version", "started", "source_kind", "simulated", "main", "metrics", "verdict", "epochs", "digest", "mi", "nf", "unit")


def _brief(r: dict) -> dict:
    return {**{k: r.get(k) for k in _KEYS}, "montage": (r.get("setup") or {}).get("montage_id"), "lost_pct": (r.get("quality") or {}).get("lost_pct"),
            "score": float(np.mean(q)) if (q := [c["score"] for c in (r.get("quality") or {}).get("channels") or [] if c.get("score") is not None]) else None}


def results_of(profile_dir: Path) -> list[dict]:
    """Готовые отчёты профиля (последняя версия методики на запись); сигнал не читается."""
    best: dict[str, dict] = {}
    for p in (profile_dir / "results").glob("*.v*.json"):
        try:
            r = json.loads(p.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if not (profile_dir / "sessions" / str(r.get("session")) / "meta.json").exists():
            continue  # запись удалена: отчёт в сравнениях не участвует
        if r["session"] not in best or r["version"] > best[r["session"]]["version"]:
            best[r["session"]] = r
    for r in best.values():
        if r["method"] in ("mi", "mi_pair") and r["version"] < METHODS[r["method"]] and r["verdict"]["level"] == "clear":  # прежние правила были мягче
            r["verdict"] = {**r["verdict"], "level": "insufficient", "title": "Прежняя методика: откройте отчёт, чтобы пересчитать"}
    return sorted((_brief(r) for r in best.values()), key=lambda r: -(r["started"] or 0))


def group_key(r: dict) -> tuple:
    """Сравнимы только отчёты одного протокола, методики, версии, схемы подключения и вида источника."""
    return (r["protocol"], r["method"], r["version"], r["montage"], r["source_kind"], unit_text(r, "АЦП"))


BASELINE_MIN = 3


def baseline(rows: list[dict], sid: str) -> dict | None:
    """Личная норма: медиана и размах ПРЕДЫДУЩИХ сравнимых записей того же человека (сама запись в норму не входит)."""
    cur = next((r for r in rows if r["session"] == sid), None)
    if cur is None:
        return None
    prev = [r for r in rows if r["session"] != sid and group_key(r) == group_key(cur) and (r["started"] or 0) < (cur["started"] or 0)
            and r["verdict"]["level"] != "insufficient" and r["metrics"]]
    if len(prev) < BASELINE_MIN:
        return {"ready": False, "have": len(prev), "need": BASELINE_MIN}
    out = {}
    for k in cur["metrics"]:
        v = [r["metrics"][k] for r in prev if r["metrics"].get(k) is not None]
        if len(v) >= BASELINE_MIN:
            out[k] = {"median": _r(np.median(v)), "min": _r(min(v)), "max": _r(max(v)), "n": len(v)}
    return {"ready": True, "have": len(prev), "need": BASELINE_MIN, "metrics": out}


def unit_name(meta: dict) -> str:
    """Единица сигнала записи словами. Микровольты называются, только если их указал сам файл или это синтетика."""
    u = str(meta.get("unit") or "")
    if meta.get("device") and "АЦП" in u and ", " in u:  # отсчёты разных плат не сравниваются: у каждой своё имя единицы
        return "отсчёты " + u.rsplit(", ", 1)[1]
    if "АЦП" in u or not u and meta.get("source_kind") == "device":
        return "отсчёты АЦП"
    if meta.get("simulated") or meta.get("source_kind") == "simulator":
        return "мкВ, синтетика"
    return u or "единицы не указаны"


def unit_text(r: dict, text: str) -> str:
    """Подпись единиц: у платы отсчёты АЦП, у симулятора синтетические микровольты, у импорта — то, что указал файл. Калибровки платы нет (HW-01: только АЦП)."""
    name = r.get("unit") or ("единицы не указаны" if r.get("source_kind") == "dataset" else unit_name(r))  # прежние отчёты единицу не хранят
    short = {"отсчёты АЦП": "АЦП", "мкВ, синтетика": "мкВ (синт.)", "единицы не указаны": "ед. файла"}.get(name, name)
    return text if short == "АЦП" else text.replace("отсчёты АЦП", name).replace("АЦП", short)


def metric_info(r: dict | None = None) -> dict:
    return {k: {"label": a, "unit": unit_text(r, b) if r else b, "across": c} for k, (a, b, c) in METRICS.items()}


def export_csv(rows: list[dict], who: str) -> str:
    """Таблица показателей для Excel, на языке приложения."""
    from .i18n_server import Own, csv
    ks = [k for k in METRICS if any(r["metrics"].get(k) is not None for r in rows)]
    out: list[list] = [["участник", "запись", "дата", "эксперимент", "источник", "схема", "методика", "вывод", "единица сигнала", *[f"{METRICS[k][0]}, " + METRICS[k][1].replace("АЦП", "единица сигнала") for k in ks]]]
    for r in rows:
        out.append([Own(who), r["session"], time.strftime("%Y-%m-%d %H:%M", time.localtime(r["started"] or 0)), r["title"],
                    {"simulator": "синтетика", "device": "устройство", "dataset": "импорт"}.get(r["source_kind"], r["source_kind"]),
                    r["montage"], f"{r['method']} v{r['version']}", r["verdict"]["title"], unit_text(r, "АЦП"), *(r["metrics"].get(k) for k in ks)])
    return csv(out)
