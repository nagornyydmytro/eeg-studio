"""«Лампа воображения»: первая пара — покой против кинестетического воображения движения правой руки.

Пары состояний объявлены протоколами (library.Pair): классы, электроды, полосы, ожидаемый рисунок и слова. Расчёт один на всех: первое состояние
пары внутри модуля называется MOVE, второе REST (canon). Запись без названной пары — это правая рука и покой, она считается ровно как раньше.

Три записи одного участника: обучение -> независимая проверка с замороженной моделью -> управление лампой.
Правила заданы до первых данных человека:
  * признаки распознавателя — только мощность мю (8–13 Гц) и бета (13–30 Гц) двигательных каналов (C3, C4). Лоб, медленные волны и высокие
    частоты в него не входят; по ним отдельно учится «модель помех»: если и она различает задания, результат не засчитывается;
  * при двух и более двигательных каналах устройство модели выбирается среди заранее заданных кандидатов (mi_models) только по обучающим записям;
  * окна берутся после того, как команда отзвучала, и одинаково для обоих заданий; окно с помехой или разрывом не используется;
  * признаки отсчитываются от среднего за предыдущие NORM_S секунд. Метки при этом не нужны, поэтому расчёт одинаков в записи и вживую;
  * модель для проверки строится из прежних записей и целиком сохраняется в паспорте проверочной записи до её начала;
  * вывод делает одна проверка: точный тест Фишера по испытаниям. Повторные попытки получают более строгий порог (сумма порогов не больше 0,05).
Лампа — рисунок в студии: к действиям Windows этот модуль не подключён."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict

import numpy as np
from scipy import stats

from . import mi_models
from .experiments.library import HAND, Pair

PROTOCOL = "mi_lamp"
MOVE, REST = "mi_right", "mi_rest"
STAGES = {
    "train": {"title": "Обучение", "trials_per_class": 20, "cue_s": 6.0},
    "test": {"title": "Независимая проверка", "trials_per_class": 20, "cue_s": 6.0},
    "control": {"title": "Управление лампой", "trials_per_class": 6, "cue_s": 8.0},
}
BANDS = {"mu1": (8, 10.5), "mu2": (10.5, 13), "beta1": (13, 20), "beta2": (20, 30)}
WIN_S, STEP_S, SKIP_S = 2.0, 0.5, 2.2
REACT_S = 0.5  # от фактического конца голосовой команды до первого окна (v2: момент берётся из журнала озвучки)
LAG_S = REACT_S + WIN_S + 2 * STEP_S  # задержка лампы: реакция человека, окно без прошлого состояния и два шага сглаживания
NORM_S, NORM_MIN_S = 100.0, 15.0
MIN_TRIALS = 15  # пригодных испытаний на задание в проверке; для обучения столько же
MIN_CV = 0.55  # ниже на обучении проверять нечего: нужен ещё один обучающий блок
MAX_TRAIN = 3  # больше обучающих блоков подряд не предлагаем
FRESH_S = 12 * 3600  # пройденная проверка открывает лампу на этот срок: на другой день электроды стоят иначе
ALPHA = 0.05
# Прерванные этапы. Правило задано до записей и действует только там, где записано в паспорт (rule).
# Проверку нельзя ни продолжить, ни отбросить: иначе неудачную можно было бы остановить на середине и начать новую с прежним порогом.
# Причина остановки значения не имеет. Меньше USED_AFTER показанных заданий — это сорванный старт: судить по нему не о чем, попытка цела.
USED_AFTER = 10
# Методика v4, назначено 25.12.2026 до новых записей. Отсутствие различия при 40 заданиях легко пропустить, поэтому порог для помех и глаз мягче порога распознавания: сомнение толкуется против лампы.
GUARD_P = 0.1
BLINK_P = 0.01  # моргания есть почти только в одном из заданий: в другом глаза, вероятно, были закрыты
MIN_BLINKS = 6  # столько обычных морганий за проверку доказывают, что лобный электрод действительно видит глаза
MAX_BLINKS_MIN = 45  # чаще человек не моргает, а пульс обычно идёт чаще
FALL_DB = 6.0  # на столько дБ фон 2–7 Гц выше фона 30–45 Гц; у шума свободного входа разницы нет
RESUME_FROM = 3  # обучение продолжается, если в прерванном блоке есть хотя бы столько пригодных испытаний каждого вида
RESUME_MIN = 5  # меньше испытаний каждого вида в продолжении не записываем: столько же уходит на настройку отсчёта


def alpha_for(attempt: int) -> float:
    """Порог для попытки k: 0,05/(k(k+1)). Сумма по любому числу попыток не превышает 0,05."""
    return ALPHA / (attempt * (attempt + 1))


# ---------------------------------------------------------------- пара состояний
def as_pair(p) -> Pair:
    """Пара из протокола, из паспорта записи или модели (словарь) либо первая, если не названа."""
    if p is None or isinstance(p, Pair):
        return p or HAND
    return Pair(**{k: tuple(v) if isinstance(v, list) else v for k, v in p.items() if k in Pair.__dataclass_fields__})


def canon(d: dict, pair: Pair) -> dict:
    """Запись в обозначениях расчёта: классы пары становятся MOVE и REST, остальные классы остаются как были и в расчёт пары не входят."""
    ren = {pair.on: MOVE, pair.off: REST}
    other = {MOVE, REST} - set(ren)  # чужой класс не должен совпасть с внутренним именем
    return {**d, "pair": pair, "segs": [{**s, "cls": ren.get(s["cls"], f"other:{s['cls']}" if s["cls"] in other else s["cls"])} for s in d["segs"]]}


def expected(rows: list[dict], names: list[str], pair: Pair) -> bool:
    """Есть ли в изменениях ритмов рисунок, который объявлен для пары."""
    got = {(e["channel"], e["band"]): np.log1p(max(e["change"], -99.9) / 100) for e in rows}
    for group in pair.expect:
        if all(c in names for e in group for c in (e["ch"], e.get("minus")) if c):
            return any(e["sign"] * (got[e["ch"], e["band"]] - (got[e["minus"], e["band"]] if e.get("minus") else 0)) > 0 for e in group
                       if (e["ch"], e["band"]) in got and (not e.get("minus") or (e["minus"], e["band"]) in got))
    return False


# ---------------------------------------------------------------- признаки
def motor(names: list[str], pair: Pair | None = None) -> list[int]:
    """Каналы распознавателя: объявленные парой, без пары — двигательные."""
    return [i for i, n in enumerate(names) if (n in pair.channels if pair else n.startswith("C"))]


def lead(names: list[str], pair: Pair | None = None) -> int:
    """Канал для графика: первый из объявленных парой, который подключён."""
    return next((names.index(c) for c in pair.channels if c in names), 0) if pair else motor(names)[0]


def window(x: np.ndarray, fs: float, mi: list[int] | None = None, bands: dict | None = None) -> dict:
    """x: (n, каналы) сырые отсчёты одного окна. Один и тот же код для записи и для живого потока. mi — ещё и подробный спектр этих каналов (mi_models)."""
    n = len(x)
    t = np.linspace(-1, 1, n)[:, None]
    y = x - x.mean(axis=0)
    y = y - t * (t * y).sum(axis=0) / (t ** 2).sum()
    f = np.fft.rfftfreq(n, 1 / fs)
    H = np.fft.rfft(y * np.hanning(n)[:, None], axis=0)
    p = np.abs(H) ** 2
    lp = lambda lo, hi: np.log(p[(f >= lo) & (f < hi)].mean(axis=0) + 1e-9)
    F = np.fft.rfft(y, axis=0)
    F[(f < 1) | (f > 6)] = 0
    return {"eeg": np.array([lp(*b) for b in (bands or BANDS).values()]), "lo": lp(1, 4), "hf": lp(55, 95), "slow": np.ptp(np.fft.irfft(F, n, axis=0), axis=0),
            "mu": lp(8, 13), "beta": lp(13, 30), "theta": lp(4, 8), **({"rich": mi_models.rich(H, f, mi)} if mi is not None else {})}


def grid(x: np.ndarray, fs: float, breaks: list[int], mi: list[int] | None = None, bands: dict | None = None) -> list[dict]:
    """Окна через STEP_S по всей записи; окно, пересекающее разрыв, пропускается."""
    w, st = int(WIN_S * fs), int(STEP_S * fs)
    br = np.array(sorted(breaks))
    out = []
    for i in range(0, len(x) - w + 1, st):
        if len(br) and ((br > i) & (br < i + w)).any():
            continue
        out.append({"i": i, **window(x[i:i + w], fs, mi, bands)})
    return out


def limits(wins: list[dict]) -> dict:
    """Пороги помех без меток: медиана + 5 MAD по всем окнам записи. Медленные волны — моргание и движение, 55–95 Гц — мышцы."""
    out = {}
    for k in ("slow", "hf"):
        v = np.array([w[k] for w in wins])
        v = np.log(v + 1e-9) if k == "slow" else v
        m = np.median(v, axis=0)
        out[k] = (m + 5 * 1.4826 * np.median(np.abs(v - m), axis=0)).tolist()
    return out


def dirty(w: dict, lim: dict) -> str | None:
    if (np.log(w["slow"] + 1e-9) > lim["slow"]).any():
        return "моргание или движение"
    return "мышцы или шум" if (w["hf"] > lim["hf"]).any() else None


class Norm:
    """Среднее признаков за предыдущие NORM_S секунд чистых окон (без меток и без заглядывания вперёд)."""

    def __init__(self) -> None:
        self.t: list[float] = []
        self.v: list[np.ndarray] = []
        self.frozen: np.ndarray | None = None

    def add(self, t: float, v: np.ndarray) -> None:
        if self.frozen is not None:
            return
        self.t.append(t)
        self.v.append(v)
        while self.t[0] < t - NORM_S:
            self.t.pop(0)
            self.v.pop(0)

    def mean(self) -> np.ndarray | None:
        if self.frozen is not None:
            return self.frozen
        return np.mean(self.v, axis=0) if len(self.v) * STEP_S >= NORM_MIN_S else None

    def freeze(self) -> None:
        self.frozen = self.mean()


def personal(names: list[str], pair: Pair | None = None) -> bool:
    """Выбирать ли устройство модели (v3). По одному каналу выбор на открытых данных ничего не дал: остаётся прежняя модель."""
    return (pair is None or pair.choose) and mi_models.worth_choosing([names[i] for i in motor(names, pair)])


def _vec(w: dict, mi: list[int], spec: dict | None = None) -> np.ndarray:
    """Признаки мозга и признаки помех одним вектором: их средние считаются одинаково. spec — устройство личной модели, без него прежние четыре полосы."""
    e = w["eeg"][:, mi].ravel() if spec is None else mi_models.features(spec, w["rich"][0][None], w["rich"][1][None])[0]
    return np.concatenate([e, w["lo"], w["hf"]])


def trials(d: dict, lim: dict | None = None, spec: dict | None = None, keep: bool = False) -> dict:
    """Испытания записи: по каждому список нормированных векторов чистых окон. keep — сохранить чистые окна и границы их отсчёта для выбора модели."""
    pair = d.get("pair")
    bands = pair.bands if pair else BANDS
    fs, mi = d["fs"], motor(d["names"], pair)
    wins = grid(d["x"], fs, d["breaks"], mi if spec or keep else None, bands)
    lim = lim or limits(wins)
    norm, w_n = Norm(), int(WIN_S * fs)
    skip = max(SKIP_S, d.get("skip_s") or 0)
    segs = [s for s in d["segs"] if s["phase"] == "cue" and s["cls"] in (MOVE, REST)]
    out = [{"trial": s["trial"], "cls": s["cls"], "a": s["a"], "b": s["b"], "v": [], "w": [], "ref": [], "total": 0, "why": []} for s in segs]
    k, clean, ne = 0, [], len(mi) * len(bands)
    for w in wins:
        i, why = w["i"], dirty(w, lim)
        while k < len(segs) and segs[k]["b"] < i + w_n:
            k += 1
        m = norm.mean()
        if k < len(segs) and i >= (segs[k]["on"] + REACT_S * fs if "on" in segs[k] else segs[k]["a"] + skip * fs):
            out[k]["total"] += 1
            if why or m is None:
                out[k]["why"].append(why or "мало данных для отсчёта")
            else:
                out[k]["v"].append(_vec(w, mi, spec) - m)
                out[k]["w"].append(w)
                out[k]["ref"].append((len(clean), len(clean) - len(norm.t), len(clean)))
        if not why:
            v = _vec(w, mi, spec)
            ne = len(v) - 2 * len(d["names"])
            norm.add(i / fs, v)
            if keep:
                clean.append(w["rich"])
    return {"trials": out, "limits": lim, "n_eeg": ne, "motor": [d["names"][i] for i in mi], "clean": clean}


# ---------------------------------------------------------------- модель
def _lda(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]).fit(X, y)
    return m.coef_[0], float(m.intercept_[0])


def _fit(ts: list[dict], cut: slice) -> tuple[np.ndarray, float]:
    X = np.array([v[cut] for t in ts for v in t["v"]])
    return _lda(X, np.array([t["cls"] == MOVE for t in ts for _ in t["v"]], dtype=int))


def _score(t: dict, wb: tuple, cut: slice) -> float:
    return float(np.mean([v[cut] @ wb[0] + wb[1] for v in t["v"]]))


def fit(ds: list[dict], choose: bool = False) -> dict:
    """Модель участника по обучающим записям. Возвращает обычный JSON без исполняемых объектов.
    choose — выбрать устройство модели среди кандидатов mi_models только по этим записям; оценка cv тогда вложенная."""
    pair = one_pair(ds)
    parts = [trials(d, keep=choose) for d in ds]
    parts = [p for p in parts if any(t["v"] for t in p["trials"])] or parts[:1]
    ts = [t for p in parts for t in p["trials"] if t["v"]]
    n = {c: sum(t["cls"] == c for t in ts) for c in (MOVE, REST)}
    if min(n.values()) < MIN_TRIALS:
        raise ValueError(f"после исключения помех для обучения осталось мало испытаний: воображение {n[MOVE]}, покой {n[REST]}, нужно не меньше {MIN_TRIALS}")
    ne = parts[0]["n_eeg"]
    eeg, art = slice(0, ne), slice(ne, None)
    # оценка на обучении: проверяются целые соседние блоки испытаний, окна одного испытания не делятся
    S = mi_models.Windows(parts, MOVE) if choose else None
    fold = np.arange(len(ts)) * 5 // len(ts)
    oof = np.zeros(len(ts))
    win_rest = []
    for m, held in mi_models.nested(S, _lda) if choose else ():
        for i in held:
            z = mi_models.window_scores(m, S, i)
            oof[i] = z.mean()
            if not S.y[i]:
                win_rest += _smooth(z.tolist())
    for f in range(0 if choose else 5):
        wb = _fit([t for t, g in zip(ts, fold) if g != f], eeg)
        for i in np.flatnonzero(fold == f):
            oof[i] = _score(ts[i], wb, eeg)
            if ts[i]["cls"] == REST:
                win_rest += _smooth([v[eeg] @ wb[0] + wb[1] for v in ts[i]["v"]])
    y = np.array([t["cls"] == MOVE for t in ts])
    wb, wa = _fit(ts, eeg), _fit(ts, art)
    lim = {k: np.median([p["limits"][k] for p in parts], axis=0).tolist() for k in ("slow", "hf")}
    if choose:
        every = np.arange(len(ts))
        name, acc = mi_models.choose(S, every, _lda)
        best = mi_models.train(name, S, every, _lda)
        wb = (np.array(best["coef"]), best["bias"])
    m = {"names": list(ds[0]["names"]), "fs": ds[0]["fs"], "coef": wb[0].tolist(), "bias": wb[1], "art_coef": wa[0].tolist(), "art_bias": wa[1], "limits": lim,
         "on": float(max(np.quantile(win_rest, 0.9), 0.0)), "sessions": [d["meta"]["id"] for d in ds], "n_trials": len(ts),
         "cv": round(float((np.mean(oof[y] > 0) + np.mean(oof[~y] <= 0)) / 2), 4)}
    if pair.id != HAND.id:
        m["pair"] = asdict(pair)
    if choose:
        m.update(kind=name, spec=best["spec"], candidates={k: round(v, 4) for k, v in acc.items()})
    m["digest"] = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:16]
    return m


def one_pair(ds: list[dict]) -> Pair:
    """Общая пара записей. Разные мысленные задачи в одну модель не складываются."""
    ps = {as_pair(d.get("pair")).id: as_pair(d.get("pair")) for d in ds}
    if len(ps) != 1:
        raise ValueError("записи разных пар состояний нельзя смешивать в одной модели: " + ", ".join(sorted(ps)))
    return next(iter(ps.values()))


def _smooth(v: list[float]) -> list[float]:
    out, s = [], None
    for x in v:
        s = x if s is None else 0.5 * s + 0.5 * x
        out.append(s)
    return out


def _fisher(ok: np.ndarray, y: np.ndarray) -> dict:
    """ok — решение «намерение», y — истина. Односторонний точный тест при фиксированном числе испытаний каждого задания."""
    a, b = int((ok & y).sum()), int((ok & ~y).sum())
    p = float(stats.fisher_exact([[a, b], [int(y.sum()) - a, int((~y).sum()) - b]], alternative="greater")[1])
    return {"p": p, "hit": a / max(1, int(y.sum())), "false": b / max(1, int((~y).sum())), "correct": a + int((~ok & ~y).sum()), "n": len(y)}


def erd(ts: list[dict], names: list[str], pair: Pair | None = None) -> list[dict]:
    """Изменение мощности при воображении относительно покоя, %. Минус — подавление ритма (ERD), плюс — усиление (ERS)."""
    out = []
    for c in motor(names, pair):
        for band in (pair.show if pair else ("mu", "beta")):
            g = {k: np.array([np.mean([w[band][c] for w in t["w"]]) for t in ts if t["cls"] == k and t["w"]]) for k in (MOVE, REST)}
            if min(map(len, g.values())) < 3:
                continue
            out.append({"channel": names[c], "band": band, "change": float(100 * (np.exp(np.median(g[MOVE]) - np.median(g[REST])) - 1)),
                        "p": float(stats.mannwhitneyu(g[MOVE], g[REST], alternative="two-sided")[1])})
    return out


def course(d: dict, lim: dict) -> dict:
    """Ход мю и бета во времени, % от уровня за секунду до команды. Окно 1 с; каждая точка — середина окна.
    При чередовании перед командой идёт предыдущее состояние, поэтому там ноль времени — начало действия, а сравнение — с общим уровнем покоя."""
    fs, c = d["fs"], lead(d["names"], d.get("pair"))
    show = d["pair"].show if d.get("pair") else ("mu", "beta")
    w = int(fs)
    segs = [s for s in d["segs"] if s["phase"] == "cue" and s["cls"] in (MOVE, REST)]
    turns = bool(segs) and all("on" in s for s in segs)
    at = (lambda s: s["on"]) if turns else (lambda s: s["a"])
    # задание, где команда прозвучала так поздно, что на действие не осталось времени, выпадает само и не обрезает график остальным
    whole = lambda s: not turns or not s.get("cut") and (s["b"] - s["on"]) / fs > 1.49
    full = [s for s in segs if whole(s)] or segs
    ts = np.arange(-1.5, min((s["b"] - at(s)) / fs for s in full) + (-0.49 if turns else 1.51), 0.25) if segs else []
    br, out = np.array(sorted(d["breaks"])), {"t": [], "channel": d["names"][c], "curves": {}}
    rows = {(k, b): [] for k in (MOVE, REST) for b in show}
    for s in filter(whole, segs):
        a0, z0 = at(s) + int((ts[0] - .5) * fs), at(s) + int((ts[-1] + .5) * fs)
        if a0 < 0 or z0 > len(d["x"]) or (len(br) and ((br > a0) & (br < z0)).any()):
            continue
        q = [window(d["x"][(i := at(s) + int((t - .5) * fs)):i + w], fs) for t in ts]
        if np.mean([(p["hf"] > lim["hf"]).any() for p in q]) > .3:
            continue
        for b in show:
            rows[s["cls"], b].append([p[b][c] for p in q])
    out["t"] = [round(float(t), 2) for t in ts]
    if turns:
        out["base"] = "rest"
    for (k, b), v in rows.items():
        if len(v) >= 3 and (not turns or len(rows[REST, b]) >= 3):
            m = np.mean(v, axis=0)
            if turns:
                lvl = np.mean(rows[REST, b], axis=0)[ts >= 1].mean()
                out["curves"][f"{b}:{'move' if k == MOVE else 'rest'}"] = [round(float(100 * (np.exp(x - lvl) - 1)), 2) for x in m]
                continue
            out["curves"][f"{b}:{'move' if k == MOVE else 'rest'}"] = [round(float(100 * (np.exp(x - m[:3].mean()) - 1)), 2) for x in m]
    return out


def eyes(ts: list[dict], names: list[str]) -> dict | None:
    """Альфа-ритм на лбу между заданиями: глаза закрылись или прикрылись — он меняется вместе с мю над центром. Только при
    лобном электроде; для счёта в уме тоже: его рисунок «альфа над Pz ослабла» дают и открывшиеся глаза. Медленный уход уровня за опыт вычитается прямой, меток она не видит. Отсутствие различия глаза не исключает, а лишь не выдаёт."""
    ch = [i for i, n in enumerate(names) if n.startswith("Fp")]
    if not ch:
        return None
    t = [x for x in ts if x["w"]]
    y = np.array([x["cls"] == MOVE for x in t], bool)
    v = np.array([np.mean([w["mu"][ch].mean() for w in x["w"]]) for x in t])
    if min(y.sum(), (~y).sum()) < 3:
        return None
    k = np.arange(len(v))
    v = v - np.polyval(np.polyfit(k, v, 1), k)
    return {"channel": names[ch[0]], "change": float(100 * (np.exp(np.median(v[y]) - np.median(v[~y])) - 1)),
            "p": float(stats.mannwhitneyu(v[y], v[~y], alternative="two-sided")[1])}


def blinks(d: dict) -> list[int] | None:
    """Моменты морганий на лобном электроде: отдельные высокие медленные волны длиной 0,05–0,6 с одной полярности. None — лобного электрода нет.
    Пустой вход, ровная линия, одна сеть 50 Гц и чистый шум таких волн не дают."""
    from scipy import signal
    ch = [i for i, n in enumerate(d["names"]) if n.startswith("Fp")]
    if not ch:
        return None
    fs, out = d["fs"], []
    y = signal.sosfiltfilt(signal.butter(2, [0.7, 8], "bandpass", fs=fs, output="sos"), d["x"][:, ch[0]].astype(float))
    a = min((s["a"] for s in d["segs"]), default=0)
    k = 1.4826 * np.median(np.abs(y[a:] - np.median(y[a:]))) if a < len(y) else 0.0
    if k < 0.5:
        return []
    for sign in (1, -1):
        e = np.diff(np.r_[0, (sign * y > 6 * k).astype(int), 0])
        out.append([int(i) for i, j in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)) if i >= a and 0.03 * fs <= j - i <= 0.6 * fs])
    return max(out, key=len)


def _fall(rows: list[np.ndarray], fs: float) -> float | None:
    """На сколько дБ фон 2–7 Гц выше фона 30–45 Гц; None — спокойных секунд меньше трёх."""
    from scipy import signal
    if len(rows) < 3:
        return None
    f, p = signal.periodogram(np.stack(rows), fs, "hann", detrend="linear")
    p = np.median(p, axis=0)
    return float(10 * np.log10((p[(f >= 2) & (f <= 7)].mean() + 1e-12) / (p[(f >= 30) & (f <= 45)].mean() + 1e-12)))


def three_blinks(y: np.ndarray, fs: float) -> bool:
    """Моргнул ли человек три раза по просьбе за последние секунды (y — один канал лба). Три–пять волн за 8 с: пульс даёт больше, отдельное моргание меньше; фон должен быть похож на ЭЭГ."""
    ev, w = blinks({"names": ["Fp"], "fs": fs, "x": y[:, None], "segs": []}), int(fs)
    if not 3 <= len(ev) <= 5:
        return False
    from scipy import signal
    z = np.abs(signal.sosfiltfilt(signal.butter(2, [0.7, 8], "bandpass", fs=fs, output="sos"), y - np.median(y)))
    top = float(np.median([z[i:i + w // 2].max() for i in ev]))
    at = signal.find_peaks(z, height=0.5 * top, distance=int(0.25 * fs))[0]
    if len(at) > 7 or at[-1] - at[0] > 4.5 * fs:  # волны такой же высоты идут всё время, а не короткой серией: это пульс или качание провода
        return False
    # начало отрезка скользит по 0,25 с: после трёх морганий спокойных целых секунд немного
    rows = [y[i:i + w] for i in range(0, len(y) - w + 1, w // 4) if not any(i - 0.6 * fs < e < i + w for e in ev)]
    fall = _fall(rows, fs)
    return fall is not None and fall >= FALL_DB


def sight(d: dict) -> dict | None:
    """Видит ли лобный электрод глаза на протяжении всей записи: число морганий и причина, по которой им нельзя верить (или None).
    Одного счёта мало: шесть «морганий» дают и пульс на свободном входе, и щелчки кабеля, и электрод, отвалившийся посреди записи.
    Поэтому моргания нужны в каждой четверти, не чаще и не ровнее человеческих, а фон между ними должен падать с частотой, как у ЭЭГ, а не лежать ровно, как у шума входа."""
    if (ev := blinks(d)) is None:
        return None
    fs, out = d["fs"], {"n": len(ev), "why": None}
    if len(ev) < MIN_BLINKS:
        return {**out, "why": "few"}
    a, z = min(s["a"] for s in d["segs"]), min(max(s["b"] for s in d["segs"]), len(d["x"]))
    gap = np.diff(ev) / fs
    if len(ev) > MAX_BLINKS_MIN * (z - a) / fs / 60:
        return {**out, "why": "often"}
    if len(gap) >= 10 and np.median(gap) < 1.7 and np.subtract(*np.quantile(gap, [.75, .25])) < 0.25 * np.median(gap):
        return {**out, "why": "even"}
    x = d["x"][:, next(i for i, n in enumerate(d["names"]) if n.startswith("Fp"))].astype(float)
    cut, w = np.linspace(a, z, 5).astype(int), int(fs)
    for lo, hi in zip(cut[:-1], cut[1:]):
        if not any(lo <= i < hi for i in ev):
            return {**out, "why": "gap"}
        fall = _fall([x[i:i + w] for i in range(lo, hi - w, w) if not any(i - w < e < i + w for e in ev)], fs)
        if fall is not None and fall < FALL_DB:
            return {**out, "why": "noise"}
    return out


def sight_text(see: dict) -> str:
    return {"few": f"На электроде лба видно морганий: {see['n']}, а нужно не меньше {MIN_BLINKS}.", "often": "Волны на электроде лба идут слишком часто для морганий: похоже на пульс или помеху.",
            "even": "Волны на электроде лба идут ровно, как пульс, а не как моргания.", "gap": "В части записи электрод лба не видел ни одного моргания: он мог отойти.",
            "noise": "Между морганиями на электроде лба шум входа, а не сигнал с кожи."}[see["why"]]


def _blink_p(ev: list[int], segs: list[dict]) -> float:
    """Точный тест: доля заданий с морганием отличается между видами заданий."""
    t = np.zeros((2, 2), int)
    for s in segs:
        if s["phase"] == "cue" and s["cls"] in (MOVE, REST):
            t[int(s["cls"] == MOVE), int(any(s["a"] <= i < s["b"] for i in ev))] += 1
    return float(stats.fisher_exact(t)[1])


def pattern_p(ts: list[dict], names: list[str], pair: Pair) -> float:
    """Объявленный для пары рисунок по отдельным заданиям, а не по одному знаку: наименьшее p с поправкой на число ритмов."""
    for group in pair.expect:
        if all(c in names for e in group for c in (e["ch"], e.get("minus")) if c):
            ps = []
            for e in group:
                a, b = names.index(e["ch"]), names.index(e["minus"]) if e.get("minus") else None
                g = {k: [np.mean([w[e["band"]][a] - (w[e["band"]][b] if b is not None else 0) for w in t["w"]]) for t in ts if t["cls"] == k and t["w"]] for k in (MOVE, REST)}
                if min(map(len, g.values())) >= 3:
                    ps.append(float(stats.mannwhitneyu(g[MOVE], g[REST], alternative="greater" if e["sign"] > 0 else "less")[1]))
            return min(1.0, min(ps) * len(ps)) if ps else 1.0
    return 1.0


def evaluate(d: dict, model: dict, alpha: float, eyes_p: float | None = None, old: bool = False) -> dict:
    """Независимая проверка: модель, пороги помех и правила пришли готовыми, здесь ничего не подбирается.
    eyes_p — порог проверки глаз из паспорта записи. Без порога или без лобного электрода глаза не проверены, и проверка не может быть пройдена.
    old — прежние методики, только для повторного расчёта старых отчётов: допуск лампы берёт отчёт нынешней."""
    pair = as_pair(d.get("pair"))
    if as_pair(model.get("pair")).id != pair.id:
        raise ValueError("модель обучена на другой паре состояний")
    p = trials(d, model["limits"], model.get("spec"))
    ts = [t for t in p["trials"] if t["v"]]
    y = np.array([t["cls"] == MOVE for t in ts], dtype=bool)
    n = {"move": int(y.sum()), "rest": int((~y).sum())}
    out = {"n": n, "alpha": alpha, "trials": p["trials"], "limits": p["limits"], "passed": False, "eyes": eyes(ts, d["names"]), "erd": erd(ts, d["names"], d.get("pair"))}
    if min(n.values()) < MIN_TRIALS:
        return {**out, "reason": "few"}
    ev = None if old else blinks(d)
    if ev is not None:
        out["blinks"], out["sight"] = len(ev), sight(d)
        if out["sight"]["why"]:  # решается до подсчёта точности: молчащий лобный электрод не должен сойти за «глаза не мешали»
            return {**out, "reason": "blind"}
        out["blink_p"] = _blink_p(ev, d["segs"])
    ne = p["n_eeg"]
    s = np.array([_score(t, (np.array(model["coef"]), model["bias"]), slice(0, ne)) for t in ts])
    a = np.array([_score(t, (np.array(model["art_coef"]), model["art_bias"]), slice(ne, None)) for t in ts])
    out.update(eeg=_fisher(s > 0, y), artifact=_fisher(a > 0, y), scores=[{"trial": t["trial"], "cls": t["cls"], "score": round(float(v), 3)} for t, v in zip(ts, s)])
    if not old:
        e, guard = out["eyes"], max(GUARD_P, eyes_p or 0)
        out["reason"] = "chance" if out["eeg"]["p"] > alpha else "artifact" if out["artifact"]["p"] <= GUARD_P \
            else "eyes" if e and e["p"] <= guard or out.get("blink_p", 1) <= BLINK_P else "pattern" if not expected(out["erd"], d["names"], pair) or pattern_p(ts, d["names"], pair) > ALPHA \
            else "unseen" if eyes_p is None or not e else None
        out["passed"] = out["reason"] is None
        return out
    out["reason"] = "chance" if out["eeg"]["p"] > alpha else "artifact" if out["artifact"]["p"] <= ALPHA \
        else "eyes" if eyes_p is not None and out["eyes"] and out["eyes"]["p"] <= eyes_p else "pattern" if not expected(out["erd"], d["names"], pair) else None
    out["passed"] = out["reason"] is None
    return out


# ---------------------------------------------------------------- лампа
class Live:
    """Состояние лампы. Включается, когда сглаженная уверенность два шага подряд выше порога; гаснет, когда намерение проходит.
    Помеха, разрыв или нехватка данных команду дать не могут."""

    def __init__(self, model: dict):
        self.pair = as_pair(model["pair"]) if model.get("pair") else None
        self.m, self.mi = model, motor(model["names"], self.pair)
        self.spec, self.ne = model.get("spec"), len(model["coef"])
        self.w, self.b = np.array(model["coef"]), model["bias"]
        self.norm = Norm()
        self.s: float | None = None
        self.up = self.bad = 0
        self.lamp = False
        self.free = False
        self.last = 0  # номер последнего обработанного отсчёта
        self.state: dict = {"state": "wait", "lamp": False, "level": 0.0}

    def interrupt(self) -> dict:
        self.s, self.up, self.lamp = None, 0, False
        self.state = {"state": "lost", "lamp": False, "level": 0.0}
        return self.state

    def step(self, x: np.ndarray, t: float) -> dict:
        """x: последние WIN_S секунд сырых отсчётов нужных каналов, без разрывов."""
        w = window(x, self.m["fs"], self.mi if self.spec else None, self.pair.bands if self.pair else None)
        why, m = dirty(w, self.m["limits"]), self.norm.mean()
        v = _vec(w, self.mi, self.spec)
        if not why:
            self.norm.add(t, v)
        if why:
            self.up, self.bad = 0, self.bad + 1
            if self.bad >= 4:  # две секунды помех: удерживать лампу нечем
                self.lamp, self.s = False, None
            st = "artifact"
        elif m is None:
            st = "wait"
        else:
            self.bad = 0
            z = float((v - m)[:self.ne] @ self.w + self.b)
            self.s = z if self.s is None else 0.5 * self.s + 0.5 * z
            self.up = self.up + 1 if self.s > self.m["on"] else 0
            self.lamp = True if self.up >= 2 else False if self.s <= 0 else self.lamp
            st = "intent" if self.lamp else "none"
        lv = 0.0 if self.s is None else float(np.clip(self.s / (2 * self.m["on"] + 1e-6) if self.m["on"] > 0 else self.s > 0, 0, 1))
        self.state = {"state": st, "lamp": self.lamp, "level": round(lv, 3)}
        return self.state


def _from(s: dict, fs: float) -> int:
    """С какого отсчёта лампа отвечает уже на это задание, а не на предыдущее состояние."""
    return s["on"] + int(LAG_S * fs) if "on" in s else s["a"] + int(SKIP_S * fs)


def _lit(lamp: list[tuple[int, bool]], i: int) -> bool:
    at = [on for k, on in lamp if k <= i]
    return bool(at and at[-1])


def control_pace(segs: list[dict], lamp: list[tuple[int, bool]], fs: float) -> dict:
    """Ложные включения в минуту покоя и задержка включения от начала действия (v3).
    Лампа, не погасшая к началу зачётного покоя, — тоже одно ложное срабатывание. Если лампа уже горела до начала воображения, задержки у задания нет."""
    rest = false = missed = already = 0
    delay = []
    for s in segs:
        if s["phase"] != "cue" or s["cls"] not in (MOVE, REST):
            continue
        a = _from(s, fs) if s["cls"] == REST else s.get("on", s["a"])
        ups = [i for i, on in lamp if on and a < i < s["b"]]
        if s["cls"] == REST:
            rest += max(0, s["b"] - a)
            false += (_lit(lamp, a) if a < s["b"] else 0) + len(ups)
        elif _lit(lamp, a):
            already += 1
        elif ups:
            delay.append((ups[0] - a) / fs)
        else:
            missed += 1
    m = rest / fs / 60
    return {"rest_s": rest / fs, "false_on": int(false), "per_min": false / m if m else None,
            "per_min_max": float(stats.chi2.ppf(0.95, 2 * (false + 1)) / 2 / m) if m else None,  # верхняя граница Пуассона, 95 %
            "delay_s": float(np.median(delay)) if delay else None, "delays_s": delay, "missed": missed, "already": already}


def control_result(segs: list[dict], lamp: list[tuple[int, bool]], fs: float) -> dict:
    """Итог управления: горела ли лампа в каждом задании после того, как команда отзвучала. При чередовании без отдыха
    отсчёт для обоих состояний одинаково начинается через LAG_S: раньше лампа ещё отвечает на предыдущее состояние."""
    rows = []
    for s in segs:
        if s["phase"] != "cue" or s["cls"] not in (MOVE, REST):
            continue
        a = _from(s, fs)
        lit = _lit(lamp, a) or any(on and a < i < s["b"] for i, on in lamp)
        rows.append({"trial": s["trial"], "cls": s["cls"], "lit": lit})
    y, ok = np.array([r["cls"] == MOVE for r in rows], bool), np.array([r["lit"] for r in rows], bool)
    return {"rows": rows, **({"stat": _fisher(ok, y)} if len(rows) and y.any() and (~y).any() else {})}


# ---------------------------------------------------------------- порядок этапов
def _mi(r: dict) -> dict:
    return r.get("mi") or {}


def resume(results: list[dict]) -> dict | None:
    """Прерванный последним обучающий блок: сколько пригодных испытаний уже есть и сколько каждого вида осталось.
    Обучение продолжать можно и в другой день: каждая запись отсчитывается от собственного уровня, а испытания в обучении просто складываются."""
    last = next((r for r in reversed(results) if _mi(r)), None)
    if not last or _mi(last).get("stage") != "train" or _mi(last).get("empty") or _mi(last).get("complete") and not last.get("part") or not _mi(last).get("n"):
        return None
    have = {k: _mi(last)["n"][k] + sum(p[k] for p in last.get("part_n", [])) for k in ("move", "rest")}
    if _mi(last).get("complete") and min(have.values()) >= MIN_TRIALS or min(have.values()) < RESUME_FROM:
        return None
    return {"sessions": [*last.get("part", []), last["session"]], "have": have,
            "trials_per_class": max(RESUME_MIN, STAGES["train"]["trials_per_class"] - min(have.values()))}


def plan(results: list[dict], now: float | None = None, elsewhere: list[float] = ()) -> dict:
    """Что делать дальше. results: готовые отчёты этапов по возрастанию времени, одна пара, одна схема подключения и один вид источника.
    elsewhere — время неудачных проверок, которых нет в results: другие пары того же человека и удалённые записи. Они делают порог только строже."""
    now = time.time() if now is None else now
    done = [r for r in results if _mi(r).get("complete")]
    tests = [r for r in results if _mi(r).get("stage") == "test" and (_mi(r).get("complete") or _mi(r).get("used"))]
    since = next((i for i in range(len(tests) - 1, -1, -1) if tests[i]["mi"].get("passed")), None)
    streak = tests if since is None else tests[since + 1:]
    judged = [t for t in streak if t["mi"].get("reason") not in ("few", "blind")]  # без пригодных данных вывода не было: попытка не потрачена
    after = -np.inf if since is None else tests[since]["started"] or 0
    att = len(judged) + 1 + sum(t > after for t in elsewhere)
    # неудачная проверка уходит в обучение, следующая проверка всегда новая; продолженный блок входит вместе со своими частями
    known = {r["session"]: r for r in results}
    blocks = []
    for r in results:
        m = _mi(r)
        if m.get("stage") not in ("train", "test") or not (m.get("complete") or m.get("used")):
            continue
        parts = [known[s] for s in r.get("part", []) if s in known]
        if m.get("usable") or parts and not m.get("empty") and min(sum(_mi(q)["n"][k] for q in [*parts, r]) for k in ("move", "rest")) >= MIN_TRIALS:
            blocks.append([*(q["session"] for q in parts), r["session"]])
    out = {"attempt": att, "alpha": alpha_for(att), "train_sessions": [s for b in blocks[-6:] for s in b],
           "n_train": sum(_mi(known[b[-1]])["stage"] == "train" for b in blocks), "resume": resume(results)}
    last = tests[-1] if tests else None
    if last and last["mi"].get("passed"):
        if now - (last["started"] or 0) < FRESH_S:
            return {**out, "next": "control", "test": last["session"]}
        return {**out, "next": "test", "why": "Проверка была давно, электроды стоят заново. Нужна новая короткая проверка."}
    if not blocks:
        return {**out, "next": "train", "why": None}
    why = f"Прошлая проверка остановлена после {last['mi'].get('shown')} заданий и считается использованной попыткой, поэтому порог строже. Продолжить её нельзя: проверка судится целиком." if last and last["mi"].get("used") else None
    return {**out, "next": "test", "why": why}
