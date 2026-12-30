"""«Нейрофидбэк»: виртуальная лампа от мощности ритма. Классификатора движения здесь нет, с mi_switch общих данных и моделей нет.

Правила заданы до первых данных человека:
  * подбор: три состояния вперемешку (смотреть, считать, успокоиться), глаза открыты. Кандидат — пара состояний, канал, показатель и направление;
    случайность лучшего кандидата считается перестановкой меток внутри блока по максимуму среди ВСЕХ кандидатов, точность — по отложенным блокам,
    причём и сам выбор повторяется без них;
  * проверка: ритм, пороги и правила помех лежат в паспорте записи до её начала. Уровень поправляется один раз по спокойному началу, до первого задания;
  * решение по заданию принимается вживую и пишется в запись вместе с номерами отсчётов: отчёт пересчитывает его по сигналу и сверяет;
  * вывод — точный тест Фишера. Попытки, включая удалённые, получают всё более строгий порог, сумма порогов не больше 0,05;
  * подтверждение невозможно без видящего глаза лобного электрода: он обязан показать обычные моргания, иначе проверка недействительна и точность не считается;
  * подтверждение невозможно при сомнении (p <= 0,1), что задания различаются по помехам или по альфе на лбу, при моргании в одном виде заданий
    и если эффект исчезает после учёта помех. Глаза, пороги сомнения и счёт морганий общие с проверкой лампы (mi_switch, D-031).
Единицы — отсчёты АЦП: сравнимы только с этим же человеком в том же подключении. Успех означает управление ритмом, а не чтение мыслей и не концентрацию."""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy import stats

from .mi_switch import BLINK_P, GUARD_P, MIN_BLINKS, MOVE, REST, _blink_p, blinks, sight, sight_text  # noqa: F401

WIN_S, STEP_S = 2.0, 0.5
REACT_S = 1.0          # от появления задания до первого отсчёта, входящего в расчёт
FOCUS, COUNT, CALM = "nf_look", "nf_count", "nf_calm"
UP, DOWN = "nf_up", "nf_down"
TASKS = {FOCUS: "смотреть на точку", COUNT: "считать в уме", CALM: "спокойно расслабиться"}
PAIRS = ((COUNT, FOCUS), (CALM, FOCUS), (COUNT, CALM))
BANDS = {"theta": (4, 8), "alpha1": (8, 10.5), "alpha2": (10.5, 13), "smr": (13, 15), "beta": (15, 25)}
RATIOS = {"tbr": ("theta", "beta"), "atr": ("alpha1", "theta")}
FEATS = (*BANDS, *RATIOS)
NAMES = {"theta": "Тета 4–8 Гц", "alpha1": "Альфа нижняя 8–10,5 Гц", "alpha2": "Альфа верхняя 10,5–13 Гц", "smr": "Полоса 13–15 Гц", "beta": "Бета 15–25 Гц",
         "tbr": "Тета к бете", "atr": "Альфа к тете"}
FAST = ("smr", "beta", "tbr")  # сюда мышцы попадают прямо
FOLDS, PERM = 5, 1999
MIN_BLOCKS, MIN_CLEAN = 6, 3   # блоков калибровки; чистых окон в задании
MIN_ACC, ALPHA = 0.6, 0.05
FEEDBACK, MIN_TRIALS, MIN_HIDDEN = 32, 12, 6  # первые 32 задания с лампой, остальные без неё
USED_AFTER = 10
FRESH_S = 12 * 3600
SETTLE = 0.35                  # сглаживание показателя за шаг 0,5 с


def alpha_for(attempt: int) -> float:
    return ALPHA / (attempt * (attempt + 1))


def forehead(names: list[str]) -> list[int]:
    return [i for i, n in enumerate(names) if n.startswith("Fp")]


def controlled(names: list[str]) -> list[int]:
    """Каналы, которыми можно управлять. Лоб — сторож глаз: он управляет, только если других нет, и тогда подтверждения не будет."""
    return [i for i, n in enumerate(names) if not n.startswith("Fp")] or list(range(len(names)))


# ---------------------------------------------------------------- признаки
def measure(X: np.ndarray, fs: float) -> dict[str, np.ndarray]:
    """X: (..., отсчёты, каналы) сырые окна. Один код для записи и живого потока. feat: (..., каналы, показатели), остальное (..., каналы)."""
    n = X.shape[-2]
    t = np.linspace(-1, 1, n)[:, None]
    y = X - X.mean(axis=-2, keepdims=True)
    y = y - t * (t * y).sum(axis=-2, keepdims=True) / (t ** 2).sum()
    f = np.fft.rfftfreq(n, 1 / fs)
    p = np.abs(np.fft.rfft(y * np.hanning(n)[:, None], axis=-2)) ** 2
    lp = lambda lo, hi: np.log(p[..., (f >= lo) & (f < hi), :].mean(axis=-2) + 1e-9)
    b = {k: lp(*v) for k, v in BANDS.items()}
    feat = np.stack([*b.values(), *(b[u] - b[v] for u, v in RATIOS.values())], axis=-1)
    F = np.fft.rfft(y, axis=-2)
    F[..., (f < 1) | (f > 6), :] = 0
    return {"feat": feat, "lo": lp(1, 4), "hf": lp(55, 95), "wide": lp(25, 45), "fa": lp(8, 13), "slow": np.log(np.ptp(np.fft.irfft(F, n, axis=-2), axis=-2) + 1e-9)}


GUARD = {"slow": 5.0, "hf": 5.0, "wide": 5.0, "fa": 4.0}  # медиана + k разбросов (MAD) всей калибровки
WHY = {"slow": "моргание или движение глаз", "hf": "мышцы", "wide": "мышцы или движение электрода", "fa": "похоже на закрытые глаза"}


def limits(w: dict, names: list[str]) -> dict:
    out = {}
    for k, z in GUARD.items():
        v = w[k][:, forehead(names)] if k == "fa" else w[k]
        m = np.median(v, axis=0)
        out[k] = (m + z * np.maximum(1.4826 * np.median(np.abs(v - m), axis=0), 0.05)).tolist()
        out["mid_" + k] = m.tolist()
    return out


def gauge(w: dict, lim: dict, names: list[str], k: str) -> float | None:
    """Стрелка сторожа: 0 — обычный уровень человека, 1 — порог помехи."""
    v, m, top = (w[k][forehead(names)] if k == "fa" else w[k]), np.array(lim["mid_" + k]), np.array(lim[k])
    return float(np.clip(((v - m) / (top - m)).max(), 0, 1)) if len(m) else None


def over(w: dict, lim: dict, names: list[str]) -> dict[str, np.ndarray]:
    """Какие сторожа сработали: по окнам."""
    pick = lambda k: w[k][..., forehead(names)] if k == "fa" else w[k]
    return {k: (pick(k) > np.array(lim[k])).any(axis=-1) for k in GUARD}


def why(w: dict, lim: dict, names: list[str]) -> str | None:
    """Причина словами. Мышцы первыми: широкая помеха задевает и медленные волны, но моргание быстрых частот не поднимает."""
    v = over(w, lim, names)
    return next((WHY[k] for k in ("hf", "slow", "wide", "fa") if v[k]), None)


def windows(x: np.ndarray, starts, fs: float) -> dict[str, np.ndarray]:
    n = int(WIN_S * fs)
    parts = [measure(np.stack([x[i:i + n] for i in starts[k:k + 64]]), fs) for k in range(0, len(starts), 64)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def grid(d: dict) -> tuple[np.ndarray, dict]:
    """Все окна записи через STEP_S; окно через разрыв не берётся."""
    n, br = int(WIN_S * d["fs"]), np.array(sorted(d["breaks"]), int)
    s = np.arange(0, len(d["x"]) - n + 1, int(STEP_S * d["fs"]))
    s = np.array([i for i in s if not ((br > i) & (br < i + n)).any()], int)
    if not len(s):
        raise ValueError("нет непрерывного сигнала")
    return s, windows(d["x"], s, d["fs"])


def trials(d: dict, starts: np.ndarray, w: dict, lim: dict) -> list[dict]:
    """Задания: среднее чистых окон. art — то же для показателей помех, считая и грязные окна: иначе помеха спряталась бы в исключённых."""
    n, bad, out = int(WIN_S * d["fs"]), over(w, lim, d["names"]), []
    dirty = np.any(list(bad.values()), axis=0)
    for s in d["segs"]:
        if s["phase"] != "cue":
            continue
        k = np.flatnonzero((starts >= s["a"] + max(REACT_S, d.get("skip_s") or 0) * d["fs"]) & (starts + n <= s["b"]))
        ok = k[~dirty[k]]
        t = {"trial": s["trial"], "cls": s["cls"], "a": s["a"], "b": s["b"], "total": len(k), "clean": len(ok), "why": {q: int(v[k].sum()) for q, v in bad.items() if v[k].any()}, "v": None}
        if len(ok) >= MIN_CLEAN:
            t.update(v=w["feat"][ok].mean(axis=0), sd=w["feat"][ok].std(axis=0))
        if len(k):
            t.update(art=art_row({q: w[q][k] for q in ("hf", "lo", "fa")}, len(ok) / len(k)), fa=w["fa"][k].mean(axis=0), hf=w["hf"][k].mean(axis=0))
        out.append(t)
    return out


def art_row(w: dict, clean: float) -> np.ndarray:
    """Помехи задания одной строкой: мышцы и медленные волны каждого канала, доля чистых окон."""
    return np.concatenate([w["hf"].mean(axis=0), w["lo"].mean(axis=0), [clean]])


# ---------------------------------------------------------------- подбор ритма
def _t(D: np.ndarray) -> np.ndarray:
    """Парная t по блокам, D: (блоки, ...)."""
    return D.mean(axis=0) / (D.std(axis=0, ddof=1) / np.sqrt(len(D)) + 0.03)


def _tensor(V: np.ndarray) -> np.ndarray:
    """V: (блоки, 3 состояния, каналы, показатели) -> разности (блоки, пары, каналы, показатели)."""
    at = {c: i for i, c in enumerate(TASKS)}
    return np.stack([V[:, at[a]] - V[:, at[b]] for a, b in PAIRS], axis=1)


def select(V: np.ndarray, allow: np.ndarray, rng: np.random.Generator, perm: int = PERM) -> dict:
    """Лучший кандидат, p с поправкой на перебор и вложенная точность. allow: (пары, каналы, показатели)."""
    T = np.where(allow, _t(_tensor(V)), 0.0)
    order = np.argsort(-np.abs(T), axis=None)
    # метки переставляются внутри блока, статистика — максимум по всем кандидатам
    top, B = np.empty(perm), len(V)
    for k in range(0, perm, 250):
        m = min(250, perm - k)
        ix = np.argsort(rng.random((m, B, 3)), axis=2)
        P = np.take_along_axis(V[None], ix[:, :, :, None, None], axis=2)  # (m, B, 3, C, F)
        D = np.stack([P[:, :, 1] - P[:, :, 0], P[:, :, 2] - P[:, :, 0], P[:, :, 1] - P[:, :, 2]], axis=2)
        S = np.abs(D.mean(axis=1) / (D.std(axis=1, ddof=1) / np.sqrt(B) + 0.03))
        top[k:k + m] = np.where(allow, S, 0).reshape(m, -1).max(axis=1)
    p = (1 + (top[None] >= np.abs(T).ravel()[:, None] - 1e-12).sum(axis=1)) / (perm + 1)
    # вложенная оценка: выбор и граница без отложенных блоков
    fold, hit = np.arange(B) * FOLDS // B, []
    at = {c: i for i, c in enumerate(TASKS)}
    for f in range(FOLDS):
        tr, te = V[fold != f], V[fold == f]
        q = np.where(allow, _t(_tensor(tr)), 0.0)
        c = np.unravel_index(np.argmax(np.abs(q)), q.shape)
        a, b = (at[n] for n in PAIRS[c[0]])
        cut, sg = (tr[:, a, c[1], c[2]].mean() + tr[:, b, c[1], c[2]].mean()) / 2, np.sign(q[c])
        hit += [*(sg * (te[:, a, c[1], c[2]] - cut) > 0), *(sg * (te[:, b, c[1], c[2]] - cut) <= 0)]
    return {"T": T, "p": p.reshape(T.shape), "order": [np.unravel_index(i, T.shape) for i in order], "acc": float(np.mean(hit))}


def blocks(ts: list[dict]) -> tuple[np.ndarray, list[list[dict]]]:
    """Полные блоки: каждое состояние по разу и все пригодны."""
    by: dict[int, dict] = {}
    for t in ts:
        by.setdefault(t["trial"] // 3, {})[t["cls"]] = t
    full = [[b[c] for c in TASKS] for _, b in sorted(by.items()) if all(c in b and b[c]["v"] is not None for c in TASKS)]
    return np.array([[t["v"] for t in b] for b in full]), full


def calibrate(d: dict) -> dict:
    """Личная калибровка. model — обычный JSON; controllable говорит, есть ли что проверять. Мало данных — ValueError."""
    starts, w = grid(d)
    lim, names = limits(w, d["names"]), d["names"]
    ts = trials(d, starts, w, lim)
    V, full = blocks(ts)
    if len(V) < MIN_BLOCKS:
        raise ValueError(f"чистых троек заданий {len(V)}, нужно не меньше {MIN_BLOCKS}: прижмите электроды, расслабьте лицо и повторите")
    ch = controlled(names)
    hf, fa = (np.array([[t[k] for t in b] for b in full]) for k in ("hf", "fa"))  # (блоки, состояния, каналы)
    pt = lambda A: 2 * stats.t.sf(np.abs(_t(_tensor(A[..., None]))[..., 0]), len(V) - 1)  # (пары, каналы)
    muscle = pt(hf) <= ALPHA
    allow = np.zeros((len(PAIRS), len(names), len(FEATS)), bool)
    allow[:, ch] = True
    allow[:, :, [FEATS.index(f) for f in FAST]] &= ~muscle.any(axis=1)[:, None, None]  # быстрые полосы не берутся, если вместе с заданием менялись мышцы
    fp = forehead(names) if len(ch) < len(names) else []
    eye = (pt(fa)[:, fp] <= ALPHA).any(axis=1) if fp else np.zeros(len(PAIRS), bool)
    rng = np.random.default_rng(int(hashlib.sha256(str(d["meta"]["id"]).encode()).hexdigest()[:8], 16))
    s = select(V, allow, rng)
    good = [c for c in s["order"] if allow[c] and s["p"][c] <= ALPHA]
    best = min(good, key=lambda c: (bool(muscle[c[0]].any() or eye[c[0]]), -abs(s["T"][c]))) if good else s["order"][0]
    look = lambda c: {"on": PAIRS[c[0]][0], "off": PAIRS[c[0]][1], "ch": names[c[1]], "feat": FEATS[c[2]], "up": bool(s["T"][c] > 0), "t": float(s["T"][c]), "p": float(s["p"][c]),
                      "muscle": bool(muscle[c[0]].any()), "eyes": bool(eye[c[0]])}
    model = fit(V, best, s["T"][best], ts, names, lim)
    q = look(best)
    model.update({k: q[k] for k in ("on", "off", "p", "muscle", "eyes")}, fs=d["fs"], names=list(names), session=d["meta"]["id"], acc=s["acc"], forehead=bool(fp),
                 controllable=bool(good) and s["acc"] >= MIN_ACC)
    model["digest"] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()[:16]
    return {"model": model, "ranking": [look(c) for c in s["order"][:8] if allow[c]], "trials": ts, "blocks": len(V), "V": V, "best": best}


def fit(V: np.ndarray, c: tuple, t: float, ts: list[dict], names: list[str], lim: dict) -> dict:
    """Шкала человека: ноль — спокойный взгляд, единица — его обычный разброс соседних окон. Пороги — между двумя состояниями."""
    at = {k: i for i, k in enumerate(TASKS)}
    a, b = (V[:, at[k], c[1], c[2]].mean() for k in PAIRS[c[0]])
    level = float(V[:, at[FOCUS], c[1], c[2]].mean())
    sd = float(np.mean([x["sd"][c[1], c[2]] for x in ts if x["v"] is not None])) or 1.0
    sg = 1.0 if t > 0 else -1.0
    za, zb = sg * (a - level) / sd, sg * (b - level) / sd
    gap = max(float(za - zb), 0.2)
    cut = float(za + zb) / 2
    return {"ch": int(c[1]), "channel": names[c[1]], "feat": FEATS[c[2]], "sign": sg, "level": level, "sd": sd, "cut": cut, "gap": gap,
            "hyst": 0.15 * gap, "limits": lim}


def score(m: dict, feat: np.ndarray, level: float | None = None) -> np.ndarray:
    """feat: (..., каналы, показатели) -> отклонение от личного уровня в личных разбросах, плюс — к «зажечь»."""
    return m["sign"] * (feat[..., m["ch"], FEATS.index(m["feat"])] - (m["level"] if level is None else level)) / m["sd"]


def start_level(m: dict, feats: list[np.ndarray]) -> float:
    """Уровень на сегодня: половина от калибровки, половина от спокойного начала записи. Меток здесь ещё нет."""
    v = [f[m["ch"], FEATS.index(m["feat"])] for f in feats]
    return m["level"] if len(v) < 10 else float(0.5 * m["level"] + 0.5 * np.median(v))


# ---------------------------------------------------------------- живой ход
class Live:
    """Лампа: яркость следует за показателем, «горит» — выше порога с гистерезисом. Помеха замораживает яркость, зажечься в это время нельзя."""

    def __init__(self, m: dict, adaptive: bool):
        self.m, self.adaptive = m, adaptive
        self.level, self.cut = m["level"], m["cut"]
        self.s: float | None = None
        self.lamp, self.bad_n = False, 0
        self.lead: list[np.ndarray] | None = []
        self.log: list[tuple[float, float | None]] = []

    def freeze_level(self) -> None:
        """Конец спокойного начала: уровень зафиксирован до первого задания."""
        if self.lead is not None:
            self.level, self.lead = start_level(self.m, self.lead), None

    def begin(self) -> None:
        """Новое задание: прошлое на решение не влияет."""
        self.s, self.lamp, self.log = None, False, []

    def lost(self, text: str) -> dict:
        self.s, self.lamp = None, False
        return {"state": "lost", "bad": text, "lamp": False, "bright": 0.0, "z": None}

    def bright(self) -> float:
        return 0.0 if self.s is None else float(np.clip(0.5 + (self.s - self.cut) / (2 * self.m["gap"]), 0, 1))

    def step(self, w: dict, at: int, count: bool = True) -> dict:
        """w — measure одного окна; at — номер отсчёта его конца; count — окно целиком внутри задания."""
        m = self.m
        bad, z = why(w, m["limits"], m["names"]), float(score(m, w["feat"], self.level))
        if count:
            self.log.append((at, None if bad else round(z, 4)))
        if bad:
            self.bad_n += 1
            if self.bad_n >= 4:  # две секунды помех: удерживать нечем
                self.lamp = False
            return {"state": "artifact", "bad": bad, "lamp": self.lamp, "bright": self.bright() if self.bad_n < 4 else 0.0, "z": self.s}
        self.bad_n = 0
        if self.lead is not None:
            self.lead.append(w["feat"])
        self.s = z if self.s is None else self.s + SETTLE * (z - self.s)
        if self.adaptive:  # цель — выше порога примерно половину времени; за минуту порог сдвигается не больше чем на половину размаха
            self.cut += np.clip(np.sign(self.s - self.cut) * STEP_S / 120 * m["gap"], -1, 1)
            self.cut = float(np.clip(self.cut, m["cut"] - 1.5 * m["gap"], m["cut"] + 1.5 * m["gap"]))
        self.lamp = self.s > self.cut + (-m["hyst"] if self.lamp else m["hyst"])
        return {"state": "ok", "bad": None, "lamp": self.lamp, "bright": self.bright(), "z": self.s}

    def decide(self) -> dict | None:
        """Решение по заданию: средний показатель чистых окон против замороженного порога."""
        return decide(self.log, self.cut)


def decide(log: list, cut: float) -> dict | None:
    v = [z for _, z in log if z is not None]
    if len(v) < MIN_CLEAN:
        return None
    s = float(np.mean(v))
    return {"score": round(s, 4), "on": bool(s > cut)}


# ---------------------------------------------------------------- проверка
def fisher(on: np.ndarray, y: np.ndarray) -> dict:
    a, b, n1, n0 = int((on & y).sum()), int((on & ~y).sum()), int(y.sum()), int((~y).sum())
    return {"p": float(stats.hypergeom.sf(a - 1, n1 + n0, n1, a + b)), "hit": a, "false": b, "n": [n1, n0], "correct": a + n0 - b}


def _z(A: np.ndarray) -> np.ndarray:
    k = np.arange(len(A))
    A = A - np.stack([np.polyval(np.polyfit(k, c, 1), k) for c in A.T], axis=1)  # медленный дрейф общий для всех заданий
    return A / (A.std(axis=0) + 1e-9)


def differ(A: np.ndarray, y: np.ndarray, rng: np.random.Generator, perm: int = 999) -> float:
    """Различаются ли задания хотя бы по одному показателю строки: перестановочный p по максимуму, поправка на число показателей внутри."""
    Z = _z(A)
    q = y / y.sum() - ~y / (~y).sum()
    Q = np.vstack([q, rng.permuted(np.tile(q, (perm, 1)), axis=1)])
    m = np.abs(Q @ Z).max(axis=1)
    return float((m >= m[0] - 1e-12).mean())


def adjusted(s: np.ndarray, y: np.ndarray, cov: np.ndarray) -> float:
    """Остаётся ли связь показателя с заданием, когда мышцы, медленные волны и альфа на лбу учтены. Односторонний p."""
    X = np.column_stack([np.ones(len(s)), y.astype(float), _z(cov)])
    b, *_ = np.linalg.lstsq(X, s, rcond=None)
    dof = len(s) - np.linalg.matrix_rank(X)
    v = ((s - X @ b) ** 2).sum() / max(dof, 1)
    se = np.sqrt(v * np.linalg.pinv(X.T @ X)[1, 1])
    return float(stats.t.sf(b[1] / (se + 1e-12), dof))


def eyes(d: dict) -> dict | None:
    """Видит ли лобный электрод глаза: число морганий за проверку и p различия их доли между видами заданий. None — лобного электрода нет."""
    if (ev := blinks(d)) is None:
        return None
    return {**sight(d), "p": _blink_p(ev, [{**s, "cls": {UP: MOVE, DOWN: REST}.get(s["cls"])} for s in d["segs"]])}


def judge(on: np.ndarray, y: np.ndarray, s: np.ndarray, art: np.ndarray, fa: np.ndarray | None, ch: int, alpha: float, seed: int = 0, blink: dict | None = None) -> dict:
    """Приговор проверке. on — решения, y — задания, s — показатель, art — строки art_row, fa — альфа на лбу или None, blink — ответ eyes().
    Порядок причин задан заранее."""
    n = min(int(y.sum()), int((~y).sum()))
    if n < MIN_TRIALS:
        return {"passed": False, "reason": "few"}
    if fa is not None and (blink is None or blink["n"] < MIN_BLINKS or blink.get("why")):  # до подсчёта точности: молчащий электрод не должен сойти за «глаза не мешали»
        return {"passed": False, "reason": "blind"}
    rng, C = np.random.default_rng(seed), (art.shape[1] - 1) // 2
    f = fisher(on, y)
    out = {"p": f["p"], "test": f, "artifact_p": differ(art, y, rng), "eyes_p": differ(fa[:, None], y, rng) if fa is not None else None}
    cov = np.column_stack([art[:, ch], art[:, C:2 * C].mean(axis=1), *([fa] if fa is not None else [])])
    out["adjusted_p"] = adjusted(s, y, cov)
    out["shift_p"] = float(stats.mannwhitneyu(s[y], s[~y], alternative="greater")[1])
    out["reason"] = "chance" if f["p"] > alpha else "artifact" if out["artifact_p"] <= GUARD_P else "forehead" if fa is None \
        else "eyes" if out["eyes_p"] <= GUARD_P or blink["p"] <= BLINK_P else "pattern" if out["shift_p"] > ALPHA else "rest" if out["adjusted_p"] > ALPHA else None
    out["passed"] = out["reason"] is None
    return out


def replay(d: dict, m: dict, notes: list[dict]) -> dict:
    """Пересчёт живых решений по записанному сигналу: те же окна, тот же код."""
    n, out = int(WIN_S * d["fs"]), {}
    first = next((s["a"] for s in d["segs"] if s["phase"] == "cue"), 0)
    lead = next((e for e in notes if e["phase"] == "level"), None)
    level = lead["level"] if lead else m["level"]
    for e in notes:
        if e["phase"] != "decision":
            continue
        ends = [a for a, _ in e["log"] if n <= a <= len(d["x"])]
        if not ends:
            continue
        w = windows(d["x"], [a - n for a in ends], d["fs"])
        bad = np.any(list(over(w, m["limits"], m["names"]).values()), axis=0)
        z = score(m, w["feat"], level)
        out[e["trial"]] = decide([(a, None if b else float(v)) for a, b, v in zip(ends, bad, z)], m["cut"])
    if lead and lead["ends"]:
        w = windows(d["x"], [a - n for a in lead["ends"] if n <= a <= first], d["fs"])
        out["level"] = start_level(m, list(w["feat"]))
    return out


# ---------------------------------------------------------------- пресеты: идеи чужих программ, код написан заново
PRESETS = {
    "focion": {"title": "Как в Focion", "author": "Ritika Mishra, Upside Down Labs", "url": "https://github.com/upsidedownlabs/Focion", "cut": 0.40,
               "about": "Доля полосы 12–30 Гц. Лампа горит, пока мгновенная доля на десятую выше порога, а средняя за 2,6 с не ниже него."},
    "cuboid": {"title": "Как в Cuboid", "author": "Upside Down Labs", "url": "https://github.com/upsidedownlabs/Cuboid", "cut": 0.30,
               "about": "Та же доля. Две секунды выше порога прибавляют яркость на 13 шагов из 100, две секунды ниже убавляют на 5."},
}
PRESET_WARN = "Это доля быстрых частот, а не концентрация. Её повышают мышцы лба и челюсти и плохой контакт, а закрытые глаза понижают. Сторож помех добавлен студией."
P_BANDS = ((0.5, 4), (4, 8), (8, 12), (12, 30), (30, 45))


def beta_share(x: np.ndarray, fs: float) -> float:
    """x: 0,512 с одного канала. Доля 12–30 Гц в сумме пяти полос 0,5–45 Гц, прямоугольное окно, как в исходных программах."""
    y = x - x.mean()
    f, p = np.fft.rfftfreq(len(y), 1 / fs), np.abs(np.fft.rfft(y)) ** 2
    b = [p[(f >= lo) & (f <= hi)].sum() for lo, hi in P_BANDS]
    return float(b[3] / (sum(b) + 1e-12))


class Preset:
    """Две игры Upside Down Labs как правила для лампы. Калибровки в них нет; сторож помех настраивается по первым 15 с."""

    def __init__(self, kind: str):
        self.kind, self.cut = kind, PRESETS[kind]["cut"]
        self.v: list[tuple[float, float]] = []
        self.lamp, self.bright, self.since, self.side = False, 0.0, None, None
        self.bad_since: float | None = None

    def step(self, x: np.ndarray, fs: float, t: float, bad: str | None) -> dict:
        if bad:
            self.v, self.side = [], None
            self.lamp = False
            self.bad_since = t if self.bad_since is None else self.bad_since
            return {"state": "artifact", "bad": bad, "lamp": False, "bright": self.bright if t - self.bad_since < 2 else 0.0, "z": None}
        self.bad_since = None
        n = int(round(0.512 * fs))
        for k in range(5, -1, -1):  # шаг живого цикла 0,25 с: добираем промежуточные окна
            e = len(x) - int(k * 0.04 * fs)
            if not self.v or t - 0.04 * k > self.v[-1][0] + 0.02:
                self.v.append((t - 0.04 * k, beta_share(x[e - n:e], fs)))
        self.v = [q for q in self.v if q[0] > t - 2.56]
        s = float(np.mean([q[1] for q in self.v]))
        if self.kind == "focion":
            self.lamp = self.v[-1][1] >= 1.1 * self.cut and s >= self.cut
            self.bright = float(np.clip(0.5 + (s - self.cut) / self.cut, 0, 1))
        else:
            side = s >= self.cut
            if side != self.side:
                self.side, self.since = side, t
            elif t - self.since >= 2:
                self.bright, self.since = float(np.clip(self.bright + (0.13 if side else -0.05), 0, 1)), t
            self.lamp = self.bright >= 0.5
        return {"state": "ok", "bad": None, "lamp": self.lamp, "bright": self.bright, "z": s}
