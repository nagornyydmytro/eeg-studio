"""Кандидаты личной модели «покой против воображения руки» и выбор между ними только по обучающим испытаниям.

Все признаки берутся из спектра того же окна, что и в mi_switch, отсчитываются от среднего за предыдущие секунды без меток и хранятся
числами (JSON), поэтому записанная модель одинаково считается в отчёте и вживую. Готовые конвейеры ml/models.py здесь не подходят:
они сохраняются исполняемыми объектами, фильтруют окно в обе стороны и не умеют причинный отсчёт от предыдущих секунд. Идеи те же: FBCSP и касательное пространство.

  base    — мощность четырёх поддиапазонов 8–30 Гц на всех двигательных каналах (прежняя и простейшая модель);
  c3      — то же по одному C3 (выбор канала);
  bands   — одна личная полоса мю и одна полоса беты;
  csp     — пространственные фильтры в каждом поддиапазоне (FBCSP);
  tangent — ковариации каналов в касательном пространстве (логарифмически-евклидова риманова метрика).
Для одного канала ковариация — это одно число, мощность: csp и tangent совпали бы с base, поэтому они и c3 не рассматриваются.

Проверка на открытых записях 53 человек (scripts/bench_mi_open.py, план задан до запуска): по одному C3 выбор модели ничего не дал (+0,0 п. п.),
поэтому там остаётся base; по C3+C4 выбор дал +1,3 п. п. [0,0; 2,6], выигрыш на границе заметного. Поэтому выбор включён только с двух каналов."""
from __future__ import annotations

import json

import numpy as np
from scipy import linalg

F0, F1, DF = 8.0, 30.0, 0.5  # окно 2 с даёт шаг 0,5 Гц
SUB = [[8, 10.5], [10.5, 13], [13, 20], [20, 30]]
MU = [[a, a + 3] for a in range(8, 12)]
BETA = [[a, a + 5] for a in range(13, 26, 2)]
FOLDS = 5
TITLE = {"base": "мощность мю и беты", "c3": "мощность мю и беты только над C3", "bands": "личные полосы мю и беты",
         "csp": "пространственные фильтры по полосам (FBCSP)", "tangent": "риманова геометрия ковариаций"}


def available(motor_names: list[str]) -> list[str]:
    """Порядок — от прежней простой модели к сложным; при равенстве берётся более ранняя."""
    if len(motor_names) < 2:
        return ["base", "bands"]
    return ["base", *(["c3"] if "C3" in motor_names else []), "bands", "csp", "tangent"]


def worth_choosing(motor_names: list[str]) -> bool:
    return len(motor_names) >= 2


# ---------------------------------------------------------------- признаки
def rich(H: np.ndarray, f: np.ndarray, mi: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """H: спектр одного окна (частоты, каналы). Возвращает мощность 8–30 Гц по шагам 0,5 Гц и ковариации каналов в поддиапазонах."""
    G = H[(f >= F0) & (f < F1)][:, mi]
    c = [G[_cut(b)] for b in SUB]
    return np.abs(G) ** 2, np.array([(g.conj().T @ g).real / len(g) for g in c])


def _cut(b) -> slice:
    return slice(round((b[0] - F0) / DF), round((b[1] - F0) / DF))


def features(spec: dict, P: np.ndarray, C: np.ndarray) -> np.ndarray:
    """P: (окна, частоты, каналы), C: (окна, поддиапазоны, каналы, каналы) -> (окна, признаки)."""
    n = len(P)
    if spec["kind"] == "power":
        return np.stack([np.log(P[:, _cut(b)][:, :, spec["ch"]].mean(1) + 1e-9) for b in spec["bands"]], 1).reshape(n, -1)
    if spec["kind"] == "csp":
        W = np.array(spec["filters"])  # (поддиапазоны, фильтры, каналы)
        return np.log(np.einsum("bfi,nbij,bfj->nbf", W, C, W) + 1e-9).reshape(n, -1)
    if spec["kind"] == "tangent":
        k = C.shape[-1]
        w, v = np.linalg.eigh(C)
        L = (v * np.log(np.maximum(w, 1e-9))[..., None, :]) @ np.swapaxes(v, -1, -2)
        i, j = np.triu_indices(k)
        return (L[..., i, j] * np.where(i == j, 1, np.sqrt(2))).reshape(n, -1)
    raise ValueError(f"неизвестный вид признаков: {spec['kind']}")


class Windows:
    """Пригодные окна обучающих записей и чистые окна, от среднего которых они отсчитываются."""

    def __init__(self, parts: list[dict], cls_move: str):
        """parts: результаты mi_switch.trials(..., keep=True)."""
        self.names = parts[0]["motor"]
        self.rec, ts = [], []
        for p in parts:
            at = []
            for t in p["trials"]:
                if t["v"]:
                    at += [(r, len(ts)) for r in t["ref"]]
                    ts.append(t["cls"] == cls_move)
            k = np.array([r for r, _ in at], dtype=int).reshape(-1, 3)
            self.rec.append({"P": np.array([w[0] for w in p["clean"]]), "C": np.array([w[1] for w in p["clean"]]), "k": k, "t": np.array([i for _, i in at], dtype=int)})
        self.y = np.array(ts, dtype=bool)  # истина по испытаниям
        self.trial = np.concatenate([r["t"] for r in self.rec])  # номер испытания каждого окна
        self._memo: dict[str, np.ndarray] = {}

    def x(self, spec: dict) -> np.ndarray:
        """Признаки окон за вычетом среднего предыдущих чистых окон. Метки не участвуют."""
        key = json.dumps(spec, sort_keys=True)
        if key not in self._memo or spec["kind"] == "csp":
            out = []
            for r in self.rec:
                f = features(spec, r["P"], r["C"])
                s = np.vstack([np.zeros(f.shape[1]), np.cumsum(f, axis=0)])
                own, lo, hi = r["k"].T
                out.append(f[own] - (s[hi] - s[lo]) / (hi - lo)[:, None])
            got = np.concatenate(out)
            if spec["kind"] == "csp":
                return got
            self._memo[key] = got
        return self._memo[key]


def learn(name: str, S: Windows, use: np.ndarray) -> dict:
    """Устройство признаков кандидата. use — номера испытаний, которые разрешено видеть."""
    every = list(range(len(S.names)))
    if name == "base":
        return {"kind": "power", "bands": SUB, "ch": every}
    if name == "c3":
        return {"kind": "power", "bands": SUB, "ch": [S.names.index("C3")]}
    if name == "tangent":
        return {"kind": "tangent"}
    if name == "bands":
        best = []
        for group in (MU, BETA):
            q = []
            for b in group:
                x = S.x({"kind": "power", "bands": [b], "ch": every})
                m = np.array([x[S.trial == t].mean(0) for t in use])
                a, z = m[S.y[use]], m[~S.y[use]]
                q.append(float((((a.mean(0) - z.mean(0)) ** 2) / (a.var(0, ddof=1) / len(a) + z.var(0, ddof=1) / len(z) + 1e-12)).sum()))
            best.append(group[int(np.argmax(q))])
        return {"kind": "power", "bands": best, "ch": every}
    if name == "csp":
        C = np.concatenate([r["C"][r["k"][:, 0]] for r in S.rec])
        C = C / np.trace(C, axis1=-2, axis2=-1)[..., None, None]
        ok, y = np.isin(S.trial, use), S.y[S.trial]
        out = []
        for b in range(len(SUB)):
            a, z = C[ok & y, b].mean(0), C[ok & ~y, b].mean(0)
            _, v = linalg.eigh(a, a + z)
            k = v.shape[1]
            out.append(v[:, sorted({0, 1, k - 2, k - 1} & set(range(k)))].T.tolist())
        return {"kind": "csp", "filters": out}
    raise ValueError(name)


# ---------------------------------------------------------------- выбор
def train(name: str, S: Windows, use: np.ndarray, lda) -> dict:
    spec = learn(name, S, use)
    ok = np.isin(S.trial, use)
    w, b = lda(S.x(spec)[ok], S.y[S.trial[ok]].astype(int))
    return {"name": name, "spec": spec, "coef": w.tolist(), "bias": b}


def window_scores(m: dict, S: Windows, t: int) -> np.ndarray:
    return S.x(m["spec"])[S.trial == t] @ np.array(m["coef"]) + m["bias"]


def blocks(use: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Соседние испытания проверяются вместе; окна одного испытания никогда не делятся."""
    g = np.arange(len(use)) * FOLDS // len(use)
    return [(use[g != f], use[g == f]) for f in range(FOLDS)]


def _right(names: list[str], S: Windows, use: np.ndarray, lda) -> dict[str, np.ndarray]:
    out = {}
    for name in names:
        ok = []
        for a, b in blocks(use):
            m = train(name, S, a, lda)
            ok += [(window_scores(m, S, t).mean() > 0) == S.y[t] for t in b]
        out[name] = np.array(ok, dtype=float)
    return out


def _bal(v: np.ndarray, y: np.ndarray) -> float:
    return float((v[y].mean() + v[~y].mean()) / 2)


def choose(S: Windows, use: np.ndarray, lda, names: list[str] | None = None) -> tuple[str, dict[str, float]]:
    """Самая простая модель, которая уступает лучшей не больше стандартной ошибки их попарной разницы."""
    names = names or available(S.names)
    ok, y = _right(names, S, use, lda), S.y[use]
    acc = {k: _bal(v, y) for k, v in ok.items()}
    top = max(names, key=lambda k: acc[k])
    for k in names:
        d = ok[top] - ok[k]
        if acc[top] - acc[k] <= np.sqrt(d[y].var(ddof=1) / y.sum() + d[~y].var(ddof=1) / (~y).sum()) / 2 + 1e-9:  # ровно одна ошибка — ещё «в пределах»
            return k, acc
    return top, acc


def nested(S: Windows, lda) -> list[tuple[dict, np.ndarray]]:
    """Честная оценка на обучении: выбор модели повторяется заново в каждом внешнем блоке и проверяемых испытаний не видит."""
    out = []
    for a, b in blocks(np.arange(len(S.y))):
        out.append((train(choose(S, a, lda)[0], S, a, lda), b))
    return out
