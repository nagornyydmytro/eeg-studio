"""Сравнение методов студии на открытых записях 53 человек по двум каналам C3+C4: правая рука (воображение) против покоя.

План записан до запуска. Окна, помехи и внешние блоки — как в bench_mi_open.py (окно 2 с, решение по испытанию — среднее по окнам).
Методы: base лампы и пять встроенных кандидатов (мощность+LDA, мощность+SVM, CSP, FBCSP, риманова геометрия), плюс мощность+логистическая регрессия.
Главный показатель — средняя точность двух классов по людям; разница с base парная, интервал 95 % с поправкой Бонферрони на число методов.
Результат описывает методы на чужих данных и не выбирает модель владельца. Запуск (окружение с mne):
python scripts/bench_mi_methods.py <папка с alexmi/ и eegmmidb/> <итог.json>"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

import bench_mi_open as B
from bench_mi_open import K, M
from eeg_studio import labguard
from eeg_studio.ml import models as MM

NAMES = ["C3", "C4"]
warnings.filterwarnings("ignore")


def one(x, fs, breaks, segs) -> dict | None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = M.trials({"x": x, "fs": fs, "breaks": breaks, "names": NAMES, "segs": segs})
    for t, s in zip(p["trials"], segs):
        t["run"] = s["run"]
    ts = [t for t in p["trials"] if t["v"]]
    y, n = np.array([t["cls"] == M.MOVE for t in ts]), int(M.WIN_S * fs)
    if min(y.sum(), (~y).sum()) < M.MIN_TRIALS:
        return None
    X = [np.stack([(x[w["i"]:w["i"] + n] - x[w["i"]:w["i"] + n].mean(0)).T for w in t["w"]]) for t in ts]
    out = {}
    s = np.zeros(len(ts))
    for a, b in B.outer(ts):
        wb = M._fit([ts[i] for i in a], slice(0, p["n_eeg"]))
        for i in b:
            s[i] = M._score(ts[i], wb, slice(0, p["n_eeg"]))
    out["base"] = K._bal((s > 0) == y, y)
    cand = {k: v[1] for k, v in MM.candidates(fs, 2).items()}
    cand["bp_lr"] = make_pipeline(MM.BandPower(fs), StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    from sklearn.base import clone
    for name, est in cand.items():
        s = np.zeros(len(ts))
        for a, b in B.outer(ts):
            m = clone(est).fit(np.concatenate([X[i] for i in a]), np.concatenate([np.full(len(X[i]), y[i]) for i in a]))
            c = list(m.classes_).index(True)
            for i in b:
                s[i] = m.predict_proba(X[i])[:, c].mean() - .5
        out[name] = K._bal((s > 0) == y, y)
    return out


def main(argv: list[str]) -> int:
    labguard.protect()
    root, rows = Path(argv[0]), {}
    for gen in (B.alexmi(root / "alexmi"), B.eegmmidb(root / "eegmmidb")):
        for who, x, fs, breaks, segs in gen:
            if r := one(x, fs, breaks, segs):
                rows[who] = r
                print(who, {k: round(v, 2) for k, v in r.items()}, flush=True)
    names = list(next(iter(rows.values())))
    V = {k: np.array([r[k] for r in rows.values()]) for k in names}
    res = {"n": len(rows)}
    for k in names:
        res[k] = {"mean": float(V[k].mean()), "sd": float(V[k].std(ddof=1))}
        if k != "base":
            d = V[k] - V["base"]
            h = stats.t.ppf(1 - .025 / (len(names) - 1), len(d) - 1) * d.std(ddof=1) / len(d) ** .5
            res[k].update(diff=float(d.mean()), ci95_bonf=[float(d.mean() - h), float(d.mean() + h)])
    Path(argv[1]).write_text(json.dumps({"summary": res, "rows": rows}, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
