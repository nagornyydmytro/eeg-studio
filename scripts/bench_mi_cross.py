"""Даёт ли модель, обученная на ДРУГИХ людях, фору на двух каналах C3+C4 (правая рука против покоя)?

План записан до запуска. Данные: eegmmidb, 45 человек (открытые записи). Пять групп людей: сеть учится на четырёх, проверяется на пятой.
Сеть EEGNet-8,2, вход — окна 2 с, 4–40 Гц, 128 Гц, нормировка по человеку без меток; число эпох (по умолчанию 40) и шаг заданы заранее, проверяемые люди не видны.
Сравниваются на одних и тех же внешних блоках проверяемого человека (целый прогон):
  base    — личная модель студии (обучена на остальных прогонах этого же человека);
  zero    — чужая сеть без единого испытания этого человека;
  tuned   — LDA со сжатием на выходах чужой сети, обученная на его остальных прогонах.
Чужая модель предлагается студии, только если нижняя граница 95 % интервала парной разницы (tuned − base) выше 0.
1) окружение с mne:  python scripts/bench_mi_cross.py prep <папка eeg-open> <файл.npz>
2) .venv-ml (torch): python scripts/bench_mi_cross.py run <файл.npz> <итог.json>"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eeg_studio import labguard  # noqa: E402

labguard.protect()
FS, T = 128, 256


def prep(root: str, out: str) -> None:
    from scipy import signal

    import bench_mi_open as B
    from bench_mi_open import K, M
    rows = {k: [] for k in ("X", "y", "who", "trial", "run")}
    base = {}
    for q, (who, x, fs, breaks, segs) in enumerate(B.eegmmidb(Path(root) / "eegmmidb")):
        p = M.trials({"x": x, "fs": fs, "breaks": breaks, "names": ["C3", "C4"], "segs": segs})
        for t, s in zip(p["trials"], segs):
            t["run"] = s["run"]
        ts = [t for t in p["trials"] if t["v"]]
        y = np.array([t["cls"] == M.MOVE for t in ts])
        if min(y.sum(), (~y).sum()) < M.MIN_TRIALS:
            continue
        s = np.zeros(len(ts))
        for a, b in B.outer(ts):
            wb = M._fit([ts[i] for i in a], slice(0, p["n_eeg"]))
            for i in b:
                s[i] = M._score(ts[i], wb, slice(0, p["n_eeg"]))
        base[str(q)] = float(K._bal((s > 0) == y, y))
        z = signal.sosfilt(signal.butter(4, [4, 40], "bandpass", fs=fs, output="sos"), x, axis=0)
        z /= np.median(np.abs(z), axis=0) * 1.4826
        n = int(M.WIN_S * fs)
        for i, t in enumerate(ts):
            for w in t["w"]:
                rows["X"].append(signal.resample(z[w["i"]:w["i"] + n], T, axis=0).T.astype(np.float32))
                for k, v in (("y", y[i]), ("who", q), ("trial", i), ("run", int(t["run"]))):
                    rows[k].append(v)
    np.savez_compressed(out, base=json.dumps(base), **{k: np.array(v) for k, v in rows.items()})
    print("людей", len(base), "окон", len(rows["y"]))


def run(src: str, out: str, epochs: int = 40) -> None:
    import torch
    from scipy import stats
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from torch import nn
    d = np.load(src)
    base = json.loads(str(d["base"]))
    X, y, who, tr, rn = np.clip(d["X"], -8, 8), d["y"].astype(int), d["who"], d["trial"], d["run"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    people = np.array(sorted(set(who.tolist())))
    np.random.default_rng(0).shuffle(people)

    def net():
        return nn.Sequential(nn.Conv2d(1, 8, (1, 64), padding="same", bias=False), nn.BatchNorm2d(8), nn.Conv2d(8, 16, (2, 1), groups=8, bias=False), nn.BatchNorm2d(16), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(.25),
                             nn.Conv2d(16, 16, (1, 16), padding="same", groups=16, bias=False), nn.Conv2d(16, 16, 1, bias=False), nn.BatchNorm2d(16), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(.25), nn.Flatten(), nn.Linear(16 * (T // 32), 2)).to(dev)
    bal = lambda ok, t: float((ok[t].mean() + ok[~t].mean()) / 2)
    res = {}
    for f in range(5):
        torch.manual_seed(f)
        test = people[f::5]
        a = np.flatnonzero(~np.isin(who, test))
        m, Xa, ya = net(), torch.tensor(X[a][:, None], device=dev), torch.tensor(y[a], device=dev)
        opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
        for _ in range(epochs):
            m.train()
            for b in torch.randperm(len(a), device=dev).split(256):
                opt.zero_grad()
                nn.functional.cross_entropy(m(Xa[b]), ya[b]).backward()
                opt.step()
        m.eval()
        for q in test:
            i = np.flatnonzero(who == q)
            with torch.no_grad():
                h = m[:-1](torch.tensor(X[i][:, None], device=dev))
                z = torch.softmax(m[-1](h), 1)[:, 1].cpu().numpy() - .5
                h = h.cpu().numpy()
            t, r, Y = tr[i], rn[i], y[i]
            u = np.unique(t)
            yy = np.array([Y[t == k][0] for k in u]).astype(bool)
            tuned = np.zeros(len(i))
            for g in np.unique(r):
                c = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[.5, .5]).fit(h[r != g], Y[r != g])
                tuned[r == g] = c.decision_function(h[r == g])
            sc = lambda v: bal((np.array([v[t == k].mean() for k in u]) > 0) == yy, yy)
            res[str(q)] = {"base": base[str(q)], "zero": sc(z), "tuned": sc(tuned)}
        print("группа", f + 1, {k: round(float(np.mean([res[str(q)][k] for q in test])), 3) for k in ("base", "zero", "tuned")}, flush=True)
    S = {"n": len(res), "device": dev, "epochs": epochs}
    B_ = np.array([r["base"] for r in res.values()])
    for k in ("base", "zero", "tuned"):
        v = np.array([r[k] for r in res.values()])
        S[k] = {"mean": float(v.mean())}
        if k != "base":
            e = v - B_
            w = stats.t.ppf(.975, len(e) - 1) * e.std(ddof=1) / len(e) ** .5
            S[k].update(diff=float(e.mean()), ci95=[float(e.mean() - w), float(e.mean() + w)])
    S["accepted"] = S["tuned"]["ci95"][0] > 0
    Path(out).write_text(json.dumps({"summary": S, "rows": res}, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(S, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"prep": prep, "run": run}[sys.argv[1]](*sys.argv[2:4])
