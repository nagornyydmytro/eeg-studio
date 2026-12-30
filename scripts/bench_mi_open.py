"""Сравнение прежней модели лампы и личного выбора модели на открытых записях людей, сведённых к каналам владельца.
Запускать в окружении с mne (не в .venv проекта):  python scripts/bench_mi_open.py <папка с alexmi/ и eegmmidb/> <итог.json>

Наборы: AlexMI (Barachant, doi:10.5281/zenodo.806023, CC BY-SA 4.0) — правая рука против покоя, 512 Гц, 8 человек;
EEG Motor Movement/Imagery (PhysioNet eegmmidb 1.0.0, ODC-BY) — воображаемое сжатие правой кисти против покоя, 160 Гц, прогоны 4, 8, 12.
План зафиксирован до первого запуска:
  * покой в eegmmidb — отрезок T0 прямо перед каждым T2; окна, помехи и причинный отсчёт — те же функции mi_switch, что у лампы;
  * внешняя проверка: eegmmidb — целый прогон, AlexMI — пять соседних блоков; выбор модели видит только обучающую часть;
  * главный показатель — средняя точность двух классов по испытаниям; разница парная по людям;
  * новая схема принимается для схемы подключения, если нижняя граница 95 % интервала средней разницы по всем людям выше нуля."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eeg_studio import mi_models as K  # noqa: E402
from eeg_studio import mi_switch as M  # noqa: E402

SETUPS = {"C3": ["C3"], "C3+C4": ["C3", "C4"]}


def alexmi(root: Path):
    import mne
    for f in sorted(root.glob("subject*.raw.fif")):
        raw = mne.io.read_raw_fif(f, preload=True, verbose="ERROR")
        ev = mne.find_events(raw, shortest_event=0, verbose="ERROR")
        fs = raw.info["sfreq"]
        x = raw.copy().pick(["C3", "C4"]).get_data().T * 1e6
        segs = [{"phase": "cue", "trial": i, "cls": M.MOVE if c == 2 else M.REST, "a": int(s - raw.first_samp), "on": int(s - raw.first_samp), "b": int(s - raw.first_samp + 3 * fs) + 1, "run": None}
                for i, (s, _, c) in enumerate(e for e in ev if e[2] in (2, 4))]
        yield f"alexmi-{f.name.split('.')[0][7:]}", x, fs, [], segs


def eegmmidb(root: Path):
    import mne
    from scipy import signal
    for s in sorted({f.name[:4] for f in root.glob("S*R04.edf")}):
        xs, segs, breaks, n = [], [], [], 0
        for run in ("04", "08", "12"):
            raw = mne.io.read_raw_edf(root / f"{s}R{run}.edf", preload=True, verbose="ERROR")
            fs = raw.info["sfreq"]
            ch = [next(c for c in raw.ch_names if c.strip(".").upper() == q) for q in ("C3", "C4")]
            x = raw.copy().pick(ch).get_data().T * 1e6
            x = signal.lfilter(*signal.iirnotch(60, 30, fs), x - x[0], axis=0)  # сеть США 60 Гц попадает в полосу мышц 55–95 Гц
            an = [(int(round(a["onset"] * fs)), int(round(a["duration"] * fs)), a["description"]) for a in raw.annotations]
            for p, q in zip(an, an[1:]):
                if q[2] == "T2" and p[2] == "T0":
                    for (o, d, _), c in ((p, M.REST), (q, M.MOVE)):
                        segs.append({"phase": "cue", "trial": len(segs), "cls": c, "a": n + o, "on": n + o, "b": min(n + o + d + 1, n + len(x)), "run": run})
            xs.append(x)
            n += len(x)
            breaks.append(n)
        yield f"eegmmidb-{s}", np.vstack(xs), fs, breaks[:-1], segs


def outer(ts: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    r = [t["run"] for t in ts]
    if r[0] is None:
        return K.blocks(np.arange(len(ts)))
    r = np.array(r)
    return [(np.flatnonzero(r != q), np.flatnonzero(r == q)) for q in sorted(set(r))]


def one(x, fs, breaks, segs, names) -> dict | None:
    d = {"x": x, "fs": fs, "breaks": breaks, "names": names, "segs": segs}
    p = M.trials(d, keep=True)
    for t, s in zip(p["trials"], segs):
        t["run"] = s["run"]
    ts = [t for t in p["trials"] if t["v"]]
    S = K.Windows([p], M.MOVE)
    if min(S.y.sum(), (~S.y).sum()) < M.MIN_TRIALS:
        return None
    ar = K.available(names)
    out = {k: np.zeros(len(ts)) for k in (*ar, "select", "artifact")}
    picks = []
    for a, b in outer(ts):
        ms = {k: K.train(k, S, a, M._lda) for k in ar}
        picks.append(K.choose(S, a, M._lda)[0])
        ms["select"] = ms[picks[-1]]
        for k, m in ms.items():
            for t in b:
                out[k][t] = K.window_scores(m, S, t).mean()
        cut = slice(p["n_eeg"], None)
        wa = M._fit([ts[i] for i in a], cut)
        for t in b:
            out["artifact"][t] = M._score(ts[t], wa, cut)
    r = {k: {"acc": K._bal((v > 0) == S.y, S.y), "p": M._fisher(v > 0, S.y)["p"]} for k, v in out.items()}
    return {"n": [int(S.y.sum()), int((~S.y).sum())], "picks": picks, "res": r}


def summary(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for k in rows[0]["res"]:
        v = np.array([r["res"][k]["acc"] for r in rows])
        out[k] = {"mean": v.mean(), "sd": v.std(ddof=1), "min": v.min(), "median": np.median(v), "max": v.max(), "not_above_chance": int(sum(r["res"][k]["p"] > 0.05 for r in rows))}
        if k not in ("base", "artifact"):
            q = v - np.array([r["res"]["base"]["acc"] for r in rows])
            h = stats.t.ppf(0.975, len(q) - 1) * q.std(ddof=1) / np.sqrt(len(q))
            out[k].update(diff=q.mean(), ci=[q.mean() - h, q.mean() + h], better=int((q > 0).sum()), worse=int((q < 0).sum()),
                          wilcoxon=float(stats.wilcoxon(q).pvalue) if (q != 0).any() else 1.0)
    return out


def main(argv: list[str]) -> int:
    root, res = Path(argv[0]), {s: [] for s in SETUPS}
    for gen in (alexmi(root / "alexmi"), eegmmidb(root / "eegmmidb")):
        for who, x, fs, breaks, segs in gen:
            for s, names in SETUPS.items():
                r = one(x[:, : len(names)], fs, breaks, segs, names)
                print(who, s, "мало испытаний" if r is None else f"{r['n']} " + " ".join(f"{k}={100 * v['acc']:.0f}" for k, v in r["res"].items()) + f" выбор={','.join(r['picks'])}", flush=True)
                if r:
                    res[s].append({"who": who, **r})
    out = {}
    for s, rows in res.items():
        for part in ("alexmi", "eegmmidb", ""):
            q = [r for r in rows if r["who"].startswith(part)]
            if len(q) > 2:
                out[f"{s} | {part or 'все'}"] = summary(q)
    Path(argv[1]).write_text(json.dumps({"summary": out, "rows": res}, ensure_ascii=False, indent=1), "utf-8")
    for k, v in out.items():
        print(f"\n{k}: n={v['n']}")
        for m, q in v.items():
            if m != "n":
                print(f"  {m:9s} {100 * q['mean']:5.1f} ± {100 * q['sd']:4.1f}  [{100 * q['min']:.0f}..{100 * q['max']:.0f}]  не лучше случайного {q['not_above_chance']}" +
                      (f"  разница {100 * q['diff']:+.1f} [{100 * q['ci'][0]:+.1f}; {100 * q['ci'][1]:+.1f}] лучше/хуже {q['better']}/{q['worse']} p={q['wilcoxon']:.3f}" if "diff" in q else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
