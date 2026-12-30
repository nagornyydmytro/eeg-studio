"""Показатели открытой выборки EEGMMIDB (PhysioNet, 109 человек) теми же функциями, что считают отчёты студии.

python scripts/build_open_eegmmidb.py [папка с S001/S001R01.edf …]. Пишет eeg_studio/research/open_eegmmidb.json: только числа по людям, без сигнала.
R01 — минута с открытыми глазами, R02 — минута с закрытыми. Правила методов alpha и iaf не меняются; записи, где чистых окон не хватило, в показатель не входят."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eeg_studio import labguard  # noqa: E402

labguard.protect()  # не мешать записи с платы
from eeg_studio import analysis as A  # noqa: E402
from eeg_studio import config  # noqa: E402
from eeg_studio.importers import read_edf  # noqa: E402

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/AI/eeg-open/eegmmidb")
OUT = config.ROOT / "eeg_studio" / "research" / "open_eegmmidb.json"
SITES = ["Fpz", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "Oz", "O2"]
SETS = [[s] for s in SITES] + [["O1", "Oz", "O2"], ["O1", "Oz", "O2", "Pz", "P3", "P4"]]  # набор электродов отчёта: помеха на любом канале снимает окно у всех, поэтому набор считается отдельно
ALPHA = ("alpha_ratio", "alpha_narrow_ratio", "alpha_rel_ratio", "rel_open", "rel_closed", "peak_hz")


def load(f: Path) -> tuple[np.ndarray, list[str], float]:
    r = read_edf(f)
    return np.asarray(r["data"], float), [str(x).strip(". ").upper() for x in r["labels"]], float(r["fs"])


def rel_bands(x: np.ndarray, seg: dict, d: dict) -> dict | None:
    """Доли диапазонов в 1–45 Гц: окна и отбраковка метода bands."""
    q, fs = A.PARAMS["bands"], d["fs"]
    ep, _ = A._epochs(d, [seg], q["skip_s"], q["epoch_s"], q["mad_k"], "threshold" in q)
    w, good = int(q["epoch_s"] * fs), [e for e in ep if e["why"] is None]
    if len(good) < q["min_epochs"]:
        return None
    f = np.fft.rfftfreq(w, 1 / fs)
    p = np.mean([A._psd(x[e["i"]:e["i"] + w], fs) for e in good], axis=0)
    return {b: A._r(100 * A._band(p, f, lo, hi) / A._band(p, f, 1, 45)) for b, (lo, hi) in config.BANDS.items()}


def person(n: int) -> dict:
    (a, la, fs), (b, lb, fb) = (load(SRC / f"S{n:03d}" / f"S{n:03d}R{r:02d}.edf") for r in (1, 2))
    if la != lb or fs != fb:
        raise ValueError(f"S{n:03d}: записи различаются")
    x, cut, out = np.vstack([a, b]), len(a), {}
    segs = [{"phase": "cue", "trial": 0, "cls": A.OPEN, "a": 0, "b": cut}, {"phase": "cue", "trial": 1, "cls": A.CLOSED, "a": cut, "b": len(x)}]
    for names in SETS:
        d = {"fs": fs, "x": x[:, [la.index(s.upper()) for s in names]], "names": names, "adc": None, "breaks": [cut], "segs": segs, "paradigm": "cue"}
        al, pk = A._alpha(d), A._iaf(d)
        row = {k: A._r(al["metrics"].get(k)) for k in ALPHA if al["metrics"]}
        row.update({k: A._r(pk["metrics"].get(k)) for k in ("iaf_peak", "iaf_cog")})
        for key, s in (("bands_open", segs[0]), ("bands_closed", segs[1])):
            row[key] = rel_bands(d["x"], s, d)
        out["+".join(sorted(names))] = {k: v for k, v in row.items() if v is not None}
    return {"id": f"S{n:03d}", "sites": out}


def main() -> None:
    with ProcessPoolExecutor(3) as ex:
        people = list(ex.map(person, range(1, 110)))
    head = {"id": "eegmmidb", "title": "EEG Motor Movement/Imagery Dataset 1.0.0", "url": "https://physionet.org/content/eegmmidb/1.0.0/", "doi": "10.13026/C28G6P",
            "license": "ODC-By 1.0", "refs": ["schalk2009_eegmmidb", "schalk2004"], "n": len(people), "fs": 160, "runs": {"R01": A.OPEN, "R02": A.CLOSED}, "run_s": 60,
            "age": None, "reference": None, "methods": {m: {"version": A.METHODS[m], "params": A.params_of(m)} for m in ("alpha", "iaf", "bands")}}
    OUT.write_text(json.dumps(head, ensure_ascii=False, indent=1)[:-2] + ',\n "people": [\n' + ",\n".join("  " + json.dumps(p, separators=(",", ":")) for p in people) + "\n ]\n}\n", "utf-8")
    for s in (["+".join(sorted(x)) for x in SETS]):
        line = [s]
        for k in (*ALPHA, "iaf_peak"):
            v = [p["sites"][s][k] for p in people if k in p["sites"][s]]
            line.append(f"{k} n={len(v)} " + "/".join(f"{q:.2f}" for q in np.percentile(v, [10, 50, 90])))
        print(" | ".join(line))


if __name__ == "__main__":
    main()
