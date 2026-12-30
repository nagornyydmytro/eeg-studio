"""Предупреждение об общем изменении спектра: появляется при нём и молчит при обычном подавлении мю и беты."""
import numpy as np
from scipy import signal
from test_mi_lamp import FS, M, rec

from eeg_studio import mi_broad


def found(d):
    ts = [t for t in M.trials(d)["trials"] if t["v"]]
    return mi_broad.changes(ts, d["names"], M.motor(d["names"]), M.MOVE, M.REST)


def test_broad_change_is_named_and_plain_erd_is_not():
    d = rec(3, names=("C3", "C4"))
    assert mi_broad.note(found(d)) is None
    slow = signal.sosfilt(signal.butter(2, [1, 4], "bandpass", fs=FS, output="sos"), np.random.default_rng(9).normal(size=d["x"].shape), axis=0)
    rest = np.zeros((len(d["x"]), 1))
    for s in d["segs"]:
        if s["cls"] == M.REST:
            rest[s["a"]:s["b"]] = 1
    d["x"] = d["x"] + 8 * slow / slow.std() * rest
    t = mi_broad.note(found(d))
    assert "1–4 Гц: −" in t and "55–95" not in t
