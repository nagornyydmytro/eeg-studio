"""Нейрофидбэк: как часто проверка подтверждает то, чего не было. Синтетический сигнал проходит весь путь: подбор ритма, заморозка, проверка.

Помеха или обман действуют и в подборе, и в проверке: человек честно напрягает лицо, моргает или прикрывает веки, когда просят зажечь лампу.
«Проверка всегда» — модель проверяется, даже если подбор сказал, что управлять нечем: это нижняя строка защиты. О людях эти числа ничего не говорят.
Запуск: python scripts/nf_false_alarms.py [прогонов на условие] [условие ...]"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from eeg_studio import neurofeedback as N  # noqa: E402

FS, NAMES = 250.0, ["Pz", "Fpz"]
KINDS = {"chance": "управления нет", "drift": "управления нет, альфа растёт к концу", "emg": "напряжение лица", "blink": "частые моргания", "lids": "прикрытые веки",
         "real": "настоящее управление: альфа в 1,6 раза", "strong": "настоящее управление: альфа в 2,2 раза"}


def signal(classes, act, kind, rng, cue=9.0, rest=2.5, lead=25.0):
    """act(cls) — старается ли человек поднять показатель в этом задании."""
    n = int((lead + len(classes) * (cue + rest) + 2) * FS)
    f = np.fft.rfftfreq(n, 1 / FS)
    pink = np.fft.irfft(np.fft.rfft(rng.normal(size=(n, 2)), axis=0) / np.maximum(f, 0.5)[:, None] ** 0.5, n, axis=0)
    emg = np.fft.irfft(np.fft.rfft(rng.normal(size=(n, 2)), axis=0) * (np.clip((f - 8) / 30, 0, 1) * (f < 115))[:, None], n, axis=0)
    env = np.convolve(rng.normal(size=n), np.ones(int(FS)) / np.sqrt(FS), "same")
    alpha = np.exp(0.4 * env) * np.sin(2 * np.pi * 9.7 * np.arange(n) / FS + 0.6 * env)
    pz, fz, mus = np.ones(n), np.full(n, 0.35), np.full(n, 0.5)
    segs, blinks = [], list(np.flatnonzero(rng.random(n) < 0.12 / FS))
    if kind == "drift":
        pz *= np.linspace(0.8, 1.8, n)
    for i, c in enumerate(classes):
        a = int((lead + i * (cue + rest) + rest) * FS)
        b = a + int(cue * FS)
        segs.append({"phase": "cue", "trial": i, "cls": c, "a": a, "b": b})
        if act(c):
            if kind == "emg":
                mus[a:b] = rng.uniform(1.0, 2.5)
            elif kind == "blink":
                blinks += list(rng.integers(a, b, 4))
            elif kind == "lids":
                pz[a:b], fz[a:b] = 2.2, 0.35 * 2.0
            elif kind in ("real", "strong"):
                g = {"real": 1.6, "strong": 2.2}[kind] * rng.uniform(0.8, 1.2)
                pz[a:b], fz[a:b] = g, 0.35 * (1 + 0.1 * (g - 1))
    x = 2048 + 12 * pink / pink.std(axis=0) + rng.normal(0, 1.5, (n, 2)) + emg / emg.std(axis=0) * mus[:, None] * [2.0, 4.0]
    x[:, 0] += 6 * pz * alpha
    x[:, 1] += 6 * fz * alpha
    k = np.hanning(int(0.35 * FS))
    for s in blinks:
        m = min(len(k), n - s)
        x[s:s + m] += k[:m, None] * rng.uniform(80, 160) * [0.15, 1.0]
    return {"x": x, "fs": FS, "names": NAMES, "segs": segs, "breaks": [], "meta": {"id": str(rng.integers(1 << 30))}}


def one(kind: str, seed: int) -> tuple[bool, str]:
    rng = np.random.default_rng([seed, list(KINDS).index(kind)])
    try:
        m = N.calibrate(signal([c for _ in range(10) for c in rng.permutation(list(N.TASKS))], lambda c: c == N.CALM, kind, rng))["model"]
    except ValueError:
        return False, "few"
    up_is_calm = m["on"] == N.CALM or m["off"] != N.CALM
    d = signal([c for _ in range(24) for c in rng.permutation([N.UP, N.DOWN])], lambda c: (c == N.UP) == up_is_calm, kind, rng)
    s, w = N.grid(d)
    first, n = d["segs"][0]["a"], int(N.WIN_S * FS)
    bad = np.any(list(N.over(w, m["limits"], NAMES).values()), axis=0)
    level = N.start_level(m, list(w["feat"][(s + n <= first) & ~bad]))
    z, rows = N.score(m, w["feat"], level), []
    for t in N.trials(d, s, w, m["limits"])[:N.FEEDBACK]:
        k = np.flatnonzero((s >= t["a"] + N.REACT_S * FS) & (s + n <= t["b"]))
        if (o := N.decide([(0, None if bad[i] else float(z[i])) for i in k], m["cut"])):
            rows.append((o["on"], t["cls"] == N.UP, o["score"], t["art"], t["fa"][1]))
    if not rows:
        return m["controllable"], "few"
    on, y, sc, art, fa = (np.array(q) for q in zip(*rows))
    return m["controllable"], N.judge(on, y, sc, art, fa, m["ch"], N.alpha_for(1), seed, N.eyes(d))["reason"] or "passed"


def main() -> int:
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    for kind in sys.argv[2:] or KINDS:
        t, r = time.time(), [one(kind, i) for i in range(runs)]
        why: dict[str, int] = {}
        for _, q in r:
            why[q] = why.get(q, 0) + 1
        print(f"{KINDS[kind]}: подбор нашёл ритм {100 * np.mean([c for c, _ in r]):.0f} %, подтверждено {100 * np.mean([c and q == 'passed' for c, q in r]):.1f} %, "
              f"проверка всегда {100 * np.mean([q == 'passed' for _, q in r]):.1f} %; причины {why}; {time.time() - t:.0f} с", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
