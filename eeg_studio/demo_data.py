"""Синтетические записи с известными свойствами: наполнение демонстрации (demo_mode.py), проверка графиков (scripts/e2e_viz.py, tests/test_viz.py). Это не измерения человека.

Заложено: воображение руки ослабляет мю 10 Гц на противоположной стороне (C3/C4) вдвое по амплитуде; закрытые глаза усиливают альфу на затылке; ЭКГ — 60 ударов в минуту
с дыхательной волной; сжатие усиливает мышцу в восемь раз; редкий тон даёт волну около 0,34 с. Помехи: моргания, участок мышц, потеря контакта O2 и один разрыв связи.
Всё считается от постоянных зёрен: одно и то же содержимое на любом компьютере.

Запуск отдельной программой: python -m eeg_studio.demo_data <участник> <часть>. В вывод идут строки «доля|что делается»."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

FS = 500


def pink(rng, n: int, k: int, amp: float = 7.0) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / FS)
    F = np.fft.rfft(rng.normal(0, 1, (n, k)), axis=0) / np.sqrt(np.maximum(f, 0.7))[:, None]
    x = np.fft.irfft(F, n, axis=0)
    return amp * x / x.std(axis=0)


def rhythm(rng, n: int, hz: float, width: float = 1.0) -> np.ndarray:
    """Узкополосный ритм с единичной мощностью: амплитуда гуляет, как у настоящего."""
    f = np.fft.rfftfreq(n, 1 / FS)
    x = np.fft.irfft(np.fft.rfft(rng.normal(0, 1, n)) * np.exp(-0.5 * ((f - hz) / width) ** 2), n)
    return x / x.std()


def save(pid: str, title: str, x: np.ndarray, names: list[str], cues: list[tuple[str, str, str, float, float]], *, days: float = 0, setup=None, gaps=(), overrides=None, extra=None) -> str:
    """cues: (этап, класс, подпись, начало, конец) в секундах."""
    from . import storage
    from .experiments import library
    p = library.BY_ID[pid]
    r = storage.Recorder({"title": title, "source_kind": "simulator", "source_name": "Синтетика для проверки графиков", "fs": FS, "n_channels": x.shape[1], "simulated": True, "unit": "мкВ (синтетика)",
                          "positions": names, "experiment": {"id": pid, "title": p.title, "paradigm": p.paradigm, "category": p.category, **({"overrides": overrides} if overrides else {}), **({"setup": setup.stamp()} if setup else {}), **(extra or {})}})
    at, cuts = 0, [int(g * FS) for g in gaps] + [len(x)]
    for c in cuts:
        r.add(x[at:c].astype(np.float32))
        if c < len(x):
            r.record_gap(240, True, "loss")
        at = c
    for i, (ph, cls, lab, a, b) in enumerate(cues):
        for kind, t in (("segment_start", a), ("segment_end", b)):
            r.add_event({"kind": kind, "phase": ph, "trial": i // 2, "class_id": cls, "label": lab, "sample": int(t * FS)})
    r.close()
    return _date(r.id, days)


def _date(sid: str, days: float) -> str:
    """Дата записи в прошлом: история опытов видна сразу."""
    from . import config
    f = config.SESSIONS_DIR / sid / "meta.json"
    f.write_text(json.dumps({**json.loads(f.read_text("utf-8")), "started": time.time() - days * 86400}, ensure_ascii=False), "utf-8")
    return sid


def hands(seed: int, trials: int = 20, days: float = 0, drop: float = 0.5, dirty: bool = True) -> str:
    """Рука левая/правая: 6 каналов, подготовка 3 с, действие 4 с."""
    rng = np.random.default_rng(seed)
    n = int((trials * 2 * 7 + 4) * FS)
    names = ["C3", "Cz", "C4", "Pz", "O1", "O2"]
    x, g = pink(rng, n, 6), np.ones((n, 6))
    order = np.array(["left", "right"] * trials)
    rng.shuffle(order)
    cues = []
    ramp = int(0.4 * FS)
    for i, c in enumerate(order):
        a = 3 + i * 7.0
        cues += [("rest", "none", "Отдых", a - 3, a), ("cue", str(c), "Левая рука" if c == "left" else "Правая рука", a, a + 4)]
        ch = 2 if c == "left" else 0
        e = np.ones(n)
        s = int((a + 0.4) * FS), int((a + 4) * FS)
        e[s[0]:s[1]] = drop
        g[:, ch] *= np.convolve(np.pad(e, ramp // 2, "edge"), np.ones(ramp + 1 - ramp % 2) / (ramp + 1 - ramp % 2), "same")[ramp // 2:ramp // 2 + n]
    for c, amp in enumerate((8, 4, 8, 5, 11, 10)):
        x[:, c] += amp * g[:, c] * rhythm(rng, n, 10.5 if c > 2 else 11) + (2.2 * g[:, c] * rhythm(rng, n, 21, 2) if c < 3 else 0)
    x += 3 * np.sin(2 * np.pi * 50 * np.arange(n) / FS)[:, None]
    if dirty:
        for t in rng.uniform(5, n / FS - 5, n // FS // 14):
            i = int(t * FS)
            x[i:i + 150] += (90 * np.hanning(150))[:, None] * np.array([.5, .6, .5, .3, .2, .2])
        i = int(62 * FS)
        x[i:i + 2 * FS] += rng.normal(0, 26, (2 * FS, 6)) * np.array([.4, .4, 1, .3, .2, .2])
        i = int(118 * FS)
        x[i:i + 9 * FS, 5] = 0
    return save("mi_lr", "Воображение руки", x + 2048, names, cues, days=days, gaps=(91.0,) if dirty else ())


def eyes(seed: int, ratio: float = 3.0, days: float = 0, cycles: int = 3, sec: int = 30) -> str:
    from .experiments import guides
    rng = np.random.default_rng(seed)
    n = cycles * 2 * sec * FS
    amp = np.repeat([1.0, np.sqrt(ratio)] * cycles, sec * FS)
    x = pink(rng, n, 1) + (5 * amp * rhythm(rng, n, 10.2))[:, None] + 2048
    cues = [("cue", "eyes_closed" if i % 2 else "eyes_open", "Глаза закрыты" if i % 2 else "Глаза открыты", i * sec, (i + 1) * sec) for i in range(cycles * 2)]
    return save("alpha_eyes", "Альфа-ритм", x, guides.OZ.names, cues, days=days, setup=guides.OZ)


def heart(seed: int = 5, sec: int = 120, bpm: float = 60, days: float = 0) -> str:
    rng = np.random.default_rng(seed)
    n = (sec + 2) * FS
    x, t = rng.normal(0, 4, n) + 20 * np.sin(2 * np.pi * 0.25 * np.arange(n) / FS), 1.0
    while t < n / FS - 1:
        for dt, a, w in ((-0.18, 14, .025), (-0.03, -18, .008), (0, 160, .010), (0.03, -35, .010), (0.26, 32, .045)):
            i = np.arange(max(0, int((t + dt - .2) * FS)), min(n, int((t + dt + .2) * FS)))
            x[i] += a * np.exp(-0.5 * ((i / FS - t - dt) / w) ** 2)
        t += 60 / bpm * (1 + 0.05 * np.sin(2 * np.pi * 0.1 * t)) + rng.normal(0, 0.008)
    return save("ecg_rest", "Пульс в покое", x[:, None] + 2048, ["ЭКГ"], [("cue", "ecg", "Сидите спокойно", 1, 1 + sec)], days=days)


def muscle(seed: int = 6, reps: int = 8, days: float = 0) -> str:
    rng = np.random.default_rng(seed)
    n = int((reps * 12 + 2) * FS)
    amp, cues = np.ones(n) * 5, []
    for i in range(reps):
        a = 2 + i * 12
        amp[a * FS:(a + 4) * FS] = 40
        cues += [("cue", "grip", "Сожмите", a, a + 4), ("cue", "relax", "Расслабьте", a + 6, a + 10)]
    x = np.diff(rng.normal(0, 1, n + 1)) * np.convolve(amp, np.ones(150) / 150, "same")
    return save("emg_grip", "Напряжение мышцы", x[:, None] + 2048, ["Мышца"], cues, days=days)


def tones(seed: int = 8, n_all: int = 170, days: float = 0) -> str:
    """Частые и редкие тоны: на редкий — волна около 0,34 с, сильнее всего над Pz и Cz."""
    from .experiments import library
    rng = np.random.default_rng(seed)
    names, n = ["Fz", "Cz", "Pz", "C3", "C4", "Oz"], int((n_all * 1.4 + 4) * FS)
    x, t, cues = pink(rng, n, 6, 6.0), np.arange(int(0.9 * FS)) / FS, []
    x += 3 * rhythm(rng, n, 10)[:, None] * np.array([.4, .7, 1.2, .7, .7, 1.6])
    g = lambda m, s, a: a * np.exp(-0.5 * ((t - m) / s) ** 2)
    rare = rng.permutation(n_all) < n_all // 5
    for i in range(n_all):
        a = 2 + i * 1.4 + rng.uniform(0, 0.25)
        k = int(a * FS)
        w = (g(.10, .022, -7) + g(.19, .03, 6))[:, None] * np.array([1, 1, .6, .8, .8, .3])
        if rare[i]:
            w = w + g(.34 + rng.normal(0, .015), .06, 13)[:, None] * np.array([.55, .85, 1, .6, .6, .5])
        x[k:k + len(t)] += w[:n - k]
        cues += [("cue", "tone_dev" if rare[i] else "tone_std", "Слушайте", a, a + 0.3), ("rest", "none", "Отдых", a + 0.3, a + 1.1)]
    return save("aep", "Ответ на звук", x + 2048, names, cues, days=days, extra={"rare": dict(library.BY_ID["aep"].rare or {})})


def lamp(stage: str, seed: int, days: float = 0, erd: float = 0.62) -> str:
    """Запись опыта «Лампа»: при воображении мю и бета над C3 слабеют, на лбу видны только моргания. Для проверки модель и порог берутся до записи, как в студии."""
    from scipy import signal

    from . import mi_lab
    from . import mi_switch as M
    from .experiments import guides
    rng, cues, t = np.random.default_rng(seed), [], 40.0
    for _ in range(M.STAGES[stage]["trials_per_class"]):
        for c in rng.permutation([M.MOVE, M.REST]):
            t += 2 + rng.uniform(-.5, .5)
            cues += [("cue", str(c), "Представьте движение" if c == M.MOVE else "Покой", t, t + 6.5), ("rest", "none", "Отдых", t + 6.5, t + 7.5)]
            t += 6.5
    n = int((t + 2) * FS)
    mv = np.zeros(n)
    for _, c, _, a, b in cues[::2]:
        if c == M.MOVE:
            mv[int(a * FS) + 250:int(b * FS)] = 1

    def band(lo, hi):
        v = signal.sosfilt(signal.butter(2, [lo, hi], "bandpass", fs=FS, output="sos"), rng.normal(size=n))
        return v / v.std()
    x = np.stack([2000 + 5 * band(1, 6) + (8 * band(9, 12.5) + 4 * band(16, 24)) * (np.sqrt(1 - erd * mv) if k == "C3" else 1) + 3 * rng.normal(size=n) for k in ("C3", "Fpz")], axis=1)
    at = 3.0
    while at < n / FS - 1:
        i = int(at * FS)
        x[i:i + 150, 1] += 150 * np.hanning(150)
        at += rng.uniform(5.4, 12.6)
    m = guides.MI_C3F
    st = mi_lab.start(m.id, "simulator") if stage != "train" else {}
    mi = {"stage": stage, "params": M.STAGES[stage], **{k: st[k] for k in ("model", "attempt", "alpha", "rule") if k in st}}
    return save("mi_lamp", "Лампа воображения", x, ["C3", "Fpz"], cues, days=days, setup=m, extra={"mi": mi})


def neuro(method: str, seed: int, days: float = 0) -> str:
    """Нейрофидбэк на симуляторе без ожидания реального времени: решения принимает тот же NfLive, что и в студии."""
    import random
    from types import SimpleNamespace as NS

    from . import nf_lab, storage, studies
    from .experiments import engine, guides
    from .nf_live import NfLive
    from .sources.simulator import Simulator
    montage = "eeg2_pz_fpz"
    p, setup = nf_lab.protocol(method), guides.MONTAGES[montage].stamp()
    nf = nf_lab.stamp(p, montage, "simulator")
    exp = {**studies.experiment_stamp(p, {"trials_per_class": p.trials_per_class}), "id": p.id, "setup": setup, "nf": nf}
    src = Simulator(seed=seed)
    src.set_positions([*setup["names"], *["O2"] * (6 - len(setup["names"]))])
    src._running, fs = True, int(src.fs)
    r = storage.Recorder({"title": p.title, "source_kind": "simulator", "source_name": "Синтетика для демонстрации", "fs": fs, "n_channels": 6, "simulated": True, "positions": src.positions, "experiment": exp})
    hub = NS(source=src, live=True, paused=False, on_board=False, total=0, _fresh=0, raw_buf=np.zeros((0, 6)), recorder=r, run_id="demo", runner=None, activity=True, mi=None)
    live = NfLive(hub)
    segs = [s for s in engine.build_timeline(p, random.Random(seed), {}) if s.phase != "done"]
    hub.runner = NS(finished=False, segments=segs, idx=0)
    if nf["stage"] == "check":
        live.run(nf, exp, setup)
    for i, s in enumerate(segs):
        hub.runner.idx = i
        ev = {"phase": s.phase, "trial": s.trial, "class_id": s.class_id, "label": s.label}
        r.add_event({"kind": "segment_start", **ev})
        src.set_task(s.class_id if s.phase == "cue" else None)
        live.on_event({"kind": "segment_start", **ev})
        for _ in range(round(s.dur * 4)):
            x = src.generate(fs // 4, src._n_done / fs).samples
            hub.raw_buf = np.vstack([hub.raw_buf, x])[-fs * 10:]
            hub.total, hub._fresh = hub.total + len(x), hub._fresh + len(x)
            r.add(x.astype(np.float32))
            live.advance()
        r.add_event({"kind": "segment_end", **ev})
        live.on_event({"kind": "segment_end", **ev})
    r.close()
    return _date(r.id, days)


TRACKS = ("lab", "nf")  # независимые части: готовятся одновременно


def fill(say=lambda share, text: None, tracks=TRACKS) -> None:
    """Содержимое демонстрации в активных путях (profiles.apply_paths). Порядок внутри части важен: проверка лампы и нейрофидбэка опираются на уже готовые отчёты."""
    from . import analysis as A
    from .ml import train
    lab = [("Альфа-ритм за две недели", lambda: [eyes(20 + i, r, 14 - 2.6 * i) for i, r in enumerate((2.4, 3.1, 2.8, 3.6, 4.4))]),
             ("Мышцы и сердце", lambda: [muscle(days=6.2), heart(days=6)]),
             ("Ответ мозга на звук", lambda: [tones(days=4)]),
             ("Воображение руки", lambda: [hands(1, 12, 3.2, dirty=False), hands(2, 12, 3, dirty=False), hands(3, days=2.1)]),
             ("Лампа: обучение", lambda: [lamp("train", 1, 0.06)]), ("Лампа: проверка", lambda: [lamp("test", 2, 0.03)]), ("Модель воображения руки", lambda: train.train(hand[:2], only_candidates=["csp_lda"]) and [])]
    nf = [("Нейрофидбэк: подбор", lambda: [neuro("nf_calib", 0, 0.12)]), ("Нейрофидбэк: проверка", lambda: [neuro("nf_check", 1, 0.09)])]
    steps, hand = [s for k, v in (("lab", lab), ("nf", nf)) if k in tracks for s in v], []
    for i, (text, fn) in enumerate(steps):
        say(i / len(steps), text)
        for sid in fn():
            A.analyse(sid)
            if text == "Воображение руки":
                hand.append(sid)


def main(pid: str, *tracks: str) -> int:
    from . import profiles
    profiles.pin(pid)  # чужие данные этой программой не трогаются
    fill(lambda share, text: print(f"{share:.2f}|{text}", flush=True), tracks or TRACKS)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(*sys.argv[1:]))
