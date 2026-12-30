"""Синтетические демонстрационные записи и отчёты по ним. ЭТО НЕ ЗАПИСИ ЧЕЛОВЕКА: сигнал построен по формулам.

  .venv\\Scripts\\python examples\\make_demo.py [--out папка] [--no-png]

Шесть записей: альфа-ритм при закрытых глазах, мышцы, сердце, обучение и независимая проверка «лампы», и ещё одна проверка,
где различия между заданиями нет: студия обязана её не засчитать. Затравка SEED постоянная, поэтому сигнал и отчёты повторяются.
Записи попадают в отдельную папку данных (по умолчанию examples/data, в git не входит) и никогда не в data/ студии."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

from eeg_studio import analysis, config, labguard, mi_lab, mi_switch, profiles, recfmt, report_files, storage, studies  # noqa: E402
from eeg_studio.experiments import guides, library  # noqa: E402
from eeg_studio.experiments.engine import build_timeline  # noqa: E402

SEED, FS, MID = 20260101, 500.0, 1340.0  # MID — середина шкалы, как у настоящего АЦП; усиление и микровольты не моделируются
T0 = 1767268800.0  # 2026-01-01 12:00 UTC: условная дата, чтобы записи шли по порядку
UNIT = "условные отсчёты (синтетика)"
MARK = "SYNTHETIC_DEMO.txt"


def _band(r: np.random.Generator, n: int, lo: float, hi: float) -> np.ndarray:
    v = signal.sosfilt(signal.butter(2, [lo, hi], "bandpass", fs=FS, output="sos"), r.normal(size=n))
    return v / v.std()


def _on(segs: list, n: int, cls: str) -> np.ndarray:
    """1 там, где идёт задание cls. Края сглажены: ритм и мышца не включаются мгновенно."""
    v = np.zeros(n)
    for s, a, b in segs:
        if s.phase == "cue" and s.class_id == cls:
            v[a:b] = 1
    k = np.hanning(int(0.4 * FS))
    return np.convolve(v, k / k.sum(), "same")


def alpha(r, segs, n):
    """Глаза закрыты: ритм около 10 Гц сильнее в три раза. Глаза открыты: моргания."""
    x = 6 * _band(r, n, 1, 6) + 5 * _band(r, n, 9, 11) * (1 + 2 * _on(segs, n, "eyes_closed")) + 2 * r.normal(size=n)
    for s, a, b in segs:
        if s.phase == "cue" and s.class_id == "eyes_open":
            for at in r.integers(a + 500, b - 500, 3):
                x[at:at + 150] += 150 * np.hanning(150)
    return x


def muscle(r, segs, n):
    return 4 * r.normal(size=n) + 60 * _band(r, n, 30, 200) * _on(segs, n, "grip")


def heart(r, segs, n):
    """Удары около 66 в минуту с небольшой изменчивостью: узкий зубец и пологая волна после него."""
    x, t = 4 * r.normal(size=n) + 10 * _band(r, n, 0.5, 1.5), 0.5
    k = np.arange(-int(0.1 * FS), int(0.45 * FS)) / FS
    beat = 220 * np.exp(-(k / 0.010) ** 2) - 50 * np.exp(-((k - 0.028) / 0.010) ** 2) + 45 * np.exp(-((k - 0.27) / 0.045) ** 2)
    while (i := int(t * FS)) + len(k) < n:
        x[i:i + len(k)] += beat
        t += 60 / 66 + r.normal(0, 0.025)
    return x


def lamp(depth: float):
    """Мю и бета слабеют в задании «представьте движение» на долю depth. depth=0: различия нет.
    Второй канал — лоб: свой фон и обычные моргания, от заданий не зависят. Без него проверка лампы не засчитывается."""
    def make(r, segs, n):
        k = np.sqrt(1 - depth * _on(segs, n, mi_switch.MOVE))
        c3 = 5 * _band(r, n, 1, 6) + (8 * _band(r, n, 9, 12.5) + 4 * _band(r, n, 16, 24)) * k + 3 * r.normal(size=n)
        eye, t = 5 * _band(r, n, 1, 6) + 4 * _band(r, n, 9, 12.5) + 3 * r.normal(size=n), 3.0
        while (i := int(t * FS)) + 150 < n:
            eye[i:i + 150] += 150 * np.hanning(150)
            t += r.uniform(9, 21)
        return np.stack([c3, eye], 1)
    return make


def use(out: Path) -> None:
    """Направить студию в отдельную папку данных. Чужую непустую папку не трогаем."""
    out = out.resolve()
    if out == (ROOT / "data").resolve() or (out.exists() and any(out.iterdir()) and not (out / MARK).exists()):
        raise SystemExit(f"Папка занята не демонстрацией: {out}. Укажите другую: --out")
    out.mkdir(parents=True, exist_ok=True)
    (out / MARK).write_text("Синтетика. Не записи человека. Папку можно удалить.\n", "utf-8")
    config.DATA_DIR, config.PROFILES_DIR, config.PROFILES_INDEX = out, out / "profiles", out / "profiles.json"
    profiles.ensure_default()


def record(name: str, k: int, protocol: str, montage: str, make, extra: dict | None = None) -> str:
    """Одна запись в том же формате и с той же разметкой, что пишет студия."""
    p, m = library.BY_ID[protocol], guides.MONTAGES[montage]
    mi = (extra or {}).get("mi")
    ov = {q: mi["params"][q] for q in ("trials_per_class", "cue_s")} if mi else None
    segs, n = [], 0
    for s in build_timeline(p, random.Random(SEED + k), ov):
        segs.append((s, n, n := n + int(s.dur * FS)))
    x = (MID + make(np.random.default_rng([SEED, k]), segs, n)).astype(np.float32).reshape(n, -1)
    sid = f"demo-{name}"
    shutil.rmtree(config.SESSIONS_DIR / sid, ignore_errors=True)
    meta = {"title": f"{p.title} (синтетика)", "source_kind": "simulator", "source_name": "Демонстрация", "unit": UNIT, "simulated": True, "hardware_verified": False,
            "adc_max": None, "positions": list(m.names), "display_filter": {}, "disclaimer": "СИНТЕТИКА, не запись человека", "fs": FS, "n_channels": x.shape[1], "seed": [SEED, k],
            "started": T0 + 3600 * k, "profile_id": config.ACTIVE_PROFILE_ID, "experiment": {**studies.experiment_stamp(p, ov), "setup": m.stamp(), **(extra or {})}}
    rec = recfmt.RecordingWriter(config.SESSIONS_DIR, sid, meta, fs=FS, n_channels=x.shape[1], threaded=False, profile_id=config.ACTIVE_PROFILE_ID)
    rec.add(x)
    for s, a, b in segs:
        for kind, at in (("segment_start", a), ("segment_end", b)):
            rec.add_event({"kind": kind, "phase": s.phase, "trial": s.trial, "class_id": s.class_id, "label": s.label, "sample": at})
    rec.close({"lost_samples": 0})
    return sid


def build() -> dict[str, dict]:
    """Все записи и отчёты: {имя: отчёт}."""
    out = {}

    def run(*a, **kw):
        out[a[0]] = analysis.analyse(record(*a, **kw), force=True)

    run("alpha", 0, "alpha_eyes", "eeg1_forehead", alpha)
    run("muscle", 1, "emg_grip", "emg1_forearm", muscle)
    run("heart", 2, "ecg_rest", "ecg1_chest", heart)
    stage = lambda s: {"stage": s, "params": dict(mi_switch.STAGES[s])}
    run("lamp-train", 3, "mi_lamp", "eeg2_c3_fpz", lamp(0.35), {"mi": stage("train")})
    # модель построена до проверок и в них не меняется; каждая следующая попытка строже
    model = mi_lab.model(["demo-lamp-train"])
    for i, (name, depth) in enumerate((("lamp-none", 0.0), ("lamp-test", 0.35)), 1):
        run(name, 3 + i, "mi_lamp", "eeg2_c3_fpz", lamp(depth), {"mi": {**stage("test"), "model": model, "attempt": i, "alpha": mi_switch.alpha_for(i), "rule": {"used_after": mi_switch.USED_AFTER, "eyes": mi_switch.GUARD_P}}})
    return out


def digest(name: str) -> str:
    """Отпечаток сигнала: одинаков при каждом запуске."""
    return hashlib.sha256(storage.open_session(f"demo-{name}").read().astype("<f4").tobytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Синтетические демонстрационные записи EEG Studio")
    ap.add_argument("--out", type=Path, default=ROOT / "examples" / "data", help="папка данных демонстрации")
    ap.add_argument("--no-png", action="store_true", help="не рисовать отчёты")
    a = ap.parse_args(argv)
    labguard.protect()  # не мешать записи с платы
    use(a.out)
    rep = config.DATA_DIR / "reports"
    rep.mkdir(exist_ok=True)
    for name, r in build().items():
        (rep / f"{name}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
        (rep / f"{name}.csv").write_bytes(report_files.metrics_csv(r, "Синтетика"))
        if not a.no_png:
            from eeg_studio import report_image
            (rep / f"{name}.png").write_bytes(report_image.draw(r["session"], who="Синтетика"))
        print(f"{name:11} {digest(name)[:12]}  {r['verdict']['title']}. {r['verdict']['text']}")
    print(f"СИНТЕТИКА, не человек. Отчёты: {rep}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
