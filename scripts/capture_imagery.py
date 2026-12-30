"""Скриншоты «Мысленных образов» с РЕАЛЬНОГО интерфейса (2560x1440 и 3840x2160, обе темы), временный профиль.

Данные готовятся офлайн-синтезом (СИНТЕТИКА) и обучением через API; профиль удаляется. Сервер должен быть запущен.
Запуск: python scripts/capture_imagery.py [папка_вывода]
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import pathlib
import subprocess
import sys
import tempfile
import time
import urllib.request

import websockets

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import capture_screens as cs  # noqa: E402
from e2e_live import api  # noqa: E402

POS = ["O1", "Oz", "O2", "P3", "Pz", "P4"]
LONG = {"prep_s": 1.0, "rest_s": 0.5, "rest_jitter": 0.0, "show_s": 0.5, "delay_s": 0.4, "delay_jitter": 0.0, "cue_s": 600, "trials_per_class": 2}


def prepare(pid: str) -> dict:
    from eeg_studio import config, profiles
    from eeg_studio.offline import synthesize_session
    profiles.apply_paths(pid)  # пути процесса указывают в каталог временного профиля сервера (общий data/)
    ov = {"trials_per_class": 10, "prep_s": 1.0}
    a = synthesize_session("im_cst", seed=1, overrides=ov, positions=POS, started=time.time() - 3 * 86400)
    b = synthesize_session("im_cst", seed=2, overrides=ov, positions=POS)
    c = synthesize_session("im_control", seed=3, overrides=ov, positions=POS)
    return {"a": a, "b": b, "c": c}


def main(outdir: pathlib.Path) -> int:
    outdir.mkdir(parents=True, exist_ok=True)
    orig = api("/api/state")["profile"]["id"]
    prof = api("/api/profiles", {"name": "screens-imagery-temp"})["profile"]
    api("/api/profiles/switch", {"id": prof["id"]})
    try:
        api("/api/positions", {"positions": POS})
        s = prepare(prof["id"])
        api("/api/train", {"sessions": [s["a"], s["b"]]})
        while api("/api/train/state")["running"]:
            time.sleep(2)
        res = api("/api/train/result")
        api("/api/model/load", {"id": res["id"]})
        api(f"/api/models/{res['id']}/control", {"sessions": [s["c"]]})
        print("модель", res["id"], "bAcc", round(res["test"]["balanced_accuracy"], 2), flush=True)
        # завершённая слепая проверка для вкладки «Проверка»
        api("/api/experiments/start", {"id": "im_cst", "overrides": {**LONG, "cue_s": 3.5, "rest_s": 1.0, "show_s": 0.8, "trials_per_class": 3}, "record": False, "realtime_check": True, "seed": 3})
        while True:
            time.sleep(2)
            e = api("/api/state")["experiment"]
            if e["finished"] or e["aborted"]:
                break
        time.sleep(1.5)
        asyncio.run(shots(outdir))
    finally:
        try:
            api("/api/experiments/stop", {})
            api("/api/profiles/switch", {"id": orig})
            api(f"/api/profiles/{prof['id']}", None, "DELETE")
        except Exception as e:  # noqa: BLE001
            print("очистка:", e)
    return 0


def start_long(phase: str) -> None:
    ov = dict(LONG)
    if phase == "show":
        ov.update(show_s=600)
    api("/api/experiments/start", {"id": "im_cst", "overrides": ov, "record": False, "seed": 5})
    time.sleep(4 if phase == "show" else 7)


async def shots(outdir: pathlib.Path) -> None:
    prof = tempfile.mkdtemp(prefix="eeg-shot-")
    proc = subprocess.Popen([cs.CHROME, "--headless=new", "--mute-audio", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={prof}",
                             f"--remote-debugging-port={cs.PORT}", "--remote-allow-origins=*", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{cs.PORT}/json", timeout=1))
                page = next(t for t in tabs if t.get("type") == "page")
                break
            except Exception:
                time.sleep(0.5)
        base = cs.BASE
        static = [("imagery-experiments", "view=experiments&cat=imagery"), ("imagery-card", "view=experiments&cat=imagery&card=im_cst"),
                  ("imagery-builder", "view=experiments&cat=imagery&card=custom"), ("imagery-training", "view=training"),
                  ("imagery-check", "view=imagery&tab=check"), ("imagery-control", "view=imagery&tab=control")]
        running = [("imagery-run-show", "show", "view=signal&run=1"), ("imagery-run-imagine", "imagine", "view=signal&run=1"),
                   ("imagery-live", "imagine", "view=imagery&tab=live")]
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=64 * 1024 * 1024) as ws:
            for (w, h) in cs.SIZES:
                for th in cs.THEMES:
                    for name, q in static:
                        out = outdir / f"{name}-{w}x{h}-{th}.png"
                        await cs.shot(ws, w, h, f"{base}?theme={th}&still=1&{q}", out)
                        print("ok", out.name, flush=True)
                    for name, phase, q in running:
                        start_long(phase)
                        out = outdir / f"{name}-{w}x{h}-{th}.png"
                        await cs.shot(ws, w, h, f"{base}?theme={th}&still=1&{q}", out)
                        api("/api/experiments/stop", {})
                        time.sleep(1.2)
                        print("ok", out.name, flush=True)
    finally:
        proc.terminate()


if __name__ == "__main__":
    target = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent / "quality" / "screenshots"
    sys.exit(main(target))
