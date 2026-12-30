"""Озвучка фраз студии местным нейросетевым голосом: бесплатно, без сети и без внешних сервисов. Голос: Kokoro-82M (Apache-2.0) через kokoro-onnx (MIT).

  <python с kokoro-onnx> scripts/voice_generate_local.py --lang en [--voice af_heart] [--pack assets/voice-en] [--copy ПАПКА]

Работает в собственном окружении (например, D:/AI/tts-venv: pip install kokoro-onnx soundfile), студии эти пакеты не нужны.
Готовые файлы ложатся в <данные>/voice-<язык>; уже озвученные фразы не повторяются. --pack создаёт сжатый набор (Ogg Opus) для поставки с программой.
Модель: kokoro-v1.0.onnx и voices-v1.0.bin из https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("EEG_KOKORO_DIR", "D:/AI/kokoro"))
CODES = {"en": "en-us", "es": "es", "fr": "fr-fr", "it": "it", "pt": "pt-br", "hi": "hi", "ja": "ja", "zh": "cmn"}  # языки, на которых умеет говорить модель
RATE, TARGET_RMS, PEAK = 24000, 0.09, 0.9
SPEED = {"cue": 0.85}  # короткие фразы модель произносит скороговоркой (до 300 слов в минуту)


def registry(lang: str, py: str) -> dict:
    """Фразы берутся у студии её же интерпретатором: здесь её пакетов нет."""
    code = ("import json, sys; from eeg_studio import i18n, voice\nwith i18n.use(sys.argv[1]):\n"
            " print(json.dumps({'root': str(voice.root()), 'format': voice.FORMAT, 'phrases': voice.phrases()}))")
    out = subprocess.run([py, "-c", code, lang], cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def trim(x: np.ndarray) -> np.ndarray:
    """Без тишины по краям (момент начала точный) и с одной громкостью у всех фраз."""
    x = np.asarray(x, float).ravel()
    n = RATE // 100
    level = np.sqrt([np.mean(x[i:i + n] ** 2) for i in range(0, max(1, len(x) - n), n)])
    on = np.flatnonzero(level > 0.01 * max(level.max(), 1e-9) * 1.5)
    x = x[max(0, on[0] * n - n):min(len(x), (on[-1] + 4) * n)]
    x = x * min(TARGET_RMS / max(1e-9, np.sqrt(np.mean(x ** 2))), PEAK / max(1e-9, np.abs(x).max()))
    k = RATE // 200
    x[:k] *= np.linspace(0, 1, k)
    x[-k:] *= np.linspace(1, 0, k)
    return x


def write_json(f: Path, d: dict) -> None:
    t = f.with_suffix(".tmp")
    t.write_text(json.dumps(d, ensure_ascii=False, indent=1), "utf-8")
    t.replace(f)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=sorted(CODES))
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--copy", type=Path)
    ap.add_argument("--studio-python", default=str(ROOT / ".venv" / "Scripts" / "python.exe"))
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from eeg_studio import labguard
    labguard.protect()  # нейросеть занимает процессор: не мешать записи с платы
    from eeg_studio.voice_key import key  # без зависимостей студии
    reg = registry(a.lang, a.studio_python)
    out = Path(reg["root"])
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"voice_id": a.voice, "voice": "Kokoro " + a.voice.split("_")[-1].capitalize(), "model": "kokoro-82m-v1.0", "settings": {"speed": 1.0}, "cue_settings": {"speed": SPEED["cue"]},
           "license": "Apache-2.0", "engine": "kokoro-onnx"}
    mf = out / "manifest.json"
    old = json.loads(mf.read_text("utf-8")) if mf.is_file() else {}
    items, todo = dict(old.get("items") or {}), {}
    for p in reg["phrases"]:
        k = key(p["say"], cfg, p["kind"], reg["format"])
        if k not in items or not (out / f"{k}.wav").is_file():
            todo[k] = p
    if todo:
        from kokoro_onnx import Kokoro
        tts = Kokoro(str(MODEL_DIR / "kokoro-v1.0.onnx"), str(MODEL_DIR / "voices-v1.0.bin"))
        for i, (k, p) in enumerate(todo.items()):
            x, rate = tts.create(p["say"], voice=a.voice, speed=SPEED.get(p["kind"], 1.0), lang=CODES[a.lang])
            assert rate == RATE, rate
            x = trim(x)
            with wave.open(str(out / f"{k}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes((x * 32767).astype("<i2").tobytes())
            items[k] = {"say": p["say"], "kind": p["kind"], "dur": round(len(x) / RATE, 3), "made": time.strftime("%Y-%m-%d"), "by": "kokoro"}
            write_json(mf, {"config": cfg, "items": items})
            print(f"{i + 1}/{len(todo)} {items[k]['dur']:5.2f} s  {p['say'][:70]}", flush=True)
    write_json(mf, {"config": cfg, "items": items})
    now = {key(p["say"], cfg, p["kind"], reg["format"]) for p in reg["phrases"]}
    if a.copy:
        a.copy.mkdir(parents=True, exist_ok=True)
        for f in [mf, *(out / f"{k}.wav" for k in now)]:
            shutil.copy2(f, a.copy / f.name)
    if a.pack:
        import soundfile as sf
        a.pack.mkdir(parents=True, exist_ok=True)
        for f in a.pack.glob("*.ogg"):
            if f.stem not in now:
                f.unlink()
        for k in now:
            if not (a.pack / f"{k}.ogg").is_file():
                x, rate = sf.read(out / f"{k}.wav")
                sf.write(a.pack / f"{k}.ogg", x, rate, format="OGG", subtype="OPUS")
        write_json(a.pack / "manifest.json", {"config": cfg, "items": {k: items[k] for k in sorted(now)}})
        print("pack:", len(now), "files,", round(sum(f.stat().st_size for f in a.pack.iterdir()) / 2 ** 20, 2), "MB")
    print("ready:", len(now), "phrases, new:", len(todo))
    return 0


if __name__ == "__main__":
    sys.exit(main())
