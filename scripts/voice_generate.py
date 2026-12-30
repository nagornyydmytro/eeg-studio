"""Озвучка недостающих фраз через ElevenLabs. Единственное место проекта, которое обращается к этому сервису.

  python scripts/voice_generate.py check            квота, недостающие фразы и объём (без генерации)
  python scripts/voice_generate.py voices           голоса, доступные аккаунту
  python scripts/voice_generate.py setup VOICE_ID ИМЯ   выбрать голос для всей студии
  python scripts/voice_generate.py generate         озвучить только то, чего нет в data/voice; без бесплатной квоты — местным голосом Windows

Ключ вводится в scripts/set_voice_key.ps1, хранится зашифрованным (DPAPI) в %LOCALAPPDATA%\\EEGStudio и нигде не печатается.
Отправляются только тексты из реестра eeg_studio/voice.py. Перед генерацией проверяется остаток квоты: сверх него запросов нет,
недостающие фразы остаются в очереди (data/voice/queue.json). Тарифы и пополнение программа не трогает."""
from __future__ import annotations

import ctypes
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from eeg_studio import voice  # noqa: E402

API = "https://api.elevenlabs.io"
KEY_FILE = Path(os.environ.get("LOCALAPPDATA", "")) / "EEGStudio" / "elevenlabs.dpapi"
MODEL = "eleven_v4"
SETTINGS = {"stability": 0.7, "similarity_boost": 0.8, "speed": 0.97}
CUE_SETTINGS = {"speed": 1.05}
RESERVE = 100  # символов квоты не трогаем: расчёт сервиса может округляться


class VoiceError(RuntimeError):
    pass


def read_key() -> str:
    """Расшифровка доступна только текущему пользователю Windows."""
    class Blob(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("p", ctypes.POINTER(ctypes.c_char))]
    if not KEY_FILE.is_file():
        raise VoiceError("ключ не введён: запустите scripts/set_voice_key.ps1")
    raw = bytes.fromhex(KEY_FILE.read_text("ascii").strip())
    buf, out = ctypes.create_string_buffer(raw, len(raw)), Blob()
    if not ctypes.windll.crypt32.CryptUnprotectData(ctypes.byref(Blob(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))), None, None, None, None, 0, ctypes.byref(out)):
        raise VoiceError("ключ не расшифровать: введите его заново")
    try:
        return ctypes.string_at(out.p, out.n).decode("utf-16-le").strip()
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(out.p, ctypes.c_void_p))


def call(path: str, body: dict | None = None) -> bytes:
    req = urllib.request.Request(API + path, json.dumps(body).encode() if body is not None else None,
                                 {"xi-api-key": read_key(), "Content-Type": "application/json", "User-Agent": "local-voice-tool"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        try:
            d = json.loads(e.read().decode()).get("detail")
            msg = (d.get("status") or d.get("code") or "") + ": " + str(d.get("message", "")) if isinstance(d, dict) else str(d)
        except Exception:
            msg = ""
        raise VoiceError(f"ElevenLabs ответил {e.code} {msg[:240]}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise VoiceError(f"нет связи с ElevenLabs ({type(e).__name__})") from None


def quota() -> dict:
    s = json.loads(call("/v1/user/subscription"))
    used, limit = int(s["character_count"]), int(s["character_limit"])
    if s.get("tier") not in ("free", "payg"):  # payg разрешён владельцем 23.12.2026 в пределах включённых кредитов: ниже проверено, что сверх них сервис списать не может
        raise VoiceError(f"тариф аккаунта «{s.get('tier')}», возможны платные списания: генерация остановлена, нужно решение владельца")
    if s.get("tier") == "payg" and (s.get("max_credit_limit_extension") != 0 or s.get("can_extend_character_limit") is not False):  # нет явного запрета — считаем, что списания возможны
        raise VoiceError("возможны платные списания, превышение квоты не запрещено: генерация остановлена")
    if s.get("max_credit_limit_extension") or s.get("can_extend_character_limit") or s.get("has_open_invoices") or float((s.get("current_overage") or {}).get("amount") or 0):
        raise VoiceError("на аккаунте возможны платные списания сверх квоты: генерация остановлена")
    return {"tier": s.get("tier"), "used": used, "limit": limit, "left": max(0, limit - used)}


def cost(items: list[dict]) -> int:
    return sum(len(i["say"]) for i in items)


def to_wav(pcm: bytes) -> tuple[bytes, float]:
    """Тишина по краям обрезается (точное время начала), громкость фраз выравнивается, пики не превышают −1 дБ."""
    x = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float64) / 32768
    rate = voice.FORMAT["rate"]
    n = max(1, int(rate * 0.01))
    env = np.sqrt(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1))
    on = np.flatnonzero(env > max(0.004, env.max() * 0.02)) if len(env) else []
    if not len(on):
        raise VoiceError("сервис вернул тишину")
    x = x[max(0, on[0] * n - int(0.02 * rate)):(on[-1] + 1) * n + int(0.06 * rate)]
    loud = np.sqrt(np.mean(np.sort(np.abs(x))[len(x) // 2:] ** 2))
    x = x * min(0.14 / loud, 0.89 / np.abs(x).max())
    f = int(0.005 * rate)
    x[:f] *= np.linspace(0, 1, f)
    x[-f:] *= np.linspace(1, 0, f)
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return b.getvalue(), round(len(x) / rate, 3)


def save(name: str, data: dict) -> None:
    voice.root().mkdir(parents=True, exist_ok=True)
    t = voice.root() / (name + ".tmp")
    t.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")
    t.replace(voice.root() / name)


def generate(progress=print) -> dict:
    pl = voice.plan()
    cfg, todo = pl["config"], [*pl["missing"], *pl["local"]]
    if not cfg:
        raise VoiceError("голос не выбран: voice_generate.py setup VOICE_ID")
    todo = sorted(todo, key=lambda i: {"cue": 0, "system": 1, "instruction": 2}[i["kind"]])  # при нехватке квоты важнее команды
    save("queue.json", {"missing": [i["say"] for i in todo]})
    if not todo:
        return {"made": 0, "left": 0}
    left = quota()["left"] - RESERVE
    progress(f"нужно символов: {cost(todo)}, доступно: {max(0, left)}")
    made, err = 0, None
    for i in list(todo):
        if len(i["say"]) > left:
            err = "не хватает квоты"
            continue
        s = {**cfg["settings"], **(cfg.get("cue_settings", {}) if i["kind"] == "cue" else {})}
        try:
            pcm = call(f"/v1/text-to-speech/{cfg['voice_id']}?output_format=pcm_{voice.FORMAT['rate']}",
                       {"text": i["say"], "model_id": cfg["model"], "voice_settings": s})
        except VoiceError as e:
            err = str(e)
            break
        wav, dur = to_wav(pcm)
        left -= len(i["say"])
        (voice.root() / f"{i['key']}.wav").write_bytes(wav)
        m = voice.manifest()
        m.setdefault("items", {})[i["key"]] = {"say": i["say"], "kind": i["kind"], "dur": dur, "made": time.strftime("%Y-%m-%d")}
        save("manifest.json", m)
        made += 1
        todo.remove(i)
        progress(f"{made}: {dur:.2f} с  {i['say'][:70]}" + ("  ДЛИННО для команды" if i["kind"] == "cue" and not voice.fits_cue(dur) else ""))
        time.sleep(0.2)
    save("queue.json", {"missing": [i["say"] for i in todo], "error": err})
    return {"made": made, "left": len(todo), "error": err}


PS = """$ErrorActionPreference='Stop'; Add-Type -AssemblyName System.Speech
$s=New-Object System.Speech.Synthesis.SpeechSynthesizer
$v=$s.GetInstalledVoices()|?{$_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'ru-RU'}|select -First 1
if(-not $v){throw 'no ru voice'}; $s.SelectVoice($v.VoiceInfo.Name)
$f=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(24000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToWaveFile($env:EEG_TTS_OUT,$f); $s.Speak([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($env:EEG_TTS_TEXT))); $s.Dispose()"""


def local_wav(say: str) -> bytes:
    """Фраза голосом Windows на этом компьютере. Возвращает отсчёты 24 кГц, 16 бит, моно."""
    import base64
    with tempfile.TemporaryDirectory(prefix="eeg-tts-") as td:
        out = Path(td) / "a.wav"
        env = {**os.environ, "EEG_TTS_OUT": str(out), "EEG_TTS_TEXT": base64.b64encode(say.replace("\u0301", "").encode()).decode()}
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", PS], env=env, capture_output=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode or not out.exists():
            raise VoiceError("нет местного русского голоса Windows")
        with wave.open(str(out), "rb") as w:
            return w.readframes(w.getnframes())


def generate_local(progress=print) -> dict:
    """Недостающие фразы — местным голосом. Когда бесплатная квота снова доступна, generate заменит их основным."""
    todo, made = voice.plan()["missing"], 0
    for i in todo:
        wav, dur = to_wav(local_wav(i["say"]))
        k = voice.key(i["say"], voice.LOCAL, i["kind"])
        voice.root().mkdir(parents=True, exist_ok=True)
        (voice.root() / f"{k}.wav").write_bytes(wav)
        m = voice.manifest()
        m.setdefault("items", {})[k] = {"say": i["say"], "kind": i["kind"], "dur": dur, "made": time.strftime("%Y-%m-%d"), "by": "windows"}
        save("manifest.json", m)
        made += 1
        progress(f"{made}: {dur:.2f} с  {i['say'][:70]}  (голос Windows)")
    return {"made": made, "left": 0, "error": None}


def main(a: list[str]) -> int:
    try:
        if a[:1] == ["check"]:
            pl = voice.plan()
            print(json.dumps({**quota(), "ready": len(pl["ready"]), "missing": len(pl["missing"]), "chars_needed": cost(pl["missing"])}, ensure_ascii=False))
        elif a[:1] == ["voices"]:
            for v in json.loads(call("/v1/voices"))["voices"]:
                lang = [f"{x.get('language')}/{x.get('model_id')}" for x in (v.get("verified_languages") or []) if x.get("language") == "ru"]
                print(v["voice_id"], "|", v["name"], "|", v.get("category"), "|", " ".join(str(x) for x in (v.get("labels") or {}).values()), "|", (v.get("description") or "")[:140], "|", lang)
        elif a[:1] == ["setup"] and len(a) == 3:
            save("manifest.json", {**voice.manifest(), "config": {"provider": "elevenlabs", "voice_id": a[1], "voice": a[2], "model": MODEL, "settings": SETTINGS, "cue_settings": CUE_SETTINGS}})
            print("голос студии:", a[2])
        elif a[:1] == ["generate"]:
            say = lambda t: print(t, flush=True)
            try:
                r = generate(say)
            except VoiceError as e:
                say(f"{e}. Недостающее озвучивает местный голос Windows.")
                r = {"left": 1}
            if r["left"]:
                r = generate_local(say)
            print(json.dumps(r, ensure_ascii=False))
            return 0 if not r["left"] else 3
        else:
            print(__doc__)
            return 2
    except VoiceError as e:
        print("ОШИБКА:", e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
