"""Единая спецификация стимулов P5/P6: `вид:ключ=значение;...`. Один разбор для сервера (проверки, признаки, предпрослушивание)
и браузера (glyphs.js, audio.js). Безопасность: мерцание запрещено (flash_safe), громкость ограничена (peak <= LIMIT), плавные
вход/выход звука. Любой новый вид стимула сначала описывается здесь и проходит validate()."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

VISUAL_KINDS = {"btn", "slider", "arrow", "word", "patch", "grating", "shape", "motion", "face", "scene", "obj", "animal", "asset", "hand", "breath", "flank", "cword", "sign"}
AUDIO_KINDS = {"tone", "rhythm", "melody", "speech"}
KIND_KEYS = {
    "btn": {"id"}, "slider": {"dir"}, "arrow": {"dir"}, "word": {"t"}, "patch": {"lum", "hue", "size"}, "grating": {"con", "sf", "ori"},
    "shape": {"k", "size", "x", "y"}, "motion": {"dir", "speed"}, "face": {"seed"}, "scene": {"k"}, "obj": {"k"}, "animal": {"k"}, "asset": {"id"},
    "hand": {"move", "s"}, "breath": {"in", "out"}, "flank": {"t"}, "cword": {"t", "c"}, "sign": {"t", "k"},
    "tone": {"f", "lvl", "ms", "ramp"}, "rhythm": {"p", "bpm"}, "melody": {"n", "timbre"}, "speech": {"t"},
}
LIMIT = 0.25  # пик амплитуды: -12 dBFS
FADE_S = 0.05
MAX_TONE_S = 6.0
MAX_MOTION_SPEED = 0.2  # доля поля в секунду
FLASH_HZ = 3.0  # допустимая частота общих вспышек (рекомендация безопасности: не более 3 в секунду)
_TXT = re.compile(r"^[0-9A-Za-zА-Яа-яЁё×+\-–. ]{1,24}$")
_SIGN = re.compile(r"^[0-9A-Za-zА-Яа-яЁё×+\-–−=? ]{1,16}$")
INKS = ("red", "green", "blue")  # цвета слов в опыте «Струп»: яркость выровнена в app.css
_NUM = re.compile(r"^-?\d+(\.\d+)?$")


class StimulusError(ValueError):
    pass


@dataclass(frozen=True)
class Stim:
    kind: str
    params: dict

    @property
    def audio(self) -> bool:
        return self.kind in AUDIO_KINDS


def parse(spec: str) -> Stim:
    if not isinstance(spec, str) or ":" not in spec:
        raise StimulusError("спецификация должна быть вида вид:ключ=значение")
    kind, _, rest = spec.partition(":")
    if kind not in VISUAL_KINDS | AUDIO_KINDS:
        raise StimulusError(f"неизвестный вид стимула: {kind}")
    params: dict = {}
    for part in filter(None, rest.split(";")):
        k, _, v = part.partition("=")
        if k not in KIND_KEYS[kind]:
            raise StimulusError(f"параметр {k!r} не разрешён для {kind}")
        params[k] = v
    return Stim(kind, params)


def _num(p: dict, k: str, lo: float, hi: float, d: float) -> float:
    v = p.get(k)
    if v is None:
        return d
    if not _NUM.match(v) or not lo <= float(v) <= hi:
        raise StimulusError(f"{k}: число от {lo} до {hi}")
    return float(v)


def validate(spec: str) -> Stim:
    s = parse(spec)
    p, k = s.params, s.kind
    if k in ("word", "speech") and not _TXT.match(p.get("t", "")):
        raise StimulusError("t: короткий безопасный текст")
    if k == "asset" and not re.match(r"^[a-z0-9]{8,32}$", p.get("id", "")):
        raise StimulusError("asset.id")
    if k == "flank" and not re.match(r"^[LR]{5}$", p.get("t", "")):
        raise StimulusError("flank.t: пять знаков L и R")
    if k == "cword" and (not _TXT.match(p.get("t", "")) or p.get("c") not in INKS):
        raise StimulusError("cword: слово и цвет")
    if k == "sign" and (not _SIGN.match(p.get("t", "")) or p.get("k", "square") not in ("square", "diamond")):
        raise StimulusError("sign: до 16 знаков")
    if k == "patch":
        _num(p, "lum", 0, 1, 0.5); _num(p, "hue", 0, 360, 0); _num(p, "size", 0.05, 0.9, 0.3)
    if k == "grating":
        _num(p, "con", 0, 1, 0.8); _num(p, "sf", 0.5, 12, 2); _num(p, "ori", 0, 180, 0)
    if k == "shape":
        _num(p, "size", 0.05, 0.9, 0.3); _num(p, "x", -0.6, 0.6, 0); _num(p, "y", -0.6, 0.6, 0)
        if p.get("k", "circle") not in ("circle", "square", "triangle", "cross", "line"):
            raise StimulusError("shape.k")
    if k == "motion":
        if p.get("dir") not in ("left", "right", "up", "down"):
            raise StimulusError("motion.dir")
        if _num(p, "speed", 0.01, 5, 0.1) > MAX_MOTION_SPEED:
            raise StimulusError("скорость движения превышает безопасный предел")
    if k == "hand":  # рисованная кисть: одно сжатие за 2–10 с, площадь линий почти постоянна
        if p.get("move") not in ("still", "grasp"):
            raise StimulusError("hand.move")
        _num(p, "s", 2, 10, 4)
    if k == "breath":  # круг для дыхания: от 4 до 12 дыханий в минуту
        if not 5 <= _num(p, "in", 2, 6, 4) + _num(p, "out", 3, 9, 6) <= 15:
            raise StimulusError("breath: темп вне спокойных пределов")
    if k == "tone":
        _num(p, "f", 80, 4000, 440); _num(p, "lvl", 0.01, LIMIT, 0.2); _num(p, "ms", 50, 1000 * MAX_TONE_S, 2000); _num(p, "ramp", 5, 50, 50)
    if k == "rhythm":
        if not re.match(r"^[x.]{2,16}$", p.get("p", "")):
            raise StimulusError("rhythm.p: знаки x и .")
        _num(p, "bpm", 40, 200, 100)
    if k == "melody":
        notes = [x for x in p.get("n", "").split(",") if x]
        if not 1 <= len(notes) <= 12 or not all(x.isdigit() and 36 <= int(x) <= 96 for x in notes):
            raise StimulusError("melody.n: до 12 нот MIDI 36–96")
        if p.get("timbre", "sine") not in ("sine", "square", "saw"):
            raise StimulusError("melody.timbre")
    return s


def flash_safe(luminance: np.ndarray, fps: float) -> dict:
    """Проверка последовательности средней яркости кадров на мерцание: число пересечений среднего уровня с заметной амплитудой в секунду.
    luminance: (n,) в [0,1]. Безопасно, если частота переходов <= FLASH_HZ или размах < 0.1."""
    x = np.asarray(luminance, float)
    if len(x) < 3:
        return {"safe": True, "flashes_per_s": 0.0}
    swing = float(x.max() - x.min())
    if swing < 0.1:
        return {"safe": True, "flashes_per_s": 0.0, "swing": swing}
    cross = np.sum(np.diff(np.sign(x - x.mean())) != 0) / 2.0
    hz = float(cross / (len(x) / fps))
    return {"safe": hz <= FLASH_HZ, "flashes_per_s": hz, "swing": swing}


def visual_luminance_track(spec: str, seconds: float = 3.0, fps: float = 30.0) -> np.ndarray:
    """Средняя яркость кадров стимула во времени. Статичные — константа; движение — скользящая метка постоянной площади (почти константа)."""
    s = validate(spec)
    n = int(seconds * fps)
    base = 0.5
    if s.kind == "motion":
        # метка постоянной площади скользит; яркость кадра меняется только на краях поля и не периодически быстрее скорости
        t = np.arange(n) / fps
        return base + 0.01 * np.sin(2 * np.pi * float(s.params.get("speed", 0.1)) * t)
    return np.full(n, base)


# ---------------------------------------------------------------- звук
def _note_hz(m: int) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _osc(kind: str, f: float, t: np.ndarray) -> np.ndarray:
    ph = 2 * np.pi * f * t
    if kind == "square":
        return np.sign(np.sin(ph)) * 0.6
    if kind == "saw":
        return (2 * ((f * t) % 1.0) - 1) * 0.6
    return np.sin(ph)


def render_audio(spec: str, sr: int = 22050) -> np.ndarray:
    """Моно-сигнал [-LIMIT, LIMIT]: тон, ритм (клики), мелодия (тембры). Речь синтезируется браузером (SAPI/Web Speech), сервер её не рендерит."""
    s = validate(spec)
    p = s.params
    if s.kind == "speech":
        raise StimulusError("речь воспроизводится синтезатором браузера и не рендерится сервером")
    if s.kind == "tone":
        dur = float(p.get("ms", 2000)) / 1000
        t = np.arange(int(dur * sr)) / sr
        y = _osc("sine", float(p.get("f", 440)), t) * min(float(p.get("lvl", 0.2)), LIMIT)
    elif s.kind == "rhythm":
        beat = 60.0 / float(p.get("bpm", 100)) / 2
        pat = p["p"]
        y = np.zeros(int(len(pat) * beat * sr))
        for i, c in enumerate(pat):
            if c == "x":
                a = int(i * beat * sr)
                n = int(0.08 * sr)
                tt = np.arange(n) / sr
                y[a:a + n] += np.sin(2 * np.pi * 330 * tt) * np.exp(-tt * 40) * 0.2
    else:
        notes = [int(x) for x in p["n"].split(",")]
        dur = 0.45
        parts = []
        for m in notes:
            t = np.arange(int(dur * sr)) / sr
            parts.append(_osc(p.get("timbre", "sine"), _note_hz(m), t) * 0.2)
        y = np.concatenate(parts)
    nf = min(len(y) // 2, int(FADE_S * sr))
    if nf > 0:
        ramp = np.linspace(0, 1, nf)
        y[:nf] *= ramp
        y[-nf:] *= ramp[::-1]
    pk = float(np.max(np.abs(y))) if len(y) else 0.0
    if pk > LIMIT:
        y = y * (LIMIT / pk)
    return y.astype(np.float32)


def audio_safe(y: np.ndarray, sr: int = 22050) -> dict:
    pk = float(np.max(np.abs(y))) if len(y) else 0.0
    nf = int(FADE_S * sr * 0.9)
    return {"peak": pk, "peak_dbfs": 20 * math.log10(max(pk, 1e-9)), "safe": pk <= LIMIT + 1e-6, "faded_in": bool(abs(y[:3]).max() < 0.02) if len(y) else True,
            "faded_out": bool(abs(y[-3:]).max() < 0.02) if len(y) else True, "seconds": len(y) / sr if len(y) else 0.0, "ok_fade_len": nf > 0}


def envelope(y: np.ndarray, sr: int, out_hz: float) -> np.ndarray:
    """Огибающая звука (RMS в окнах) с частотой out_hz: признак для TRF."""
    h = max(1, int(sr / out_hz))
    n = len(y) // h
    return np.sqrt((y[: n * h].reshape(n, h) ** 2).mean(1)) if n else np.zeros(0)
