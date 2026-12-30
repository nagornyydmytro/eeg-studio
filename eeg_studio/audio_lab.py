"""P3: необязательная запись речи (только режим «Чтение вслух») и локальная транскрипция.

Микрофон выключен по умолчанию. Звук принимается ТОЛЬКО пока идёт исследование с включённым микрофоном; вне его сервер отклоняет.
Оригинал аудио, транскрипт, интервалы и уверенность хранятся локально рядом с записью. Временные метки транскрипции приблизительные
(не физически точные) — привязка слов к EEG учитывает неопределённость синхронизации.
Модель Whisper локальная и не скачивается автоматически (local_files_only=True); если её нет — остальные исследования работают.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

MAX_CHUNK = 4_000_000
MAX_TOTAL = 200_000_000
TIMING_NOTE = "приблизительные метки времени распознавания; не физическая точность"


def _whisper_dir() -> Path:
    from . import config
    return config.WEIGHTS_DIR / "whisper" / "tiny"


def availability() -> dict:
    try:
        from .ml import nets_lab
        if nets_lab.ML_PY.exists() and (_whisper_dir() / "config.json").exists():
            return {"engine": "transformers_whisper", "available": True, "note": "локальный Whisper-tiny в окружении .venv-ml; сеть не используется"}
    except Exception:
        pass
    try:
        import faster_whisper  # noqa: F401
        return {"engine": "faster_whisper", "available": True, "note": "модель берётся только из локального кэша, загрузка не выполняется"}
    except Exception:
        pass
    try:
        import whisper  # noqa: F401
        return {"engine": "whisper", "available": True, "note": "модель берётся только из локального кэша"}
    except Exception:
        return {"engine": None, "available": False, "note": "локальная модель Whisper не установлена: запись звука возможна, транскрипции не будет"}


def _fake_transcriber(path: Path) -> dict:  # подменяется в тестах
    raise RuntimeError("транскрибатор недоступен")


TRANSCRIBER = None  # callable(path) -> {"language","segments":[{start,end,text,words:[{word,start,end,prob}]}]} ; None = автоопределение


def transcribe(path: Path) -> dict:
    if TRANSCRIBER is not None:
        return TRANSCRIBER(path)
    av = availability()
    if not av["available"]:
        raise RuntimeError(av["note"])
    if av["engine"] == "transformers_whisper":
        import subprocess
        import tempfile
        from . import config
        from .ml import nets_lab
        out = Path(tempfile.mkdtemp(prefix="asr-")) / "t.json"
        job = out.with_name("job.json")
        job.write_text(json.dumps({"mode": "whisper", "dir": str(_whisper_dir()), "audio": str(path), "out": str(out), "language": "ru"}), "utf-8")
        r = subprocess.run([str(nets_lab.ML_PY), "-m", "eeg_studio.ml.models_worker", str(job)], cwd=str(config.ROOT), capture_output=True, text=True, timeout=900)
        if r.returncode != 0 or not out.exists():
            raise RuntimeError("транскрипция не выполнена: " + r.stderr[-200:])
        return json.loads(out.read_text("utf-8"))
    if av["engine"] == "faster_whisper":
        from faster_whisper import WhisperModel
        model = WhisperModel("tiny", device="cpu", compute_type="int8", local_files_only=True)  # без загрузки; нет в кэше — исключение
        segs, info = model.transcribe(str(path), word_timestamps=True)
        out = []
        for s in segs:
            out.append({"start": s.start, "end": s.end, "text": s.text.strip(), "avg_logprob": s.avg_logprob,
                        "words": [{"word": w.word.strip(), "start": w.start, "end": w.end, "prob": w.probability} for w in (s.words or [])]})
        return {"language": info.language, "segments": out}
    raise RuntimeError("транскрипция openai-whisper не подключена без явной загрузки модели")


class AudioSession:
    def __init__(self, rec_dir, run_id: str):
        self.dir = Path(rec_dir) / "audio" if rec_dir else None
        self.run_id = run_id
        self.total = 0
        self.chunks: list[dict] = []
        self.closed = False
        self.transcript: dict | None = None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, data: bytes, t_start_sample: int | None, mime: str) -> dict:
        if self.closed or not self.dir:
            raise PermissionError("аудиосессия закрыта")
        if not isinstance(data, (bytes, bytearray)) or not 0 < len(data) <= MAX_CHUNK:
            raise ValueError("недопустимый размер аудиофрагмента")
        if self.total + len(data) > MAX_TOTAL:
            raise ValueError("превышен лимит аудио исследования")
        if not re.match(r"^audio/[a-z0-9.+-]{1,24}(;.*)?$", mime or ""):
            raise ValueError("только audio/*")
        i = len(self.chunks)
        name = f"a{i:05d}." + ("webm" if "webm" in mime else "ogg" if "ogg" in mime else "wav" if "wav" in mime else "bin")
        (self.dir / name).write_bytes(bytes(data))
        self.total += len(data)
        c = {"file": name, "bytes": len(data), "start_sample": t_start_sample, "mime": mime}
        self.chunks.append(c)
        return c

    def close(self) -> None:
        self.closed = True

    def finalize(self, words_in_eeg: list | None = None) -> dict:
        """Сохраняет индекс аудио и (если модель есть) транскрипт. Сбой распознавания не ломает запись."""
        self.closed = True
        out = {"chunks": self.chunks, "timing_precision": "approximate", "note": TIMING_NOTE, "transcript": None, "transcription": "none"}
        if self.chunks and self.dir:
            full = self.dir / "all.bin"
            with open(full, "wb") as f:
                for c in self.chunks:
                    f.write((self.dir / c["file"]).read_bytes())
            try:
                tr = transcribe(full)
                out["transcript"] = tr
                out["transcription"] = "ok"
            except Exception as e:
                out["transcription"] = f"недоступна: {type(e).__name__}: {e}"
        if self.dir:
            (self.dir / "audio_index.json").write_text(json.dumps(out, ensure_ascii=False), "utf-8")
        self.transcript = out
        return out


def map_words_to_eeg(transcript: dict, audio_start_sample: int, fs: float, sync_uncertainty_samples: float) -> list[dict]:
    """Слова транскрипта -> интервалы отсчётов EEG; неопределённость = погрешность синхронизации + допуск на неточность меток времени (0.25 с)."""
    res = []
    tol = 0.25 * fs
    for s in (transcript or {}).get("segments", []):
        for w in s.get("words") or []:
            a = audio_start_sample + int(w["start"] * fs)
            b = audio_start_sample + int(w["end"] * fs)
            res.append({"word": w["word"], "start_sample": a, "end_sample": b, "uncertainty_samples": float(sync_uncertainty_samples + tol),
                        "confidence": w.get("prob"), "timing": "approximate"})
    return res
