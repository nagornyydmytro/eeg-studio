"""Имя файла готовой фразы. Отдельно от voice.py, чтобы программа озвучки считала его в своём окружении, без пакетов студии."""
from __future__ import annotations

import hashlib
import json


def key(say: str, cfg: dict, kind: str, fmt: dict) -> str:
    """Команды и инструкции озвучиваются с разной скоростью, поэтому параметры берутся по виду фразы."""
    s = {**cfg.get("settings", {}), **(cfg.get("cue_settings", {}) if kind == "cue" else {})}
    d = {"text": say, "voice": cfg.get("voice_id"), "model": cfg.get("model"), "settings": s, "format": fmt}
    return hashlib.sha256(json.dumps(d, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:20]
