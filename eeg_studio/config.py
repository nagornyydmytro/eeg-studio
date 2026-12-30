"""Глобальные константы и пути EEG Studio."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("EEG_STUDIO_DATA", ROOT / "data"))
# Локальные веса внешних моделей (CLIP, DINOv2, Whisper): общие для всех профилей и не зависят от каталога данных пользователя
WEIGHTS_DIR = Path(os.environ.get("EEG_STUDIO_WEIGHTS", ROOT / "data"))
PROFILES_DIR = DATA_DIR / "profiles"
PROFILES_INDEX = DATA_DIR / "profiles.json"
# Пути активного профиля (обновляются profiles.apply_paths / ensure_default).
ACTIVE_PROFILE_ID = "default"
PROFILE_DIR = PROFILES_DIR / ACTIVE_PROFILE_ID
SESSIONS_DIR = PROFILE_DIR / "sessions"
MODELS_DIR = PROFILE_DIR / "models"
SETTINGS_FILE = PROFILE_DIR / "settings.json"
WEB_DIR = ROOT / "web"

HOST = "127.0.0.1"  # только localhost, наружу не открывается
PORT = int(os.environ.get("EEG_STUDIO_PORT", "8765"))

N_CHANNELS = 6
DEFAULT_FS = 500.0  # частота NPG Lite по документации Upside Down Labs
DEFAULT_POSITIONS = ["C3", "Cz", "C4", "Pz", "O1", "O2"]

# Позиции 10-20: имя -> (x, y) на схеме головы, нос сверху, диапазон -1..1.
POSITIONS_10_20: dict[str, tuple[float, float]] = {
    "Fp1": (-0.30, 0.86), "Fpz": (0.0, 0.90), "Fp2": (0.30, 0.86),
    "F7": (-0.72, 0.55), "F3": (-0.38, 0.52), "Fz": (0.0, 0.50), "F4": (0.38, 0.52), "F8": (0.72, 0.55),
    "FC3": (-0.43, 0.26), "FCz": (0.0, 0.25), "FC4": (0.43, 0.26), "CPz": (0.0, -0.25),  # 10-10: моторный монтаж мастер-плана
    "T7": (-0.88, 0.0), "C3": (-0.46, 0.0), "Cz": (0.0, 0.0), "C4": (0.46, 0.0), "T8": (0.88, 0.0),
    "P7": (-0.72, -0.55), "P3": (-0.38, -0.52), "Pz": (0.0, -0.50), "P4": (0.38, -0.52), "P8": (0.72, -0.55),
    "O1": (-0.30, -0.86), "Oz": (0.0, -0.90), "O2": (0.30, -0.86),
    "A1": (-0.98, -0.12), "A2": (0.98, -0.12),
}

BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

# Класс «нет команды» общий для всех протоколов.
NO_COMMAND = "none"

# Аварийная клавиша отключения реального управления (глобальная).
KILL_HOTKEY_LABEL = "Ctrl+Alt+Shift+X"


def ensure_dirs() -> None:
    """Каталог data/ и активный профиль (с миграцией legacy при необходимости)."""
    from . import profiles
    profiles.ensure_default()
    for d in (DATA_DIR, SESSIONS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
