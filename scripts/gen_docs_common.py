"""Общее для gen_api_docs.py и gen_experiments_docs.py: отдельная пустая папка данных, запись файла или сверка."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Callable


def finish(out: Path, render: Callable[[], str], argv: list[str]) -> int:
    from eeg_studio import config, profiles
    sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="eeg-docs-") as t:  # данные студии не читаются и не создаются
        d = Path(t)
        config.DATA_DIR, config.PROFILES_DIR, config.PROFILES_INDEX = d, d / "profiles", d / "profiles.json"
        profiles.ensure_default()
        text = render()
    if "--check" in argv:
        same = out.exists() and out.read_text("utf-8") == text
        print("актуален" if same else "устарел: запустите без --check", out.name)
        return 0 if same else 1
    out.write_text(text, "utf-8", newline="\n")
    print("записан", out)
    return 0
