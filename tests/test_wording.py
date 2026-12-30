"""Интерфейс, отчёты и документы для людей не называют задания по воображению распознаванием мыслей."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = re.compile(r"силой мысли|управл\w+ мыслью|мысленн\w+ управлени|мысленная команда распознана|распознавать мысленн|"
                    r"mind[- ]controlled|thought control|mind control|control by thought|mental command was recogni|recogni[sz]es? (your )?(thoughts|mental)", re.I)


def test_no_thought_recognition_claims():
    dirs = [ROOT / "eeg_studio", ROOT / "web", ROOT / "docs"]
    files = [p for d in dirs for p in d.rglob("*") if p.suffix in (".py", ".js", ".html", ".md", ".json")]
    files += [ROOT / "README.md", ROOT / "README.ru.md"]
    bad = []
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith("docs/dev/") or re.match(r"docs/.*(AUDIT|MASTER[_]PLAN|SPRINT)", rel):  # внутренние записи о прошлом, в комплект не входят
            continue
        bad += [f"{rel}: {m[0]}" for m in CLAIMS.finditer(p.read_text("utf-8"))]
    assert not bad, bad[:20]
