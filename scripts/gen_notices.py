"""Таблица библиотек в THIRD_PARTY_NOTICES.md: версии из requirements-lock.txt, лицензии из метаданных установленных пакетов.

    python scripts/gen_notices.py    после изменения requirements-lock.txt"""
from __future__ import annotations

import importlib.metadata as md
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "THIRD_PARTY_NOTICES.md"
BEGIN, END = "<!-- packages: scripts/gen_notices.py -->", "<!-- /packages -->"


def locked() -> list[tuple[str, str]]:
    return [tuple(ln.strip().split("==", 1)) for ln in (ROOT / "requirements-lock.txt").read_text("utf-8").splitlines() if "==" in ln and not ln.startswith("#")]


def licence(name: str) -> str:
    """Выражение SPDX, иначе короткое поле License, иначе классификаторы. Ничего не найдено — так и пишем."""
    m = md.metadata(name)
    if (x := m.get("License-Expression")):
        return x
    cls = [c.split(" :: ")[-1] for c in m.get_all("Classifier") or [] if c.startswith("License ::") and c != "License :: OSI Approved"]
    text = (m.get("License") or "").strip()
    return text if text and "\n" not in text and len(text) < 60 else ", ".join(cls) or "not stated in metadata"


def files(name: str) -> int:
    """Сколько файлов лицензий пакет несёт с собой."""
    return sum(bool(re.search(r"(?i)(licen[cs]e|copying|notice)", p.name)) and ".dist-info" in str(p) for p in md.files(name) or [])


def table() -> str:
    from build_release import runtime_requirements
    run = {r.split("==")[0].lower() for r in runtime_requirements()}
    rows = ["| Package | Version | Licence (from package metadata) | Licence files | In the installer |", "|---|---|---|---|---|"]
    for n, v in locked():
        lic = licence(n).replace("|", "/")
        rows.append(f"| [{n}](https://pypi.org/project/{n}/) | {v} | {lic} | {files(n) or 'none'} | {'yes' if n.lower() in run else 'no, tests only'} |")
    return "\n".join(rows)


def render() -> str:
    head, rest = OUT.read_text("utf-8").split(BEGIN)
    return f"{head}{BEGIN}\n{table()}\n{END}{rest.split(END)[1]}"


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts"))
    OUT.write_text(render(), "utf-8", newline="\n")
    print(OUT.name, "обновлён")
