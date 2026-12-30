"""Синтетический пример: запускается, повторяется и называет себя синтетикой."""
import importlib.util
import re
from pathlib import Path

import pytest

from eeg_studio import config, storage

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("make_demo", ROOT / "examples" / "make_demo.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

LEVELS = {"alpha": "clear", "muscle": "clear", "heart": "described", "lamp-train": "described", "lamp-none": "absent", "lamp-test": "clear"}


def test_reports_find_what_was_put_in_and_nothing_else():
    first = demo.build()
    sums = {n: demo.digest(n) for n in first}
    assert {n: r["verdict"]["level"] for n, r in first.items()} == LEVELS
    m = {n: r["metrics"] for n, r in first.items()}
    assert m["alpha"]["alpha_ratio"] == pytest.approx(8.3, abs=0.1)
    assert m["heart"]["hr_bpm"] == pytest.approx(66, abs=1)
    assert m["lamp-none"]["mi_correct"] == pytest.approx(52.63) and m["lamp-test"]["mi_correct"] == pytest.approx(92.31)
    assert not first["lamp-none"]["mi"]["passed"] and first["lamp-test"]["mi"]["passed"]
    for n, r in first.items():
        meta = storage.open_session(r["session"]).meta
        assert r["simulated"] and meta["simulated"] and meta["source_kind"] == "simulator" and "СИНТЕТИКА" in meta["disclaimer"], n
        assert "синтетический" in r["notes"][0]
    again = demo.build()  # второй запуск поверх первого
    assert {n: demo.digest(n) for n in again} == sums
    assert {n: r["metrics"] for n, r in again.items()} == m


def test_readme_code_runs_as_written(tmp_path, monkeypatch, capsys):
    code = re.search(r"```python\n(.*?)```", (ROOT / "examples" / "README.md").read_text("utf-8"), re.S)[1]
    for k in ("DATA_DIR", "PROFILES_DIR", "PROFILES_INDEX"):
        monkeypatch.setattr(config, k, getattr(config, k))
    monkeypatch.chdir(ROOT)
    exec(code.replace('"examples/data"', repr(str(tmp_path / "demo"))), {})
    out = capsys.readouterr().out
    assert "(106750, 1) СИНТЕТИКА, не запись человека" in out and "Альфа-ритм усиливается" in out and "8.29" in out


def test_demo_never_writes_into_studio_or_foreign_folder(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "file.txt").write_text("чужое")
    for p in (ROOT / "data", tmp_path / "x"):
        with pytest.raises(SystemExit):
            demo.use(p)
