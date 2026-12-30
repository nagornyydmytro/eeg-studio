"""Запись с платы важнее собственных тестов проекта."""
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from eeg_studio import labguard

ROOT = Path(__file__).resolve().parents[1]


def test_beacon_only_for_real_board(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(labguard, "_priority", seen.append)
    p = tmp_path / "x" / "recording.lock"
    hub = SimpleNamespace(recorder=object(), on_board=False)
    b = labguard.Beacon(hub, p)
    b.tick()
    assert not labguard.busy(p) and seen == []  # симулятор и открытые записи ничего не блокируют
    hub.on_board = True
    b.tick()
    assert labguard.busy(p) and seen == [True]
    hub.recorder = None
    b.tick()
    assert not p.exists() and seen == [True, False]


def test_stale_mark_is_ignored(tmp_path):
    p = tmp_path / "recording.lock"
    p.write_text("{}")
    os.utime(p, (time.time() - 60,) * 2)
    assert not labguard.busy(p)


def _run(p, code):
    return subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "EEG_STUDIO_LAB_LOCK": str(p), "PYTHONUTF8": "1"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def test_heavy_check_refuses_and_stops(tmp_path):
    p = tmp_path / "recording.lock"
    a = _run(p, "import time;from eeg_studio import labguard as g;g.protect(0.1);print('ok',flush=True);time.sleep(300);print('late')")
    assert a.stdout.readline().strip() == b"ok"
    p.write_text("{}")
    out, _ = a.communicate(timeout=100)
    assert a.returncode != 0 and b"late" not in out  # идущая проверка прервана
    p.write_text("{}")
    b = _run(p, "from eeg_studio import labguard as g;g.protect();print('ran')")
    end = time.time() + 100
    while b.poll() is None and time.time() < end:  # студия обновляет метку раз в секунду
        p.write_text("{}")
        time.sleep(0.5)
    out, err = b.communicate(timeout=100)
    assert b.returncode != 0 and b"ran" not in out and "запись с платы" in err.decode("utf-8")


def test_every_heavy_script_is_guarded():
    """Новый скрипт обязан вызвать protect(); без защиты — только перечисленные лёгкие и те, что сами работают с платой."""
    light = {"acceptance_63.py", "beast.py", "fetch_models.py", "gen_api_docs.py", "gen_docs_common.py", "gen_experiments_docs.py", "make_icon.py", "version_tool.py", "voice_generate.py", "voice_listen.py",
             "gen_notices.py", "gen_research_docs.py", "i18n_extract.py",  # читают тексты и пишут один документ или список: секунды одного ядра
             "verify_refs.py",  # только ждёт ответов сети
             "make_logo.py",  # несколько SVG; PNG рисует Chrome за секунды
             "packaged.py"}  # запуск и остановка установленной студии: во время записи сам отказывается
    bare = {f.name for f in (ROOT / "scripts").glob("*.py") if "protect()" not in f.read_text("utf-8")}
    assert bare <= light, f"нет labguard.protect(): {sorted(bare - light)}"
