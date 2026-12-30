"""Мастер прошивки на подставной программе записи: настоящая плата и настоящие порты не используются."""
from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from eeg_studio import config, firmware as FW

YES = {k: True for k in FW.CONFIRM}
FAKE = Path(__file__).with_name("fake_esptool.py")


def image(seed: int) -> bytes:
    """Память 4 МБ с целой программой: заголовок, один сегмент, контрольная сумма."""
    seg = bytes([seed]) * 1000
    app = b"\xe9\x01" + b"\0" * 22 + struct.pack("<II", 0x42000020, len(seg)) + seg
    app += b"\0" * (16 - len(app) % 16 if len(app) % 16 else 16)
    app += hashlib.sha256(app).digest()
    return b"\xff" * FW.APP + app + b"\xff" * (FW.FLASH - FW.APP - len(app))


OLD, NEW = image(1), image(2)
FP = lambda img: hashlib.sha256(img[FW.APP:FW.APP + 1040]).hexdigest()  # сумма, по которой узнаётся программа


@pytest.fixture
def rig(tmp_path, monkeypatch):
    b = tmp_path / "board"
    b.mkdir()
    (b / "flash.bin").write_bytes(OLD)
    (b / "port").touch()
    monkeypatch.setenv("FAKE_BOARD", str(b))
    monkeypatch.setitem(FW.OFFICIAL, "sha256", hashlib.sha256(NEW).hexdigest())
    monkeypatch.setitem(FW.KNOWN, FP(NEW), ("Официальная", True))
    monkeypatch.setitem(FW.KNOWN, FP(OLD), ("Другая программа", False))  # по ней плата опознаётся как NPG Lite
    hub = SimpleNamespace(on_board=False, recorder=None, activity=None, _bg=None, train_state={}, hw=SimpleNamespace(active=False))
    f = FW.Firmware(hub)
    f.tool, f.ports = [sys.executable, str(FAKE)], lambda: ["COM77"] if (b / "port").exists() else []
    f.dir.mkdir(parents=True)
    (f.dir / FW.OFFICIAL["file"]).write_bytes(NEW)

    def mode(**kw):
        (b / "mode.json").write_text(json.dumps(kw), "utf-8")
    mode()
    return SimpleNamespace(f=f, hub=hub, b=b, mode=mode, flash=lambda: (b / "flash.bin").read_bytes(), wrote=lambda: [x for x in calls(b) if x.startswith("write-flash")])


def calls(b):
    return (b / "calls.txt").read_text("utf-8").splitlines() if (b / "calls.txt").exists() else []


def wait(f, s=30):
    end = time.monotonic() + s
    while f.job:
        assert time.monotonic() < end, f.job
        time.sleep(0.02)
    return f.error


def test_fingerprint_helper_matches_identify():
    assert FW.identify(OLD)["title"] == "Другая программа" and not FW.identify(OLD)["ok"]
    broken = bytearray(OLD)
    broken[FW.APP + 100] ^= 1
    assert FW.identify(bytes(broken))["title"] == "Программа на плате повреждена"
    assert FW.identify(b"\xff" * FW.FLASH)["title"] == "Программы на плате нет" and not FW.identify(b"")["ok"] and not FW.identify(OLD[:FW.APP + 40])["ok"]


def test_check_saves_a_copy_and_changes_nothing(rig):
    rig.f.check()
    assert wait(rig.f) is None
    p = rig.f.public()
    assert p["board"]["name"] == "00:01" and p["board"]["fw"]["title"] == "Другая программа" and not p["interrupted"]
    path, meta = rig.f._backup(p["board"]["backup"])
    assert path.read_bytes() == OLD and meta["mac"] == ":".join("02 00 00 00 00 01".split())  # собственный адрес, а не общая вставка ff:fe
    assert rig.flash() == OLD and not rig.wrote()
    rig.f.check()
    assert wait(rig.f) is None and len(rig.f.backups()) == 1  # та же память второй раз не копируется
    assert "60:55:f9" not in json.dumps(p)  # полный адрес странице не нужен


def test_flash_then_restore_byte_for_byte(rig):
    rig.f.check(); wait(rig.f)
    old = rig.f.board["backup"]
    rig.f.write("official", YES)
    assert wait(rig.f) is None and rig.flash() == NEW and rig.f.done == {"title": FW.OFFICIAL["title"], "ok": True}
    rig.f.check()
    assert wait(rig.f) is None and rig.f.board["fw"] == {"title": "Официальная", "ok": True, "known": True} and len(rig.f.backups()) == 2
    rig.f.write(old, YES)
    assert wait(rig.f) is None and rig.flash() == OLD and rig.f.done == {"title": "Другая программа", "ok": False}


def test_nothing_is_written_without_consent_check_and_copy(rig):
    with pytest.raises(ValueError, match="проверьте плату"):
        rig.f.write("official", YES)
    rig.f.check(); wait(rig.f)
    for bad in ({}, {**YES, "no_electrodes": False}, {**YES, "replace": "yes"}):
        with pytest.raises(ValueError, match="подтвердите"):
            rig.f.write("official", bad)
    p, _ = rig.f._backup(rig.f.board["backup"])
    good = p.read_bytes()
    p.write_bytes(good[:-1] + b"\0")  # копия испорчена: вернуть было бы нечего
    rig.f.write("official", YES)
    assert wait(rig.f) == "backup"
    p.write_bytes(good)
    (rig.f.dir / FW.OFFICIAL["file"]).write_bytes(NEW[:-1] + b"\0")  # файл подменили на диске
    rig.f.write("official", YES)
    assert wait(rig.f) == "checksum" and not (rig.f.dir / FW.OFFICIAL["file"]).exists()
    with pytest.raises(ValueError, match="скачайте"):
        rig.f.write("official", YES)
    (rig.f.dir / FW.OFFICIAL["file"]).write_bytes(NEW)
    for name in ("../../x", "нет такой", ""):
        rig.f.write(name, YES)
        assert wait(rig.f) == "backup"
    rig.mode(mac=":".join("02 00 00 00 00 02".split()))  # между проверкой и записью плату поменяли
    rig.f.write("official", YES)
    assert wait(rig.f) == "other_board"
    assert not rig.wrote() and rig.flash() == OLD


def test_unplug_during_write_is_remembered_and_repaired(rig):
    rig.f.check(); wait(rig.f)
    old = rig.f.board["backup"]
    rig.mode(unplug=1)
    rig.f.write("official", YES)
    assert wait(rig.f) == "unplugged" and rig.flash() not in (OLD, NEW)
    f = FW.Firmware(rig.hub)  # студию за это время перезапустили
    f.tool, f.ports = rig.f.tool, rig.f.ports
    assert f.public()["interrupted"] == {"name": "00:01", "backup": old, "npg": True}
    f.write("official", YES)
    assert wait(f) == "no_board"
    (rig.b / "port").touch()
    rig.mode()
    f.check()  # недописанная память не становится копией
    assert wait(f) is None and len(f.backups()) == 1 and f.board["backup"] == old and not f.board["fw"]["ok"]
    f.write(old, YES)
    assert wait(f) is None and rig.flash() == OLD and f.public()["interrupted"] is None


def test_failed_verification_stays_unfinished(rig):
    rig.f.check(); wait(rig.f)
    rig.mode(bad_write=1)
    rig.f.write("official", YES)
    assert wait(rig.f) == "verify" and rig.f.public()["interrupted"]
    rig.mode()
    rig.f.write("official", YES)
    assert wait(rig.f) is None and rig.flash() == NEW and not rig.f.public()["interrupted"]


@pytest.mark.parametrize("mode, code", [({"busy": 1}, "busy"), ({"boot": 1}, "boot"), ({"chip": "ESP32-S3"}, "chip"), ({"size": "8MB"}, "chip"), ({"secure": 1}, "protected"), ({"short": 1000}, "tool")])
def test_trouble_is_named_and_leaves_no_copy(rig, mode, code):
    rig.mode(**mode)
    rig.f.check()
    assert wait(rig.f) == code and not rig.f.backups() and rig.f.board is None and not (rig.f.dir / "read.part").exists()
    assert rig.f.public()["error"]["help"]


def test_ports_stop_stall_and_busy_studio(rig, monkeypatch):
    ports, rig.f.ports = rig.f.ports, lambda: ["COM77", "COM78"]
    rig.f.check()
    assert wait(rig.f) == "many" and not calls(rig.b)
    rig.f.ports = ports
    rig.mode(slow=1)
    rig.f.check()
    while not (rig.f.job and rig.f.job["step"] == "read"):
        time.sleep(0.02)
    with pytest.raises(RuntimeError, match="дождитесь"):
        rig.f.check()
    rig.f.stop()
    assert wait(rig.f) == "stopped"
    monkeypatch.setattr(FW, "STALL_S", 0.4)
    rig.mode(slow=5)
    rig.f.check()
    assert wait(rig.f) == "stalled"
    rig.hub.on_board = True
    with pytest.raises(RuntimeError, match="отключите плату"):
        rig.f.check()
    rig.hub.on_board, rig.hub.recorder = False, object()
    with pytest.raises(RuntimeError, match="идёт запись"):
        rig.f.check()


def test_write_cannot_be_stopped_and_holds_the_studio(rig):
    from eeg_studio import maintenance
    rig.f.check(); wait(rig.f)
    rig.mode(slow=1)
    rig.f.write("official", YES)
    rig.hub.firmware = rig.f
    with pytest.raises(RuntimeError, match="прерывать нельзя"):
        rig.f.stop()
    assert "программы на плату" in maintenance.closing_reason(rig.hub)
    assert wait(rig.f) is None and rig.flash() == NEW and maintenance.closing_reason(rig.hub) is None


class Reply(io.BytesIO):
    def __init__(self, data, url):
        super().__init__(data)
        self.url = url


def test_download_accepts_only_the_pinned_file(rig, monkeypatch):
    f, item, good = rig.f, FW.OFFICIAL, "https://release-assets.githubusercontent.com/x"
    dst = f.dir / "x.bin"
    f.job = {"kind": "fetch"}

    def get(data, url=good):
        monkeypatch.setattr(FW.urllib.request, "urlopen", lambda *a, **k: Reply(data, url))
        try:
            f._fetch(item, dst, 0, item["size"])
        except FW.Fault as e:
            assert not dst.exists() and not list(f.dir.glob("*.part"))
            return e.code
    assert get(OLD) == "checksum" and get(NEW + b"1") == "checksum" and get(NEW[:-5]) == "download"
    assert get(NEW, "https://example.com/x") == "checksum" and get(NEW, "http://github.com/x") == "checksum" and get(NEW, "https://evilgithub.com/x") == "checksum"

    def offline(*a, **k):
        raise urllib.error.URLError("нет сети")
    monkeypatch.setattr(FW.urllib.request, "urlopen", offline)
    with pytest.raises(FW.Fault, match="download"):
        f._fetch(item, dst, 0, item["size"])
    assert get(NEW) is None and dst.read_bytes() == NEW


def test_replaced_tool_is_never_started(rig, monkeypatch):
    (rig.f.dir / FW.TOOL["exe"]).write_bytes(b"MZ other")
    rig.f.tool = None
    monkeypatch.setattr(FW.subprocess, "Popen", lambda *a, **k: pytest.fail("запущен чужой файл"))
    monkeypatch.setattr(FW.sys, "platform", "win32")
    rig.f.check()
    assert wait(rig.f) == "checksum" and not (rig.f.dir / FW.TOOL["exe"]).exists()


def test_api_needs_token_and_consent(rig):
    from fastapi.testclient import TestClient

    from eeg_studio.app import create_app
    app = create_app(port=8765, kill_switch=False, token="T")
    f = app.state.hub.firmware
    f.tool, f.ports = rig.f.tool, rig.f.ports
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        assert c.post("/api/firmware/check", json={}).status_code in (401, 403)
        h = {"X-EEG-Token": "T"}
        assert c.get("/api/firmware", headers=h).json()["ports"] == ["COM77"]
        assert c.post("/api/firmware/write", json={"target": "official", "confirm": YES}, headers=h).status_code == 400
        assert c.post("/api/firmware/check", json={}, headers=h).status_code == 200 and wait(f) is None
        assert c.post("/api/firmware/write", json={"target": "official", "confirm": [1]}, headers=h).status_code == 400 and not rig.wrote()
        assert c.post("/api/firmware/write", json={"target": "official", "confirm": YES}, headers=h).status_code == 200
        assert wait(f) is None and rig.flash() == NEW
    assert str(config.DATA_DIR) in str(f.dir)


def test_pinned_sources_are_official():
    for x in (FW.OFFICIAL, FW.TOOL):
        assert x["url"].startswith(("https://github.com/upsidedownlabs/", "https://github.com/espressif/")) and len(x["sha256"]) == 64 and x["licence"]
    assert FW.ERRORS.keys() >= {"no_board", "many", "busy", "boot", "unplugged", "chip", "protected", "other_board", "verify", "download", "checksum", "backup", "disk", "stalled", "stopped", "tool"}


def test_port_that_vanished_is_not_called_busy():
    said = "Could not open COM5, the port is busy or doesn't exist. (could not open port 'COM5': FileNotFoundError(2, 'x'))"
    assert FW.fault_of(said, True) == "unplugged" and FW.fault_of(said.replace("FileNotFoundError", "PermissionError"), True) == "busy"


# ---------- модель и ревизия должны быть подтверждены самой платой ----------
def _refused(rig):
    with pytest.raises(ValueError, match="не подтверждена"):
        rig.f.write("official", YES)
    assert not rig.wrote()


@pytest.mark.parametrize("why", ["foreign program", "empty flash", "other revision"])
def test_official_build_is_not_written_to_an_unconfirmed_board(rig, why):
    if why == "foreign program":  # ESP32-C6 с 4 МБ, но не NPG Lite
        (rig.b / "flash.bin").write_bytes(image(7))
    elif why == "empty flash":
        (rig.b / "flash.bin").write_bytes(b"\xff" * FW.FLASH)
    else:
        rig.mode(rev="v0.1")
    before = rig.flash()
    rig.f.check()
    assert wait(rig.f) is None
    b = rig.f.public()["board"]
    assert b["npg"] is False and b["backup"]  # копия всё равно сохранена
    _refused(rig)
    rig.f.write(b["backup"], YES)  # вернуть плате её собственную память можно всегда
    assert wait(rig.f) is None and rig.flash() == before


def test_confirmed_board_is_marked(rig):
    rig.f.check()
    assert wait(rig.f) is None and rig.f.public()["board"]["npg"] is True


def test_board_swapped_for_another_revision_is_not_written(rig):
    rig.f.check()
    assert wait(rig.f) is None
    rig.mode(rev="v0.1")
    rig.f.write("official", YES)
    assert wait(rig.f) == "model" and not rig.wrote()


def test_interrupted_restore_does_not_confirm_an_unknown_board(rig):
    (rig.b / "flash.bin").write_bytes(image(7))
    rig.f.check()
    assert wait(rig.f) is None
    backup = rig.f.public()["board"]["backup"]
    rig.mode(unplug=True)
    rig.f.write(backup, YES)
    assert wait(rig.f) == "unplugged"
    (rig.b / "port").touch()
    rig.mode()
    assert rig.f.public()["interrupted"]["npg"] is False
    with pytest.raises(ValueError, match="не подтверждена"):
        rig.f.write("official", YES)
    rig.f.write(backup, YES)
    assert wait(rig.f) is None and rig.flash() == image(7)


def test_factory_and_release_programs_of_npg_lite_are_known():
    """Отпечатки: три сборки выпуска Chords для NPG Lite и заводская программа, снятая с платы владельца 23.12.2026."""
    assert FW.KNOWN["86f8b87b1c870a2b47a268902669ad2d1ea1e4593f578b6891b666ac04280f47"][1] is False
    assert FW.KNOWN["e524d55f7356d6c029bc587efb7bfda92fa97b3aba472ab28a72749cc1dd8ad7"][1] is True
