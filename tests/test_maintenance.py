"""Надёжность: копии, миграции, восстановление после настоящего убийства процесса, сторож, смена версии, конфликты двух вкладок."""
import asyncio
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import backup as BK, config, maintenance as MT, profiles, storage
from eeg_studio.app import create_app

ROOT = Path(__file__).resolve().parents[1]
H = {"X-EEG-Token": "TESTTOKEN"}


@pytest.fixture
def api():
    app = create_app(port=8765, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url="http://127.0.0.1:8765", raise_server_exceptions=False) as c:
        c.headers["X-EEG-Token"] = "TESTTOKEN"
        hub, t = app.state.hub, time.monotonic()
        while not (hub.live and hub.total) and time.monotonic() - t < 20:
            time.sleep(0.05)
        yield app, c


def rec(n=1000) -> str:
    r = storage.Recorder({"title": "т", "source_kind": "simulator", "fs": 500, "n_channels": 6, "simulated": True})
    r.add(np.arange(n * 6, dtype=np.float32).reshape(n, 6))
    r.close()
    return r.id


# ---------------------------------------------------------------- копии
def test_auto_backup_rotates_skips_unchanged_and_keeps_manual(monkeypatch):
    monkeypatch.setattr(MT, "KEEP_AUTO", 2)
    rec()
    manual = BK.create("вручную")["name"]
    assert MT.backup_due("default") and MT.auto_backup("default")["state"] == "ok" and not MT.backup_due("default")
    assert MT.auto_backup("default")["state"] == "unchanged" and len(BK.auto_copies("default")) == 1
    for _ in range(3):
        rec()
        assert MT.auto_backup("default")["state"] == "ok"
    names = {b["name"] for b in BK.list_backups()}
    assert len(BK.auto_copies("default")) == 2 and manual in names and all(BK.verify(n)["ok"] for n in names)


def test_low_disk_writes_nothing_and_says_so(monkeypatch):
    rec()
    monkeypatch.setattr(BK, "free_bytes", lambda: 9 * 2 ** 30)
    r = MT.auto_backup("default")
    assert r["state"] == "error" and "мало места" in r["message"] and MT.backup_due("default")
    assert not [p for p in BK.backups_dir().iterdir() if p.suffix in (".zip", ".part")]


def test_backup_gives_way_to_recording_and_skips_secrets():
    rec()
    (config.PROFILE_DIR / "voice.key").write_text("секрет")
    (config.PROFILE_DIR / ".env").write_text("K=1")
    assert MT.auto_backup("default", stop=lambda: True)["state"] == "postponed" and not BK.list_backups()
    with zipfile.ZipFile(BK.backups_dir() / BK.create()["name"]) as z:
        assert not [n for n in z.namelist() if n.endswith((".key", ".env"))]


def test_restored_recordings_belong_to_new_participant_and_open():
    sid = rec()
    before = storage.load_session(sid)[1]
    r = BK.restore(BK.create()["name"])
    profiles.set_active(r["profile_id"])
    meta, raw, _ = storage.load_session(sid)
    assert meta["profile_id"] == r["profile_id"] and np.array_equal(raw, before)
    assert storage.open_session(sid).verify() == []


# ---------------------------------------------------------------- миграции
def test_migration_copies_first_and_old_recording_opens():
    d = config.DATA_DIR
    shutil.rmtree(d)
    s = d / "sessions" / "20250101-101010-abcde"
    s.mkdir(parents=True)
    raw = np.random.default_rng(0).normal(size=(500, 6)).astype(np.float32)
    np.save(s / "raw.npy", raw)
    (s / "meta.json").write_text(json.dumps({"id": s.name, "title": "старая", "fs": 500, "n_channels": 6, "n_samples": 500, "status": "done"}), "utf-8")
    (s / "events.json").write_text("[]")
    assert MT.data_schema() == 1 and MT.prepare_data() == [2]
    profiles.ensure_default()
    assert np.array_equal(storage.load_session(s.name)[1], raw) and MT.data_schema() == 2 and MT.prepare_data() == []
    b = next(BK.backups_dir().glob("before-schema-2-*.zip"))
    assert BK.verify(b.name)["ok"] and f"data/sessions/{s.name}/raw.npy" in zipfile.ZipFile(b).namelist()


def test_newer_data_is_refused_untouched():
    (config.DATA_DIR / "schema.json").write_text('{"schema": 99}')
    with pytest.raises(MT.DataRefused, match="более новой"):
        MT.prepare_data()
    assert MT.data_schema() == 99


# ---------------------------------------------------------------- две вкладки и понятные ошибки
def test_conflicting_actions_are_refused_in_russian(api):
    app, c = api
    old = rec()
    a = c.post("/api/record/start", json={}).json()["id"]
    assert c.post("/api/record/start", json={}).json()["id"] == a  # второй щелчок не создаёт вторую запись
    other = c.post("/api/profiles", json={"name": "Б"}).json()["profile"]["id"]
    for m, url, d in (("POST", "/api/source", {"kind": "simulator"}), ("POST", "/api/profiles/switch", {"id": other}), ("DELETE", f"/api/sessions/{a}", None),
                      ("POST", "/api/backups", {}), ("POST", "/api/maintenance/backup", {}), ("POST", "/api/maintenance/shutdown", {})):
        r = c.request(m, url, json=d) if d is not None else c.request(m, url)
        assert r.status_code == 409 and re.search("[а-я]", r.json()["detail"]), (url, r.text)
    assert app.state.hub.recorder.id == a  # запись цела после всех попыток
    c.post("/api/record/stop", json={})
    done = app.state.hub.background_begin()
    assert c.delete(f"/api/sessions/{old}").status_code == 409
    done()
    assert c.delete(f"/api/sessions/{old}").status_code == 200


def test_open_recording_is_deleted_whole_or_not_at_all():
    sid = rec()
    chunk = next((config.SESSIONS_DIR / sid / "chunks").glob("*.bin"))
    if os.name == "nt":
        with open(chunk, "rb"), pytest.raises(storage.SessionBusy):
            storage.delete_session(sid)
        assert storage.open_session(sid).verify() == []
    storage.delete_session(sid)
    assert not (config.SESSIONS_DIR / sid).exists()


def test_errors_are_plain_russian_without_trace(api):
    _, c = api
    for r in (c.get("/api/nope"), c.post("/api/sim/param", json={"key": "x", "value": "abc"}), c.get("/api/sessions/x/signal?start=abc"),
              c.post("/api/import", json={"path": "C:/нет.csv"})):
        d = r.json()["detail"]
        assert r.status_code in (400, 404, 422) and re.search("[а-я]", d) and not re.search(r"Traceback|Error\b|File \"", d), d

    r = c.post("/api/assets", content=b"{}", headers={"content-type": "application/json", "content-length": str(MT.MAX_BODY + 1)})
    assert r.status_code == 413 and "большой" in r.json()["detail"]


def test_token_never_reaches_log_and_closed_tab_is_not_an_error():
    f = MT._Safe("%(message)s")
    assert "abcdefghijklmnopqrstuv" not in f.format(logging.LogRecord("x", 40, "", 0, 'GET /ws?token=abcdefghijklmnopqrstuv', (), None))
    loop, seen = asyncio.new_event_loop(), []
    MT.quiet_loop(loop)
    loop.default_exception_handler = seen.append
    n = MT.NOISE["closed_connections"]
    loop.call_exception_handler({"message": "Exception in callback _ProactorBaseWritePipeTransport._call_connection_lost(None)", "exception": ConnectionResetError(10054, "x")})
    assert MT.NOISE["closed_connections"] == n + 1 and not seen
    loop.call_exception_handler({"message": "Task exception was never retrieved", "exception": ConnectionResetError(10054, "x")})
    loop.call_exception_handler({"message": "_call_connection_lost", "exception": ValueError("настоящая")})
    assert len(seen) == 2
    loop.close()


def test_websocket_clients_do_not_leak(api):
    app, c = api
    for _ in range(15):
        with c.websocket_connect("/ws?token=TESTTOKEN", headers={"host": "127.0.0.1:8765"}) as ws:
            assert json.loads(ws.receive_text())["type"] == "hello"
    t = time.monotonic()
    while app.state.hub.clients and time.monotonic() - t < 5:
        time.sleep(0.05)
    assert not app.state.hub.clients


def test_idle_exit_needs_two_quiet_hours(api):
    app, _ = api
    k = MT.Keeper(app)
    app.state.last_request = time.monotonic() - 999
    assert not k.tick_idle(10 ** 6) and k.idle == 60  # сон компьютера не засчитывается целиком
    k.idle = MT.IDLE_EXIT_S
    assert k.tick_idle(1)
    q = app.state.hub.add_client()
    assert not k.tick_idle(1) and k.idle == 0
    app.state.hub.remove_client(q)


# ---------------------------------------------------------------- плата
async def test_board_that_dies_and_returns_many_times_gives_one_stream(monkeypatch):
    """Обрыв, выключенная плата, возврат: один поток, без повторов, без лишних соединений и задач."""
    import types

    from eeg_studio import hub as HB
    from eeg_studio.sources import npg_lite as N
    monkeypatch.setattr(HB, "RECONNECT_AFTER_S", 0.2)
    monkeypatch.setattr(HB, "RECONNECT_EVERY_S", 0.1)
    monkeypatch.setattr(HB, "STALE_AFTER_S", 0.3)
    made, on = [], {"v": True}

    class Bleak:
        def __init__(self, addr, disconnected_callback=None):
            self.is_connected, self.gone, self.data, self.address = False, disconnected_callback, None, addr
            made.append(self)

        async def connect(self):
            if not on["v"]:
                raise OSError("нет платы")
            self.is_connected = True

        async def disconnect(self):
            self.is_connected = False

        async def start_notify(self, u, fn):
            if u == N.DATA_CHAR_UUID:
                self.data = fn

        async def read_gatt_char(self, *_):
            return bytearray([70])

        async def write_gatt_char(self, *_a, **_k):
            pass

    async def discover(timeout=0):
        return [types.SimpleNamespace(name="NPG-LITE-6CH:1", address="a")] if on["v"] else []
    monkeypatch.setitem(sys.modules, "bleak", types.SimpleNamespace(BleakClient=Bleak, BleakScanner=types.SimpleNamespace(discover=discover)))
    monkeypatch.setattr(N.NpgLiteSource, "_seen", {})
    from eeg_studio.hub import Hub
    hub, board = Hub(kill_switch=False), N.FakeNpgBoard()
    await hub.startup()
    await hub.set_source(N.NpgLiteSource("a"))
    src, sent = hub.source, 0

    async def play(n):
        nonlocal sent
        for _ in range(n):
            pkt = bytearray(board.next_notification())
            made[-1].data(None, pkt)
            for old in made[:-1]:  # прежние соединения запоздало присылают то же самое
                if old.data:
                    old.data(None, pkt)
            sent += N.BLOCK_COUNT
            await asyncio.sleep(0.02)
    await play(20)
    hub.start_recording("т", diagnostic=True)
    base, tasks = sent, len(asyncio.all_tasks())
    for _ in range(4):
        await play(15)
        on["v"] = False
        made[-1].is_connected = False
        made[-1].gone(made[-1])
        await asyncio.sleep(0.5)  # несколько неудачных попыток
        on["v"] = True
        for _ in range(100):
            await asyncio.sleep(0.05)
            if src.connected:
                break
        assert src.connected and hub.source is src
        made[0].gone(made[0])  # запоздалый «обрыв» прежнего соединения новое не роняет
        assert src.connected
    await play(15)
    await asyncio.sleep(0.2)
    got = hub.recorder.n
    meta = hub.stop_recording()
    assert abs(got - (sent - base)) <= N.BLOCK_COUNT * 2 and meta["duplicates"] == 0 and meta["gaps"] == 4  # каждый пакет ровно один раз
    assert sum(b.is_connected for b in made) == 1 and len(asyncio.all_tasks()) <= tasks
    await hub.shutdown()


needs_git = pytest.mark.skipif(not shutil.which("git"), reason="нужен git")


# ---------------------------------------------------------------- сбои при смене версии и закрытии
@pytest.fixture
def versions(tmp_path, monkeypatch):
    """Маленькая программа с двумя версиями; студия не запускается, переключение файлов настоящее."""
    root = tmp_path / "prog"
    (root / "eeg_studio").mkdir(parents=True)
    monkeypatch.setenv("EEG_STUDIO_DATA", str(tmp_path / "vdata"))
    monkeypatch.setenv("EEG_STUDIO_NO_WINDOW", "1")
    g = lambda *a: subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout.strip()
    g("init", "-q", "-b", "main")
    for n in ("launch.py", "requirements.txt", "requirements-lock.txt"):
        (root / n).write_text("1", "utf-8")
    g("add", "-A")
    g("commit", "-qm", "старая")
    g("tag", "before-new")
    (root / "launch.py").write_text("2", "utf-8")
    g("commit", "-qam", "новая")
    t = MT._tool()
    monkeypatch.setattr(t, "stop_studio", lambda r: True)
    monkeypatch.setattr(t, "start_studio", lambda r, w: True)
    return t, root, g




@needs_git
def test_power_loss_after_checkout_keeps_way_back(versions, monkeypatch):
    t, root, g = versions
    seen = []

    def start(r, w):  # питание пропало бы здесь: файлы уже переключены, студия ещё не ответила
        seen.append((g("branch", "--show-current"), t.info(root)["latest"]))
        return len(seen) > 1
    monkeypatch.setattr(t, "start_studio", start)
    with pytest.raises(t.VersionError, match="не запустилась"):
        t.switch(root, "before-new", False)
    assert seen[0] == ("", {"ref": "main", "problem": None})
    assert g("branch", "--show-current") == "main" and t.read_state(root) == {}  # неудачная смена следа не оставляет
    monkeypatch.setattr(t, "start_studio", lambda r, w: True)
    t.switch(root, "before-new", False)
    before = t.read_state(root)
    assert before["latest"] == "main"
    fails = iter([False, True])
    monkeypatch.setattr(t, "start_studio", lambda r, w: next(fails))
    with pytest.raises(t.VersionError):
        t.switch(root, "main", False)
    assert t.read_state(root) == before and t.info(root)["latest"]["ref"] == "main"


@needs_git
def test_power_loss_inside_checkout_is_repaired(versions, monkeypatch):
    """Часть файлов уже от другой версии, git не закончил: следующий запуск возвращает файлы, а не отказывает навсегда."""
    t, root, g = versions
    t.data_dir(root).mkdir(parents=True, exist_ok=True)
    t._write_state(root, {"latest": "main", "current": "before-new", "previous": "main", "switching": True})
    (root / "launch.py").write_text("1", "utf-8")
    (root / ".git" / "index.lock").write_text("", "utf-8")
    assert t.recover(root) and (root / "launch.py").read_text("utf-8") == "2" and not (root / ".git" / "index.lock").exists()
    assert "launch.py" in next(t.data_dir(root).glob("version_recovered-*.patch")).read_text("utf-8")  # отличия не стёрты без следа
    (root / "launch.py").write_text("правка", "utf-8")
    assert not t.recover(root) and (root / "launch.py").read_text("utf-8") == "правка"  # метка снята: чужая правка цела
    (root / "launch.py").write_text("2", "utf-8")
    assert "switching" not in t.switch(root, "before-new", False) and "switching" not in t.read_state(root)
    (root / "launch.py").write_text("правка разработчика", "utf-8")
    assert not t.recover(root)  # смена закончена: чужие изменения не трогаются
    with pytest.raises(t.VersionError, match="изменены"):
        t.switch(root, "main", False)


@needs_git
def test_full_disk_still_starts_the_old_studio(versions, monkeypatch):
    t, root, g = versions
    started, real, n = [], t._write_state, []

    def write(r, st):
        n.append(1)
        if len(n) > 1:
            raise OSError(28, "нет места")
        real(r, st)
    monkeypatch.setattr(t, "_write_state", write)
    monkeypatch.setattr(t, "start_studio", lambda r, w: started.append(1) or len(started) > 1)
    with pytest.raises(t.VersionError, match="Прежняя версия снова работает"):
        t.switch(root, "before-new", False)
    assert g("branch", "--show-current") == "main" and len(started) == 2


@needs_git
def test_version_is_not_changed_during_recording(monkeypatch, versions):
    t, root, g = versions
    monkeypatch.setattr(t, "_call", lambda path, *a, **k: '{"recording": {"id": "x"}}')
    monkeypatch.setattr(t, "stop_studio", lambda r: t._close("K"))
    with pytest.raises(t.VersionError, match="идёт запись"):
        t.switch(root, "before-new", False)
    assert g("branch", "--show-current") == "main" and t.read_state(root) == {}


@needs_git
def test_switch_without_copy_only_by_owner_choice(versions, monkeypatch):
    t, root, g = versions
    g("checkout", "-q", "main")
    (root / "eeg_studio" / "maintenance.py").write_text("def поломано(:", "utf-8")
    g("add", "-A")
    g("commit", "-qm", "сломанная")
    with pytest.raises(t.VersionError, match="копия данных не создана"):  # так идёт запрос из студии (--to)
        t.switch(root, "before-new", False)
    assert g("branch", "--show-current") == "main"
    asked = []
    with pytest.raises(t.VersionError, match="копия данных не создана"):
        t.switch(root, "before-new", False, lambda why: asked.append(why))
    assert asked and g("branch", "--show-current") == "main"
    assert not t.ask_without_copy("нет места")  # без окна спросить некого: отказ
    assert t.switch(root, "before-new", False, lambda why: True)["current"] == "before-new" and g("branch", "--show-current") == ""


@needs_git
@pytest.mark.skipif(os.name != "nt", reason="мьютекс Windows")
def test_two_version_changes_do_not_mix(versions, monkeypatch):
    import threading
    t, root, g = versions
    inside, go, out = threading.Event(), threading.Event(), []
    monkeypatch.setattr(t, "start_studio", lambda r, w: inside.set() or go.wait(120))
    th = threading.Thread(target=lambda: out.append(t.switch(root, "before-new", False)))
    th.start()
    try:
        assert inside.wait(120) and t.switching(root)
        stopped = []
        monkeypatch.setattr(t, "stop_studio", lambda r: stopped.append(1))
        with pytest.raises(t.VersionError, match="уже идёт"):
            t.switch(root, "before-new", False)
    finally:
        go.set()
        th.join(120)
    assert out[0]["current"] == "before-new" and not stopped and not t.switching(root)


def _half(t, root, files: dict):
    """Смена прервалась: часть файлов уже другая."""
    t.data_dir(root).mkdir(parents=True, exist_ok=True)
    t._write_state(root, {"latest": "main", "switching": True})
    for n, b in files.items():
        (root / n).write_bytes(b)


@needs_git
@pytest.mark.parametrize("crlf", ["true", "false"])
def test_saved_patch_gives_back_every_byte(versions, crlf):
    t, root, g = versions
    g("config", "core.autocrlf", crlf)
    g("config", "color.diff", "always")
    old = {"lf": b"a\nb\nc\n\n", "crlf": b"a\r\nb\r\nc\r\n", "cp1251": "привет\n".encode("cp1251"), "bin": bytes(range(256)), "tail": b"x\n\n"}
    new = {"lf": b"a\nMINE\nc\n\n", "crlf": b"a\r\nMINE\r\nc\r\n", "cp1251": "привет мой\n".encode("cp1251"), "bin": bytes(range(255, -1, -1)), "tail": b"x\n \n\n\n"}
    for n, b in old.items():
        (root / n).write_bytes(b)
    g("add", "-A")
    g("commit", "-qm", "файлы")
    _half(t, root, new)
    assert t.recover(root) and not g("status", "--porcelain")
    g("apply", str(next(t.data_dir(root).glob("version_recovered-*.patch"))))
    eol = lambda b: b.replace(b"\r\n", b"\n") if crlf == "true" else b  # noqa: E731  перевод строк тогда выбирает сам git
    assert {n: eol((root / n).read_bytes()) for n in new} == {n: eol(b) for n, b in new.items()}


@needs_git
def test_changes_are_copied_when_patch_is_not_exact(versions, monkeypatch):
    t, root, g = versions
    _half(t, root, {"launch.py": b"\xff mine"})
    monkeypatch.setattr(t, "_patch_exact", lambda *a: False)
    assert t.recover(root) and (root / "launch.py").read_text("utf-8") == "2"
    assert next(t.data_dir(root).glob("version_recovered-*/launch.py")).read_bytes() == b"\xff mine" and not list(t.data_dir(root).glob("*.patch"))


@needs_git
def test_zeroed_git_index_is_rebuilt(versions):
    t, root, g = versions
    idx = root / ".git" / "index"
    whole = idx.read_bytes()
    assert not t._index_broken(root)
    for part in (b"", whole[:-60] + b"\0" * 60, whole[:40]):
        idx.write_bytes(part)
        assert t._index_broken(root)
    idx.write_bytes(whole)
    for spoil in (lambda: idx.write_bytes(b"\0" * idx.stat().st_size), idx.unlink):
        spoil()
        assert "EEG-Rollback" in t.info(root)["reason"]
        (root / "launch.py").write_text("правка", "utf-8")
        (root / ".git" / "index.lock").write_text("", "utf-8")
        assert not t.recover(root) and (root / "launch.py").read_text("utf-8") == "правка" and g("status", "--porcelain") == "M launch.py"  # смены не было: правка цела
        _half(t, root, {"launch.py": b"1"})
        spoil()
        assert t.recover(root) and (root / "launch.py").read_text("utf-8") == "2" and not g("status", "--porcelain")
    assert t.switch(root, "before-new", False)["current"] == "before-new"


@needs_git
def test_no_room_for_patch_is_explained_and_studio_starts(versions, monkeypatch, capsys):
    t, root, g = versions
    _half(t, root, {"launch.py": b"1"})
    calls = []
    monkeypatch.setattr(t, "stop_studio", lambda r: calls.append("stop"))
    monkeypatch.setattr(t, "start_studio", lambda r, w: calls.append("start") or True)
    monkeypatch.setattr(t.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(28, "full")))
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(root), "--return"])
    assert t.main() == 1 and calls == ["stop", "start"]
    assert "нет места" in capsys.readouterr().out and (root / "launch.py").read_text("utf-8") == "1" and t.read_state(root)["switching"]
    assert not list(t.data_dir(root).glob("version_recovered-*"))


@needs_git
def test_owner_files_are_kept_before_leftovers_are_replaced(versions, monkeypatch):
    t, root, g = versions
    (root / "sub").mkdir()
    for n in ("notes.txt", "same.txt", "sub/a.txt"):
        (root / n).write_text("v3", "utf-8")
    g("add", "-A")
    g("commit", "-qm", "v3")
    g("tag", "release-3")
    g("rm", "-q", "-r", "notes.txt", "same.txt", "sub")
    g("commit", "-qm", "v4")
    (root / "notes.txt").write_text("моя заметка", "utf-8")
    (root / "same.txt").write_text("v3", "utf-8")
    (root / "sub").write_text("мой файл", "utf-8")
    t.data_dir(root).mkdir(parents=True, exist_ok=True)
    t._write_state(root, {"leftover": True})
    ok = iter([False, True, True])
    monkeypatch.setattr(t, "start_studio", lambda r, w: next(ok))
    with pytest.raises(t.VersionError, match="не запустилась"):
        t.switch(root, "release-3", False)
    assert (root / "notes.txt").read_text("utf-8") == "моя заметка" and (root / "sub").read_text("utf-8") == "мой файл"  # прежняя версия вернулась вместе с ними
    kept = Path(t.switch(root, "release-3", False)["kept"])
    assert (root / "notes.txt").read_text("utf-8") == (root / "sub" / "a.txt").read_text("utf-8") == "v3"
    assert {p.name: p.read_text("utf-8") for p in kept.iterdir()} == {"notes.txt": "моя заметка", "sub": "мой файл"}


@needs_git
@pytest.mark.skipif(os.name != "nt", reason="мьютекс Windows")
def test_asking_about_a_switch_does_not_block_it(versions, monkeypatch):
    import threading
    t, root, g = versions
    held = t._Only(root).__enter__()
    assert t.switching(root)
    threading.Timer(0.1, held.__exit__).start()  # чужой вопрос держит мьютекс мгновение
    assert t.switch(root, "before-new", False)["current"] == "before-new"
    monkeypatch.setattr(t._Only, "__enter__", lambda self: pytest.fail("вопрос захватил мьютекс"))
    assert not t.switching(root)


def _launch(monkeypatch, port=1):
    import importlib.util
    spec = importlib.util.spec_from_file_location("launch_under_test", ROOT / "launch.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "PORT", port)
    monkeypatch.setattr(m, "URL", f"http://127.0.0.1:{port}/")
    monkeypatch.setattr(m, "DATA", config.DATA_DIR)
    return m


def test_stop_mark_from_the_future_is_ignored(monkeypatch):
    m, f = _launch(monkeypatch), config.DATA_DIR / "stop_asked"
    f.write_text(str(time.time() + 3600))  # студию закрыли, потом часы перевели на час назад
    assert not m.stop_asked() and not f.exists()  # иначе через час отметка закрыла бы работающую студию
    monkeypatch.setattr(m, "ASKED", time.time() - 5)
    f.write_text(str(time.time()))
    assert m.stop_asked() and f.exists()


def test_watchdog_polling_is_not_use(monkeypatch):
    """Настоящий сторож опрашивает настоящий сервер: забытая студия всё равно считается забытой."""
    import threading

    import uvicorn
    port = _port()
    app = create_app(port=port, kill_switch=False, token="TESTTOKEN")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=server.run)
    th.start()
    try:
        t = time.monotonic()
        while not server.started and time.monotonic() - t < 120:
            time.sleep(0.05)
        m = _launch(monkeypatch, port)
        monkeypatch.setattr(m, "HANG_S", 12.0)  # опрос каждые 4 с
        polls, real = [], m.page

        def page(*a, **k):
            polls.append(real(*a, **k)[0])
            return "ours", ""
        monkeypatch.setattr(m, "page", page)
        k = MT.Keeper(app, supervised=True)
        k.idle, app.state.last_request = MT.IDLE_EXIT_S, time.monotonic() - 999
        class Server:
            poll = staticmethod(lambda: 0 if len(polls) >= 2 else None)
        assert m._follow(Server()) == 0 and polls == ["ours"] * 2
        assert k.tick_idle(1)
        assert real()[0] == "ours" and not k.tick_idle(1)  # щелчок по ярлыку — использование
        app.state.last_request = time.monotonic() - 999
        with pytest.raises(urllib.error.HTTPError, match="403"):  # пометка сторожа не заменяет ключ
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/api/state", headers={"X-EEG-Watch": "1"}), timeout=30)
        assert time.monotonic() - app.state.last_request < 60
    finally:
        server.should_exit = True
        th.join(60)


def test_voice_job_blocks_closing_and_version_change(api, monkeypatch):
    import threading

    from eeg_studio import lab_api
    app, c = api
    go, closed = threading.Event(), []
    app.state.stop = lambda: closed.append(1)

    def run(cmd, **_):  # вместо настоящей озвучки: в сеть тест не ходит
        assert "voice_generate.py" in cmd[1]
        go.wait(60)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(lab_api, "subprocess", type("S", (), {"run": staticmethod(run)}))
    assert c.post("/api/voice/generate", json={}).json()["running"]
    try:
        for url, d in (("shutdown", {}), ("version", {"ref": "before-x", "confirm": True})):
            r = c.post("/api/maintenance/" + url, json=d)
            assert r.status_code == 409 and "озвучка" in r.json()["detail"], r.text
        k = MT.Keeper(app)
        k.idle, app.state.last_request = MT.IDLE_EXIT_S, time.monotonic() - 999
        assert not k.tick_idle(1)
    finally:
        go.set()
    t = time.monotonic()
    while c.get("/api/voice").json()["job"]["running"] and time.monotonic() - t < 20:
        time.sleep(0.05)
    assert c.post("/api/maintenance/shutdown", json={}).status_code == 200


def test_leftover_parts_are_removed_but_only_ours():
    d = BK.backups_dir()
    ours = ["auto-20261224-101010-default.part", "20261224-101010-default.part", "20261224-101010-default-ab12.part", "before-schema-2-20261224-101010.part"]
    other = ["film.part", "auto-20261224-101010-default.zip", "20261224.part"]
    for n in ours + other:
        (d / n).write_bytes(b"x")
    MT.clean_trash()
    assert {p.name for p in d.iterdir()} == set(other)


def test_unrecoverable_recording_is_reported_once(api):
    _, c = api
    sid = rec()
    mp = config.SESSIONS_DIR / sid / "meta.json"
    mp.write_text(json.dumps({**json.loads(mp.read_text("utf-8")), "status": "recording"}), "utf-8")
    real = MT.recfmt.recover
    MT.recfmt.recover = lambda d: (_ for _ in ()).throw(ValueError("битая"))
    try:
        MT.recover_interrupted()
        MT.recover_interrupted()  # второй запуск до «Понятно»: то же сообщение, а не второе
        assert [r["id"] for r in MT.recovered()] == [sid]
        c.post("/api/maintenance/recovered/ack", json={})
        MT.recover_interrupted()
        assert MT.recovered() == []
    finally:
        MT.recfmt.recover = real
    MT.recover_interrupted()  # позже удалось: об этом сказать нужно
    assert [r["id"] for r in MT.recovered()] == [sid] and "Сохранено" in MT.recovered()[0]["text"]


def test_second_version_change_from_studio_is_refused(api, monkeypatch):
    app, c = api
    app.state.stop, runs = lambda: None, []
    tool = type("T", (), {"info": staticmethod(lambda r: {"available": True, "targets": [{"ref": "before-x", "problem": None}], "latest": None}), "switching": staticmethod(lambda r: False)})
    monkeypatch.setattr(MT, "_tool", lambda: tool)
    monkeypatch.setattr(MT.subprocess, "Popen", lambda cmd, **k: runs.append(cmd) or type("P", (), {"poll": staticmethod(lambda: None)}))
    d = {"ref": "before-x", "confirm": True, "without_copy": True}
    assert c.post("/api/maintenance/version", json=d).json()["started"]
    r = c.post("/api/maintenance/version", json=d)
    assert r.status_code == 409 and "уже идёт" in r.json()["detail"]
    assert len(runs) == 1 and runs[0][2:] == ["--to", "before-x"]  # согласие продолжить без копии через запрос не передаётся


# ---------------------------------------------------------------- настоящие процессы
# Лаунчер, сторож, смена версии, git и процессы — настоящие. Сама студия заменена маленьким сервером с теми же ответами: загрузка настоящей
# занимает минуты на занятом компьютере, а проверяется здесь не она.
MINI = '''
import http.server, json, os, pathlib, sys, threading, time
VERSION = "старая"
D = pathlib.Path(os.environ["EEG_STUDIO_DATA"])
class H(http.server.BaseHTTPRequestHandler):
    def out(self, s, code=200):
        b = s.encode(); self.send_response(code); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self.out('<meta name="eeg-token" content="K">' if self.path == "/" else json.dumps({"version": VERSION}))
    def do_POST(self):
        self.out("{}"); threading.Thread(target=s.shutdown).start()
    def log_message(self, *a): pass
time.sleep(float(os.environ.get("MINI_START_S", 0)))
s = http.server.ThreadingHTTPServer(("127.0.0.1", int(os.environ["EEG_STUDIO_PORT"])), H)
(D / "server.pid").write_text(str(os.getpid()))
s.serve_forever()
'''


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Studio:
    """Все запущенные процессы, их дети и отсоединённые внуки живут в одном задании Windows: выход из with завершает всех, что бы ни случилось."""

    def __init__(self, tmp: Path):
        import ctypes
        self.root, self.data, self.port, self.end = tmp / "app", tmp / "live", _port(), time.monotonic() + 55
        for d in (self.root / "eeg_studio", self.root / "scripts", self.data):
            d.mkdir(parents=True)
        for n in ("launch.py", "requirements.txt", "requirements-lock.txt", ".gitignore", "scripts/version_tool.py"):
            shutil.copy(ROOT / n, self.root / n)
        (self.root / "eeg_studio" / "__init__.py").touch()
        (self.root / "eeg_studio" / "app.py").write_text(MINI, "utf-8")
        self.env = {**os.environ, "EEG_STUDIO_DATA": str(self.data), "EEG_STUDIO_PORT": str(self.port), "EEG_STUDIO_NO_WINDOW": "1", "PYTHONUTF8": "1", "EEG_STUDIO_START_WAIT_S": "50"}
        self.exe = getattr(sys, "_base_executable", sys.executable)  # только стандартная библиотека: без прослойки .venv вдвое меньше процессов
        k = self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = ctypes.c_void_p
        k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p] * 2
        k.QueryInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        k.TerminateJobObject.argtypes, k.CloseHandle.argtypes = [ctypes.c_void_p, ctypes.c_uint32], [ctypes.c_void_p]
        self.job = k.CreateJobObjectW(None, None)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.k.TerminateJobObject(self.job, 1)
        self.k.CloseHandle(self.job)

    def alive(self) -> int:
        import ctypes
        b = (ctypes.c_uint32 * 12)()  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION: ActiveProcesses — одиннадцатое по порядку слово
        assert self.k.QueryInformationJobObject(self.job, 1, b, ctypes.sizeof(b), None)
        return b[10]

    def start(self, *a) -> subprocess.Popen:
        p = subprocess.Popen([self.exe, *a], cwd=self.root, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        assert self.k.AssignProcessToJobObject(self.job, int(p._handle))
        return p

    def run(self, *a) -> tuple[int, str]:
        p = self.start(*a)
        out = p.communicate(timeout=max(1, self.end - time.monotonic()))[0]
        return p.returncode, out

    def version(self) -> str:
        return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/state", timeout=5).read())["version"]

    def pid(self) -> int:
        return int((self.data / "server.pid").read_text())

    def wait(self, fn):
        while time.monotonic() < self.end:
            try:
                if (v := fn()):
                    return v
            except (OSError, ValueError):
                pass
            time.sleep(0.1)
        raise AssertionError("не дождались за отведённую минуту")


win = pytest.mark.skipif(os.name != "nt", reason="сторож и ярлык — только Windows")


@win
def test_stop_during_slow_start_leaves_nothing_behind(tmp_path):
    """Студию закрыли, пока она ещё запускалась: ждущий лаунчер поднимал её снова, и сторож оставался навсегда."""
    with Studio(tmp_path) as s:
        s.env["MINI_START_S"] = "3"
        p = s.start("launch.py")
        s.wait(lambda: (s.data / "watchdog.json").exists())
        assert s.run("launch.py", "--stop")[0] == 0 and p.wait(30) == 0
        s.wait(lambda: s.alive() == 0)
        s.env.update(MINI_START_S="0", EEG_STUDIO_ASKED="1")  # лаунчер из-под студии (смена версии) наследует старое время и всё равно обязан открыть
        assert s.run("launch.py")[0] == 0 and s.version()


@win
def test_killed_studio_comes_back_once_and_closes_for_good(tmp_path):
    with Studio(tmp_path) as s:
        assert s.run("launch.py")[0] == 0
        first = s.pid()
        assert s.run("launch.py")[0] == 0 and s.pid() == first  # второй щелчок не поднимает второй сервер
        os.kill(first, signal.SIGTERM)  # в Windows это TerminateProcess: без уборки, как kill -9
        s.wait(lambda: s.pid() != first and s.version())
        assert json.loads((s.data / "watchdog.json").read_text("utf-8"))["restarts"] == 1
        assert s.run("launch.py", "--stop")[0] == 0
        s.wait(lambda: s.alive() == 0)  # обычное закрытие сторож не отменяет


def test_recording_survives_killed_process(tmp_path):
    """Процесс, который пишет запись, убит посередине: подтверждённая часть открывается, и об этом сказано один раз."""
    code = ("import sys, time, numpy as np\nfrom pathlib import Path\nfrom eeg_studio import config, profiles, storage\n"
            "config.DATA_DIR = Path(sys.argv[1]); config.PROFILES_DIR = config.DATA_DIR / 'profiles'; config.PROFILES_INDEX = config.DATA_DIR / 'profiles.json'\n"
            "profiles.ensure_default()\nr = storage.Recorder({'title': 'т', 'source_kind': 'simulator', 'fs': 500, 'n_channels': 6, 'simulated': True})\n"
            "for i in range(10 ** 6):\n    r.add(np.full((500, 6), i, np.float32)); time.sleep(0.01)\n    print(r.id, r.committed, flush=True)\n")
    p = subprocess.Popen([sys.executable, "-c", code, str(config.DATA_DIR)], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        for ln in p.stdout:
            sid, n = ln.split()
            if int(n) >= 3000:
                break
    finally:
        if os.name == "nt":  # вместе с настоящим интерпретатором, который запустила прослойка .venv
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        p.kill()
        p.wait(10)
    got = MT.recover_interrupted()
    assert [r["id"] for r in got] == [sid] and got[0]["seconds"] * 500 >= int(n) and "прервалась" in got[0]["text"]
    meta, raw, _ = storage.load_session(sid)
    assert meta["status"] == "recovered_incomplete" and np.array_equal(raw[:, 0], np.arange(len(raw)) // 500)
    assert MT.recover_interrupted() == []


@needs_git
def test_rollback_allows_added_libraries_and_refuses_changed_ones(tmp_path):
    g = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    g("init", "-q", "-b", "main")
    (tmp_path / "launch.py").write_text("1", "utf-8")

    def version(tag, req, lock):
        (tmp_path / "requirements.txt").write_text(req, "utf-8")
        (tmp_path / "requirements-lock.txt").write_text(lock, "utf-8")
        g("add", "-A")
        g("commit", "-qm", tag)
        g("tag", tag)
    version("before-gone", "numpy>=1.26\nold>=1\n", "numpy==2.0\n")
    version("before-changed", "numpy>=1.26\n", "numpy==1.9\n")
    version("before-added", "# прежний текст\nnumpy>=1.26\n", "numpy==2.0\n")
    version("now", "# новый текст\n\nmatplotlib>=3.8\nnumpy>=1.26\n", "numpy==2.0\nmatplotlib==3.11.2\n")
    p = MT._tool().problems(tmp_path, ["before-gone", "before-changed", "before-added"])
    assert p["before-added"] is None and all("библиотек" in p[t] for t in ("before-gone", "before-changed"))


@win
@needs_git
def test_rollback_and_return_keep_data(tmp_path):
    with Studio(tmp_path) as s:
        g = lambda *a: subprocess.run(["git", "-C", str(s.root), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *a], check=True, capture_output=True, text=True, timeout=30).stdout.strip()
        (s.root / "eeg_studio" / "maintenance.py").write_text("import os, pathlib\npathlib.Path(os.environ['EEG_STUDIO_DATA'], 'copied').write_text('1')\n", "utf-8")
        for n in ("requirements.txt", "requirements-lock.txt"):
            (s.root / n).write_text("numpy\n", "utf-8")
        g("init", "-q", "-b", "main")
        g("add", "-A")
        g("commit", "-qm", "старая")
        g("tag", "before-new")
        f = s.root / "eeg_studio" / "app.py"
        f.write_text(f.read_text("utf-8").replace('"старая"', '"новая"'), "utf-8", newline="\n")
        with open(s.root / "requirements.txt", "a", encoding="utf-8", newline="\n") as o:  # новой версии понадобилась ещё одна библиотека: вернуться к ней всё равно можно
            o.write("\nmatplotlib>=3.8\n")
        g("commit", "-qam", "новая")
        assert s.run("launch.py")[0] == 0 and s.version() == "новая"
        code, out = s.run("scripts/version_tool.py", "--previous")
        assert code == 0 and s.version() == "старая" and (s.data / "copied").exists(), out
        code, out = s.run(str(s.data / "version_tool.py"), "--root", str(s.root), "--return")  # тем же путём, что data/EEG-Studio-Return.bat
        assert code == 0 and s.version() == "новая" and g("branch", "--show-current") == "main", out
