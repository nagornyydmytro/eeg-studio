"""Выключение питания во время записи маленьких файлов: участники, настройки и дневник не теряются, студия открывается."""
import json

import pytest
from fastapi.testclient import TestClient

from eeg_studio import config, diary, keepjson, profiles
from eeg_studio.app import create_app

ZEROS = b"\0" * 300  # так выглядит файл, который система не успела дописать


def _hdr(app):
    return {"X-EEG-Token": app.state.token, "Host": "127.0.0.1:8765"}


def test_second_copy_replaces_a_broken_file(tmp_path):
    p = tmp_path / "a.json"
    with pytest.raises(FileNotFoundError):
        keepjson.read(p)
    keepjson.write(p, {"x": 1})
    for bad in (ZEROS, b"", b'{"x": ', b"[]"):
        p.write_bytes(bad)
        assert keepjson.read(p) == {"x": 1} and json.loads(p.read_text("utf-8")) == {"x": 1}
    p.unlink()
    assert keepjson.read(p) == {"x": 1}
    p.write_bytes(ZEROS)
    (tmp_path / "a.json.bak").write_bytes(ZEROS)
    with pytest.raises(keepjson.Broken):
        keepjson.read(p)
    assert any(f.read_bytes() == ZEROS for f in tmp_path.glob("a.json.broken-*"))  # испорченный файл не удалён


def test_broken_people_list_does_not_hide_people():
    profiles.ensure_default()
    a = profiles.create_profile("Анна")
    pid = a["id"]
    profiles.set_consent(pid, True)
    config.PROFILES_INDEX.write_bytes(ZEROS)
    q = next(p for p in profiles.list_profiles() if p["id"] == pid)
    assert q["name"] == "Анна" and q["consent"]["given"]
    (config.PROFILES_DIR / pid / "sessions").mkdir(parents=True, exist_ok=True)
    config.PROFILES_INDEX.write_bytes(ZEROS)
    keepjson._bak(config.PROFILES_INDEX).write_bytes(ZEROS)
    q = next(p for p in profiles.list_profiles() if p["id"] == pid)  # потеряны обе копии: участник остаётся, согласие нужно дать снова
    assert "Восстановленный" in q["name"] and not (q.get("consent") or {}).get("given")


def test_broken_diary_does_not_close_results():
    app = create_app(port=8765, kill_switch=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        h = _hdr(app)
        assert c.post("/api/diary", json={"day": "2026-01-05", "feel": 4}, headers=h).status_code == 200
        diary._file().write_bytes(ZEROS)
        assert c.get("/api/diary", headers=h).json()["entries"][0]["feel"] == 4
        for f in (diary._file(), keepjson._bak(diary._file())):
            f.write_bytes(ZEROS)
        assert c.get("/api/diary", headers=h).json()["entries"] == []
        assert c.post("/api/diary", json={"day": "2026-01-06", "feel": 3}, headers=h).json()["entries"][0]["feel"] == 3


def test_body_without_declared_size_is_rejected():
    app = create_app(port=8765, kill_switch=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        r = c.post("/api/diary", content=iter([b'{"day": "2026-01-05", ', b'"feel": 4}']), headers={**_hdr(app), "Content-Type": "application/json"})
        assert r.status_code == 403 and "length" in r.text


def test_lost_list_is_rebuilt_even_after_a_failed_write(monkeypatch):
    """Обе копии испорчены и нет места: после освобождения места участники видны, а не «По умолчанию» один."""
    profiles.ensure_default()
    pid = profiles.create_profile("Анна")["id"]
    (config.PROFILES_DIR / pid / "sessions").mkdir(parents=True, exist_ok=True)
    for f in (config.PROFILES_INDEX, keepjson._bak(config.PROFILES_INDEX)):
        f.write_bytes(ZEROS)
    with monkeypatch.context() as m:
        m.setattr(keepjson.recfmt, "atomic_write_json", _full)
        with pytest.raises(OSError):
            profiles.list_profiles()
    assert pid in {p["id"] for p in profiles.list_profiles()}


def _full(*a, **k):
    raise OSError(28, "нет места")


def test_stale_second_copy_does_not_lose_a_person(monkeypatch):
    """Прежняя версия программы вторую копию не обновляла: новый участник находится по папке."""
    profiles.ensure_default()
    old = keepjson._bak(config.PROFILES_INDEX).read_bytes()
    pid = profiles.create_profile("Борис")["id"]
    (config.PROFILES_DIR / pid / "sessions").mkdir(parents=True, exist_ok=True)
    keepjson._bak(config.PROFILES_INDEX).write_bytes(old)
    config.PROFILES_INDEX.write_bytes(ZEROS)
    assert pid in {p["id"] for p in profiles.list_profiles()}


def test_second_copy_problems_do_not_fail_the_action(tmp_path, monkeypatch):
    p, real = tmp_path / "a.json", keepjson.recfmt.atomic_write_json
    p.write_text('{"x": 1}', "utf-8")
    assert keepjson.read(p) == {"x": 1} and keepjson._bak(p).exists()  # копия появляется при первом чтении
    monkeypatch.setattr(keepjson.recfmt, "atomic_write_json", lambda f, o: _full() if f.name.endswith(".bak") else real(f, o))
    keepjson.write(p, {"x": 2})
    assert keepjson.read(p) == {"x": 2} and not keepjson._bak(p).exists()  # устаревшая копия не остаётся
    monkeypatch.setattr(keepjson.recfmt, "atomic_write_json", real)
    keepjson.write(p, {"x": 3})
    p.write_bytes(ZEROS)
    monkeypatch.setattr(keepjson.recfmt, "atomic_write_json", _full)
    assert keepjson.read(p) == {"x": 3}  # места нет, но данные читаются


def test_person_with_an_open_file_is_not_half_deleted():
    """Файл участника открыт: удаление отказывает целиком, участник остаётся в списке, повтор после закрытия проходит."""
    profiles.ensure_default()
    pid = profiles.create_profile("Анна")["id"]
    d = config.PROFILES_DIR / pid
    d.mkdir(parents=True, exist_ok=True)
    (d / "a.bin").write_bytes(b"1")
    if keepjson.recfmt.os.name == "nt":
        with open(d / "a.bin", "rb"):
            with pytest.raises(RuntimeError, match="используются"):
                profiles.delete_profile(pid)
        assert pid in {p["id"] for p in profiles.list_profiles()} and (d / "a.bin").exists()
    with open(keepjson._bak(config.PROFILES_INDEX), "rb"):  # вторая копия занята другой программой: действие всё равно проходит
        profiles.delete_profile(pid)
    assert pid not in {p["id"] for p in profiles.list_profiles()} and not d.exists() and not list(config.PROFILES_DIR.glob(".deleted-*"))


def _busy(monkeypatch, name):
    """Другая программа держит файл: ни заменить, ни удалить."""
    from pathlib import Path
    real, un = keepjson.recfmt.atomic_write_json, Path.unlink
    m = monkeypatch.context()
    c = m.__enter__()
    c.setattr(keepjson.recfmt, "atomic_write_json", lambda f, o: (_ for _ in ()).throw(keepjson.recfmt.WriterError("занят")) if f.name == name else real(f, o))
    c.setattr(Path, "unlink", lambda s, **k: (_ for _ in ()).throw(PermissionError(13, "занят")) if s.name == name else un(s, **k))
    return lambda: m.__exit__(None, None, None)


def test_withdrawn_consent_does_not_come_back(monkeypatch):
    profiles.ensure_default()
    pid = profiles.create_profile("Анна")["id"]
    profiles.set_consent(pid, True)
    free = _busy(monkeypatch, "profiles.json.bak")
    profiles.set_consent(pid, False)
    free()
    config.PROFILES_INDEX.write_bytes(ZEROS)  # чтений между отзывом и порчей не было
    assert not profiles.consent_ok(pid) and profiles.get_profile(pid)["name"] == "Анна"
    profiles.set_consent(pid, True)
    config.PROFILES_INDEX.write_bytes(ZEROS)
    assert profiles.consent_ok(pid)  # новая копия снова свежая


def test_late_second_copy_is_mended_by_reading(tmp_path, monkeypatch):
    p, bak = tmp_path / "a.json", tmp_path / "a.json.bak"
    keepjson.write(p, {"x": 1})
    free = _busy(monkeypatch, bak.name)
    keepjson.write(p, {"x": 2})
    assert keepjson.read(p) == {"x": 2} and json.loads(bak.read_text("utf-8")) == {"x": 1}
    free()
    monkeypatch.setattr(keepjson, "_later", {})
    assert keepjson.read(p) == {"x": 2} and json.loads(bak.read_text("utf-8")) == {"x": 2} and not keepjson._old(p).exists()
    p.write_text('{"x": 3}', "utf-8")  # так пишет прежняя версия программы: вторую копию она не знает
    assert keepjson.read(p) == {"x": 3} and json.loads(bak.read_text("utf-8")) == {"x": 3}


def _with_data(name="Анна"):
    pid = profiles.create_profile(name)["id"]
    f = config.PROFILES_DIR / pid / "sessions" / "a.bin"
    f.write_bytes(b"1")
    return pid, f


def test_failed_deletion_never_erases_data(monkeypatch):
    from pathlib import Path

    from eeg_studio import maintenance
    pid, f = _with_data()
    rename = Path.rename
    with monkeypatch.context() as m:
        m.setattr(keepjson.recfmt, "atomic_write_json", _full)
        m.setattr(Path, "rename", lambda s, t: (_ for _ in ()).throw(PermissionError(13, "занят")) if s.name.startswith(".deleted") else rename(s, t))
        with pytest.raises(OSError):
            profiles.delete_profile(pid)
    assert not f.exists()
    maintenance.clean_trash()
    assert f.read_bytes() == b"1" and pid in {p["id"] for p in profiles.list_profiles()}
    profiles.delete_profile(pid)
    maintenance.clean_trash()
    assert not f.parent.parent.exists() and not list(config.PROFILES_DIR.glob(".deleted-*"))


def test_power_loss_during_deletion_returns_the_folder():
    from eeg_studio import maintenance
    (pid, f), (other, g) = _with_data(), _with_data("Борис")
    for i in (pid, other):
        (config.PROFILES_DIR / i).rename(config.PROFILES_DIR / f".deleted-{i}-abc123")
    profiles.set_active(other)  # выбрали раньше, чем прошла уборка: данные на месте, а не пустая папка
    assert g.read_bytes() == b"1"
    f.parent.mkdir(parents=True)
    maintenance.clean_trash()
    assert f.read_bytes() == b"1" and not list(config.PROFILES_DIR.glob(".deleted-*"))


def test_lost_list_does_not_confirm_a_deletion():
    from eeg_studio import maintenance
    pid, f = _with_data()
    f.parent.parent.rename(config.PROFILES_DIR / f".deleted-{pid}-abc123")
    for p in (config.PROFILES_INDEX, keepjson._bak(config.PROFILES_INDEX)):
        p.write_bytes(ZEROS)
    maintenance.clean_trash()
    assert f.read_bytes() == b"1" and pid in {p["id"] for p in profiles.list_profiles()}
