"""P8 аудит безопасности (50): токен на всех маршрутах, JSON-only, обход путей, привязка к localhost, отсутствие исходящей сети и реального управления."""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
H = {"X-EEG-Token": "TESTTOKEN"}


@pytest.fixture
def client():
    from eeg_studio.app import create_app

    app = create_app(port=8765, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        c.app_ = app
        yield c


def _routes(app):
    out = []
    for r in app.routes:
        p = getattr(r, "path", "")
        if p.startswith("/api"):
            for m in getattr(r, "methods", set()) - {"HEAD", "OPTIONS"}:
                out.append((m, p))
    return out


def test_every_api_route_requires_token_and_json(client):
    rs = _routes(client.app_)
    assert len(rs) > 100
    for m, p in rs:
        url = re.sub(r"\{[^}]+\}", "x1", p)
        r = client.request(m, url, content=b"{}" if m != "GET" else None, headers={"content-type": "application/json"} if m != "GET" else {})
        assert r.status_code == 403, (m, p, r.status_code)  # без токена всегда отказ
    for m, p in rs:
        if m in ("POST", "PUT", "PATCH", "DELETE"):
            url = re.sub(r"\{[^}]+\}", "x1", p)
            r = client.request(m, url, content=b"a=1", headers={**H, "content-type": "text/plain"})
            assert r.status_code == 403, (m, p, r.status_code)  # тело не в JSON — отказ (защита от CSRF-форм)


def test_foreign_origin_and_host_rejected(client):
    assert client.get("/api/state", headers={**H, "Origin": "http://evil.example"}).status_code == 403
    assert client.get("/api/state", headers={**H, "Host": "evil.example"}).status_code == 403


@pytest.mark.parametrize("path", ["/api/assets/{x}/file", "/api/datasets/{x}/verify", "/api/reports/{x}", "/api/jobs/{x}"])
def test_ids_cannot_traverse(client, path):
    for bad in ("..%2f..%2fsecrets", "%2e%2e%2f%2e%2e%2fx", "a" * 300, "x/../../y"):
        r = client.get(path.format(x=bad), headers=H)
        assert r.status_code in (400, 404, 405), (path, bad, r.status_code)


def test_backup_names_and_import_paths_are_validated(client):
    for n in ("../x.zip", "..\\x.zip", "/etc/passwd.zip", "a.txt"):
        assert client.post("/api/backups/verify", headers=H, json={"name": n}).status_code == 404
        assert client.post("/api/backups/restore", headers=H, json={"name": n}).status_code == 409
    assert client.post("/api/import/edf", headers=H, json={"path": "C:/Windows/system.ini", "license": "cc0", "source": "x"}).status_code == 400
    assert client.post("/api/assets", headers=H, json={"data": "AAAA", "name": "x", "license": "own", "category": "c"}).status_code == 400


def test_server_binds_localhost_only():
    src = (ROOT / "eeg_studio" / "app.py").read_text(encoding="utf-8")
    from eeg_studio import config
    assert config.HOST == "127.0.0.1" and "0.0.0.0" not in src


def test_no_outbound_network_code_in_application():
    banned = re.compile(r"\b(requests\.|urllib\.request|http\.client|httpx\.(get|post|Client)|aiohttp|socket\.create_connection\(\(\"[a-z]|from_pretrained\((?!job)|snapshot_download)")
    for f in (ROOT / "eeg_studio").rglob("*.py"):
        t = f.read_text(encoding="utf-8")
        if f.name == "firmware.py":  # единственное исключение: см. test_firmware_downloads_only_pinned_official_files
            continue
        for m in banned.finditer(t):
            line = t[: m.start()].count("\n") + 1
            ctx = t.splitlines()[line - 1]
            assert "local_files_only" in t or "job[" in ctx, f"{f.name}:{line}: возможное обращение к сети: {ctx.strip()}"


def test_firmware_downloads_only_pinned_official_files():
    """Мастер прошивки скачивает ровно два файла: с официальных выпусков, с известными размером и суммой, другим адресам не доверяет."""
    from eeg_studio import firmware
    assert firmware.OFFICIAL["url"].startswith("https://github.com/upsidedownlabs/Chords-Arduino-Firmware/releases/download/")
    assert firmware.TOOL["url"].startswith("https://github.com/espressif/esptool/releases/download/")
    assert all(len(x["sha256"]) == 64 and x["size"] > 0 for x in (firmware.OFFICIAL, firmware.TOOL))
    src = (ROOT / "eeg_studio" / "firmware.py").read_text(encoding="utf-8")
    assert src.count("urlopen(") == 1 and 'h.hexdigest() != item["sha256"]' in src

def test_windows_backend_only_reachable_through_mapper_gates():
    """WindowsBackend создаётся только в ControlMapper при выполнении ВСЕХ условий; песочница, регрессия и нейросети его не используют."""
    users = [f.name for f in (ROOT / "eeg_studio").rglob("*.py") if "WindowsBackend" in f.read_text(encoding="utf-8") or "SendInput" in f.read_text(encoding="utf-8")]
    assert sorted(users) == ["actions.py", "mapper.py"]
    mp = (ROOT / "eeg_studio" / "control" / "mapper.py").read_text(encoding="utf-8")
    for gate in ("emergency_ok", "source_simulated", 'source_kind != "npg"', "hardware_verified", "source_live", "СИНТЕТИКА", "model_validated"):
        assert gate in mp, gate


def test_real_control_default_off_and_cannot_be_enabled_for_simulator(client):
    st = client.get("/api/control", headers=H).json() if client.get("/api/control", headers=H).status_code == 200 else client.get("/api/state", headers=H).json().get("control", {})
    assert st.get("real_enabled", False) is False
    assert client.get("/api/tracking", headers=H).json()["real_control_possible"] is False
    assert client.get("/api/sandbox", headers=H).json()["real"] is False


def test_blocked_flicker_stimuli_stay_blocked(client):
    for pid in ("p300", "ssvep", "tep"):
        assert client.post("/api/experiments/start", headers=H, json={"id": pid}).status_code == 403
        assert client.post(f"/api/studies/{pid}/run", headers=H, json={}).status_code == 403


def test_secrets_not_in_repo_tracked_files():
    import subprocess
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    assert not [f for f in files if f.startswith(("data/", ".venv", ".claude/")) or f.endswith((".npz", ".edf", ".joblib", ".pt", ".pkl", ".env"))]
    pat = re.compile(r"(api[_-]?key|secret|token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{24,}['\"]", re.I)
    for f in files:
        if f.endswith((".py", ".js", ".md", ".json", ".sh", ".ps1")) and not f.startswith("tests/"):
            try:
                t = (ROOT / f).read_text(encoding="utf-8")
            except Exception:
                continue
            assert not pat.search(t), f
