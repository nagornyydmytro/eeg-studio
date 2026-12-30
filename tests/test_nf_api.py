"""Нейрофидбэк: защита запросов живого экрана."""
from fastapi.testclient import TestClient

from eeg_studio.app import create_app


def test_live_screen_requests_are_guarded_and_open_nothing_else():
    app = create_app(port=8765, kill_switch=False, token="t")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        assert c.get("/api/nf/state").status_code in (401, 403)
        h = {"X-EEG-Token": "t", "Origin": "http://127.0.0.1:8765"}
        s = c.get("/api/nf/state", headers=h).json()
        assert s["next"] == "calib" and s["attempt"] == 1 and not s["checks"]
        for what in ("чужое", "own"):  # own: подбора ещё не было. Ответ — причина отказа, а не «неверный запрос»: иначе кнопка не работает никогда
            r = c.post("/api/nf/demo", json={"what": what}, headers=h)
            assert r.status_code in (400, 409, 428) and "request" not in r.text, r.text
        assert "request" not in c.post("/api/nf/sim", json={"on": True}, headers=h).text
        assert c.post("/api/nf/stop", json={}, headers=h).status_code == 200
        assert next(q for q in c.get("/api/playground", headers=h).json()["sources"] if q["id"] == "mind")["locked"]
        assert not c.get("/api/control/state", headers=h).json()["real_enabled"]


def test_board_results_stay_visible_while_the_board_is_off(monkeypatch):
    """Дефект: без платы экран просил подбор заново, потому что смотрел на записи фонового симулятора."""
    from eeg_studio import nf_lab
    made = lambda montage, kind: {"montage": montage, "source_kind": kind, "calib": {"session": "s"} if kind == "device" else None, "checks": [], "next": "check" if kind == "device" else "calib"}
    monkeypatch.setattr(nf_lab, "state", made)
    with TestClient(create_app(port=8765, kill_switch=False, token="t"), base_url="http://127.0.0.1:8765") as c:
        s = c.get("/api/nf/state", headers={"X-EEG-Token": "t"}).json()
        assert s["source_kind"] == "device" and s["next"] == "check" and not s["ready"]
