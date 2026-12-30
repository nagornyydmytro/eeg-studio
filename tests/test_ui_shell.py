"""Оболочка интерфейса: свежие файлы после обновления, сводка участника, карта экранов."""
from __future__ import annotations

import re

from fastapi.testclient import TestClient

from eeg_studio import config, profiles
from eeg_studio.app import create_app

HDR = {"X-EEG-Token": "t"}


def client() -> TestClient:
    return TestClient(create_app(port=8765, kill_switch=False, token="t"), base_url="http://127.0.0.1:8765")


def test_page_asks_for_fresh_files_and_unique_screens():
    with client() as c:
        html = c.get("/").text
        links = re.findall(r'(?:src|href)="(/static/[^"]+\.(?:js|css)[^"]*)"', html)
        assert len(links) > 20 and all(re.search(r"\?v=[0-9a-f]{12}$", x) for x in links)
        r = c.get(links[0])
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
        views, targets = re.findall(r'id="view-([a-z]+)"', html), re.findall(r'data-view="([a-z]+)"', html)
        assert len(views) == len(set(views)) and set(targets) == set(views)  # до каждого экрана есть путь, мёртвых ссылок нет
        assert c.get("/api/about", headers=HDR).json()["data_dir"] == str(config.DATA_DIR.resolve())


def test_profile_summary_counts_without_switching():
    with client() as c:
        me, other = profiles.active_id(), profiles.create_profile("Сводка")["id"]
        s = config.PROFILES_DIR / other / "sessions" / "s1"
        s.mkdir(parents=True)
        (s / "meta.json").write_text("{}", "utf-8")
        d = c.get(f"/api/profiles/{other}/summary", headers=HDR).json()
        assert (d["sessions"], d["models"], d["bytes"]) == (1, 0, 2) and d["last"]
        assert profiles.active_id() == me
        assert c.get("/api/profiles/net-takogo/summary", headers=HDR).status_code == 404
