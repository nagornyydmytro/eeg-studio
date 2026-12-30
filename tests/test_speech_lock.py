"""Опыты со слышимыми словами закрыты: студия не может подтвердить, что слово прозвучало (замечание ревью F1).
Отказ даёт сервер до начала записи и не зависит от голосов браузера."""
from __future__ import annotations

from dataclasses import replace

import pytest

from fastapi.testclient import TestClient

from eeg_studio import storage, studies  # noqa: F401  (studies регистрирует расширенные протоколы)
from eeg_studio.app import create_app
from eeg_studio.experiments import engine, library, library_bio, library_ext

SPEECH = ("aud_speech", "aud_imag_speech")


@pytest.fixture
def client():
    with TestClient(create_app(port=8765, kill_switch=False, token="TESTTOKEN"), base_url="http://127.0.0.1:8765", headers={"X-EEG-Token": "TESTTOKEN"}) as c:
        yield c


def _words(p) -> bool:
    return any(str(c.glyph).startswith("speech:") for c in p.classes)


def test_every_protocol_with_spoken_words_is_locked():
    found = {p.id: p for p in [*library_bio.CATALOG, *library.PROTOCOLS, *library_ext.EXTENDED] if _words(p)}
    assert set(found) == set(SPEECH)
    assert all(p.blocked and p.blocked_reason == library.SPEECH_LOCK for p in found.values())


@pytest.mark.parametrize("pid", SPEECH)
def test_engine_refuses_even_without_the_catalogue_flag(pid):
    for p in (library.BY_ID[pid], replace(library.BY_ID[pid], blocked=False, blocked_reason="")):
        with pytest.raises(PermissionError, match="прозвучало"):
            engine.Runner(p, lambda ev: None)


@pytest.mark.parametrize("pid", SPEECH)
def test_server_refuses_before_anything_is_recorded(client, pid):
    before = len(storage.list_sessions())
    r = client.post("/api/experiments/start", json={"id": pid, "record": True})
    assert r.status_code == 403 and "прозвучало" in r.json()["detail"]
    assert len(storage.list_sessions()) == before
    assert client.get("/api/state").json().get("recording") in (None, False)
