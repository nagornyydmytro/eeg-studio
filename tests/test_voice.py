"""Озвучка: реестр фраз, кэш, отсутствие повторных запросов, квота, паспорт записи и журнал воспроизведения. ElevenLabs здесь подменён."""
from __future__ import annotations

import json
import sys
import re
import time

import numpy as np
import pytest

from eeg_studio import analysis, config, events, voice
from eeg_studio.experiments import library, library_bio
from tests.test_profiles import _client, _hdr

sys.path.insert(0, str(config.ROOT / "scripts"))
import voice_generate as G  # noqa: E402

CFG = {"voice_id": "v", "voice": "Тест", "model": "m", "settings": {"speed": 1.0}, "cue_settings": {}}


def pcm(sec=0.8):
    t = np.arange(int(sec * 24000)) / 24000
    x = np.concatenate([np.zeros(4800), 0.3 * np.sin(2 * np.pi * 200 * t), np.zeros(9600)])
    return (x * 32767).astype("<i2").tobytes()


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(G.time, "sleep", lambda s: None)
    calls = []
    sub = {"tier": "free", "character_count": 0, "character_limit": 20000, "max_credit_limit_extension": 0, "can_extend_character_limit": False,
           "current_overage": {"amount": "0"}, "has_open_invoices": False}

    def call(path, body=None):
        calls.append((path, body))
        return json.dumps(sub).encode() if "subscription" in path else pcm()
    monkeypatch.setattr(G, "call", call)
    G.save("manifest.json", {"config": CFG})
    return calls, sub


def tts(calls):
    return [b for p, b in calls if "text-to-speech" in p]


def test_registry_covers_every_spoken_text_and_nothing_personal():
    f = {(x["kind"], x["text"]) for x in voice.phrases()}
    for p in library_bio.CATALOG:
        if voice.cueable(p):
            assert ("instruction", p.instruction) in f
            assert p.task or all((("cue", c.cue) in f) == (p.paradigm != "imagery") or p.paradigm == "imagery" for c in p.classes)  # в заданиях с ответами голос молчит
    assert not any("aep" in x["used"] for x in voice.phrases())  # звук — стимул
    assert all(not set("«»×") & set(x["say"]) or x["say"] in voice.SPEECH.values() for x in voice.phrases())  # в ручных заменах кавычки задают паузу


def test_generates_once_then_never_calls_the_service_again(service):
    calls, _ = service
    r = G.generate(lambda t: None)
    n = len(tts(calls))
    assert r["left"] == 0 and n == len({(b["text"]) for b in tts(calls)}) and not voice.plan()["missing"]
    calls.clear()
    assert G.generate(lambda t: None)["made"] == 0 and calls == []  # даже квота не запрашивается


def test_new_and_changed_phrases_are_detected(service, monkeypatch):
    calls, _ = service
    G.generate(lambda t: None)
    calls.clear()
    p = library.Protocol("voice_new", "basic", "Новый", "", "Совсем новая инструкция.", [library.ClassDef("a", "А", "Новая команда")], ["Oz"])
    monkeypatch.setattr(library_bio, "CATALOG", [*library_bio.CATALOG, p])
    assert {i["say"] for i in voice.plan()["missing"]} == {"Совсем новая инструкция.", "Новая команда."}
    G.generate(lambda t: None)
    assert {b["text"] for b in tts(calls)} == {"Совсем новая инструкция.", "Новая команда."}
    G.save("manifest.json", {**voice.manifest(), "config": {**CFG, "voice_id": "other"}})
    assert not voice.plan()["ready"]  # другой голос — другой ключ кэша


def test_quota_is_never_exceeded_and_queue_is_kept(service):
    calls, sub = service
    sub["character_count"] = 20000 - G.RESERVE - 50
    r = G.generate(lambda t: None)
    assert sum(len(b["text"]) for b in tts(calls)) <= 50 and r["left"] > 0
    assert len(json.loads((voice.root() / "queue.json").read_text("utf-8"))["missing"]) == r["left"]


@pytest.mark.parametrize("bad", [{"tier": "creator"}, {"tier": "payg", "max_credit_limit_extension": None}, {"tier": "payg", "can_extend_character_limit": None}, {"can_extend_character_limit": True}, {"max_credit_limit_extension": "unlimited"}, {"has_open_invoices": True}, {"current_overage": {"amount": "0.5"}}])
def test_possible_paid_usage_stops_generation(service, bad):
    calls, sub = service
    sub.update(bad)
    with pytest.raises(G.VoiceError, match="платные"):
        G.generate(lambda t: None)
    assert not tts(calls)


def test_silence_is_trimmed_so_start_time_is_exact():
    _, dur = G.to_wav(pcm(0.8))
    assert 0.8 <= dur <= 0.9


def test_long_command_moves_the_analysed_part():
    exp = {"overrides": {"voice_cues": True}, "voice": {"cue_end_s": 2.19}}
    assert voice.skip_s(exp, 2.0) == pytest.approx(2.69) and voice.skip_s({"overrides": {"voice_cues": True}}, 2.0) == 2.0 and voice.skip_s({}, 2.0) == 0
    assert analysis.voice is voice


def test_playback_event_needs_matching_segment_and_known_fields():
    g = events.EventGate()
    issued = {"e1": {"run_id": "r", "phase": "cue", "trial": 0, "mono_ns": 1, "acked": False}}
    raw = {"kind": "voice_ack", "run_id": "r", "ref_event_id": "e1", "phase": "cue", "trial": 0, "label_source": "system", "provenance": "system", "source_role": "studio_ui",
           "payload": {"key": "ab12", "status": "played", "planned_ms": 220, "late_ms": 4, "dur_ms": 900}, "client": {"visibility": "visible"}}
    kw = dict(run_id="r", profile_id="p", recorder_active=True, stream_epoch=0, server_now_ns=time.monotonic_ns(), client_to_server_ns=lambda *a: None, allow_typing=False, origin="client", issued=issued)
    ev = g.check(raw, **kw)
    assert ev["payload"]["late_ms"] == 4 and not issued["e1"]["acked"]  # подтверждение показа остаётся отдельным
    for ch in ({"trial": 1}, {"ref_event_id": "zz"}, {"payload": {**raw["payload"], "text": "x"}}, {"payload": {**raw["payload"], "status": "?"}}):
        with pytest.raises(events.EventRejected):
            g.check({**raw, **ch}, **kw)


def test_api_serves_files_and_extends_preparation(service):
    G.generate(lambda t: None)
    c, app = _client()
    with c:
        v = c.get("/api/voice", headers=_hdr()).json()
        k = next(iter(v["ready"].values()))["key"]
        r = c.get(f"/api/voice/file/{k}", headers=_hdr())
        assert r.status_code == 200 and r.content[:4] == b"RIFF" and c.get(f"/api/voice/file/{k}").status_code == 403
        assert c.get("/api/voice/file/..%2Fmanifest", headers=_hdr()).status_code == 404
        t = time.time()
        while not app.state.hub.live and time.time() - t < 5:
            time.sleep(0.05)
        s = c.post("/api/experiments/start", json={"id": "eyes_oc", "overrides": {"voice_cues": True, "trials_per_class": 1}, "record": True}, headers=_hdr())
        assert s.status_code == 200, s.text
        hub = app.state.hub
        assert hub.runner.segments[0].dur >= voice.PREP_LEAD_S + 0.8 * 2 + 0.3 and hub.recorder.meta["experiment"]["voice"]["cue_end_s"] > 1
        c.post("/api/experiments/stop", json={}, headers=_hdr())
        with pytest.MonkeyPatch.context() as mp:  # окно запуска всегда присылает длительность: обычная продлевается под длинную команду, выбранная вручную нет
            mp.setattr(voice, "extended", lambda p, s: {"cue_s": 5.7})
            for sent, want in ((4.0, 5.7), (3.0, 3.0)):
                t = time.time()
                while c.get("/api/state", headers=_hdr()).json().get("recording") and time.time() - t < 8:  # запись закрывается сразу после остановки
                    time.sleep(0.1)
                s = c.post("/api/experiments/start", json={"id": "mi_lr", "overrides": {"voice_cues": True, "trials_per_class": 1, "cue_s": sent}, "record": True}, headers=_hdr())
                assert s.status_code == 200, s.text
                assert next(x for x in hub.runner.segments if x.phase == "cue").dur == want
                c.post("/api/experiments/stop", json={}, headers=_hdr())


def test_spoken_overrides_belong_to_real_phrases_and_mark_stress():
    texts = {f["text"].rstrip(".") for f in voice.phrases()}
    assert {t.rstrip(".") for t in voice.SPEECH} <= texts  # текст на экране изменился — замена не должна молча потеряться
    assert voice.spoken("Левая рука") == "Ле\u0301вая рука." and voice.spoken("Моргните") == "Моргни\u0301те." and "ноутбу\u0301к" in voice.spoken("Выключите ноутбук")


def test_every_command_says_what_to_do():
    cues = {c.cue for p in library_bio.CATALOG if voice.cueable(p) and p.paradigm != "imagery" and not p.task for c in p.classes}
    assert all(re.search(r"(йте|ите|ьте|тесь|ьтесь)\b|^Взгляд ", c) for c in cues), cues


def test_no_command_without_an_object():
    """«Смотрите», «Представляйте», «Сожмите» без слова «что» непонятны посреди записи."""
    bare = {"Смотрите", "Представляйте", "Сожмите", "Сжимайте", "Готовьтесь", "Вспоминайте", "Влево", "Вправо", "Вверх", "Вниз", "Сжимайте кисть"}
    cues = {c.cue for p in library_bio.CATALOG if voice.cueable(p) and p.paradigm != "imagery" and not p.task for c in p.classes}
    assert not cues & bare


def test_preparation_leaves_time_for_the_windows_voice(service):
    p = next(p for p in library_bio.CATALOG if p.id == "mi_lr")
    ov, _ = voice.fit(p, {"voice_cues": True})
    assert ov["prep_s"] >= voice.PREP_LEAD_S + 1.3 + 0.3 + 0.5 + 0.075 * len(p.instruction) + 0.5 > p.prep_s  # то же условие, что в cues.js


def test_long_command_extends_the_stage():
    by = {p.id: p for p in library_bio.CATALOG}
    p = by["mi_lr"]
    e = voice.extended(p, {"cue_end_s": 3.26})
    assert e["cue_s"] - 3.76 == pytest.approx(p.cue_s - 0.5, abs=0.06) and e["rest_s"] == p.rest_s + 1.5  # заданию остаётся столько же, сколько без голоса
    assert voice.extended(by["alpha_eyes"], {"cue_end_s": 1.4}) == {} and voice.extended(by["blink"], {"cue_end_s": 1.4}) == {} and voice.extended(p, {"cue_end_s": None}) == {}


def test_windows_voice_length_is_estimated_when_there_is_no_file():
    p = next(p for p in library_bio.CATALOG if p.id == "mi_lr")
    assert voice.stamp(p)["cue_end_s"] > 3
