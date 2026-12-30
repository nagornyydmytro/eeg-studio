"""P3 Neural Typing (18–22): корпуса, режимы, разметка, согласие, клавиатура только в поле студии, возобновление, микрофон."""
import json
import time

import pytest
from fastapi.testclient import TestClient

from eeg_studio import config, storage, studies
from eeg_studio import typing_lab as TL, typing_modes as TM

H = {"X-EEG-Token": "TESTTOKEN"}


@pytest.fixture
def client():
    from eeg_studio.app import create_app

    app = create_app(port=8765, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        yield c


def _key(run_id, i, code, ch=None, kind="key_down"):
    pl = {"code": code, "field_id": TL.FIELD_ID}
    if ch is not None:
        pl["ch"] = ch
    return {"kind": kind, "run_id": run_id, "event_id": f"k{i}{kind[4:]}", "label_source": "physical_action", "provenance": "observed",
            "source_role": "studio_text_field", "focused": True, "payload": pl}


def _wait_state(client, pred, t=8.0):
    end = time.time() + t
    while time.time() < end:
        st = client.get("/api/typing", headers=H).json()["state"]
        if st and pred(st):
            return st
        time.sleep(0.05)
    raise AssertionError("состояние не достигнуто")


def _events(sid):
    meta, raw, ev = storage.load_session(sid)
    return meta, ev


def test_ten_modes_are_distinct_studies_with_unique_identity():
    assert len(TM.MODES) == 10
    ids = {m.study_id for m in TM.MODES.values()}
    assert len(ids) == 10 and all(i in studies.BY_ID for i in ids)
    digs = {studies.BY_ID[i].spec.digest() for i in ids}
    assert len(digs) == 10
    methods = {m.method for m in TM.MODES.values()}
    assert len(methods) == 10


def test_physical_typing_records_keys_and_labels(client):
    r = client.post("/api/typing/start", headers=H, json={"mode": "physical", "lang": "en", "source": "words", "n_items": 4, "vocab_size": 4,
                                                          "seed": 1, "store_text": True, "timings": {"prep": 0.1}})
    assert r.status_code == 200, r.text
    run = client.get("/api/typing", headers=H).json()
    st = _wait_state(client, lambda s: s["phase"] == "typing" and s.get("text"))
    assert st["field_id"] == TL.FIELD_ID
    rid = client.get("/api/state", headers=H).json()["recording"]["run_id"] if "recording" in client.get("/api/state", headers=H).json() else None
    assert rid
    n = 0
    for item in range(4):
        st = _wait_state(client, lambda s: s["phase"] == "typing" and s.get("text") and s["item"] == item)
        for j, c in enumerate(st["text"]):
            n += 1
            code = "Space" if c == " " else "Key" + c.upper()
            assert client.post("/api/events", headers=H, json=_key(rid, n, code, c)).status_code == 200
            # в конце текста нужен ввод одного неверного и исправление
    time.sleep(0.4)
    fin = client.get("/api/typing", headers=H).json()
    assert fin["last"]["status"] == "finished", fin["last"]
    sid = fin["last"]["session"]["id"]
    meta, ev = _events(sid)
    kinds = {e["kind"] for e in ev}
    assert {"stimulus_shown", "key_down", "char_typed", "word_start", "word_end", "segment_start", "segment_end"} <= kinds
    assert meta["experiment"]["study_id"] == "txt_physical" and meta["experiment"]["store_text"] is True
    assert all(e.get("label_source") for e in ev if e["kind"] in ("char_typed", "word_start"))


import base64
AUD = {"mime": "audio/webm", "data": base64.b64encode(b"x" * 100).decode()}
FAST = {"prep": 0.1, "show": 0.2, "delay": 0.2, "imagine": 0.4, "rest": 0.1, "cue": 0.3, "typing": 1.5, "guess": 0.5, "confirm": 0.5}


def _start(client, mode, **kw):
    t = time.time()
    while not client.app.state.hub.live and time.time() - t < 10:  # на загруженном компьютере поток оживает не сразу
        time.sleep(0.05)
    body = {"mode": mode, "lang": "en", "source": "words", "n_items": 4, "vocab_size": 4, "seed": 3, "timings": FAST, **kw}
    r = client.post("/api/typing/start", headers=H, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _rid(client):
    return client.get("/api/state", headers=H).json()["recording"]["run_id"]


def _finish_wait(client, t=90.0):  # номинал исследования ~11 с (таймлайн FAST); запас на нагрузку, возврат сразу по завершению
    end = time.time() + t
    while time.time() < end:
        d = client.get("/api/typing", headers=H).json()
        if d["last"] and d["state"] is None or (d["state"] and d["state"]["status"] in ("finished", "aborted")):
            if d["last"]:
                return d["last"]
        time.sleep(0.1)
    raise AssertionError("не завершилось")


def test_keys_rejected_without_session_and_from_other_roles(client):
    r = client.post("/api/events", headers=H, json=_key("r", 1, "KeyA", "a"))
    assert r.status_code in (400, 409)
    _start(client, "physical", n_items=4)
    rid = _rid(client)
    _wait_state(client, lambda s: s["phase"] == "typing")
    bad = _key(rid, 2, "KeyA", "a")
    bad["source_role"] = "studio_ui"
    assert client.post("/api/events", headers=H, json=bad).status_code == 400  # не поле студии: глобального перехвата нет
    bad = _key(rid, 3, "KeyA", "a")
    bad["focused"] = False
    assert client.post("/api/events", headers=H, json=bad).status_code == 400
    client.post("/api/typing/finish", headers=H, json={"abort": True})
    _finish_wait(client)
    assert client.post("/api/events", headers=H, json=_key(rid, 4, "KeyA", "a")).status_code in (400, 409)  # после исследования клавиши не принимаются


def test_typed_chars_stored_only_with_consent_and_corrections_recorded(client):
    for consent in (False, True):
        _start(client, "physical", n_items=4, store_text=consent)
        rid = _rid(client)
        st = _wait_state(client, lambda s: s["phase"] == "typing" and s.get("text"))
        txt = st["text"]
        n = 100 if consent else 0
        seq = [("KeyZ", "z"), ("Backspace", None)] + [("Space" if c == " " else "Key" + c.upper(), c) for c in txt]
        for code, ch in seq:
            n += 1
            assert client.post("/api/events", headers=H, json=_key(rid, n, code, ch)).status_code == 200
        client.post("/api/typing/finish", headers=H, json={"abort": False})
        sid = _finish_wait(client)["session"]["id"]
        meta, ev = _events(sid)
        typed = [e for e in ev if e["kind"] == "char_typed"]
        assert typed and any(e["kind"] == "char_correction" for e in ev)
        assert any(e["kind"] == "char_typed" and e["payload"]["ok"] is False for e in ev)  # неверный символ записан как ошибка
        has_ch = any("ch" in (e.get("payload") or {}) for e in ev if e["kind"] in ("char_typed", "key_down"))
        assert has_ch is consent
        assert meta["experiment"]["store_text"] is consent
        time.sleep(0.2)


def test_inner_speech_hides_word_after_show_and_labels_imagine_phase(client):
    _start(client, "inner", n_items=4)
    seen = {}
    end = time.time() + 10
    while time.time() < end:
        st = client.get("/api/typing", headers=H).json()["state"]
        if st:
            seen.setdefault(st["phase"], []).append(st.get("text"))
            if st["status"] == "finished":
                break
        time.sleep(0.05)
    d = _finish_wait(client)
    assert any(t for t in seen.get("show", []))
    for ph in ("delay", "imagine"):
        assert all(t is None for t in seen.get(ph, [None]))  # текст скрыт, класс не раскрывается
    meta, ev = _events(d["session"]["id"])
    segs = [e for e in ev if e["kind"] == "segment_start"]
    assert {e["phase"] for e in segs} >= {"show", "delay", "imagine", "rest"}
    im = [e for e in segs if e["phase"] == "imagine"]
    assert im and all(e["label_source"] == "instructed_mental" and e["label_method"] == "imagined_word_speech" for e in im)
    assert all(e["study_id"] == "txt_inner" for e in segs)
    from eeg_studio.ml import dataset as ds
    ws = ds.build_windows([d["session"]["id"]], win_s=0.3, step_s=0.1, skip_cue_s=0.0, skip_rest_s=0.0)
    assert set(ws.y) - {"none"} <= set(meta["experiment"]["classes"])


def test_pause_resume_finish_and_interrupted_recovery(client):
    _start(client, "silent", n_items=6)
    time.sleep(0.4)
    assert client.post("/api/typing/pause", headers=H, json={"on": True}).status_code == 200
    _wait_state(client, lambda s: s["status"] == "paused")
    item = client.get("/api/typing", headers=H).json()["state"]["item"]
    time.sleep(0.8)
    assert client.get("/api/typing", headers=H).json()["state"]["item"] <= item + 1  # на паузе элементы не идут
    assert client.post("/api/typing/pause", headers=H, json={"on": False}).status_code == 200
    _wait_state(client, lambda s: s["status"] == "running")
    client.post("/api/typing/finish", headers=H, json={"abort": True})
    last = _finish_wait(client)
    assert last["status"] == "aborted"
    runs = client.get("/api/typing", headers=H).json()["runs"]
    run = next(r for r in runs if r["run_id"] == last["run_id"])
    assert run["status"] == "aborted" and run["next_item"] < 6
    meta1 = storage.open_session(last["session"]["id"]).meta
    r = client.post("/api/typing/start", headers=H, json={"mode": "silent", "resume_run": last["run_id"], "timings": FAST})
    assert r.status_code == 200, r.text
    assert r.json()["item"] == run["next_item"]
    last2 = _finish_wait(client)
    assert last2["status"] == "finished"
    meta2 = storage.open_session(last2["session"]["id"]).meta
    assert meta2["experiment"]["resume_of"] == last["session"]["id"] and meta2["experiment"]["plan_digest"] == meta1["experiment"]["plan_digest"]
    assert client.post("/api/typing/start", headers=H, json={"mode": "silent", "resume_run": last["run_id"]}).status_code == 400  # уже завершено
    # разное содержимое: режим нельзя подменить при продолжении
    assert client.post("/api/typing/start", headers=H, json={"mode": "inner", "resume_run": last["run_id"]}).status_code == 400


def test_microphone_off_by_default_and_refused_outside_overt_study(client):
    assert client.post("/api/typing/audio", headers=H, json=AUD).status_code == 409
    _start(client, "inner", n_items=4, microphone=True)  # микрофон допустим только в «Чтении вслух»
    assert client.post("/api/typing/audio", headers=H, json=AUD).status_code == 409
    client.post("/api/typing/finish", headers=H, json={"abort": True})
    _finish_wait(client)
    _start(client, "overt", n_items=4)  # без включения микрофон выключен
    assert client.post("/api/typing/audio", headers=H, json=AUD).status_code == 409
    client.post("/api/typing/finish", headers=H, json={"abort": True})
    _finish_wait(client)
    _start(client, "overt", n_items=4, microphone=True)
    r = client.post("/api/typing/audio", headers=H, json=AUD)
    assert r.status_code == 200
    assert client.post("/api/typing/audio", headers=H, json={**AUD, "mime": "text/plain"}).status_code == 400
    last = _finish_wait(client)
    d = config.SESSIONS_DIR / last["session"]["id"] / "audio"
    idx = json.loads((d / "audio_index.json").read_text("utf-8"))
    assert idx["timing_precision"] == "approximate" and idx["chunks"]
    assert idx["transcription"] != "ok"  # модели нет — исследование работает без неё
    meta = storage.open_session(last["session"]["id"]).meta
    assert meta["experiment"]["microphone"] is True
    # после исследования звук не принимается
    assert client.post("/api/typing/audio", headers=H, json=AUD).status_code == 409


def test_custom_corpus_validation_and_profile_isolation(client):
    ok = "Тихий вечер над рекой. Мы долго шли по дороге и слушали птиц. Ветер приносил запах дождя и влажной земли. Город был далеко."
    r = client.post("/api/typing/corpora", headers=H, json={"name": "мой", "lang": "ru", "text": ok})
    assert r.status_code == 200, r.text
    cid = r.json()["id"]
    assert client.post("/api/typing/corpora", headers=H, json={"name": "x", "lang": "en", "text": ok}).status_code == 400  # алфавит не совпадает
    assert client.post("/api/typing/corpora", headers=H, json={"name": "x", "lang": "ru", "text": "коротко"}).status_code == 400
    assert any(c["id"] == cid for c in client.get("/api/typing", headers=H).json()["corpora"])
    p = TL.make_plan("silent", "ru", "custom", n_items=8, seed=1, vocab_size=4, corpus_id=cid)
    assert p.corpus == cid and all(w in ok.lower() for w in p.vocab)
    pr = client.post("/api/profiles", headers=H, json={"name": "Другой"})
    assert pr.status_code == 200, pr.text
    first = config.ACTIVE_PROFILE_ID
    pid = pr.json().get("id") or pr.json()["profile"]["id"]
    assert client.post("/api/profiles/switch", headers=H, json={"id": pid}).status_code == 200
    assert not any(c["id"] == cid for c in client.get("/api/typing", headers=H).json()["corpora"])  # корпус принадлежит профилю
    client.post("/api/profiles/switch", headers=H, json={"id": first})
    assert any(c["id"] == cid for c in client.get("/api/typing", headers=H).json()["corpora"])


def test_plan_order_is_balanced_unique_per_seed_and_languages():
    for lang in ("ru", "uk", "en"):
        a = TL.make_plan("inner", lang, "words", n_items=24, seed=1, vocab_size=4)
        b = TL.make_plan("inner", lang, "words", n_items=24, seed=2, vocab_size=4)
        assert a.vocab == b.vocab and a.vocab_digest == b.vocab_digest  # словарь общий для сеансов
        assert a.digest != b.digest and TL.order_correlation(a, b) < 0.7  # порядок меняется
        cl = [i["class_id"] for i in a.items]
        assert all(cl.count(w) == 6 for w in a.vocab) and all(x != y for x, y in zip(cl, cl[1:]))
    for src in ("sentences", "text"):
        assert TL.make_plan("physical", "uk", src, n_items=6, seed=1).items[0]["text"]
    with pytest.raises(TL.TypingError):
        TL.make_plan("inner", "de", "words")
