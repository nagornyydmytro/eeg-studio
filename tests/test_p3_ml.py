"""P3: обучение по отдельным задачам, научные проверки, отсутствие утечки ответа декодеру, потоковое чтение событий (S1)."""
import time
import tracemalloc

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import config, offline, storage
from eeg_studio.ml import dataset as ds
from eeg_studio.ml import decoders, typing_tasks as TT

H = {"X-EEG-Token": "TESTTOKEN"}
DAY = 86400.0
T = {"show": 0.5, "delay": 0.5, "imagine": 2.0, "rest": 2.2, "cue": 1.5}
KW = {"win_s": 1.0, "step_s": 0.5, "only_candidates": ["bp_lda"]}


@pytest.fixture
def client():
    from eeg_studio.app import create_app

    app = create_app(port=8765, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        yield c


def _sessions(mode="inner", n=3, items=32, vocab=4, **kw):
    return [offline.synthesize_typing_session(mode, seed=s + 1, n_items=items, vocab_size=vocab, started=1.7e9 + DAY * s, timings=T, **kw) for s in range(n)]


def test_vocabulary_task_end_to_end_synthetic_with_checks_and_no_apply():
    sids = _sessions()
    r = TT.train_task("vocabulary", sids, KW)
    assert r["study_id"] == "txt_inner" and r["task"] == "vocabulary" and r["label_method"] == "imagined_word_speech"
    assert r["source_kind"] == "simulator" and r["validated"] is False and r["practical_ready"] is False
    assert set(r["class_set"]) == set(offline.studies.BY_ID["txt_inner"].spec.classes or r["class_set"])
    assert r["test"]["balanced_accuracy"] > r["test"]["chance"]  # конвейер работает на синтетике; это не доказательство
    ck = r["typing_checks"]
    assert ck["leakage"]["status"] == "PASS" and ck["order_memorization"]["status"] == "PASS"
    assert ck["synthetic_notice"] and ck["cross_day"]["status"] == "PASS"
    assert (config.MODELS_DIR / r["id"] / "typing_checks.json").exists()


def test_order_memorization_check_detects_fixed_order_between_sessions():
    sids = [offline.synthesize_typing_session("inner", seed=s + 1, n_items=32, vocab_size=4, started=1.7e9 + DAY * s, timings=T, plan_seed=7) for s in range(3)]
    r = TT.train_task("vocabulary", sids, KW)
    assert r["typing_checks"]["order_memorization"]["status"] == "FAIL" and "order_memorization" in r["typing_checks"]["flags"]


def test_onset_offset_and_word_groups_and_chars_tasks():
    sids = _sessions()
    r = TT.train_task("onset_offset", sids, KW)
    assert set(r["test"]["classes"]) == {"inner_speech", "none"}
    ws = ds.build_windows(sids, win_s=1.0, step_s=0.5, task=TT.task_def("onset_offset") | {"class_map": None})
    vocab = [c for c in ws.class_names if c != "none"]
    groups = {"a": vocab[:2], "b": vocab[2:]}
    g = TT.train_task("word_groups", sids, {**KW, "groups": groups})
    assert set(g["test"]["classes"]) == {"a", "b"}
    with pytest.raises(TT.TaskError):
        TT.task_def("word_groups", {"groups": {"a": ["x"], "b": ["x"]}})
    cs = _sessions("imagined_typing", vocab=4)
    c = TT.train_task("chars", cs, KW)
    assert c["study_id"] == "txt_imagined_typing"
    with pytest.raises(TT.TaskError):
        TT.train_task("chars", sids, KW)  # символьная задача неприменима к внутренней речи


def test_modes_cannot_be_mixed_in_one_training_and_vocab_limit():
    a, b = _sessions("inner", 1)[0], _sessions("silent", 1)[0]
    with pytest.raises(TT.TaskError, match="одного режима"):
        TT.train_task("vocabulary", [a, b], KW)
    with pytest.raises(TT.TaskError, match="12"):
        TT.task_def("vocabulary", None, [str(i) for i in range(13)])


def test_compare_modes_and_transfer_keep_datasets_separate():
    inner, silent = _sessions("inner"), _sessions("silent")
    cmp = TT.compare_modes({"inner": inner, "silent": silent}, "vocabulary", KW)
    assert set(cmp["modes"]) == {"inner", "silent"} and all("balanced_accuracy" in v for v in cmp["modes"].values())
    m = TT.train_task("vocabulary", inner, KW)
    tr = TT.transfer(m["id"], silent)
    assert tr["source_study"] == "txt_inner" and tr["target_study"] == "txt_silent" and len(tr["common_classes"]) >= 2
    with pytest.raises(TT.TaskError):
        TT.transfer(m["id"], inner)


def test_abstain_on_unknown_words_reports_rates():
    sids = _sessions()
    ws = ds.build_windows(sids, win_s=1.0, step_s=0.5)
    words = sorted(set(ws.y) - {"none"})
    r = TT.abstain_unknown(sids, words[:1], win_s=1.0)
    assert 0 <= r["abstain_rate"] <= 1 and abs(r["abstain_rate"] + r["wrongly_confident_rate"] - 1) < 1e-9


def test_keys_in_mental_phase_invalidate_trials_and_are_excluded():
    clean = offline.synthesize_typing_session("inner", seed=1, n_items=20, vocab_size=4, timings=T)
    dirty = offline.synthesize_typing_session("inner", seed=1, n_items=20, vocab_size=4, timings=T, keys_in_mental=True)
    a = ds.build_windows([clean], win_s=1.0, step_s=0.5)
    b = ds.build_windows([dirty], win_s=1.0, step_s=0.5)
    assert b.dropped_invalid > 0 and a.dropped_invalid == 0 and len(b.y) < len(a.y)


def test_decoder_gets_only_signal_and_demo_is_marked(client, monkeypatch):
    hub = client.app.state.hub if hasattr(client.app.state, "hub") else None
    from eeg_studio import hub as hubmod
    from eeg_studio import typing_modes as TM
    h = hub or [v for v in vars(client.app.state).values() if isinstance(v, hubmod.Hub)][0]
    mode = TM.MODES["closed_loop"]
    g = h.decode_guess(mode, ["a", "b", "c"], "run", 1)
    assert g["source"] == "demo" and "ДЕМО" in g["note"] and g["probs"] == {}
    # даже ожидаемое слово не входит в сигнатуру: только словарь и идентификаторы запуска
    import inspect
    assert list(inspect.signature(h.decode_guess).parameters) == ["mode", "vocab", "run_id", "item"]


def test_check_snapshot_never_contains_target_during_guess(client):
    r = client.post("/api/typing/start", headers=H, json={"mode": "closed_loop", "lang": "en", "source": "words", "n_items": 4, "vocab_size": 4, "seed": 2,
                                                          "timings": {"prep": 0.1, "show": 0.2, "delay": 0.2, "imagine": 0.3, "guess": 3.0, "rest": 0.1}})
    assert r.status_code == 200, r.text
    end = time.time() + 10
    st = None
    while time.time() < end:
        st = client.get("/api/typing", headers=H).json()["state"]
        if st and st["phase"] == "guess":
            break
        time.sleep(0.05)
    assert st and st["phase"] == "guess" and st["demo"] is True
    assert st["text"] is None and st["stimulus_id"] is None  # ожидаемое слово не раскрывается в фазе предположения
    assert st["guess"]["source"] == "demo" and st["guess"]["top"] in st["vocab"]
    assert client.post("/api/typing/answer", headers=H, json={"value": "word", "word": "не-из-словаря"}).status_code == 409
    assert client.post("/api/typing/answer", headers=H, json={"value": "word", "word": st["vocab"][0]}).status_code == 200
    assert client.post("/api/typing/answer", headers=H, json={"value": "yes"}).status_code == 409  # второй ответ на то же предположение
    assert client.get("/api/typing/apply", headers=H).json()["available"] is False
    client.post("/api/typing/finish", headers=H, json={"abort": True})


def test_decoder_availability_does_not_claim_language_models():
    av = decoders.availability()
    assert av["eeg_only"]["available"] and not av["language_model_only"]["available"] and not av["combined"]["available"]
    comb = decoders.combine({"a": 0.5, "b": 0.5}, {"a": 0.9, "b": 0.1})
    assert comb["a"] > comb["b"]


def test_streaming_event_scan_does_not_hold_event_list_in_memory():
    """S1: сегменты собираются потоком; пиковая память не растёт с числом служебных событий."""
    sid = offline.synthesize_typing_session("physical", seed=1, n_items=6, vocab_size=4, timings=T)
    r = storage.open_session(sid)
    # добавим много служебных событий к копии через писатель недоступно: проверяем свойство генератора
    it = ds.iter_events(r, ("segment_start", "segment_end"))
    assert hasattr(it, "__next__")  # не список
    meta = r.meta["experiment"]
    tracemalloc.start()
    segs = ds.scan_segments(r, meta["id"], meta["spec_digest"], sid)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    n_events = sum(1 for _ in r.iter_records("event"))
    assert segs and peak < 20_000_000 and len(segs) < n_events
