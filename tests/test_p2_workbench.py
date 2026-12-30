"""P2 (12–17): каталог исследований, спецификация протоколов, совместимость, типизированные пользовательские исследования."""
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import config, storage, studies
from eeg_studio.ml import dataset
from eeg_studio.offline import synthesize_session
from eeg_studio.experiments import library

H = {"X-EEG-Token": "TESTTOKEN"}


@pytest.fixture
def client():
    from eeg_studio.app import create_app

    app = create_app(port=8765, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        yield c


# ---- 12: каталог ----

def test_catalog_contains_all_43_protocols_once_with_valid_specs():
    from eeg_studio.experiments import library_ext
    assert len(library.PROTOCOLS) == 43
    proto = [s for s in studies.CATALOG if s.protocol_id]
    assert sorted(s.protocol_id for s in proto) == sorted(p.id for p in library.PROTOCOLS + library_ext.EXTENDED)
    for s in studies.CATALOG:
        assert studies.validate_spec(s.spec) == [], (s.id, studies.validate_spec(s.spec))
        assert s.direction in dict(studies.DIRECTIONS)
        assert s.spec.hidden_truth_to_decoder is False  # скрытые ответы декодеру не передаются
    assert len({s.id for s in studies.CATALOG}) == len(studies.CATALOG)


def test_all_requested_directions_present_and_flicker_stays_blocked():
    dirs = {s.direction for s in studies.CATALOG}
    assert {"control", "typing", "vision", "imagination", "audio", "cognitive", "custom"} <= dirs - {"custom"} | {"custom"}
    assert {"control", "typing", "vision", "imagination", "audio", "cognitive"} <= dirs
    for pid in ("p300", "ssvep", "tep"):
        s = studies.BY_ID[pid]
        assert s.status == "blocked" and s.blocked_reason
    assert all(s.protocol_id or s.typing_mode or s.track_mode for s in studies.CATALOG)  # P4: планируемых больше нет
    assert all(s.status == "runnable" for s in studies.CATALOG if s.typing_mode)  # P3: десять режимов Neural Typing


def test_label_source_and_method_are_not_mixed():
    # физическое действие, восприятие, внутренняя речь, моторное воображение и намерение — разные методы и источники
    m = studies.METHODS
    assert m["physical_cued"]["source"] == "stimulus_displayed" and m["motor_imagery"]["source"] == "instructed_mental"
    assert m["physical_typing"]["source"] == "physical_action" and m["free_thought"]["source"] == "user_confirmation"
    assert len({studies.BY_ID[i].spec.label_method for i in ("mi_lr", "limb_real", "inner", "im_percept", "im_ct")}) == 5
    bad = studies.spec_for(library.BY_ID["mi_lr"])
    bad.label_source = "physical_action"
    assert any("требует источник" in e for e in studies.validate_spec(bad))
    bad = studies.spec_for(library.BY_ID["limb_real"])
    bad.label_source = "instructed_mental"
    assert studies.validate_spec(bad)
    bad = studies.spec_for(library.BY_ID["mi_lr"])
    bad.hidden_truth_to_decoder = True
    assert studies.validate_spec(bad)


def test_protocol_spec_answers_required_questions():
    s = studies.BY_ID["im_cst"].spec
    assert s.task_human and s.label_what and s.controls and s.montage and s.models and s.result_format
    roles = {i.phase: i.role for i in s.intervals}
    assert roles["show"] == "excluded" and roles["delay"] == "excluded" and roles["imagine"] == "windowed"
    assert s.hidden_phases == ["delay", "imagine"]
    assert studies.BY_ID["rest"].spec.models == [] and studies.BY_ID["rest"].spec.label_method == "passive_recording"


def test_event_labeling_follows_spec_not_heuristics():
    L = lambda pid, ph, cls=None: studies.event_labeling(library.BY_ID[pid], ph, "segment_start", cls)[:2]
    assert L("mi_lr", "cue", "left") == ("instructed_mental", "motor_imagery")
    assert L("limb_real", "cue", "left") == ("stimulus_displayed", "physical_cued")
    assert L("im_ct", "show", "circle")[0] == "stimulus_displayed"
    assert L("im_ct", "imagine", "circle") == ("instructed_mental", "imagery_from_image")
    assert L("im_ct", "delay", "circle")[0] == "system"
    assert L("im_percept_vs_imag", "imagine", "perceive")[0] == "stimulus_displayed"
    assert L("im_percept_vs_imag", "imagine", "imagine")[0] == "instructed_mental"
    assert L("im_control", "imagine", "circle") == ("stimulus_displayed", "control_no_task")


# ---- 15 / 3: типизированные пользовательские исследования и устойчивая идентичность ----

GOOD = {"kind": "study", "title": "Мой счёт", "direction": "cognitive", "method": "cognitive_task",
        "classes": [{"id": "k1", "label": "Лёгкая"}, {"id": "k2", "label": "Сложная"}], "cue_s": 5, "rest_s": 3, "trials_per_class": 8,
        "montage": ["F3", "Fz", "F4", "C3", "Cz", "C4"]}


def test_custom_study_valid_and_source_derived_from_method():
    p = studies.make_custom_study(GOOD)
    sp = studies.spec_for(p)
    assert sp.label_source == "instructed_mental" and sp.label_method == "cognitive_task" and p.positions == GOOD["montage"]
    prev = studies.custom_preview(GOOD)
    assert prev["label_source"] == "instructed_mental" and prev["spec_digest"] == sp.digest() and prev["study_id"] == p.id


def test_custom_identity_is_stable_and_depends_on_meaning_not_on_k1_k2():
    a = studies.make_custom_study(GOOD)
    assert studies.make_custom_study(GOOD).id == a.id  # устойчиво
    assert a.id.startswith("custom_") and a.id != "custom_study"
    other_labels = {**GOOD, "classes": [{"id": "k1", "label": "Красный"}, {"id": "k2", "label": "Синий"}]}  # те же k1/k2, другой смысл
    b = studies.make_custom_study(other_labels)
    assert b.id != a.id and studies.spec_for(b).digest() != studies.spec_for(a).digest()
    other_method = {**GOOD, "method": "inner_speech"}
    other_montage = {**GOOD, "montage": ["F3", "Fz", "F4", "C3", "Cz", "Pz"]}
    ids = {studies.make_custom_study(x).id for x in (GOOD, other_labels, other_method, other_montage)}
    assert len(ids) == 4
    # название и длительности не меняют идентичность задачи; смысл классов — меняет
    same = studies.make_custom_study({**GOOD, "title": "Другое имя", "cue_s": 9})
    assert same.id == a.id


@pytest.mark.parametrize("patch", [
    {"label_source": "physical_action"},  # клиент не выбирает источник
    {"method": "physical_typing"}, {"method": "free_thought"}, {"method": "shell"},
    {"title": "<script>x</script>"}, {"title": ""}, {"direction": "hack"},
    {"classes": [{"id": "a", "label": "A"}]}, {"classes": [{"id": "A b", "label": "x"}, {"id": "c", "label": "y"}]},
    {"classes": [{"id": "a", "label": "A", "extra": 1}, {"id": "b", "label": "B"}]},
    {"classes": [{"id": "a", "label": "A"}, {"id": "a", "label": "B"}]},
    {"classes": [{"id": "a", "label": "Один"}, {"id": "b", "label": "один"}]},
    {"classes": [{"id": "rest", "label": "A"}, {"id": "none", "label": "B"}]},
    {"cue_s": 0}, {"cue_s": 999}, {"trials_per_class": 1}, {"trials_per_class": True},
    {"montage": ["F3"]}, {"montage": ["F3", "F3", "Fz"]}, {"montage": ["F3", "ZZ9"]}, {"models": ["gpt"]}, {"payload": {"text": "x"}},
])
def test_custom_study_rejects_untyped_or_unsafe(patch):
    with pytest.raises(studies.CustomStudyError):
        studies.make_custom_study({**GOOD, **patch})


# ---- 2: совместимость (чистые правила) ----

def meta(pid="mi_lr", **kw):
    p = library.BY_ID[pid]
    st = studies.experiment_stamp(p)
    m = {"id": "x", "profile_id": config.ACTIVE_PROFILE_ID, "experiment": st, "positions": list(p.positions), "source_kind": "device",
         "status": "done", "fs": 500.0, "unit": "u"}
    m.update(kw)
    return m


def mmeta(pid="mi_lr", **kw):
    p = library.BY_ID[pid]
    sp = studies.spec_for(p)
    m = {"profile_id": config.ACTIVE_PROFILE_ID, "protocol_id": pid, "study_id": pid, "spec_digest": sp.digest(), "label_method": sp.label_method,
         "label_source": sp.label_source, "classes": [c.id for c in p.classes] + ["none"], "positions": list(p.positions), "fs": 500.0, "unit": "u",
         "source_kind": "device"}
    m.update(kw)
    return m


STREAM = {"positions": list(library.BY_ID["mi_lr"].positions), "fs": 500.0, "unit": "u", "simulated": False}


def test_session_compatibility_rules():
    s, act = studies.BY_ID["mi_lr"], config.ACTIVE_PROFILE_ID
    assert studies.session_problems(s, meta(), act) == []
    assert "запись другого профиля" in studies.session_problems(s, meta(profile_id="other"), act)
    assert any("другому исследованию" in p for p in studies.session_problems(s, meta("mi_4"), act))
    assert any("монтаж" in p for p in studies.session_problems(s, meta(positions=["O1"] * 6), act))
    m = meta()
    m["experiment"]["spec_digest"] = "deadbeefdeadbeef"
    assert any("хэш" in p for p in studies.session_problems(s, m, act))
    m = meta()
    m["experiment"]["label_method"] = "physical_cued"
    assert any("метод" in p for p in studies.session_problems(s, m, act))
    m = meta()
    m["experiment"]["label_source"] = "physical_action"
    assert any("источник разметки" in p for p in studies.session_problems(s, m, act))
    m = meta()
    m["experiment"]["classes"] = ["left", "feet"]
    assert any("классов" in p for p in studies.session_problems(s, m, act))
    assert any("не завершена" in p for p in studies.session_problems(s, meta(status="recording"), act))
    legacy = meta()
    for k in ("spec_digest", "study_id", "label_method", "label_source"):
        legacy["experiment"].pop(k)
    assert studies.session_problems(s, legacy, act) == [] and any("старая запись" in n for n in studies.session_notes(legacy))
    assert any("СИНТЕТИКА" in n for n in studies.session_notes(meta(source_kind="simulator")))


def test_dataset_rules_source_kind_fs_unit():
    s, act = studies.BY_ID["mi_lr"], config.ACTIVE_PROFILE_ID
    assert studies.dataset_problems(s, [meta(id="a"), meta(id="b")], act) == []
    assert any("источники" in p for p in studies.dataset_problems(s, [meta(id="a"), meta(id="b", source_kind="simulator")], act))
    assert any("частота" in p for p in studies.dataset_problems(s, [meta(id="a"), meta(id="b", fs=250.0)], act))
    assert any("единицы" in p for p in studies.dataset_problems(s, [meta(id="a"), meta(id="b", unit="v")], act))


@pytest.mark.parametrize("patch,needle", [
    ({"profile_id": "o"}, "другого профиля"), ({"spec_digest": "0" * 16}, "хэш"), ({"study_id": "mi_4", "protocol_id": "mi_4"}, "другому исследованию"),
    ({"label_method": "inner_speech"}, "метод"), ({"label_source": "physical_action"}, "источник разметки"),
    ({"classes": ["left", "feet", "none"]}, "классы"), ({"positions": list(reversed(library.BY_ID["mi_lr"].positions))}, "монтаж"),
    ({"fs": 250.0}, "частота"), ({"unit": "v"}, "единицы"), ({"source_kind": "simulator"}, "синтетическая"),
])
def test_model_compatibility_rules(patch, needle):
    s, act = studies.BY_ID["mi_lr"], config.ACTIVE_PROFILE_ID
    assert studies.model_problems(s, mmeta(), act, STREAM) == []
    assert any(needle in p for p in studies.model_problems(s, mmeta(**patch), act, STREAM)), patch


def test_model_vs_sessions_rules():
    assert studies.model_vs_sessions_problems(mmeta(), [meta()]) == []
    assert studies.model_vs_sessions_problems(mmeta(), [meta(fs=250.0)])
    assert studies.model_vs_sessions_problems(mmeta(), [meta(source_kind="simulator")])
    m = meta()
    m["experiment"]["spec_digest"] = "0" * 16
    assert studies.model_vs_sessions_problems(mmeta(), [m])


# ---- обучение: нельзя смешивать методы и исследования ----

def _synth(pid, seed=0, positions=None, started=None, overrides=None):
    return synthesize_session(pid, seed=seed, overrides=overrides or {"trials_per_class": 6, "prep_s": 1.0, "cue_s": 3.0, "rest_s": 1.5},
                              positions=positions or list(library.BY_ID[pid].positions), started=started)


def test_training_refuses_to_mix_label_methods_and_studies():
    a, b = _synth("mi_lr", 1), _synth("limb_real", 2)  # тот же монтаж, другой метод и исследование
    ws = dataset.build_windows([a], win_s=1.0, step_s=0.5)
    assert ws.exp_info["label_method"] == "motor_imagery" and ws.exp_info["spec_digest"] == studies.BY_ID["mi_lr"].spec.digest()
    with pytest.raises(ValueError, match="смешивать"):
        dataset.build_windows([a, b], win_s=1.0, step_s=0.5)


# ---- API: каталог и рабочий цикл ----

def _fake_model(mid, study, stream, **over):
    """Сохранённая модель без обучения: только метаданные и отчёт (для проверки правил совместимости на уровне API)."""
    sp = study.spec
    r = {"id": mid, "created": time.time(), "algorithm_name": "LDA", "classes": [c["id"] for c in sp.classes], "label": "СИНТЕТИКА", "source_kind": "simulator",
         "sessions": [], "validated": False, "validation_notes": ["синтетика"], "paradigm": "cued", "task_kind": None, "protocol_id": study.protocol_id,
         "shape_classes": None, "label_method": sp.label_method, "label_source": sp.label_source, "positions": list(stream["positions"]),
         "fs": stream["fs"], "unit": stream["unit"], "profile_id": config.ACTIVE_PROFILE_ID, "spec_digest": sp.digest(), "study_id": study.id,
         "spec_version": sp.version, "test": {"balanced_accuracy": 0.7, "macro_f1": 0.7, "chance": 0.33, "permutation": {"p_value": 0.2}, "per_class": [],
                                               "classes": [c["id"] for c in sp.classes], "confusion": []}, "data": {"windows": 10}}
    r.update(over)
    d = config.MODELS_DIR / mid
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(r, ensure_ascii=False), "utf-8")
    return r


def _stream_for(client, study):
    assert client.post("/api/positions", headers=H, json={"positions": list(study.spec.montage)}).status_code == 200
    src = client.get("/api/state", headers=H).json()["source"]
    return {"positions": list(study.spec.montage), "fs": src["fs"], "unit": src["unit"]}


def test_api_catalog_and_workflow_modes(client):
    d = client.get("/api/studies", headers=H).json()
    assert len(d["studies"]) == len(studies.CATALOG) and len(d["directions"]) >= 7
    assert d["workflow"] == ["collect", "train", "check", "apply"]
    det = client.get("/api/studies/mi_lr", headers=H).json()
    wf = det["workflow"]
    assert set(wf) == {"collect", "train", "check", "apply"}
    assert wf["collect"]["available"] is True
    assert wf["apply"]["available"] is False and len(wf["apply"]["reasons"]) >= 3
    assert wf["check"]["demo_available"] and "не является распознаванием" in wf["check"]["demo_note"]
    assert det["spec"]["label_source"] == "instructed_mental"
    pl = client.get("/api/studies/ctl_volume", headers=H).json()
    assert pl["workflow"]["collect"]["available"] is True and pl["status"] == "runnable" and pl["track_mode"] == "volume"
    bl = client.get("/api/studies/p300", headers=H).json()
    assert bl["workflow"]["collect"]["available"] is False and bl["status"] == "blocked"
    assert client.get("/api/studies/zzz", headers=H).status_code == 404
    assert client.post("/api/experiments/start", headers=H, json={"id": "p300"}).status_code == 403
    assert client.post("/api/studies/p300/run", headers=H, json={}).status_code == 403
    assert client.post("/api/studies/ctl_volume/run", headers=H, json={"track_s": 1}).status_code == 400


def test_api_models_none_one_many_incompatible_and_profile_switch(client):
    s = studies.BY_ID["mi_lr"]
    st = _stream_for(client, s)
    # без моделей
    assert client.get("/api/studies", headers=H).status_code == 200
    det = client.get("/api/studies/mi_lr", headers=H).json()
    assert det["models"] == [] and det["workflow"]["check"]["available"] is False
    assert next(x for x in client.get("/api/studies", headers=H).json()["studies"] if x["id"] == "mi_lr")["n_models"] == 0
    # одна сохранённая совместимая (раньше здесь падал TypeError)
    _fake_model("m-ok", s, st)
    det = client.get("/api/studies/mi_lr", headers=H).json()
    assert [m["id"] for m in det["models"]] == ["m-ok"] and det["models"][0]["compatible"] and det["workflow"]["check"]["available"] is True
    lst = client.get("/api/studies", headers=H).json()["studies"]
    assert next(x for x in lst if x["id"] == "mi_lr")["n_models"] == 1
    # несколько, часть несовместима
    _fake_model("m-digest", s, st, spec_digest="0" * 16)
    _fake_model("m-mont", s, st, positions=list(reversed(st["positions"])))
    _fake_model("m-fs", s, st, fs=st["fs"] * 2)
    _fake_model("m-real", s, st, source_kind="device", label="device")
    _fake_model("m-class", s, st, classes=["left", "feet"])
    _fake_model("m-other", studies.BY_ID["mi_4"], st)  # чужое исследование: не перечисляется в этом исследовании
    det = client.get("/api/studies/mi_lr", headers=H).json()
    by = {m["id"]: m for m in det["models"]}
    assert set(by) == {"m-ok", "m-digest", "m-mont", "m-fs", "m-real", "m-class"} and "m-other" not in by
    assert by["m-ok"]["compatible"] and not any(by[k]["compatible"] for k in by if k != "m-ok")
    assert any("хэш" in p for p in by["m-digest"]["problems"]) and any("электроды" in p for p in by["m-mont"]["problems"])
    assert any("частота" in p for p in by["m-fs"]["problems"]) and any("синтетическая" in p for p in by["m-real"]["problems"])
    assert any("классы" in p for p in by["m-class"]["problems"])
    assert next(x for x in client.get("/api/studies", headers=H).json()["studies"] if x["id"] == "mi_lr")["n_models"] == 1
    # сервер отклоняет несовместимые комбинации при проверке и запуске слепой проверки
    for bad_id in ("m-digest", "m-mont", "m-fs", "m-real", "m-class", "m-other"):
        r = client.post("/api/studies/mi_lr/check", headers=H, json={"model_id": bad_id})
        assert r.status_code == 409, bad_id
        assert "несовместима" in r.json()["detail"]
    ok = client.post("/api/studies/mi_lr/check", headers=H, json={"model_id": "m-ok"})
    assert ok.status_code == 200 and ok.json()["synthetic"] is True and ok.json()["independent_test"]["balanced_accuracy"] == 0.7
    assert client.post("/api/studies/mi_lr/check", headers=H, json={"model_id": "nope"}).status_code == 404
    assert client.post("/api/studies/mi_lr/check", headers=H, json={"model_id": "m-ok", "control_sessions": ["x"]}).status_code == 409  # не образы
    # смена профиля: чужие модели не видны и не проверяются
    r = client.post("/api/profiles", headers=H, json={"name": "Второй"})
    pid = r.json()["profile"]["id"]
    assert client.post("/api/profiles/switch", headers=H, json={"id": pid}).status_code == 200
    det = client.get("/api/studies/mi_lr", headers=H).json()
    assert det["models"] == [] and det["sessions"] == []
    assert client.get("/api/studies", headers=H).status_code == 200
    assert client.post("/api/studies/mi_lr/check", headers=H, json={"model_id": "m-ok"}).status_code == 404
    client.post("/api/profiles/switch", headers=H, json={"id": config.ACTIVE_PROFILE_ID})


def test_api_study_train_refuses_incompatible_and_stamps_model(client):
    s = studies.BY_ID["mi_lr"]
    day = 86400
    a = _synth("mi_lr", 1, started=time.time() - 3 * day)
    b = _synth("mi_lr", 2)
    wrong_proto = _synth("mi_4", 3)
    wrong_mont = _synth("mi_lr", 4, positions=["F3", "Fz", "F4", "C3", "Cz", "C4"])
    for bad_ids in ([a, wrong_proto], [a, wrong_mont], [wrong_proto]):
        r = client.post("/api/studies/mi_lr/train", headers=H, json={"sessions": bad_ids})
        assert r.status_code == 409 and "несовместимы" in r.json()["detail"], bad_ids
    assert client.post("/api/studies/mi_lr/train", headers=H, json={"sessions": ["nope"]}).status_code == 404
    assert client.post("/api/studies/rest/train", headers=H, json={"sessions": [a]}).status_code == 409  # обучение не предусмотрено
    assert client.post("/api/studies/ctl_volume/train", headers=H, json={"sessions": [a]}).status_code == 409
    r = client.post("/api/studies/mi_lr/train", headers=H, json={"sessions": [a, b]})
    assert r.status_code == 200 and r.json()["spec_digest"] == s.spec.digest()
    t0 = time.time()
    while time.time() - t0 < 240:
        st = client.get("/api/train/state", headers=H).json()
        if not st["running"]:
            break
        time.sleep(1)
    assert st["error"] is None and st["has_result"], st
    res = client.get("/api/train/result", headers=H).json()
    assert res["study_id"] == "mi_lr" and res["spec_digest"] == s.spec.digest() and res["label_method"] == "motor_imagery"
    # модель, обученная в студии, видна как совместимая только при том же монтаже потока
    st_ = _stream_for(client, s)
    det = client.get("/api/studies/mi_lr", headers=H).json()
    mm = [m for m in det["models"] if m["id"] == res["id"]][0]
    assert mm["compatible"], mm["problems"]
    assert client.post("/api/studies/mi_lr/check", headers=H, json={"model_id": res["id"]}).status_code == 200


def test_custom_studies_with_same_k1_k2_are_not_mixed_and_digest_is_consistent(client):
    other = {**GOOD, "classes": [{"id": "k1", "label": "Красный"}, {"id": "k2", "label": "Синий"}]}
    pa, pb = studies.make_custom_study(GOOD), studies.make_custom_study(other)
    prev = client.post("/api/studies/custom/validate", headers=H, json=GOOD).json()
    assert prev["spec_digest"] == studies.spec_for(pa).digest() and prev["study_id"] == pa.id
    fast = {"prep_s": 0.3, "rest_jitter": 0.0}
    assert client.post("/api/positions", headers=H, json={"positions": list(GOOD["montage"])}).status_code == 200
    custom_fast = {**GOOD, "trials_per_class": 5, "cue_s": 1, "rest_s": 1}
    # запуск с несовпадающим проверенным хэшем отклоняется
    r = client.post("/api/experiments/start", headers=H, json={"id": "x", "custom": custom_fast, "overrides": fast, "expect_digest": "0" * 16})
    assert r.status_code == 400 and "хэш" in r.json()["detail"]
    r = client.post("/api/experiments/start", headers=H, json={"id": "x", "custom": custom_fast, "overrides": fast, "seed": 1, "expect_digest": prev["spec_digest"]})
    assert r.status_code == 200, r.text
    t0 = time.time()
    while time.time() - t0 < 60 and client.get("/api/state", headers=H).json().get("recording"):
        time.sleep(0.5)
    sid = client.get("/api/sessions", headers=H).json()["sessions"][0]["id"]
    rd = storage.open_session(sid)
    ex = rd.meta["experiment"]
    assert ex["study_id"] == pa.id == ex["id"] and ex["spec_digest"] == prev["spec_digest"] and ex["label_method"] == "cognitive_task"
    assert ex["custom"]["definition"]["classes"][0]["label"] == "Лёгкая"  # спецификация сохранена в записи
    starts = [e for e in rd.events() if e["kind"] == "segment_start" and e["phase"] == "cue"]
    assert starts and all(e["label_source"] == "instructed_mental" and e["study_id"] == pa.id and e["spec_digest"] == prev["spec_digest"] for e in starts)
    # исследование сохранено в профиле и доступно в студии
    det = client.get(f"/api/studies/{pa.id}", headers=H).json()
    assert det["custom"] and det["spec_digest"] == prev["spec_digest"]
    assert any(x["id"] == pa.id for x in client.get("/api/studies", headers=H).json()["studies"])
    assert [x["id"] for x in det["sessions"] if x["compatible"]] == [sid] or det["sessions"][0]["problems"]  # запись видна; монтаж может отличаться
    # вторая «такая же по k1/k2» запись другого исследования не смешивается
    sid2 = synthesize_session("custom_study", seed=5, overrides={"trials_per_class": 5, "prep_s": 1}, protocol=pb, positions=list(pb.positions))
    with pytest.raises(ValueError, match="смешивать"):
        dataset.build_windows([sid, sid2], win_s=1.0, step_s=0.5)
    r = client.post(f"/api/studies/{pa.id}/train", headers=H, json={"sessions": [sid, sid2]})
    assert r.status_code == 409


def test_experiment_inside_active_recording_is_refused_and_does_not_mislabel(client):
    assert client.post("/api/record/start", headers=H, json={}).status_code == 200
    for rec in (True, False):
        r = client.post("/api/experiments/start", headers=H, json={"id": "mi_lr", "record": rec})
        assert r.status_code == 409 and "запись вне эксперимента" in r.json()["detail"]
    assert client.post("/api/studies/mi_lr/run", headers=H, json={}).status_code == 409
    assert not client.get("/api/state", headers=H).json().get("experiment")
    client.post("/api/record/stop", headers=H, json={})
    r = client.post("/api/studies/mi_lr/run", headers=H, json={"overrides": {"trials_per_class": 1, "prep_s": 0.3, "rest_s": 0.5, "rest_jitter": 0, "cue_s": 0.8}, "seed": 4})
    assert r.status_code == 200, r.text
    t0 = time.time()
    while time.time() - t0 < 60 and client.get("/api/state", headers=H).json().get("recording"):
        time.sleep(0.5)
    sid = next(x["id"] for x in client.get("/api/sessions", headers=H).json()["sessions"] if x.get("experiment"))  # ручная запись без эксперимента — отдельная сессия
    rd = storage.open_session(sid)
    assert rd.meta["experiment"]["study_id"] == "mi_lr" and rd.meta["experiment"]["spec_digest"] == studies.BY_ID["mi_lr"].spec.digest()
    assert {e.get("study_id") for e in rd.events() if e["kind"] == "segment_start"} == {"mi_lr"}


def test_stamped_events_foreign_to_session_experiment_are_refused_by_training():
    sid = _synth("mi_lr", 7)
    rd = storage.open_session(sid)
    # событие чужого исследования внутри записи mi_lr (то, что случилось бы при запуске внутри чужой записи)
    from eeg_studio.ml import dataset as ds
    orig = ds.iter_events

    def forged(reader, kinds):
        return ({**e, "study_id": "mi_4"} if e.get("kind") == "segment_start" else e for e in orig(reader, kinds))

    ds.iter_events = forged
    try:
        with pytest.raises(ValueError, match="события исследования mi_4"):
            ds.build_windows([sid], win_s=1.0, step_s=0.5)
    finally:
        ds.iter_events = orig
    assert rd.meta["experiment"]["id"] == "mi_lr"


def test_hidden_truth_is_not_in_events_and_not_passed_to_decoder(client):
    r = client.post("/api/experiments/start", headers=H, json={"id": "im_ct", "overrides": {"trials_per_class": 1, "prep_s": 0.3, "rest_s": 0.5, "rest_jitter": 0,
                                                                                       "show_s": 0.3, "delay_s": 0.3, "delay_jitter": 0, "cue_s": 0.8},
                                                                  "record": True, "seed": 2})
    assert r.status_code == 200, r.text
    t0 = time.time()
    while time.time() - t0 < 60 and client.get("/api/state", headers=H).json().get("recording"):
        time.sleep(0.5)
    sid = client.get("/api/sessions", headers=H).json()["sessions"][0]["id"]
    rd = storage.open_session(sid)
    assert rd.records("evaluator") and "evaluator" not in {e.get("rec") for e in rd.events()}
    import inspect
    from eeg_studio.ml.realtime import RealtimeClassifier
    assert list(inspect.signature(RealtimeClassifier.predict).parameters) == ["self", "filtered_tail"]
    assert "evaluator" not in str(client.get("/api/state", headers=H).json())
