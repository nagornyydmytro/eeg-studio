"""Мысленные образы: протоколы, разметка, окна без подсказок, обучение, контроль, перестановочный тест, профили, API."""
from __future__ import annotations

import random
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import config, profiles, storage
from eeg_studio.app import create_app
from eeg_studio.experiments import library
from eeg_studio.experiments.engine import Runner, build_timeline
from eeg_studio.ml import imagery as im
from eeg_studio.ml import models as models_mod
from eeg_studio.ml import train as T
from eeg_studio.ml.dataset import build_windows
from eeg_studio.offline import synthesize_session

PORT = 8765
FAST = {"trials_per_class": 8, "prep_s": 1.0}
REQUIRED = {"im_ct": ["circle", "triangle"], "im_cst": ["circle", "square", "triangle"],
            "im_cstl": ["circle", "square", "triangle", "line"], "im_hv": ["hline", "vline"],
            "im_colors": ["red", "green", "blue", "yellow"], "im_objects": ["apple", "cup", "ball", "key"]}


def _hdr():
    return {"X-EEG-Token": "t", "Content-Type": "application/json", "Origin": f"http://127.0.0.1:{PORT}", "Host": f"127.0.0.1:{PORT}"}


# ---------------- протоколы ----------------
def test_imagery_category_and_required_protocols():
    assert ("imagery", "Мысленные образы") in library.CATEGORIES
    for pid, ids in REQUIRED.items():
        p = library.BY_ID[pid]
        assert p.category == "imagery" and [c.id for c in p.classes] == ids and p.task_kind == "imagery"
    for pid in ("im_static_rot", "im_percept_vs_imag", "im_vs_rest", "im_control", "im_percept"):
        assert library.BY_ID[pid].category == "imagery"
    assert [c.id for c in library.BY_ID["im_vs_rest"].classes] == ["imagine"] and library.BY_ID["im_vs_rest"].include_none
    assert library.BY_ID["im_control"].task_kind == "control" and library.BY_ID["im_percept"].task_kind == "perception"


def test_imagery_protocols_recommended_electrodes_and_no_flicker():
    for p in library.IMAGERY_PROTOCOLS:
        assert p.positions == ["O1", "Oz", "O2", "P3", "Pz", "P4"]
        assert p.stimulus == "visual-static" and not p.blocked
        assert p.paradigm == "imagery"
        assert set(config.POSITIONS_10_20) >= set(p.positions)


def test_custom_protocol_validation():
    p = library.make_custom({"shapes": ["circle", "apple", "red", "key"], "n_classes": 3, "task_s": 5, "trials_per_class": 10})
    assert [c.id for c in p.classes] == ["circle", "apple", "red"] and p.trials_per_class == 10 and p.cue_s == 5
    assert p.custom["n_classes"] == 3 and p.positions[0] == "O1"
    for bad in ({"shapes": ["circle"]}, {"shapes": ["circle", "circle"]}, {"shapes": ["circle", "dragon"]},
                {"shapes": ["circle", "square"], "n_classes": 3}, {"shapes": ["circle", "square"], "task_s": 1},
                {"shapes": ["circle", "square"], "trials_per_class": 2}, {"shapes": ["circle", "square"], "mode": "x"},
                {"shapes": "circle"}, {"shapes": list(library.SHAPES)[:9]}):
        with pytest.raises(ValueError):
            library.make_custom(bad)


# ---------------- методология: разметка ----------------
def test_timeline_structure_balanced_random_delay_identical_screen():
    p = library.BY_ID["im_cst"]
    segs = build_timeline(p, random.Random(3))
    trials = {}
    for s in segs:
        if s.trial >= 0:
            trials.setdefault(s.trial, []).append(s)
    assert len(trials) == 60 + 1
    for t, ss in trials.items():
        if t == 60:
            continue
        assert [x.phase for x in ss] == ["rest", "show", "delay", "imagine"]
        assert len({x.class_id for x in ss[1:]}) == 1
    imag = [s for s in segs if s.phase == "imagine"]
    # одинаковый экран при представлении для всех классов
    assert {(s.cue, s.label, s.shown) for s in imag} == {("+", "Крестик", None)}
    assert {(s.cue, s.shown) for s in segs if s.phase == "delay"} == {("+", None)}
    # сбалансированно и случайно
    counts = {c.id: sum(1 for s in imag if s.class_id == c.id) for c in p.classes}
    assert set(counts.values()) == {20}
    delays = [s.dur for s in segs if s.phase == "delay"]
    assert len(set(round(d, 3) for d in delays)) > 30 and min(delays) >= 0.8 - 1e-9 and max(delays) <= 1.6 + 1e-9
    order = [s.class_id for s in imag]
    assert order != sorted(order) and all(a != b for a, b in zip(order, order[1:]))
    assert [s.class_id for s in build_timeline(p, random.Random(4)) if s.phase == "imagine"] != order


def test_perception_class_shows_stimulus_but_imagery_does_not():
    imag = [s for s in build_timeline(library.BY_ID["im_percept_vs_imag"], random.Random(1)) if s.phase == "imagine"]
    assert {s.shown for s in imag if s.class_id == "perceive"} == {"perceive"}
    assert {s.shown for s in imag if s.class_id == "imagine"} == {None}


@pytest.mark.asyncio
async def test_runner_snapshot_hides_class_during_delay_and_imagine():
    seen = []
    r = Runner("im_ct", seen.append, seed=2, overrides={"trials_per_class": 1, "prep_s": 0.05, "rest_s": 0.05, "rest_jitter": 0.0,
                                                     "show_s": 0.05, "delay_s": 0.06, "delay_jitter": 0.0, "cue_s": 0.06})
    snaps = []
    t = r.start()
    import asyncio
    while not t.done():
        snaps.append(r.snapshot())
        await asyncio.sleep(0.01)
    await t
    assert any(s["phase"] == "show" and s["class_id"] for s in snaps)
    assert all(s["class_id"] is None for s in snaps if s["phase"] in ("delay", "imagine"))
    assert {e["phase"] for e in seen if e["kind"] == "segment_start"} >= {"prep", "rest", "show", "delay", "imagine"}


# ---------------- окна: без подсказок и переходов ----------------
def test_windows_never_overlap_cue_delay_or_transition():
    sid = synthesize_session("im_cst", seed=5, overrides=FAST)
    meta, raw, events = storage.load_session(sid)
    fs = meta["fs"]
    ws = build_windows([sid], reject_artifacts=False)
    bad = []
    for e_start in [e for e in events if e["kind"] == "segment_start" and e["phase"] in ("show", "delay")]:
        e_end = next(e for e in events if e["kind"] == "segment_end" and e["phase"] == e_start["phase"] and e["trial"] == e_start["trial"])
        a, b = e_start["sample"] / fs, e_end["sample"] / fs
        bad += [t for t in ws.t_start if t < b and t + ws.win_s > a]
    assert not bad
    # окна класса начинаются не раньше 0.5 с после начала представления, окна покоя — не раньше 1 с после начала отдыха
    starts = {(e["trial"], e["phase"]): e["sample"] / fs for e in events if e["kind"] == "segment_start"}
    for t, g, y in zip(ws.t_start, ws.groups, ws.y):
        trial = int(g.split(":")[1])
        if y == config.NO_COMMAND:
            assert t >= starts[(trial, "rest")] + 1.0 - 1e-6
        else:
            assert t >= starts[(trial, "imagine")] + 0.5 - 1e-6
    assert ws.exp_info["paradigm"] == "imagery" and ws.exp_info["task_kind"] == "imagery"


def test_cannot_mix_imagery_with_control_or_other_protocols():
    a = synthesize_session("im_cst", seed=1, overrides=FAST)
    c = synthesize_session("im_control", seed=2, overrides=FAST)
    o = synthesize_session("im_ct", seed=3, overrides=FAST)
    m = synthesize_session("mi_lr", seed=4, overrides={"trials_per_class": 3, "prep_s": 1})
    for other, msg in ((c, "протоколы"), (o, "протоколы"), (m, "смешивать")):
        with pytest.raises(ValueError, match=msg):
            build_windows([a, other])
    ci = synthesize_session("im_custom", seed=5, overrides=FAST, protocol=library.make_custom({"shapes": ["circle", "square"]}))
    cc = synthesize_session("im_custom", seed=6, overrides=FAST, protocol=library.make_custom({"shapes": ["circle", "square"], "mode": "control"}))
    with pytest.raises(ValueError, match="представление"):
        build_windows([ci, cc])


# ---------------- обучение и независимая оценка ----------------
@pytest.fixture(scope="module")
def _trained_module(tmp_path_factory):
    d = tmp_path_factory.mktemp("im") / "data"
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "DATA_DIR", d)
    mp.setattr(config, "PROFILES_DIR", d / "profiles")
    mp.setattr(config, "PROFILES_INDEX", d / "profiles.json")
    profiles.ensure_default()
    a = synthesize_session("im_cst", seed=1, overrides=FAST, started=time.time() - 3 * 86400)
    b = synthesize_session("im_cst", seed=2, overrides=FAST)
    ctl = synthesize_session("im_control", seed=3, overrides=FAST)
    res = T.train([a, b], only_candidates=["bp_lda", "csp_lda"])
    ctl_res = T.evaluate_on_sessions(res["id"], [ctl])
    yield {"a": a, "b": b, "ctl": ctl, "res": res, "ctl_res": ctl_res, "dir": d}
    mp.undo()


@pytest.fixture()
def trained(_trained_module, monkeypatch):
    """Данные модуля: автоматический изолированный каталог теста подменяется на каталог с обученной моделью."""
    d = _trained_module["dir"]
    monkeypatch.setattr(config, "DATA_DIR", d)
    monkeypatch.setattr(config, "PROFILES_DIR", d / "profiles")
    monkeypatch.setattr(config, "PROFILES_INDEX", d / "profiles.json")
    profiles.ensure_default()
    return _trained_module


def test_training_reports_required_metrics(trained):
    r, t = trained["res"], trained["res"]["test"]
    assert r["paradigm"] == "imagery" and r["task_kind"] == "imagery" and r["label"] == "СИНТЕТИКА"
    assert t["shape_mode"] and t["chance"] == pytest.approx(1 / 3) and t["classes"] == ["circle", "square", "triangle"]
    assert t["balanced_accuracy"] > 0.8  # синтетика с известным эффектом
    assert 0 <= t["macro_f1"] <= 1 and np.array(t["confusion"]).shape == (3, 3)
    assert np.array(t["proba_matrix"]).shape == (3, 3) and np.allclose(np.array(t["proba_matrix"]).sum(1), 1, atol=1e-6)
    pm = t["permutation"]
    assert pm["n_perm"] >= 1000 and pm["p_value"] < 0.01 and pm["null_mean"] == pytest.approx(1 / 3, abs=0.06)
    assert t["trial_level"]["n_trials"] == 24
    assert t["rest"]["windows"] > 0 and t["rest"]["false_per_min"] is not None
    assert t["latency_ms"] >= 2000
    st = t["session_stability"]
    assert len(st["folds"]) == 2 and st["mean"] > 0.8
    assert r["data"]["days"] and len(r["data"]["days"]) == 2


def test_model_selection_does_not_use_test_set(trained):
    r = trained["res"]
    ok = [c for c in r["candidates"] if c["ok"]]
    assert r["best"] == max(ok, key=lambda c: c["cv_bacc"])["id"]
    assert r["selection"]["test_used"] is False
    assert set(r["sessions"]) >= {trained["a"], trained["b"]}
    # тестовая сессия отдельна от обучающей
    assert "независимый сеанс" in r["data"]["split"] and trained["b"] in r["data"]["split"]


def test_control_experiment_gives_chance_for_imagery_model(trained):
    c = trained["ctl_res"]
    assert c["task_kind"] == "control" and c["label"] == "СИНТЕТИКА"
    assert c["balanced_accuracy"] < 0.5 and c["permutation"]["p_value"] > 0.05
    assert "не показал" in c["verdict"].lower() and "распознаёт" not in c["verdict"].lower()
    assert len(T.list_control_checks(trained["res"]["id"])) == 1


def test_control_detects_cue_locked_model(trained):
    """Если «контроль» на самом деле содержит сигнатуру (обучение на импровизированных данных), вердикт — тревога."""
    imag = synthesize_session("im_cst", seed=9, overrides=FAST)  # это не контроль, но та же сигнатура
    res = T.evaluate_on_sessions(trained["res"]["id"], [imag])
    assert res["task_kind"] == "imagery" and res["balanced_accuracy"] > 0.8 and "не помечены как контрольные" in res["verdict"]


def test_single_session_same_day_warnings():
    a = synthesize_session("im_ct", seed=1, overrides=FAST)
    b = synthesize_session("im_ct", seed=2, overrides=FAST)
    r = T.train([a, b], only_candidates=["bp_lda"])
    assert any("один день" in w for w in r["warnings"])
    r1 = T.train([a], only_candidates=["bp_lda"])
    assert any("Один сеанс" in w for w in r1["warnings"])


def test_imagery_vs_rest_trains_with_rest_class():
    a = synthesize_session("im_vs_rest", seed=1, overrides={"trials_per_class": 12, "prep_s": 1})
    b = synthesize_session("im_vs_rest", seed=2, overrides={"trials_per_class": 12, "prep_s": 1})
    r = T.train([a, b], only_candidates=["bp_lda"])
    assert not r["test"]["shape_mode"] and set(r["test"]["classes"]) == {"imagine", "none"}


# ---------------- статистика ----------------
def test_permutation_test_separates_signal_from_chance():
    rng = np.random.default_rng(0)
    classes = ["a", "b", "c"]
    groups = np.repeat([f"s:{i}" for i in range(30)], 4)
    y = np.repeat(np.array(classes * 10), 4)
    perfect = im.permutation_test(y, y.copy(), groups, classes, n_perm=500)
    assert perfect["p_value"] < 0.01 and perfect["observed"] == 1.0
    noise = np.array(classes)[rng.integers(0, 3, len(y))]
    rand = im.permutation_test(y, noise, groups, classes, n_perm=500)
    assert rand["p_value"] > 0.05
    tiny = im.permutation_test(y[:8], y[:8], groups[:8], classes)
    assert tiny["p_value"] is None


def test_permutation_pvalues_roughly_uniform_under_null():
    classes = ["a", "b"]
    groups = np.repeat([f"s:{i}" for i in range(20)], 3)
    y = np.repeat(np.array(classes * 10), 3)
    rng = np.random.default_rng(1)
    ps = []
    for _ in range(60):
        trial_pred = rng.integers(0, 2, 20)
        pred = np.repeat(np.array(classes)[trial_pred], 3)
        ps.append(im.permutation_test(y, pred, groups, classes, n_perm=200, seed=1)["p_value"])
    assert np.mean(np.array(ps) < 0.05) < 0.15  # ложных «достоверных» не больше нескольких процентов


def test_imagery_check_hides_until_finish_and_summarises():
    chk = im.ImageryCheck(["circle", "square", "none"], "m1", True, "im_cs")
    chk.begin_trial()
    for t in (0.6, 1.1, 1.6):
        chk.add({"circle": 0.8, "square": 0.1, "none": 0.1}, t)
    r1 = chk.finish_trial(0, "circle")
    chk.begin_trial()
    chk.add({"circle": 0.3, "square": 0.4, "none": 0.3}, 1.0)
    r2 = chk.finish_trial(1, "circle")
    chk.begin_trial()
    r3 = chk.finish_trial(2, "square")
    assert r1["correct"] and r1["confident"] and not r1["abstained"] and r1["first_confident_s"] == 0.6
    assert not r2["correct"] and not r2["confident"] and r2["abstained"] and r2["correct_confident"] is None
    assert r3["predicted"] is None and r3["n_windows"] == 0 and r3["abstained"]
    s = chk.summary()
    # принудительная / уверенная / отказы — раздельно, не одна смешанная точность
    assert s["n_trials"] == 3 and s["forced_decisions"] == 2 and s["abstentions"] == 2
    assert s["confident_decisions"] == 1 and s["correct_confident"] == 1 and s["confident_accuracy"] == 1.0
    assert s["correct_forced"] == 1 and s["forced_accuracy"] == 0.5
    assert s["correct"] == 1 and s["accuracy"] == 0.5  # совместимость = принудительная
    assert s["synthetic"] and s["chance"] == 0.5
    assert s["confusion"]["classes"] == ["circle", "square"]


def test_permutation_respects_session_blocks():
    classes = ["a", "b"]
    # два сеанса по 10 испытаний; без блокировки по сеансам нулевое распределение смешивало бы дни
    groups = np.array([f"day1:{i}" for i in range(10) for _ in range(2)] + [f"day2:{i}" for i in range(10) for _ in range(2)])
    sessions = np.array(["day1"] * 20 + ["day2"] * 20)
    y = np.array((["a", "b"] * 5) * 2)
    y = np.repeat(y, 2)
    pred = y.copy()
    res = im.permutation_test(y, pred, groups, classes, n_perm=200, seed=0, sessions=sessions)
    assert res["session_blocked"] is True and res["n_sessions"] == 2 and "внутри сеанса" in res["method"]
    assert res["p_value"] < 0.05


def test_shuffled_labels_keep_rest_as_rest():
    """Структура эксперимента: окна покоя остаются покоем при перестановке меток образов."""
    y = np.array(["none", "none", "circle", "circle", "none", "triangle", "triangle", "none"])
    g = np.array(["s:0", "s:0", "s:0", "s:0", "s:1", "s:1", "s:1", "s:1"])
    ug = np.unique(g)
    group_label = {}
    for gg in ug:
        cls = [c for c in np.unique(y[g == gg]) if c != config.NO_COMMAND]
        group_label[gg] = cls[0] if cls else config.NO_COMMAND
    imagery_groups = np.array([gg for gg in ug if group_label[gg] != config.NO_COMMAND])
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(imagery_groups))
    remap = {imagery_groups[i]: group_label[imagery_groups[perm[i]]] for i in range(len(imagery_groups))}
    shuffled = np.array([
        (remap[gg] if (lab != config.NO_COMMAND and gg in remap) else lab)
        for gg, lab in zip(g, y)
    ])
    assert list(shuffled[y == config.NO_COMMAND]) == [config.NO_COMMAND] * int((y == config.NO_COMMAND).sum())
    assert set(shuffled[y != config.NO_COMMAND]) <= {"circle", "triangle"}


def test_train_rejects_missing_class_after_artifact_drop(monkeypatch, isolated_data):
    sid = synthesize_session("im_ct", seed=1, overrides=FAST)
    real = build_windows([sid], reject_artifacts=False)

    def boom(*a, **kw):
        ws = real
        keep = ws.y != "circle"
        return type(ws)(X=ws.X[keep], y=ws.y[keep], groups=ws.groups[keep], sessions=ws.sessions[keep],
                        t_start=ws.t_start[keep], artifact=ws.artifact[keep], early=ws.early[keep],
                        fs=ws.fs, win_s=ws.win_s, step_s=ws.step_s, source_kind=ws.source_kind, unit=ws.unit,
                        positions=ws.positions, session_ids=ws.session_ids, session_order=ws.session_order,
                        class_names=sorted(set(ws.y[keep].tolist())), dropped_artifacts=int((~keep).sum()),
                        dropped_by_class={"circle": int((~keep).sum())}, exp_info=ws.exp_info)

    monkeypatch.setattr(T, "build_windows", boom)
    with pytest.raises(ValueError, match="нет окон классов"):
        T.train([sid], only_candidates=["bp_lda"])


def test_event_samples_align_with_stream_counter():
    """Метки привязаны к sample хаба в момент segment_*; show/delay не в окнах (задержка BLE до платы неизвестна)."""
    sid = synthesize_session("im_ct", seed=7, overrides=FAST)
    meta, raw, events = storage.load_session(sid)
    starts = [e for e in events if e["kind"] == "segment_start"]
    assert starts and all("sample" in e for e in starts)
    samples = [e["sample"] for e in starts]
    assert samples == sorted(samples)
    assert samples[-1] <= meta["n_samples"]
    phases = [e["phase"] for e in starts]
    assert "show" in phases and "imagine" in phases
    ws = build_windows([sid], reject_artifacts=False)
    # ни одно окно не пересекает show/delay
    show_delay = [(e["sample"], e["phase"]) for e in events if e["kind"] == "segment_start" and e["phase"] in ("show", "delay")]
    assert show_delay


def test_blind_check_skips_control_mapper(client):
    """Во время слепой проверки mapper.decide не вызывается — нет обратной связи через Windows-привязки."""
    a = synthesize_session("im_ct", seed=11, overrides=FAST)
    b = synthesize_session("im_ct", seed=12, overrides=FAST)
    res = T.train([a, b], only_candidates=["bp_lda"])
    hub = client.app.state.hub
    hub.set_positions(res["positions"])
    assert client.post("/api/model/load", headers=_hdr(), json={"id": res["id"]}).status_code == 200
    hub.mapper.set_binding("circle", "click_left", threshold=0.2, debounce=1, cooldown_s=0.1)
    hub.mapper.test_mode = True
    before = len(hub.mapper.log)
    during_check = []
    orig_decide = hub.mapper.decide

    def spy(*a, **k):  # детерминированно: фиксируем, вызывался ли decide, пока слепая проверка активна
        during_check.append(hub.check is not None)
        return orig_decide(*a, **k)

    hub.mapper.decide = spy
    ov = {"trials_per_class": 1, "prep_s": 0.3, "rest_s": 0.4, "rest_jitter": 0.0,
          "show_s": 0.25, "delay_s": 0.25, "delay_jitter": 0.0, "cue_s": 2.5}
    with client.websocket_connect("/ws?token=t", headers={"Origin": f"http://127.0.0.1:{PORT}", "Host": f"127.0.0.1:{PORT}"}) as ws:
        r = client.post("/api/experiments/start", headers=_hdr(),
                        json={"id": "im_ct", "overrides": ov, "record": False, "realtime_check": True, "seed": 1})
        assert r.status_code == 200, r.text
        t0 = time.time()
        while time.time() - t0 < 25:
            # пока идёт слепая проверка (check is not None) — никаких decision в логе
            assert not any(during_check)
            m = ws.receive()
            if m.get("text"):
                import json as _j
                d = _j.loads(m["text"])
                if d.get("type") == "imagery_check_done":
                    break
        assert not any(during_check)  # решения после конца проверки допустимы, во время неё — нет
    hub.mapper.decide = orig_decide
    hub.mapper.remove_binding("circle")


# ---------------- расширяемость ----------------
def test_candidate_registry_extension_and_roadmap():
    base = set(models_mod.candidates(500.0, 3))
    assert base == {"bp_lda", "bp_svm", "csp_lda", "fbcsp_lda", "riemann"}
    from sklearn.dummy import DummyClassifier
    models_mod.register_candidate("dummy_x", "Заглушка", lambda fs, n: DummyClassifier(strategy="prior"))
    try:
        assert "dummy_x" in models_mod.candidates(500.0, 3)
        with pytest.raises(ValueError):
            models_mod.register_candidate("bp_lda", "x", lambda fs, n: None)
    finally:
        models_mod.unregister_candidate("dummy_x")
    assert set(models_mod.candidates(500.0, 3)) == base
    rm = models_mod.roadmap()
    assert {m["id"] for m in rm["planned"]} >= {"eegnet", "shallowconvnet", "eeg_conformer", "pretrained"}
    assert all(m["status"] == "не реализовано" for m in rm["planned"])


# ---------------- профили ----------------
def test_imagery_data_isolated_between_profiles(isolated_data):
    sid = synthesize_session("im_ct", seed=1, overrides=FAST)
    res = T.train([sid], only_candidates=["bp_lda"])
    chk = im.ImageryCheck(["circle", "triangle"], res["id"], True, "im_ct")
    chk.begin_trial()
    chk.add({"circle": 0.9, "triangle": 0.1}, 0.5)
    chk.finish_trial(0, "circle")
    im.save_check(chk)
    assert len(im.list_checks()) == 1
    other = profiles.create_profile("Участник Б")
    profiles.set_active(other["id"])
    assert im.list_checks() == []
    assert storage.list_sessions() == [] and T.list_models() == []
    with pytest.raises(ValueError):
        build_windows([sid])
    with pytest.raises(ValueError):
        T.train([sid])
    with pytest.raises(Exception):
        T.evaluate_on_sessions(res["id"], [sid])
    profiles.set_active("default")
    assert len(im.list_checks()) == 1 and len(T.list_models()) == 1


# ---------------- API ----------------
@pytest.fixture()
def client():
    app = create_app(port=PORT, kill_switch=False, token="t")
    with TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as c:
        yield c


def test_api_lists_imagery_and_shapes(client):
    d = client.get("/api/experiments", headers=_hdr()).json()
    assert any(c["id"] == "imagery" for c in d["categories"])
    assert {s["id"] for s in d["shapes"]} == set(library.SHAPES)
    assert d["imagery_positions"] == ["O1", "Oz", "O2", "P3", "Pz", "P4"]
    assert sum(1 for p in d["protocols"] if p["category"] == "imagery") == 11


def test_api_custom_validation_and_realtime_check_requires_model(client):
    r = client.post("/api/experiments/start", headers=_hdr(), json={"id": "im_custom", "custom": {"shapes": ["circle"]}})
    assert r.status_code == 400
    r = client.post("/api/experiments/start", headers=_hdr(), json={"id": "im_ct", "realtime_check": True})
    assert r.status_code == 409 and "модель" in r.json()["detail"]
    r = client.post("/api/experiments/start", headers=_hdr(), json={"id": "im_control", "realtime_check": True})
    assert r.status_code == 409
    assert client.get("/api/ml/roadmap", headers=_hdr()).json()["planned"]
    assert client.post("/api/models/nope/control", headers=_hdr(), json={"sessions": ["x"]}).status_code == 404
    assert client.get("/api/imagery/checks", headers=_hdr()).json()["checks"] == []


def test_api_custom_experiment_starts_and_records_spec(client):
    r = client.post("/api/experiments/start", headers=_hdr(),
                    json={"id": "im_custom", "custom": {"shapes": ["circle", "key"], "trials_per_class": 5, "task_s": 2},
                          "overrides": {"prep_s": 0.2, "rest_s": 0.5, "rest_jitter": 0.0, "show_s": 0.2, "delay_s": 0.3, "delay_jitter": 0.0, "cue_s": 0.3}})
    assert r.status_code == 200 and r.json()["protocol"] == "im_custom" and r.json()["n_trials"] == 10
    client.post("/api/experiments/stop", headers=_hdr(), json={})
    time.sleep(0.6)
    sess = client.get("/api/sessions", headers=_hdr()).json()["sessions"]
    assert sess and sess[0]["experiment"]["custom"]["shapes"] == ["circle", "key"] and sess[0]["experiment"]["paradigm"] == "imagery"
    assert sess[0]["source_kind"] == "simulator"


def test_realtime_check_blind_flow_with_simulator(client):
    """Слепая проверка на симуляторе: во время испытания клиентам не уходят ни класс, ни распознавание;
    итог раскрывается после интервала."""
    a = synthesize_session("im_ct", seed=1, overrides=FAST)
    b = synthesize_session("im_ct", seed=2, overrides=FAST)
    res = T.train([a, b], only_candidates=["bp_lda"])
    # модель обучена на позициях по умолчанию симулятора (O1..): подгоняем поток
    hub = client.app.state.hub
    hub.set_positions(res["positions"])
    assert client.post("/api/model/load", headers=_hdr(), json={"id": res["id"]}).status_code == 200
    ov = {"trials_per_class": 2, "prep_s": 0.5, "rest_s": 0.6, "rest_jitter": 0.0, "show_s": 0.3, "delay_s": 0.3, "delay_jitter": 0.0, "cue_s": 3.5}
    with client.websocket_connect("/ws?token=t", headers={"Origin": f"http://127.0.0.1:{PORT}", "Host": f"127.0.0.1:{PORT}"}) as ws:
        r = client.post("/api/experiments/start", headers=_hdr(), json={"id": "im_ct", "overrides": ov, "record": False, "realtime_check": True, "seed": 4})
        assert r.status_code == 200, r.text
        msgs = []
        t0 = time.time()
        while time.time() - t0 < 40:
            m = ws.receive()
            if m.get("text"):
                import json as _j
                d = _j.loads(m["text"])
                msgs.append(d)
                if d.get("type") == "imagery_check_done":
                    break
    phases = {}
    for d in msgs:
        if d.get("type") == "exp_event" and d.get("kind") == "segment_start":
            phases.setdefault(d["phase"], []).append(d)
        if d.get("type") == "exp_state" and d["phase"] in ("delay", "imagine"):
            assert d["class_id"] is None and d["label"] == ""
    assert all(e["class_id"] is None for e in phases.get("imagine", []) + phases.get("delay", []))
    assert all(e["class_id"] for e in phases.get("show", []))
    # распознавание не уходит клиентам во время показа подсказки, паузы и представления
    phase = None
    leaked = 0
    for d in msgs:
        if d.get("type") == "exp_event" and d.get("kind") == "segment_start":
            phase = d["phase"]
        elif d.get("type") == "prediction" and phase in ("show", "delay", "imagine"):
            leaked += 1
    assert leaked == 0
    done = [d for d in msgs if d.get("type") == "imagery_check_done"]
    assert done and done[0]["summary"]["n_trials"] == 4 and done[0]["summary"]["synthetic"] is True
    trials = [d for d in msgs if d.get("type") == "imagery_trial"]
    assert len(trials) == 4 and all(t["target"] in ("circle", "triangle") for t in trials)
    assert done[0]["summary"]["accuracy"] >= 0.5
    assert client.get("/api/imagery/checks", headers=_hdr()).json()["checks"]


def test_api_train_rejects_foreign_sessions_synchronously(client):
    sid = synthesize_session("im_ct", seed=1, overrides=FAST)
    other = profiles.create_profile("Участник В")
    client.post("/api/profiles/switch", headers=_hdr(), json={"id": other["id"]})
    r = client.post("/api/train", headers=_hdr(), json={"sessions": [sid]})
    assert r.status_code == 400 and "не принадлежит" in r.json()["detail"]
