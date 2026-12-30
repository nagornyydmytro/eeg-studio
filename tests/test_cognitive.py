"""Задания с ответами: ряды стимулов, ответы, волны условного участника с известной правдой, проверка на ложные находки."""
from __future__ import annotations

import collections
import random
import time

import numpy as np
import pytest

from eeg_studio import analysis as A
from eeg_studio import cog_methods as M
from eeg_studio import offline, stimuli, storage, studies
from eeg_studio.experiments import engine, guides, library, library_cog, tasks
from eeg_studio.sources.simulator import SLOWING_S, SSRT_S, WAVES, Participant
from tests.test_profiles import _client, _hdr

P = {p.id: p for p in library_cog.PROTOCOLS}
ALL = pytest.mark.parametrize("p", library_cog.PROTOCOLS, ids=lambda p: p.id)


def segs(p, seed=1, **o):
    return engine.build_timeline(p, random.Random(seed), o)


def main(p, seed=1, **o):
    return [s for s in segs(p, seed, **o) if s.item and not s.item.get("practice")]


def session(pid, seed=3, effect=1.0, **o):
    pos = list(P[pid].positions)
    return offline.synthesize_session(pid, seed=seed, overrides=o, effect=effect, positions=(pos + [x for x in ("Fz", "Cz", "Pz", "FCz", "Oz", "C3", "C4") if x not in pos])[:6])


# ---------------------------------------------------------------- ряды
@ALL
def test_sequence_is_reproducible_valid_and_never_flickers(p):
    a, b, c = segs(p, 1), segs(p, 1), segs(p, 2)
    assert a == b and a != c
    t, last, ids = 0.0, -9.0, {k["id"] for k in p.task["keys"]}
    for s in a:
        if s.phase == "cue":
            i = s.item
            for v in (i["v"], i["a"]):
                if v:
                    stimuli.validate(v)
            assert i["v"] or i["a"]
            assert i["ans"] in (None, "any") or i["ans"] in ids
            if i["v"]:
                assert t - last >= tasks.MIN_SOA_S - 1e-9 and i["dur"] >= tasks.MIN_SHOW_S
                last = t
            if "say_at" in i:  # подсказка появляется сама: до неё и после неё та же пауза
                assert i["say_at"] >= tasks.MIN_SOA_S
        t += s.dur
    n = collections.Counter(s.class_id for s in a if s.item and not s.item.get("practice"))
    assert set(n) == {k.id for k in p.classes}
    assert abs(p.duration_s - sum(s.dur for s in a)) < 0.05 * p.duration_s


def test_rare_events_and_balance():
    for pid, odd, share in (("cog_gonogo", "gn_nogo", 0.25), ("cog_stop", "sp_stop", 0.25), ("erp_oddball", "ao_tgt", 0.2), ("erp_mmn", "mm_dev", 0.2)):
        x = [s.class_id for s in main(P[pid])]
        assert x.count(odd) == round(share * len(x))
        assert not any(a == b == odd for a, b in zip(x, x[1:])) and odd not in x[:2]
    x = [s.class_id for s in main(P["cog_flanker"])]
    assert x.count("fl_con") == x.count("fl_inc") and all(len(set(x[i:i + 5])) == 2 for i in range(len(x) - 4))


def test_answers_follow_the_rules():
    for s in main(P["cog_flanker"]):
        assert s.item["ans"] == {"L": "left", "R": "right"}[s.item["v"][-3]] and (len(set(s.item["v"][-5:])) == 1) == (s.class_id == "fl_con")
    for s in main(P["cog_stroop"]):
        q = stimuli.parse(s.item["v"]).params
        assert s.item["ans"] == q["c"] and (tasks.COLORS[q["c"]] == q["t"]) == (s.class_id == "st_con")
    for s in main(P["cog_arith"]):
        left, right = s.item["v"].split("=", 1)[1].split(" = ")
        assert (eval(left.replace("−", "-")) == int(right)) == (s.item["ans"] == "yes")  # noqa: S307 — строка из своего же ряда
    seq = main(P["cog_nback"])
    for b in {s.item["block"] for s in seq}:
        x = [s for s in seq if s.item["block"] == b]
        if x[0].class_id.startswith("nb2"):
            assert all((i >= 2 and s.item["v"] == x[i - 2].item["v"]) == (s.item["ans"] == "yes") for i, s in enumerate(x))
    x = main(P["cog_switch"])
    rule = lambda s: stimuli.parse(s.item["v"]).params["k"]
    assert all((rule(a) != rule(b)) == (b.class_id == "sw_new") for a, b in zip(x, x[1:]) if a.item["block"] == b.item["block"])
    x = main(P["cog_sternberg"])
    for a, b in zip(x[::2], x[1::2]):
        ds = stimuli.parse(a.item["v"]).params["t"].split()
        assert len(set(ds)) == int(a.class_id[-1]) and (stimuli.parse(b.item["v"]).params["t"] in ds) == (b.item["ans"] == "yes")
    for s in main(P["erp_pitch"]):
        if s.item["role"] == "cmp":
            assert (float(stimuli.parse(s.item["a"]).params["f"]) > 1000) == (s.item["ans"] == "high")


def test_practice_is_separate_and_can_be_switched_off():
    p = P["cog_flanker"]
    warm = [s for s in segs(p) if s.item and s.item.get("practice")]
    assert len(warm) == p.task["practice"] and all(s.item["block"] == 0 for s in warm)
    assert not any(s.item and s.item.get("practice") for s in segs(p, practice=0))


def test_task_and_seed_are_stored_only_for_tasks():
    assert studies.experiment_stamp(P["cog_rt"])["task"]["gen"] == "rt"
    assert "task" not in studies.experiment_stamp(library.BY_ID["alpha_eyes"])


# ---------------------------------------------------------------- статистика
def test_statistics():
    assert M.dprime(50, 100, 50, 100) == 0 and M.dprime(95, 100, 5, 100) == pytest.approx(3.206, abs=0.001)
    go = np.arange(400.0, 600.0)
    assert M.ssrt(go, 200, 1300, 0.5, 250) == pytest.approx(249)  # медиана 499 минус средняя задержка
    t = lambda ok, rt: {"ok": ok, "rt": rt, "block": 1}
    assert M.post_error([t(True, 400), t(False, 300), t(True, 450), t(True, 400)]).tolist() == [50]


def test_false_positive_rate_is_nominal():
    q, rng = {**M._BASE, "permutations": 399, "bootstrap": 50}, np.random.default_rng(5)
    hit = np.mean([M.contrast(rng.normal(0, 3, 25), rng.normal(0, 1, 120), q, rng)["p"] < 0.05 for _ in range(200)])
    even = np.mean([M.contrast(rng.exponential(1, 40), rng.exponential(1, 40), q, rng)["p"] < 0.05 for _ in range(400)])
    k = (np.repeat(range(0, 8, 2), 10), np.repeat(range(1, 8, 2), 10))
    drift = lambda b: rng.normal(0, 1, 40) + np.repeat(rng.normal(0, 2, 4), 10)  # блоки отличаются сами по себе
    block = np.mean([M.contrast(drift(0), drift(1), q, rng, blocks=k)["p"] < 0.05 for _ in range(300)])
    assert 0.02 <= even <= 0.08 and block <= 0.06 and hit <= 0.09  # hit: редкое условие с большим разбросом, простая разность средних ошибалась бы чаще


# ---------------------------------------------------------------- отчёт по условному участнику
@pytest.mark.parametrize("pid,wave,pk,sign", [("cog_flanker", "ern", "ern", -1), ("erp_oddball", "p3b", "p3b", 1), ("cog_reward", "rewp", "rewp", 1)])
def test_known_waves_are_recovered(pid, wave, pk, sign):
    r = A.analyse(session(pid))
    assert r["verdict"]["level"] == "clear", r["verdict"]
    s = next(x for x in r["stats"] if x["id"] == wave)
    assert np.sign(s["value"]) == sign and s["ci"][0] * s["ci"][1] > 0 and s["p"] < 0.01 and s["sme"] and s["n"][0] >= 8
    assert abs(s["latency_ms"] - 1000 * WAVES[pk][0]) <= 35  # пик известен заранее
    fig = r["figures"][0]
    assert fig["kind"] == "line" and all(len(q["y"]) == len(q["lo"]) == len(q["hi"]) == len(fig["x"]) for q in fig["series"]) and "программным меткам" in fig["xlabel"]
    assert r["sync"][0]["value"] == 100 and len(r["sync"]) > 3
    from eeg_studio import report_files
    rows = report_files.trials(r["session"], r)
    assert rows[0][4] == "Время ответа, мс" and len(rows) > 60 and all(len(x) == 6 for x in rows)
    assert r["digest"] == A.analyse(r["session"], force=True)["digest"]


def test_behaviour_is_recovered():
    r = A.analyse(session("cog_stop"))
    assert r["metrics"]["cg_ssrt"] == pytest.approx(1000 * SSRT_S, abs=35) and 35 <= r["metrics"]["cg_stop_rate"] <= 65
    r = A.analyse(session("cog_flanker"))
    assert r["metrics"]["cg_pes"] == pytest.approx(1000 * SLOWING_S, abs=45) and 45 < r["metrics"]["cg_rt_diff"] < 120


@pytest.mark.parametrize("pid", ["erp_visual", "cog_reward", "erp_mmn"])
def test_no_effect_means_no_finding(pid):
    r = A.analyse(session(pid, seed=11, effect=0.0))
    assert r["verdict"]["level"] == "absent" and "не значит" in r["verdict"]["text"]


@ALL
def test_every_protocol_runs_short_and_never_concludes_from_too_little(p):
    r = A.analyse(session(p.id, trials_per_class=5, prep_s=0, break_s=1, practice=0))
    assert r["method"] == p.method and r["verdict"]["level"] == "insufficient", r["verdict"]
    assert not any(w in (r["verdict"]["text"] + " ".join(r["notes"])).lower() for w in ("диагноз", "патолог", "норма "))


def test_no_answers_means_no_conclusion(monkeypatch):
    monkeypatch.setattr(Participant, "answer", lambda *a, **k: None)
    r = A.analyse(session("cog_stroop"))
    assert r["verdict"]["level"] == "insufficient" and "Пропущено" in r["verdict"]["text"]


# ---------------------------------------------------------------- живой запуск
def _wait(f, sec):
    t = time.time()
    while not (v := f()) and time.time() - t < sec:
        time.sleep(0.02)
    return v


def test_live_run_accepts_only_declared_answers():
    c, app = _client()
    with c:
        hub = app.state.hub
        assert _wait(lambda: hub.live, 10)
        post = lambda u, b: c.post(u, headers=_hdr(), json=b)
        r = post("/api/experiments/start", {"id": "cog_flanker", "overrides": {"trials_per_class": 3, "prep_s": 0, "practice": 0, "break_s": 0.5}, "record": True})
        assert r.status_code == 200, r.text
        sid, done, k = hub.recorder.id, set(), 0
        ev = lambda ref, info, kind, payload, **kw: post("/api/events", {"kind": kind, "run_id": hub.run_id, "ref_event_id": ref, "phase": info["phase"], "trial": info["trial"], "source_role": "studio_ui",
                                                                        "label_source": "physical_action" if kind == "response" else "system", "client": {"visibility": "visible"}, "payload": payload, **kw})
        while not hub.runner.finished:
            for ref, info in list(hub.issued_events.items()):
                if ref in done or not info.get("item"):
                    continue
                done.add(ref)
                assert ev(ref, info, "render_ack", {"basis": "raf", "frame_ms": 16.7, "late_ms": 20}).status_code == 200
                if not k:
                    assert ev(ref, info, "response", {"resp": "up", "rt_ms": 300, "n": 1, "by": "key"}).status_code != 200
                    assert ev(ref, info, "response", {"resp": "left", "rt_ms": 300}).status_code != 200
                    assert ev(ref, info, "response", {"resp": "left", "rt_ms": 300, "n": 1, "by": "key"}, trial=info["trial"] + 1).status_code != 200
                k += 1
                assert ev(ref, info, "response", {"resp": info["item"]["ans"], "rt_ms": 300 + k, "n": 1, "by": "key"}).status_code == 200
                assert ev(ref, info, "display_timing", {"frames": 60, "frame_ms": 16.7, "stimuli": k}).status_code == 200
            time.sleep(0.02)
        assert k == 6 and _wait(lambda: storage.open_session(sid).meta.get("status") == "done", 10)
        s = storage.open_session(sid)
        assert s.meta["experiment"]["seed"] >= 0 and s.meta["experiment"]["task"]["gen"] == "flanker"
        tr, seen = M.trials({**A._load(sid)}, A.PARAMS["cog_flanker"])
        assert len(tr) == 6 and all(t["ok"] and 300 < t["rt"] < 310 for t in tr) and seen["total"] == 6
        assert c.get(f"/api/results/{sid}", headers=_hdr()).json()["verdict"]["level"] == "insufficient"


def test_answers_are_rejected_outside_tasks():
    c, app = _client()
    with c:
        hub = app.state.hub
        assert _wait(lambda: hub.live, 10)
        assert c.post("/api/experiments/start", headers=_hdr(), json={"id": "alpha_eyes", "overrides": {"trials_per_class": 1, "prep_s": 0, "cue_s": 3, "rest_s": 0}, "record": True}).status_code == 200
        ref, info = _wait(lambda: next(((k, v) for k, v in hub.issued_events.items() if v["phase"] == "cue"), None), 5)
        r = c.post("/api/events", headers=_hdr(), json={"kind": "response", "run_id": hub.run_id, "ref_event_id": ref, "phase": "cue", "trial": info["trial"], "source_role": "studio_ui", "label_source": "physical_action",
                                                        "payload": {"resp": "left", "rt_ms": 300, "n": 1, "by": "key"}})
        assert r.status_code != 200


def test_references_belong_to_the_catalogue():
    from eeg_studio import research
    for p in P.values():
        assert len(research.of(p.refs)) == len(p.refs) >= 2 and guides.guide(p)["sources"]
