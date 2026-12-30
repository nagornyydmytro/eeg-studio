"""Критерии 22 и 31 в полной формулировке мастер-плана и отмена обучения сети."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import offline
from eeg_studio.ml import decoders as D
from eeg_studio.ml import nets_lab as NL
from eeg_studio.ml import typing_tasks as TT
from eeg_studio.ml import visual_decode as VD

T = {"show": 0.5, "delay": 0.5, "imagine": 2.0, "rest": 2.2, "cue": 1.5}


def test_error_rates_follow_declared_rules():
    assert D.error_rates(["Ёлка", "дом"], ["елка", "дом"]) == {"cer": 0.0, "wer": 0.0}
    r = D.error_rates(["кот", "дом"], ["кит", "дом"])
    assert r["wer"] == 0.5 and r["cer"] == pytest.approx(1 / 7)
    assert D.edit_distance("abc", "") == 3 and D.edit_distance("kitten", "sitting") == 3


def test_bigram_prior_is_a_distribution_learned_from_training_order():
    p = D.BigramPrior([["a", "b"] * 20])
    d = p.prior(["a"], ["a", "b"])
    assert sum(d.values()) == pytest.approx(1) and d["b"] > 0.8
    assert D.BigramPrior([]).prior([], ["a", "b"]) == {"a": 0.5, "b": 0.5}


def _ids(**kw):
    return [offline.synthesize_typing_session("inner", seed=s + 1, n_items=24, vocab_size=4, started=1.7e9 + 86400 * s, timings=T, **kw) for s in range(2)]


def test_decoders_are_compared_on_the_same_trials():
    r = TT.compare_decoders(_ids(), win_s=1.0)
    assert set(r["results"]) == {"eeg_only", "text_only", "combined"} and 16 <= r["n_trials"] <= 24
    assert r["results"]["eeg_only"]["balanced_accuracy"] > r["results"]["text_only"]["balanced_accuracy"]  # порядок слов случайный, класс виден только в сигнале
    assert r["label"] == "СИНТЕТИКА" and not r["eeg_adds_to_text"]["supported"] and r["warnings"]


def test_predictable_order_is_credited_to_text_not_to_eeg():
    r = TT.compare_decoders(_ids(plan_seed=7), win_s=1.0)
    assert r["results"]["text_only"]["balanced_accuracy"] > 0.5


def test_generator_uses_only_features_and_controls_win_when_eeg_is_noise():
    truth = [{"size": 0.3, "x": x, "y": 0.0} for x in np.linspace(-0.3, 0.3, 8)]
    const = [{"size": 0.3, "x": 0.0, "y": 0.0}] * 8
    assert VD.generator_eval(truth, const, truth)["beats_controls"]
    r = VD.generator_eval(const, const, truth)
    assert not r["beats_controls"] and set(r["per_seed"]) == {0, 1, 2}
    assert {g["id"]: g["available"] for g in VD.generator_availability()} == {"geometry": True, "diffusion": False}


def test_network_training_can_be_cancelled_and_leaves_no_report(monkeypatch):

    from eeg_studio.app import create_app
    ids = [offline.synthesize_session("mi_lr", seed=1, overrides={"trials_per_class": 2})]

    def slow(ids, arch, job_dir=None, **kw):
        t0 = time.time()
        while not (job_dir / "cancel").exists():
            assert time.time() - t0 < 20
            time.sleep(0.05)
        return {"run": {"status": "cancelled"}}
    monkeypatch.setattr(NL, "train_net", slow)
    app = create_app(port=8765, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-EEG-Token": "TESTTOKEN"}) as c:
        r = c.post("/api/jobs", json={"kind": "net_train", "sessions": ids, "arch": "eegnet"})
        jid = r.json()["id"]
        assert c.post(f"/api/jobs/{jid}/cancel", json={}).status_code == 200
        t0 = time.time()
        while (j := c.get(f"/api/jobs/{jid}").json())["status"] == "running" and time.time() - t0 < 20:
            time.sleep(0.05)
        assert j["status"] == "cancelled" and j["report"] is None and j["result"] is None
        assert c.post(f"/api/jobs/{jid}/cancel", json={}).status_code == 409

