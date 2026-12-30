"""P7 (42–45): EEGNet и компактный Conformer в отдельном окружении, воспроизводимость, чекпоинт/отмена/возобновление, бенчмарк, реестр предобученных, персональный энкодер."""
import functools
import json
import time

import numpy as np
import pytest

from eeg_studio import offline
from eeg_studio.ml import nets_lab as NL, pretrained as PT

pytestmark = pytest.mark.skipif(not NL.ML_PY.exists(), reason="нет окружения .venv-ml (опциональное)")
DAY = 86400


def _sessions(n=2, pid="mi_lr", tpc=10):
    return [offline.synthesize_session(pid, seed=s + 1, overrides={"trials_per_class": tpc}, started=1.7e9 + DAY * s) for s in range(n)]


def test_status_reports_torch_and_gpu_honestly():
    st = NL.status()
    assert st["available"] and st["torch"] and "cuda" in st


def test_both_architectures_train_and_compare_with_classical_on_same_split():
    ids = _sessions(3)
    for arch in ("eegnet", "conformer"):
        r = NL.train_net(ids, arch, epochs=4, seed=0)
        assert r["run"]["status"] == "done" and r["realtime"] is False and r["practical_ready"] is False and r["label"] == "СИНТЕТИКА"
        assert 0 <= r["test_bacc"] <= 1 and "baseline_bp_lda_bacc" in r and 0 < r["permutation_p"] <= 1
        assert r["run"]["n_params"] > 1000 and r["split"]


def test_checkpoint_cancel_and_resume(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6, 500)).astype(np.float32)
    y = rng.integers(0, 2, 400)
    job = tmp_path / "j"
    p = NL.run_job(job, "eegnet", X, y, np.arange(400), X[:40], y[:40], 2, 250.0, epochs=40, patience=99, start_only=True)
    end = time.time() + 120
    while time.time() < end and not (job / "progress.json").exists():
        time.sleep(0.2)
    (job / "cancel").write_text("1")
    p.wait(timeout=120)
    r1 = json.loads((job / "result.json").read_text("utf-8"))
    assert r1["status"] == "cancelled" and 1 <= r1["epochs_done"] < 40 and (job / "checkpoint.pt").exists()
    r2 = NL.run_job(job, "eegnet", X, y, np.arange(400), X[:40], y[:40], 2, 250.0, epochs=r1["epochs_done"] + 2, patience=99)
    assert r2["status"] == "done" and r2["resumed"] and r2["epochs_done"] == r1["epochs_done"] + 2


def test_cpu_fallback_and_benchmark_reports_vram():
    b = NL.benchmark("eegnet", n=128, epochs=1, device="cpu")
    assert b["device"] == "cpu" and b["vram_peak_mb"] is None and b["sec_per_epoch"] > 0
    if NL.status().get("cuda"):
        g = NL.benchmark("conformer", n=128, epochs=1)
        assert g["device"] == "cuda" and 0 < g["vram_peak_mb"] < 4000  # влезает в 8 ГБ с запасом


def test_pretrained_registry_blocks_ineligible_and_no_autodownload():
    el = {m["id"]: m for m in PT.eligibility(6)}
    assert not el["labram"]["eligible"] and any("каналов" in r for r in el["labram"]["reasons"])
    assert not el["biot"]["eligible"] and any("весов" in r for r in el["biot"]["reasons"])
    assert el["personal_ssl"]["eligible"]


def test_self_supervised_training_repeats_with_the_same_seed():
    s = _sessions(1, tpc=8)
    a, b = (PT.pretrain(s, epochs=3, seed=0)["loss"] for _ in range(2))
    assert np.allclose(a, b, rtol=1e-3)


def test_personal_encoder_few_shot_and_continual_labelled(monkeypatch):
    monkeypatch.setattr(PT, "pretrain", functools.partial(PT.pretrain, epochs=5))  # проверяется устройство расчёта, а не качество обучения
    a, b, c = _sessions(3, tpc=8)
    r = PT.few_shot_eval([a, b], [a, b, c], ks=(5,), scratch_epochs=6)
    assert set(r["by_k"]["5"]) == {"frozen_encoder_probe", "bp_lda_few", "eegnet_scratch", "n_labeled"} and r["label"] == "СИНТЕТИКА" and r["practical_ready"] is False
    assert r["pretrain"]["loss"][-1] <= r["pretrain"]["loss"][0] * 1.05  # потеря реконструкции не растёт
    k = PT.continual_eval([a], [b])
    assert k["continued"] and -1 <= k["embedding_shift_cosine"] <= 1 and "forgetting_flag" in k
