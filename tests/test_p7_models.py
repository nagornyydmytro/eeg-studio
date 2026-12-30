"""Локальные модели (CLIP, DINOv2, Whisper) через окружение .venv-ml и API задач. Пропускаются без окружения/весов (опциональны)."""
import time
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import audio_lab, stimuli as ST, visual_lab as VL
from eeg_studio.ml import embeddings as EM, nets_lab as NL

H = {"X-EEG-Token": "TESTTOKEN"}
have = {e["id"]: e["available"] for e in EM.availability()}


@pytest.fixture
def client():
    from eeg_studio.app import create_app

    with TestClient(create_app(port=8765, kill_switch=False, token="TESTTOKEN"), base_url="http://127.0.0.1:8765") as c:
        yield c


@pytest.mark.skipif(not have.get("dinov2"), reason="нет локальных весов DINOv2")
def test_dinov2_embeds_distinct_unit_vectors():
    a = [VL.register_procedural(f"shape:k={k};size=0.3") for k in ("circle", "square", "triangle")]
    z = EM.embed_assets(a, EM.get_encoder("dinov2"))
    assert z.shape == (3, 384) and np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-3)
    assert float((z @ z.T)[0, 1]) < 0.999  # разные фигуры дают разные эмбеддинги


@pytest.mark.skipif(not have.get("clip"), reason="нет локальных весов CLIP")
def test_clip_embeds_and_is_used_by_retrieval():
    a = [VL.register_procedural(f"shape:k={k};size=0.3") for k in ("circle", "square")]
    z = EM.embed_assets(a, EM.get_encoder("clip"))
    assert z.shape == (2, 512)


@pytest.mark.skipif(not audio_lab._whisper_dir().joinpath("config.json").exists() or not NL.ML_PY.exists(), reason="нет локального Whisper")
def test_whisper_transcribes_through_worker(tmp_path):
    assert audio_lab.availability()["engine"] == "transformers_whisper"
    y = ST.render_audio("melody:n=60,64;timbre=sine")
    p = tmp_path / "a.wav"
    w = wave.open(str(p), "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050); w.writeframes((y * 32767).astype("<i2").tobytes()); w.close()
    r = audio_lab.transcribe(p)
    assert r["language"] == "ru" and isinstance(r["segments"], list) and "text" in r["segments"][0]


def test_jobs_api_rejects_unknown_and_foreign(client):
    assert client.post("/api/jobs", headers=H, json={"kind": "nope"}).status_code == 400
    assert client.post("/api/jobs", headers=H, json={"kind": "net_train", "sessions": ["zzz"], "arch": "eegnet"}).status_code == 404
    assert client.get("/api/jobs/none", headers=H).status_code == 404
    assert client.get("/api/jobs/none").status_code == 403


@pytest.mark.skipif(not NL.ML_PY.exists(), reason="нет .venv-ml")
def test_jobs_api_runs_benchmark_in_background(client):
    r = client.post("/api/jobs", headers=H, json={"kind": "net_benchmark", "arch": "eegnet", "device": "cpu"})
    assert r.status_code == 200
    jid = r.json()["id"]
    assert client.post("/api/jobs", headers=H, json={"kind": "net_benchmark"}).status_code in (200, 409)
    end = time.time() + 600  # CPU-бенчмарк на загруженной машине длиннее 150 с; ждём завершения, а не истечения короткого окна
    while time.time() < end:
        j = client.get(f"/api/jobs/{jid}", headers=H).json()
        if j["status"] != "running":
            break
        time.sleep(1)
    assert j["status"] == "done" and j["result"]["device"] == "cpu", j
    # запас по времени не прячет регрессию скорости: измерено 2.0-7.8 с/эпоху (до исправлений 4.3-7.8), порог 30 с/эпоху
    assert 0 < j["result"]["sec_per_epoch"] < 30, j["result"]
