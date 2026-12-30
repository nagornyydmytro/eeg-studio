"""P6 звук и когнитивные задачи (34–38)."""
import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import offline, stimuli as ST, studies
from eeg_studio.experiments import library_ext
from eeg_studio.ml import trf as TRF

H = {"X-EEG-Token": "TESTTOKEN"}


@pytest.fixture
def client():
    from eeg_studio.app import create_app

    with TestClient(create_app(port=8765, kill_switch=False, token="TESTTOKEN"), base_url="http://127.0.0.1:8765") as c:
        yield c


def test_all_audio_protocols_safe_and_separated():
    ids = {p.id for p in library_ext.AUDIO}
    assert {"aud_pitch", "aud_level", "aud_rhythm", "aud_timbre", "aud_melody", "aud_speech", "aud_imag_melody", "aud_imag_speech"} <= ids
    for p in library_ext.AUDIO:
        assert p.stimulus == "audio" and p.rest_s >= 2.5
        for c in p.classes:
            s = ST.validate(c.glyph)
            if s.kind != "speech":
                y = ST.render_audio(c.glyph)
                a = ST.audio_safe(y)
                assert a["safe"] and a["peak_dbfs"] <= -11.9 and a["faded_in"] and a["faded_out"]
    # слышимое и воображаемое — разные методы и группы совместимости; воображаемая речь отдельно от внутренней речи без звука
    assert studies.BY_ID["aud_melody"].spec.label_method == "perception_auditory"
    assert studies.BY_ID["aud_imag_melody"].spec.label_method == "auditory_imagery"
    assert studies.BY_ID["aud_melody"].compat_group != studies.BY_ID["aud_imag_melody"].compat_group
    assert studies.BY_ID["aud_imag_speech"].compat_group != studies.BY_ID["ctl_inner"].compat_group
    assert studies.BY_ID["aud_imag_melody"].spec.hidden_phases == ["delay", "imagine"]


def test_audio_levels_ordered_and_loud_rejected():
    peaks = [float(np.abs(ST.render_audio(c.glyph)).max()) for c in library_ext.EXTENDED_BY_ID["aud_level"].classes]
    assert peaks == sorted(peaks) and peaks[-1] <= ST.LIMIT + 1e-6
    with pytest.raises(ST.StimulusError):
        ST.validate("tone:f=440;lvl=0.5")


def test_cognitive_catalogue_does_not_claim_abilities():
    s = studies.BY_ID["cog_lab"]
    assert s.spec.label_method == "cognitive_task" and len(library_ext.EXTENDED_BY_ID["cog_lab"].classes) == 4
    assert "способност" in library_ext.EXTENDED_BY_ID["cog_lab"].summary


def test_trf_recovers_known_response_and_rejects_noise():
    fs, n = 50.0, 6000
    rng = np.random.default_rng(1)
    env = np.abs(np.convolve(rng.normal(size=n), np.ones(10) / 10, "same")) + 0.05
    k = np.exp(-np.arange(8) / 3)
    resp = np.convolve(env, k)[:n]
    eeg = np.stack([resp * w + rng.normal(0, 1.0, n) for w in (1.0, -0.5, 0.3, 0.0, 0.2, 0.1)], 1)
    r = TRF.fit_predict_trf(eeg, env, fs, 0.0, 0.3)
    assert r["supported"] and r["pearson"] > 0.3 and r["controls"]["shifted_audio_p95"] < r["pearson"]
    nz = TRF.fit_predict_trf(rng.normal(size=(n, 6)), env, fs, 0.0, 0.3)
    assert not nz["supported"]


def test_trf_on_synthetic_sessions_is_labelled_not_a_result():
    ids = [offline.synthesize_session("aud_melody", seed=s + 1, overrides={"trials_per_class": 8}) for s in range(2)]
    r = TRF.trf_sessions(ids)
    assert r["label"] == "СИНТЕТИКА" and r["practical_ready"] is False and r["n_stimuli"] > 0
    assert not r["supported"]  # симулятор не моделирует отклик на звук


def test_trf_refuses_session_without_audio():
    sid = offline.synthesize_session("vis_shapes", seed=1, overrides={"trials_per_class": 5})
    with pytest.raises(ValueError, match="звуков"):
        TRF.trf_sessions([sid])


def test_preview_wav_safe_and_bad_spec(client):
    r = client.get("/api/audio_stim/preview", headers=H, params={"spec": "melody:n=60,64,67;timbre=saw"})
    assert r.status_code == 200
    w = wave.open(io.BytesIO(r.content))
    x = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32768.0
    assert np.abs(x).max() <= 0.26 and abs(x[0]) < 0.01
    assert client.get("/api/audio_stim/preview", headers=H, params={"spec": "tone:f=440;lvl=0.9"}).status_code == 400
    assert client.get("/api/audio_stim/preview", headers=H, params={"spec": "speech:t=дом"}).status_code == 400
    assert client.get("/api/audio_stim/preview", params={"spec": "tone:f=440"}).status_code == 403
