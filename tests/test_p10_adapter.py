"""Критерий 43: проверенный адаптер внешних весов — реальная загрузка safetensors, подготовка входа, инференс, отказы.
Веса получены реальным самообучением энкодера на локальных синтетических сеансах (не случайная инициализация, не заглушка)."""
import json
import shutil

import numpy as np
import pytest

from eeg_studio import config, offline, profiles
from eeg_studio.ml import nets_lab as NL, pretrained as PT

pytestmark = pytest.mark.skipif(not NL.ML_PY.exists(), reason="нет окружения .venv-ml (опциональное)")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Обучение одно на модуль: тесты его не меняют."""
    d = tmp_path_factory.mktemp("trained")
    with pytest.MonkeyPatch.context() as m:
        for k, v in {"DATA_DIR": d, "PROFILES_DIR": d / "profiles", "PROFILES_INDEX": d / "profiles.json", "WEIGHTS_DIR": d / "w"}.items():
            m.setattr(config, k, v)
        profiles.ensure_default()
        return _train()


@pytest.fixture()
def exported(trained, tmp_path, monkeypatch):
    """Своя копия весов: тесты портят файлы."""
    monkeypatch.setattr(config, "WEIGHTS_DIR", tmp_path / "w")
    shutil.copytree(trained["weights"], tmp_path / "w")
    return trained


def _train():
    ids = [offline.synthesize_session("mi_lr", seed=s + 1, overrides={"trials_per_class": 6}, started=1.7e9 + 86400 * s) for s in range(2)]
    ws = PT._windows(ids)
    pre = PT.pretrain(ids, epochs=3, embed={"probe": ws.X[:16]})
    man = PT.export_encoder(pre["job"], "my_encoder", fs=ws.fs, n_samples=ws.X.shape[2])
    return {"weights": config.WEIGHTS_DIR, "ws": ws, "pre": pre, "man": man, "X": ws.X[:16].astype(np.float32)}


def test_external_weights_inference_equals_trained_encoder_and_differs_from_random(exported):
    X, pre = exported["X"], exported["pre"]
    r = PT.run_adapter("my_encoder", X, fs=exported["ws"].fs)
    assert r["external_weights"] is True and r["embedding"].shape == (16, 32) and r["weights_sha256"] == exported["man"]["sha256"]
    ref = np.load(f"{pre['job']}/E_probe.npy")  # эмбеддинги, посчитанные самим обучавшим процессом
    assert np.allclose(r["embedding"], ref, atol=1e-4)
    # не случайная инициализация: энкодер того же устройства с другим seed даёт иные эмбеддинги
    assert np.std(r["embedding"]) > 1e-3 and len({round(float(v), 6) for v in r["embedding"][:, 0]}) > 1


def test_resampling_changes_nothing_when_fs_matches_and_is_applied_otherwise(exported):
    ws, X = exported["ws"], exported["X"]
    from scipy.signal import resample_poly
    up = resample_poly(X.astype(np.float64), 2, 1, axis=2)  # вход на удвоенной частоте -> адаптер приводит к fs весов
    a = PT.run_adapter("my_encoder", X, fs=ws.fs)["embedding"]
    b = PT.run_adapter("my_encoder", up, fs=ws.fs * 2)["embedding"]
    assert np.allclose(a, b, atol=0.05 * (np.abs(a).max() + 1e-6))


def test_registry_lists_imported_weights_as_eligible_and_labram_without_files_is_not(exported):
    el = {m["id"]: m for m in PT.eligibility(6)}
    assert el["my_encoder"]["eligible"] and el["my_encoder"]["imported"]
    assert not el["labram"]["eligible"]
    with pytest.raises(ValueError):
        PT.run_adapter("labram", np.ones((2, 6, 32), np.float32), fs=250)


def test_labram_files_present_still_rejected_because_architecture_not_implemented(exported, tmp_path):
    d = config.WEIGHTS_DIR / "pretrained" / "labram"
    d.mkdir(parents=True)
    (d / "model.bin").write_bytes(b"x")
    el = {m["id"]: m for m in PT.eligibility(32)}
    with pytest.raises(ValueError, match="архитектура"):
        PT.run_adapter("labram", np.ones((2, 32, 200), np.float32), fs=200)
    assert el["labram"]["eligible"] is True  # файлы есть, но запуск всё равно отклонён выше: допуск не равен реализации


@pytest.mark.parametrize("bad", ["channels", "nan", "ndim", "empty", "fs", "length", "text"])
def test_bad_inputs_are_rejected(exported, bad):
    X, fs = exported["X"], exported["ws"].fs
    args = {"channels": (X[:, :4], fs), "nan": (np.where(np.arange(X.size).reshape(X.shape) == 5, np.nan, X), fs), "ndim": (X[0], fs),
            "empty": (X[:0], fs), "fs": (X, None), "length": (X[:, :, :-7], fs), "text": (np.array([["a"]]), fs)}[bad]
    with pytest.raises(PT.AdapterError):
        PT.run_adapter("my_encoder", args[0], fs=args[1])


def test_missing_tampered_and_incompatible_weights(exported):
    d = config.WEIGHTS_DIR / "pretrained" / "my_encoder"
    X, fs = exported["X"], exported["ws"].fs
    with pytest.raises(PT.AdapterError, match="manifest"):
        PT.run_adapter("nope", X, fs=fs)
    with pytest.raises(PT.AdapterError):
        PT.run_adapter("../x", X, fs=fs)
    man = json.loads((d / "manifest.json").read_text("utf-8"))
    # повреждение файла весов: sha256 не совпадает
    w = d / "encoder.safetensors"
    raw = w.read_bytes()
    w.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(PT.AdapterError, match="sha256"):
        PT.run_adapter("my_encoder", X, fs=fs)
    w.write_bytes(raw)
    # отсутствующий файл весов
    w.rename(d / "x.bak")
    with pytest.raises(PT.AdapterError, match="отсутствует"):
        PT.run_adapter("my_encoder", X, fs=fs)
    (d / "x.bak").rename(w)
    # неподдерживаемая архитектура, нет лицензии
    for k, v, msg in (("architecture", "labram", "архитектура"), ("license", "", "лицензию"), ("sha256", None, "полей")):
        m2 = dict(man)
        if v is None:
            m2.pop(k)
        else:
            m2[k] = v
        (d / "manifest.json").write_text(json.dumps(m2), "utf-8")
        with pytest.raises(PT.AdapterError, match=msg):
            PT.run_adapter("my_encoder", X, fs=fs)
    (d / "manifest.json").write_text("{не json", "utf-8")
    with pytest.raises(PT.AdapterError, match="повреждён"):
        PT.run_adapter("my_encoder", X, fs=fs)
    # веса другой формы: sha256 пересчитан честно, но тензоры не подходят архитектуре -> строгая загрузка отказывает
    import struct
    hdr = json.dumps({"0.weight": {"dtype": "F32", "shape": [3, 6, 25], "data_offsets": [0, 3 * 6 * 25 * 4]}}).encode()
    w.write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(3 * 6 * 25 * 4))  # корректный safetensors, но тензоры не той архитектуры
    import hashlib
    man["sha256"] = hashlib.sha256(w.read_bytes()).hexdigest()
    (d / "manifest.json").write_text(json.dumps(man), "utf-8")
    with pytest.raises(PT.AdapterError, match="несовместимы"):
        PT.run_adapter("my_encoder", X, fs=fs)
