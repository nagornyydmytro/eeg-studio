"""Критерий 40: MOABB — рабочий конвейер экспорт (scripts/moabb_export.py, реальная библиотека MOABB) -> импорт эпох -> окна обучения.
Без сети: FakeDataset из самой MOABB. Реальный экспорт запускается только если задан EEG_MOABB_PYTHON (окружение с moabb)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eeg_studio import importers as IM, storage
from eeg_studio.ml.dataset import build_windows

ROOT = Path(__file__).resolve().parents[1]


def _fixture(folder: Path, n=12, fs=128.0, t=384):
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1e-5, (n, 6, t))  # вольты, как отдаёт MNE/MOABB
    y = np.array(["left_hand", "right_hand"] * (n // 2))
    folder.mkdir()
    np.savez(folder / "epochs.npz", X=X.astype(np.float32), y=y, fs=fs, channels=np.array(["C3", "Cz", "C4", "Pz", "O1", "O2"]), unit="V")
    return X, y


def test_epochs_import_units_labels_gaps_and_windows(tmp_path):
    X, y = _fixture(tmp_path / "m")
    sid = IM.import_moabb_local(str(tmp_path / "m"), "moabb", "cc-by", "FakeDataset")
    r = storage.open_session(sid)
    assert r.meta["source_kind"] == "dataset" and r.meta["downloaded_by_app"] is False and r.meta["unit"] == "мкВ"
    raw = r.read()
    assert raw.shape == (12 * 384, 6) and np.allclose(raw[:384].T, X[0] * 1e6, rtol=1e-4, atol=1e-3)  # В -> мкВ
    ev = [e for e in r.events({"segment_start"})]
    assert [e["class_id"] for e in ev] == list(y) and {e["label_source"] for e in ev} == {"dataset_annotation"}
    ws = build_windows([sid], win_s=1.0, step_s=0.5, skip_cue_s=0.0, reject_artifacts=False)
    assert set(ws.y) == {"left_hand", "right_hand"} and ws.source_kind == "dataset"
    # окна не пересекают границы эпох: начало и конец окна лежат в одной эпохе
    for t0 in ws.t_start:
        s = int(round(t0 * ws.fs))
        assert s // 384 == (s + int(ws.win_s * ws.fs) - 1) // 384
    # метки окон совпадают с меткой эпохи
    for t0, lab in zip(ws.t_start, ws.y):
        assert lab == y[int(round(t0 * ws.fs)) // 384]


@pytest.mark.parametrize("mut", ["nan", "shape", "ylen", "fs"])
def test_bad_epochs_rejected(tmp_path, mut):
    X, y = _fixture(tmp_path / "m")
    z = dict(np.load(tmp_path / "m" / "epochs.npz"))
    if mut == "nan":
        z["X"][0, 0, 0] = np.nan
    elif mut == "shape":
        z["X"] = z["X"][:, :, 0]
    elif mut == "ylen":
        z["y"] = z["y"][:-1]
    else:
        z["fs"] = np.array(0.0)
    np.savez(tmp_path / "m" / "epochs.npz", **z)
    with pytest.raises(IM.ImportErrorEEG):
        IM.import_moabb_local(str(tmp_path / "m"), "m", "cc0", "s")


def test_license_required_and_no_network(tmp_path):
    _fixture(tmp_path / "m")
    with pytest.raises(IM.ImportErrorEEG):
        IM.import_moabb_local(str(tmp_path / "m"), "m", "", "s")
    with pytest.raises(IM.ImportErrorEEG):
        IM.import_moabb_local(str(tmp_path / "empty"), "m", "cc0", "s")


@pytest.mark.skipif(not os.environ.get("EEG_MOABB_PYTHON"), reason="нужен python с установленным moabb (EEG_MOABB_PYTHON)")
def test_real_moabb_fake_dataset_roundtrip(tmp_path):
    out = tmp_path / "exp"
    p = subprocess.run([os.environ["EEG_MOABB_PYTHON"], str(ROOT / "scripts" / "moabb_export.py"), str(out), "--fake"], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-500:]
    sid = IM.import_moabb_local(str(out), "moabb-fake", "other-documented", "moabb FakeDataset")
    ws = build_windows([sid], win_s=1.0, step_s=0.5, skip_cue_s=0.0, reject_artifacts=False)
    assert set(ws.y) == {"left_hand", "right_hand"} and ws.fs == 128.0 and len(ws.y) > 50 and ws.positions == ["C3", "Cz", "C4", "Pz", "O1", "O2"]
