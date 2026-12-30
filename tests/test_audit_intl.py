"""Находки независимого аудита безопасности перед выпуском: демонстрация, формулы в выгрузке, проверки импорта."""
import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from eeg_studio import config, importers, profiles, storage
from eeg_studio.hub import Hub


@pytest.mark.parametrize("kind", ["npg", "serial", "lsl", "brainflow"])
def test_demo_refuses_every_real_device(monkeypatch, kind):
    monkeypatch.setattr(profiles, "in_demo", lambda: True)
    src = SimpleNamespace(info=SimpleNamespace(kind=kind, simulated=False, device_id="x"))
    with pytest.raises(RuntimeError, match="демонстрация"):
        asyncio.run(Hub().set_source(src))


def test_raw_export_does_not_let_a_marker_become_a_formula(tmp_path, monkeypatch):
    meta = {"unit": "отсч.", "simulated": False}
    rec = SimpleNamespace(n_channels=1, meta=meta, events=lambda: [{"sample": 0, "label": '=HYPERLINK("x")'}],
                          iter_blocks=lambda n: [(0, np.zeros((2, 1)))])
    monkeypatch.setattr(storage, "open_session", lambda s: rec)
    monkeypatch.setattr(storage, "_dir", lambda s: tmp_path)
    row = open(storage.export_csv("s"), encoding="utf-8").read().splitlines()[1]
    assert row.split(",", 2)[2].startswith("\"'=")


@pytest.mark.parametrize("meta", [{"fs": -5, "channels": ["a", "b"]}, {"fs": 250, "channels": ["a"]}])
def test_moabb_import_rejects_impossible_metadata(tmp_path, meta):
    np.save(tmp_path / "data.npy", np.zeros((100, 2)))
    (tmp_path / "meta.json").write_text(json.dumps(meta), "utf-8")
    with pytest.raises(importers.ImportErrorEEG):
        importers.import_moabb_local(str(tmp_path), "t", "CC0", "test")
