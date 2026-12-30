"""Экспорт набора MOABB в локальную папку для импорта в EEG Studio (запускать В ОКРУЖЕНИИ С MOABB, не в .venv проекта).
  python scripts/moabb_export.py <out_dir> [--fake]            # --fake: встроенный синтетический FakeDataset MOABB (без сети)
  python scripts/moabb_export.py <out_dir> BNCI2014_001 1      # реальный набор: скачивание выполняете ВЫ (сеть, лицензия набора)
Пишет epochs.npz (X, y, fs, channels, unit) и meta.json. Приложение само ничего не скачивает."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")


def main(argv: list[str]) -> int:
    from moabb.paradigms import MotorImagery
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    if "--fake" in argv:
        from moabb.datasets.fake import FakeDataset
        ds = FakeDataset(event_list=["left_hand", "right_hand"], n_sessions=1, n_runs=1, n_subjects=1, paradigm="imagery", duration=60, sfreq=128,
                         channels=["C3", "Cz", "C4", "Pz", "O1", "O2"])
        subj = [1]
    else:
        import moabb.datasets as D
        ds, subj = getattr(D, argv[1])(), [int(argv[2])]
    par = MotorImagery(n_classes=2)
    epochs, y, _meta = par.get_data(ds, subjects=subj, return_epochs=True)
    X = epochs.get_data()  # (эпохи, каналы, время), вольты (MNE)
    fs = float(epochs.info["sfreq"])  # частота ПОСЛЕ возможного ресемплинга парадигмой
    chans = list(epochs.ch_names)
    np.savez(out / "epochs.npz", X=X.astype(np.float32), y=np.array(y), fs=fs, channels=np.array(chans), unit="V")
    (out / "meta.json").write_text(json.dumps({"dataset": ds.code, "fs": fs, "channels": chans, "unit": "V"}), "utf-8")
    print(f"{len(X)} эпох, {len(chans)} каналов, {fs} Гц, классы {sorted(set(map(str, y)))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
