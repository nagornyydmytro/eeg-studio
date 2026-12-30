"""Синтетические записи для проверки графиков (scripts/e2e_viz.py, tests/test_viz.py): сами генераторы — в eeg_studio/demo_data.py. Это не измерения человека.

Заложено: воображение руки ослабляет мю 10 Гц на противоположной стороне (C3/C4) вдвое по амплитуде; закрытые глаза усиливают альфу на затылке; ЭКГ — 60 ударов в минуту
с дыхательной волной; сжатие усиливает мышцу в восемь раз. Помехи: моргания, участок мышц, потеря контакта O2 и один разрыв связи."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

from eeg_studio.demo_data import FS, eyes, hands, heart, muscle, pink, rhythm, save  # noqa: E402, F401


def seed_all(model: bool = True, candidates=("csp_lda", "bandpower_lda")) -> dict:
    from eeg_studio import analysis as A
    from eeg_studio import profiles, storage
    profiles.ensure_default()
    a = profiles.create_profile("Анна")["id"]
    profiles.set_active(a)
    for i, r in enumerate((1.8, 2.2, 2.0, 2.6)):
        eyes(40 + i, r, 6 - i)
    for s in storage.list_sessions():
        A.analyse(s["id"])
    profiles.set_active("default")
    out = {"eyes": [eyes(20 + i, r, 8 - i) for i, r in enumerate((3.0, 3.6, 2.7, 3.3, 4.8))], "heart": heart(), "muscle": muscle(), "hands": [hands(1, 12, 2, dirty=False), hands(2, 12, 1, dirty=False), hands(3)]}
    for s in storage.list_sessions():
        A.analyse(s["id"])
    if model:
        from eeg_studio.ml import train
        out["model"] = train.train(out["hands"][:2], only_candidates=list(candidates))["id"]
    return out
