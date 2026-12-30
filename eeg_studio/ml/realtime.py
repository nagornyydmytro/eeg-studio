"""Распознавание в реальном времени по обученной модели."""
from __future__ import annotations

import time

import numpy as np

from . import train as train_mod


class RealtimeClassifier:
    def __init__(self, model_id: str):
        bundle = train_mod.load_model(model_id)
        self.model = bundle["model"]
        self.meta = bundle["meta"]
        self.model_id = model_id
        self.classes = list(self.model.classes_)
        self.win = int(self.meta["win_s"] * self.meta["fs"])
        self.last_ms = 0.0

    @property
    def label(self) -> str:
        return self.meta.get("label", "")

    def predict(self, filtered_tail: np.ndarray) -> dict[str, float] | None:
        """filtered_tail: (n, ch) последние отфильтрованные отсчёты (тем же каузальным фильтром, что при обучении)."""
        if filtered_tail.shape[0] < self.win:
            return None
        x = filtered_tail[-self.win:].T[None].astype(np.float32)
        t0 = time.perf_counter()
        p = self.model.predict_proba(x)[0]
        self.last_ms = (time.perf_counter() - t0) * 1000
        return {c: float(v) for c, v in zip(self.classes, p)}
