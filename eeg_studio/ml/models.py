"""Кандидаты-классификаторы (классические baseline). Нейросети — позже, по необходимости."""
from __future__ import annotations

import numpy as np
from scipy import signal
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..config import BANDS

_FEAT_BANDS = {**BANDS, "mu": (10.0, 12.0)}


class BandPower(BaseEstimator, TransformerMixin):
    """log10 мощности по диапазонам на канал (Welch). X: (n, ch, T)."""

    def __init__(self, fs: float = 500.0, bands: dict | None = None):
        self.fs = fs
        self.bands = bands

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        bands = self.bands or _FEAT_BANDS
        n, ch, T = X.shape
        nper = min(T, int(self.fs))
        f, p = signal.welch(X, fs=self.fs, nperseg=nper, noverlap=nper // 2, axis=-1)
        df = f[1] - f[0]
        feats = []
        for lo, hi in bands.values():
            m = (f >= lo) & (f < hi)
            bp = p[..., m].sum(-1) * df
            feats.append(np.log10(bp + 1e-12))
        return np.concatenate(feats, axis=1)  # (n, ch * bands)


class ProbeFeatures(BaseEstimator, TransformerMixin):
    """Проба-конфаундер: только EMG-диапазон (30–45 Гц) или только EOG-диапазон (1–3 Гц)."""

    def __init__(self, fs: float = 500.0, kind: str = "emg"):
        self.fs = fs
        self.kind = kind

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        lo, hi = (30.0, 45.0) if self.kind == "emg" else (1.0, 3.0)
        n, ch, T = X.shape
        f, p = signal.welch(X, fs=self.fs, nperseg=min(T, int(self.fs)), axis=-1)
        m = (f >= lo) & (f < hi)
        return np.log10(p[..., m].sum(-1) + 1e-12)


class FilterBankCSP(BaseEstimator, TransformerMixin):
    """FBCSP: CSP в нескольких полосах, объединение лог-дисперсий."""

    BANKS = [(4, 8), (8, 12), (12, 16), (16, 24), (24, 32)]

    def __init__(self, fs: float = 500.0, nfilter: int = 4):
        self.fs = fs
        self.nfilter = nfilter

    def _filt(self, X, lo, hi):
        sos = signal.butter(3, [lo, hi], btype="bandpass", fs=self.fs, output="sos")
        return signal.sosfiltfilt(sos, X, axis=-1)

    def fit(self, X, y):
        from pyriemann.estimation import Covariances
        from pyriemann.spatialfilters import CSP

        self.cov_ = Covariances(estimator="oas")
        self.csps_ = []
        for lo, hi in self.BANKS:
            c = CSP(nfilter=min(self.nfilter, X.shape[1]), log=True)
            c.fit(self.cov_.transform(self._filt(X, lo, hi)), y)
            self.csps_.append(c)
        return self

    def transform(self, X):
        return np.hstack([c.transform(self.cov_.transform(self._filt(X, lo, hi))) for c, (lo, hi) in zip(self.csps_, self.BANKS)])


# --- расширяемость ---------------------------------------------------------------------------------------------
# Нейросетевые и предобученные модели подключаются через register_candidate(id, name, factory) после появления
# реальных данных. factory(fs, n_classes) -> sklearn-совместимый оценщик (fit/predict_proba/classes_) для окон (n, ch, T).
# Пока не реализованы: список ниже честно показывает это в интерфейсе и документации.
_EXTRA: dict[str, tuple[str, object]] = {}

PLANNED_MODELS: list[dict] = [
    {"id": "eegnet", "name": "EEGNet", "status": "не реализовано", "needs": "реальные данные Beast; torch/braindecode",
     "ref": "Lawhern et al. 2018, doi:10.1088/1741-2552/aace8c"},
    {"id": "shallowconvnet", "name": "ShallowConvNet", "status": "не реализовано", "needs": "реальные данные Beast; torch/braindecode",
     "ref": "Schirrmeister et al. 2017, doi:10.1002/hbm.23730"},
    {"id": "eeg_conformer", "name": "EEG Conformer", "status": "не реализовано", "needs": "реальные данные Beast; torch",
     "ref": "Song et al. 2023, doi:10.1109/TNSRE.2022.3230250"},
    {"id": "pretrained", "name": "Предобученные EEG-модели", "status": "не реализовано",
     "needs": "реальные данные Beast; такие модели обучены на многоканальной ЭЭГ — переносимость на 6 каналов не проверена",
     "ref": "см. docs/VISUAL_IMAGERY_RESEARCH.md"},
]


def register_candidate(cid: str, name: str, factory) -> None:
    if cid in ("bp_lda", "bp_svm", "csp_lda", "fbcsp_lda", "riemann"):
        raise ValueError("нельзя заменять встроенные алгоритмы")
    _EXTRA[cid] = (name, factory)


def unregister_candidate(cid: str) -> None:
    _EXTRA.pop(cid, None)


def roadmap() -> dict:
    return {"implemented": [{"id": k, "name": v[0]} for k, v in candidates(500.0, 2).items()], "planned": PLANNED_MODELS}


def candidates(fs: float, n_classes: int) -> dict[str, tuple[str, object]]:
    """id -> (человекочитаемое имя, sklearn-оценщик, принимающий (n, ch, T))."""
    from pyriemann.estimation import Covariances
    from pyriemann.spatialfilters import CSP
    from pyriemann.tangentspace import TangentSpace

    out: dict[str, tuple[str, object]] = {
        "bp_lda": ("Мощность диапазонов + LDA", make_pipeline(BandPower(fs), StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))),
        "bp_svm": ("Мощность диапазонов + SVM", make_pipeline(BandPower(fs), StandardScaler(), SVC(kernel="rbf", C=2.0, probability=True))),
        "csp_lda": ("CSP + LDA", make_pipeline(Covariances(estimator="oas"), CSP(nfilter=4, log=True), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))),
        "fbcsp_lda": ("FBCSP + LDA", make_pipeline(FilterBankCSP(fs), StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))),
        "riemann": ("Риманова геометрия + LR", make_pipeline(Covariances(estimator="oas"), TangentSpace(metric="riemann"), StandardScaler(), LogisticRegression(max_iter=500))),
    }
    for cid, (name, factory) in _EXTRA.items():
        out[cid] = (name, factory(fs, n_classes))
    return out
