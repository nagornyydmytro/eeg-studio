"""P3: интерфейсы декодеров текста. Реализованы классический EEG-only и статистический текстовый приор (частоты слов обучающих сеансов).

Языковые модели и специализированные нейросети НЕ подключены (локальные LLM владельца не используются, тяжёлые модели не скачиваются).
Сравнение «только EEG / только языковая модель / комбинация» доступно, когда соответствующие реализации зарегистрированы;
красивый или грамматичный текст не считается успехом декодирования EEG.
"""
from __future__ import annotations

import unicodedata
from typing import Protocol

import numpy as np


class EEGDecoder(Protocol):
    """Принимает ТОЛЬКО окно отфильтрованного сигнала (ch, T); ожидаемые слова, порядок стимулов и введённый текст не передаются."""
    name: str

    def predict_proba(self, window: np.ndarray) -> dict[str, float]: ...


class PriorModel(Protocol):
    """Языковая модель-приор: даёт вероятности следующего слова по уже ПОДТВЕРЖДЁННОМУ контексту; EEG не видит."""
    name: str

    def prior(self, context: list[str], vocab: list[str]) -> dict[str, float]: ...


class BigramPrior:
    """Текстовый приор без EEG: частоты слов и пар «предыдущее -> следующее» в ОБУЧАЮЩИХ сеансах со сглаживанием."""
    name = "bigram"

    def __init__(self, sequences: list[list[str]], smooth: float = 1.0):
        self.smooth = smooth
        self.uni: dict[str, int] = {}
        self.bi: dict[str, dict[str, int]] = {}
        for s in sequences:
            for w in s:
                self.uni[w] = self.uni.get(w, 0) + 1
            for a, b in zip(s, s[1:]):
                self.bi.setdefault(a, {})
                self.bi[a][b] = self.bi[a].get(b, 0) + 1

    def prior(self, context: list[str], vocab: list[str]) -> dict[str, float]:
        n = sum(self.uni.get(w, 0) for w in vocab)
        p1 = {w: (self.uni.get(w, 0) + self.smooth) / (n + self.smooth * len(vocab)) for w in vocab}
        row = self.bi.get(context[-1], {}) if context else {}
        m = sum(row.get(w, 0) for w in vocab)
        return {w: (row.get(w, 0) + self.smooth * len(vocab) * p1[w]) / (m + self.smooth * len(vocab)) for w in vocab}


def normalize_text(s: str) -> str:
    """Правило сравнения текста: Unicode NFKC, нижний регистр, ё=е, один пробел между словами."""
    return " ".join(unicodedata.normalize("NFKC", s).lower().replace("ё", "е").split())


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rates(true: list[str], pred: list[str]) -> dict:
    """CER и WER: расстояние Левенштейна к эталону, делённое на длину эталона (может превышать 1)."""
    t, p = normalize_text(" ".join(true)), normalize_text(" ".join(pred))
    return {"cer": edit_distance(t, p) / max(1, len(t)), "wer": edit_distance(t.split(), p.split()) / max(1, len(t.split()))}


REGISTRY: dict[str, object] = {}


def register(kind: str, impl) -> None:
    if kind not in ("eeg", "prior", "neural"):
        raise ValueError("kind: eeg | prior | neural")
    REGISTRY[kind + ":" + impl.name] = impl


def availability() -> dict:
    kinds = {k.split(":")[0] for k in REGISTRY}
    return {"eeg_only": {"available": True, "engine": "classical (bp_lda, bp_svm, csp_lda, fbcsp_lda, riemann)"},
            "text_prior": {"available": True, "engine": "частоты слов и пар слов обучающих сеансов"},
            "language_model_only": {"available": "prior" in kinds, "note": "" if "prior" in kinds else "не подключена (локальные LLM владельца не используются)"},
            "combined": {"available": "prior" in kinds and "eeg" in kinds, "note": "" if "prior" in kinds else "нужна модель-приор"},
            "specialized_neural": {"available": "neural" in kinds, "note": "интерфейс есть; тяжёлые модели не загружаются"}}


def combine(eeg: dict[str, float], prior: dict[str, float], alpha: float = 0.5) -> dict[str, float]:
    """Комбинация EEG и приора (логарифмическое смешивание). Используется ТОЛЬКО для сравнения, если приор зарегистрирован."""
    ks = [k for k in eeg if k in prior]
    if not ks:
        return dict(eeg)
    lo = np.array([alpha * np.log(max(eeg[k], 1e-9)) + (1 - alpha) * np.log(max(prior[k], 1e-9)) for k in ks])
    p = np.exp(lo - lo.max())
    p /= p.sum()
    return dict(zip(ks, map(float, p)))
