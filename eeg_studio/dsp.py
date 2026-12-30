"""Обработка сигналов: потоковые фильтры, спектры, диапазоны, качество, артефакты.

Потоковые (каузальные) фильтры используются и для отображения, и для обучения,
и для распознавания в реальном времени, чтобы признаки совпадали.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .config import BANDS


@dataclass
class FilterConfig:
    notch_hz: float | None = 50.0
    band_lo: float | None = 1.0
    band_hi: float | None = 45.0
    order: int = 4

    def as_dict(self) -> dict:
        return {"notch_hz": self.notch_hz, "band_lo": self.band_lo, "band_hi": self.band_hi, "order": self.order}


def validate_filter(fs: float, cfg: FilterConfig) -> None:
    """ValueError с понятной причиной, если фильтр построить нельзя. Проверяется ДО применения настроек."""
    names = {"notch_hz": "режекторный фильтр", "band_lo": "нижняя граница полосы", "band_hi": "верхняя граница полосы"}
    for k, title in names.items():
        v = getattr(cfg, k)
        if v is not None and not (isinstance(v, (int, float)) and np.isfinite(v) and v > 0):
            raise ValueError(f"{title}: нужно положительное число, получено {v}")
    hi = min(cfg.band_hi, fs / 2 * 0.95) if cfg.band_hi else fs / 2
    if cfg.band_lo and cfg.band_lo >= hi:
        raise ValueError(f"нижняя граница полосы ({cfg.band_lo:g} Гц) должна быть меньше верхней ({hi:g} Гц)")


def build_sos(fs: float, cfg: FilterConfig) -> np.ndarray:
    parts: list[np.ndarray] = []
    if cfg.notch_hz and cfg.notch_hz < fs / 2:
        b, a = signal.iirnotch(cfg.notch_hz, Q=30.0, fs=fs)
        parts.append(signal.tf2sos(b, a))
    lo, hi = cfg.band_lo, cfg.band_hi
    if hi and hi >= fs / 2:
        hi = fs / 2 * 0.95
    if lo and hi:
        parts.append(signal.butter(cfg.order, [lo, hi], btype="bandpass", fs=fs, output="sos"))
    elif hi:
        parts.append(signal.butter(cfg.order, hi, btype="lowpass", fs=fs, output="sos"))
    elif lo:
        parts.append(signal.butter(cfg.order, lo, btype="highpass", fs=fs, output="sos"))
    if not parts:
        return np.zeros((0, 6))
    return np.vstack(parts)


class StreamFilter:
    """Каузальный фильтр с состоянием для блоков (n_samples, n_channels)."""

    def __init__(self, fs: float, n_channels: int, cfg: FilterConfig | None = None):
        self.fs = fs
        self.n_channels = n_channels
        self.cfg = cfg or FilterConfig()
        self.sos = build_sos(fs, self.cfg)
        self.reset()

    def reset(self) -> None:
        self._zi: np.ndarray | None = None
        self._primed = False

    def process(self, block: np.ndarray) -> np.ndarray:
        if self.sos.shape[0] == 0 or block.size == 0:
            return block.astype(np.float64)
        x = block.astype(np.float64)
        if self._zi is None:
            zi0 = signal.sosfilt_zi(self.sos)  # (sections, 2)
            self._zi = np.repeat(zi0[:, :, None], self.n_channels, axis=2)
        if not self._primed:
            # Убираем стартовый скачок от постоянной составляющей АЦП.
            self._zi = self._zi * x[0][None, None, :]
            self._primed = True
        y, self._zi = signal.sosfilt(self.sos, x, axis=0, zi=self._zi)
        return y


def filter_offline(x: np.ndarray, fs: float, cfg: FilterConfig | None = None) -> np.ndarray:
    """Тот же каузальный фильтр, применённый ко всей записи (n, ch)."""
    f = StreamFilter(fs, x.shape[1], cfg)
    return f.process(x)


def filter_offline_segments(x: np.ndarray, fs: float, cfg: FilterConfig | None, bounds) -> np.ndarray:
    """Каузальный фильтр отдельно на каждом непрерывном сегменте. bounds — индексы отсчётов, перед которыми поток НЕ
    непрерывен (разрыв/пауза/смена эпохи): состояние фильтра не переносится через них и не затекает в соседний сегмент."""
    cuts = sorted({int(b) for b in bounds if 0 < int(b) < x.shape[0]})
    if not cuts:
        return filter_offline(x, fs, cfg)
    out = np.empty(x.shape, dtype=np.float64)
    edges = [0, *cuts, x.shape[0]]
    for a, b in zip(edges[:-1], edges[1:]):
        out[a:b] = filter_offline(x[a:b], fs, cfg)
    return out


def welch_psd(x: np.ndarray, fs: float, nperseg: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """PSD Welch по каналам. x: (n, ch) -> (freqs, psd[ch, f])."""
    n = x.shape[0]
    nperseg = nperseg or min(n, int(fs * 2))
    f, p = signal.welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=0, detrend="constant")
    return f, p.T


def band_powers(freqs: np.ndarray, psd: np.ndarray, bands: dict[str, tuple[float, float]] | None = None) -> dict[str, np.ndarray]:
    """Абсолютная мощность по диапазонам (интеграл PSD). psd: (ch, f)."""
    out: dict[str, np.ndarray] = {}
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    for name, (lo, hi) in (bands or BANDS).items():
        m = (freqs >= lo) & (freqs < hi)
        out[name] = psd[:, m].sum(axis=1) * df if m.any() else np.zeros(psd.shape[0])
    return out


def spectrogram(x: np.ndarray, fs: float, win_s: float = 1.0, step_s: float = 0.25, fmax: float = 45.0):
    """Спектрограмма одного канала -> (freqs, times, power[f, t])."""
    nper = max(16, int(win_s * fs))
    nov = max(0, nper - int(step_s * fs))
    f, t, s = signal.spectrogram(x, fs=fs, nperseg=nper, noverlap=nov, detrend="constant", mode="psd")
    m = f <= fmax
    return f[m], t, s[m]


# ---------- качество сигнала (без выдуманного импеданса) ----------

RAIL_CODE = 3300  # 12 бит: питание 3,3 В соответствует коду около 3360, код 4093 на плате недостижим (расчёт 24.12.2026; на записях максимум 2641)
RAIL_RUN, RAIL_SWING = 5, 50.0  # столько одинаковых отсчётов подряд на краю размаха; у тихого входа размах меньше, и повторы там случайны


def at_rail(x: np.ndarray, adc_max: float | None) -> np.ndarray:
    """Отсчёты на пределе измерения (маска той же формы, время по оси 0): код у края шкалы или «полка» — подряд одинаковые отсчёты на крайнем уровне окна.
    Единый признак для живых проверок. Сохранённые отчёты считаются прежним правилом (channel_quality без rail)."""
    x = np.asarray(x, float)
    if not adc_max:
        return np.zeros(x.shape, bool)
    out = (x <= 2) | (x >= (RAIL_CODE if adc_max == 4095 else adc_max - 2))
    cols, res = (x[:, None], out[:, None]) if x.ndim == 1 else (x, out)
    for c in range(cols.shape[1]) if len(x) else ():
        v = cols[:, c]
        if np.ptp(v) < RAIL_SWING:
            continue
        for edge in (v.max(), v.min()):
            d = np.diff(np.r_[0, v == edge, 0].astype(int))
            for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                if b - a >= RAIL_RUN:
                    res[a:b, c] = True
    return out


@dataclass
class Quality:
    score: float  # 0..1
    level: str  # good | fair | poor | flat
    rms: float
    line_ratio: float
    hf_ratio: float
    notes: list[str]

    def as_dict(self) -> dict:
        return {
            "score": round(float(self.score), 3), "level": self.level, "rms": round(float(self.rms), 3),
            "line_ratio": round(float(self.line_ratio), 3), "hf_ratio": round(float(self.hf_ratio), 3),
            "notes": self.notes,
        }


def channel_quality(raw: np.ndarray, fs: float, adc_max: float | None = None, line_hz: float = 50.0, rail: bool = False) -> Quality:
    """Оценка качества одного канала по окну сырого сигнала.

    Использует только то, что можно честно измерить из самого сигнала: плоская линия,
    насыщение АЦП, доля сетевой наводки, доля высокочастотной (мышечной) мощности.
    Импеданс не измеряется и не имитируется. rail — предел измерения по at_rail (живые проверки); без него — прежнее правило сохранённых отчётов.
    """
    notes: list[str] = []
    x = np.asarray(raw, dtype=np.float64)
    if x.size < int(fs * 0.5):
        return Quality(0.0, "poor", 0.0, 0.0, 0.0, ["мало данных"])
    xd = x - x.mean()
    rms = float(np.sqrt(np.mean(xd ** 2)))
    if rms < 1e-9 or np.ptp(x) < 1e-9:
        return Quality(0.0, "flat", rms, 0.0, 0.0, ["плоская линия"])
    f, p = signal.welch(xd, fs=fs, nperseg=min(len(xd), int(fs * 2)))
    total = p[(f >= 1) & (f <= min(100, fs / 2 - 1))].sum() + 1e-18
    line = p[(f >= line_hz - 1.5) & (f <= line_hz + 1.5)].sum() / total
    hf = p[(f >= 30) & (f <= min(100, fs / 2 - 1))].sum() / total
    score = 1.0
    if line > 0.25:
        score -= min(0.5, line); notes.append("сетевая наводка")
    if hf > 0.45:
        score -= min(0.4, hf - 0.2); notes.append("много высоких частот (мышцы/шум)")
    if adc_max is not None:
        sat = float(np.mean(at_rail(x, adc_max) if rail else (x <= 2) | (x >= adc_max - 2)))
        if sat > 0.01:
            score -= min(0.6, sat * 10); notes.append("насыщение АЦП")
    score = float(np.clip(score, 0.0, 1.0))
    level = "good" if score >= 0.75 else "fair" if score >= 0.45 else "poor"
    return Quality(score, level, rms, float(line), float(hf), notes)


# ---------- артефакты ----------

def detect_artifacts(filtered: np.ndarray, fs: float, win_s: float = 0.5, amp_thr: float | None = None) -> np.ndarray:
    """Маска артефактных окон (n_windows,) по окнам win_s.

    Критерии: большая амплитуда относительно робастной оценки (моргание/движение) или
    избыток высоких частот (мышцы). Порог амплитуды адаптивный (медиана + k*MAD).
    """
    n, ch = filtered.shape
    w = max(1, int(win_s * fs))
    nw = n // w
    if nw == 0:
        return np.zeros(0, dtype=bool)
    seg = filtered[: nw * w].reshape(nw, w, ch)
    ptp = np.ptp(seg, axis=1)  # (nw, ch)
    med = np.median(ptp, axis=0)
    mad = np.median(np.abs(ptp - med), axis=0) + 1e-9
    thr = amp_thr if amp_thr is not None else None
    if thr is None:
        bad_amp = (ptp > med + 8 * mad).any(axis=1)
    else:
        bad_amp = (ptp > thr).any(axis=1)
    return bad_amp
