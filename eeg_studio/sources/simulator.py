"""Симулятор 6 каналов. ВСЯ генерация синтетическая — это не EEG.

Модель: 1/f-шум + осцилляции по диапазонам + «сигнатура» текущей задачи
(для известных протоколов — физиологически мотивированная: ERD мю-ритма над C3/C4,
усиление альфы при закрытых глазах; для остальных — детерминированная псевдослучайная
сигнатура по имени класса) + артефакты (моргание, движение глаз, мышцы) +
потеря пакетов и отключение. Нужен, чтобы проверять конвейер, а не наука.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
from scipy import signal

from ..config import DEFAULT_FS, DEFAULT_POSITIONS, N_CHANNELS, POSITIONS_10_20
from .base import GapRecord, PullResult, Source, SourceInfo

# (диапазон) -> две частоты осцилляций
_OSC = {
    "delta": (1.7, 3.1),
    "theta": (5.2, 6.9),
    "alpha": (8.5, 9.7),
    "mu": (10.6, 11.8),
    "beta": (17.5, 23.8),
    "gamma": (33.0, 40.0),
}
_BASE_AMP = {"delta": 6.0, "theta": 4.0, "alpha": 7.0, "mu": 3.0, "beta": 2.5, "gamma": 0.8}
_BANDS = list(_OSC)
_PINK_B = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
_PINK_A = [1.0, -2.494956002, 2.017265875, -0.522189400]

_FRONTAL = {"Fpz": 1.0, "Fp1": 1.0, "Fp2": 1.0, "F7": 0.7, "F8": 0.7, "F3": 0.5, "F4": 0.5, "Fz": 0.55}

# Протоколы library_neuro: известное изменение вместо случайной сигнатуры. класс -> [(диапазон, электроды, множитель амплитуды)]
_CENTRAL, _BACK, _MID = ("C3", "Cz", "C4"), ("Oz", "O1", "O2", "Pz", "P3", "P4"), ("Fz", "F3", "F4")
_NEURO = {
    "quiet": [("alpha", _BACK, 2.0)], "ld_rest": [], "ld_calc": [("theta", _MID, 1.5), ("alpha", _BACK, 0.6)], "ld_recall": [("theta", _MID, 1.25), ("alpha", _BACK, 0.8)],
    "cf_calm": [("alpha", _BACK, 1.4)], "cf_focus": [("theta", _MID, 1.3)], "br_own": [], "br_slow": [("alpha", _BACK, 1.3)], "rm_nice": [], "rm_road": [], "rm_look": [],
    "sr_low": [], "sr_high": [], "sr_tune": [], "sr_rough": [], "mm_still": [], "mm_own": [("mu", _CENTRAL, 0.4), ("alpha", _CENTRAL, 0.5), ("beta", _CENTRAL, 0.5)],
    "mm_watch": [("mu", _CENTRAL, 0.6), ("alpha", _CENTRAL, 0.6)], "mm_imagine": [("mu", _CENTRAL, 0.5), ("alpha", _CENTRAL, 0.6)], "mm_dot": [("alpha", _BACK, 0.9)],
    "mv_still": [], "mv_ready": [("beta", _CENTRAL, 0.7), ("mu", _CENTRAL, 0.7)], "mv_go": [("beta", _CENTRAL, 1.6)],
}


def _hash_signature(label: str, n_ch: int) -> np.ndarray:
    """Детерминированные множители мощности (n_bands, n_ch) для произвольного класса."""
    h = hashlib.sha256(label.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
    g = np.ones((len(_BANDS), n_ch))
    for bi in range(len(_BANDS)):
        mask = rng.random(n_ch) < 0.5
        g[bi, mask] = rng.uniform(0.35, 2.4, size=int(mask.sum()))
    return g


# Волны условного участника: задержка пика и ширина (с), точка максимума. Амплитуды по условиям — TRUTH (мкВ в точке максимума). Всё известно заранее, чтобы проверять методики.
WAVES = {"n1": (0.10, 0.018, "Cz"), "p2": (0.18, 0.025, "Cz"), "mmn": (0.175, 0.03, "FCz"), "n2": (0.275, 0.035, "FCz"), "rewp": (0.29, 0.035, "FCz"),
         "p3a": (0.36, 0.045, "FCz"), "p3b": (0.45, 0.07, "Pz"), "n450": (0.425, 0.045, "CPz"), "ern": (0.05, 0.02, "FCz"), "pe": (0.30, 0.06, "Pz")}
_V, _A = {"n1": -3.0, "p2": 2.0}, {"n1": -6.0, "p2": 4.0}
TRUTH: dict[str, dict[str, float]] = {
    "fl_con": {**_V, "n2": -1.0, "p3b": 5.0}, "fl_inc": {**_V, "n2": -4.0, "p3b": 5.0}, "st_con": {**_V, "p3b": 5.0}, "st_inc": {**_V, "p3b": 5.0, "n450": -4.0},
    "gn_go": {**_V, "n2": -1.0, "p3a": 2.0}, "gn_nogo": {**_V, "n2": -5.0, "p3a": 8.0}, "sa_go": {**_V, "p3a": 2.0}, "sa_nogo": {**_V, "n2": -4.0, "p3a": 9.0},
    "sp_go": {**_V, "p3b": 4.0}, "sp_stop": {**_V, "p3b": 4.0}, "sw_rep": {**_V, "p3b": 4.0}, "sw_new": {**_V, "p3b": 8.0}, "rt_simple": {**_V, "p3b": 4.0}, "rt_choice": {**_V, "p3b": 7.0},
    "tt_left": {**_V, "p3b": 5.0}, "tt_right": {**_V, "p3b": 5.0}, "nb0_hit": {**_V, "p3b": 10.0}, "nb0_non": {**_V, "p3b": 4.0}, "nb2_hit": {**_V, "p3b": 5.0}, "nb2_non": {**_V, "p3b": 3.0},
    "ms_2": {**_V, "p3b": 9.0}, "ms_4": {**_V, "p3b": 6.5}, "ms_6": {**_V, "p3b": 4.0}, "ar_1": _V, "ar_2": _V, "ar_3": _V, "rw_pick": _V, "rw_loss": {**_V, "p3b": 5.0}, "rw_win": {**_V, "p3b": 5.0, "rewp": 6.0},
    "ao_std": _A, "ao_tgt": {**_A, "p3b": 10.0}, "nv_std": _A, "nv_tgt": {**_A, "p3b": 10.0}, "nv_new": {**_A, "p3a": 9.0}, "mm_std": {"n1": -2.0, "p2": 1.5}, "mm_dev": {"n1": -2.0, "p2": 1.5, "mmn": -4.0},
    "vo_std": {**_V, "p3b": 2.0}, "vo_tgt": {**_V, "p3b": 10.0}, "tr_1": {"n1": -10.0, "p2": 7.0}, **{f"tr_{i}": {"n1": -3.0, "p2": 2.0} for i in range(2, 6)},
    "di_ref": _A, "di_1": {**_A, "p3b": 9.0}, "di_2": {**_A, "p3b": 6.0}, "di_3": {**_A, "p3b": 3.0}}
# Ответы: обычное время (с) и доля ошибок
ACTS = {"fl_con": (0.40, 0.03), "fl_inc": (0.47, 0.14), "st_con": (0.62, 0.02), "st_inc": (0.74, 0.07), "gn_go": (0.36, 0.01), "gn_nogo": (0.31, 0.15), "sa_go": (0.36, 0.01), "sa_nogo": (0.30, 0.3),
        "sp_go": (0.48, 0.02), "sp_stop": (0.48, 0.02), "sw_rep": (0.72, 0.03), "sw_new": (0.90, 0.07), "rt_simple": (0.26, 0.0), "rt_choice": (0.40, 0.03), "tt_left": (0.40, 0.03), "tt_right": (0.40, 0.03),
        "nb0_hit": (0.45, 0.03), "nb0_non": (0.45, 0.02), "nb2_hit": (0.65, 0.2), "nb2_non": (0.65, 0.08), "ms_2": (0.58, 0.02), "ms_4": (0.66, 0.05), "ms_6": (0.74, 0.1), "ar_1": (1.1, 0.02), "ar_2": (1.7, 0.06),
        "ar_3": (2.5, 0.15), "rw_pick": (0.5, 0.0), "ao_tgt": (0.40, 0.03), "nv_tgt": (0.42, 0.05), "vo_std": (0.42, 0.02), "vo_tgt": (0.48, 0.06), "di_1": (0.55, 0.03), "di_2": (0.65, 0.15), "di_3": (0.8, 0.38)}
ERROR_WAVES, HIT_WAVES = {"ern": -9.0, "pe": 7.0}, {"ern": -1.0}
SSRT_S, SLOWING_S = 0.22, 0.05  # время остановки; замедление после ошибки
LOAD = {"nb0_hit": 0.0, "nb0_non": 0.0, "nb2_hit": 1.0, "nb2_non": 1.0, "ms_2": 0.0, "ms_4": 0.5, "ms_6": 1.0, "ar_1": 0.0, "ar_2": 0.5, "ar_3": 1.0}


class Participant:
    """Условный участник: волны на стимулы, ответы и ошибки. effect=0 — условия ничем не различаются (проверка на ложные находки)."""

    def __init__(self, seed: int, effect: float = 1.0):
        self.rng, self.effect, self.slow = np.random.default_rng(seed + 7919), effect, 0.0

    @staticmethod
    def _twin(cls: str) -> str:
        """Общее условие того же опыта, с которым совпадают все остальные при effect=0."""
        return next((c for c in TRUTH if c[:2] == cls[:2]), cls)

    @staticmethod
    def stimulus(cls: str, item: dict, effect: float = 1.0) -> list[tuple[str, float]]:
        if item.get("role") in ("set", "pick"):
            return list(_V.items())
        a, b = TRUTH.get(cls, {}), TRUTH.get(Participant._twin(cls), {})
        return [(w, b.get(w, 0.0) + effect * (a.get(w, 0.0) - b.get(w, 0.0))) for w in {**b, **a}]

    @staticmethod
    def reaction(correct: bool, effect: float = 1.0) -> list[tuple[str, float]]:
        return [(w, HIT_WAVES.get(w, 0.0) + (0.0 if correct else effect * (v - HIT_WAVES.get(w, 0.0)))) for w, v in ERROR_WAVES.items()]

    @staticmethod
    def load(cls: str | None, effect: float = 1.0) -> str | None:
        return f"{'hold' if cls.startswith('ms_') else 'load'}:{LOAD[cls] * effect:g}" if cls in LOAD else None

    def answer(self, cls: str, item: dict, keys: list[str], ssd_s: float | None = None) -> tuple[str, float] | None:
        """Ответ на испытание: (вариант, время от стимула в секундах) или None."""
        c = cls if self.effect else self._twin(cls) if self._twin(cls) in ACTS else next((k for k in ACTS if k[:2] == cls[:2]), cls)  # первым может идти условие без ответа
        if not keys or c not in ACTS or item.get("role") in ("set", "ref", "out") or cls in ("ao_std", "nv_std", "nv_new"):
            return None
        med, miss = ACTS[c]
        rt = float(np.clip(med + self.slow + self.rng.normal(0, 0.12 * med) + self.rng.exponential(0.1 * med), 0.16, item["win"] - 0.05))
        err, ans = self.rng.random() < miss, item["ans"]
        self.slow = 0.0
        if ssd_s is not None:
            if rt > ssd_s + SSRT_S:
                return None
            return item["side"], rt
        if ans is None:
            if err:
                self.slow = SLOWING_S * self.effect
            return (keys[0], rt) if err else None
        if ans == "any":
            return keys[int(self.rng.integers(len(keys)))], rt
        if err:
            self.slow = SLOWING_S * self.effect
            rest = [k for k in keys if k != ans]
            return (rest[int(self.rng.integers(len(rest)))], max(0.16, rt * 0.85)) if rest else None
        return ans, rt


class Simulator(Source):
    def __init__(self, positions: list[str] | None = None, fs: float = DEFAULT_FS, seed: int | None = None):
        self.info = SourceInfo(
            kind="simulator", name="Симулятор", fs=fs, n_channels=N_CHANNELS, unit="мкВ (синтетика)",
            simulated=True, note="Синтетические данные. Не EEG.", counter_dtype="uint8",
        )
        self.fs = fs
        self.positions = positions or list(DEFAULT_POSITIONS)
        self.rng = np.random.default_rng(seed)
        self.params = {
            "alpha_gain": 1.0, "beta_gain": 1.0, "noise": 1.0,
            "blink_rate": 0.15,  # морганий/с (случайные), 0 — выключено
            "emg": 0.0, "packet_loss": 0.0,
        }
        self._running = False
        self._t_last = 0.0
        self._n_done = 0
        self._task: str | None = None
        self._gain = np.ones((len(_BANDS), N_CHANNELS))
        self._target = np.ones((len(_BANDS), N_CHANNELS))
        self._phase = self.rng.uniform(0, 2 * np.pi, size=(len(_BANDS), 2, N_CHANNELS))
        self._pink_zi = [signal.lfilter_zi(_PINK_B, _PINK_A) * 0.0 for _ in range(N_CHANNELS)]
        self._events: list[tuple[float, str]] = []  # (t_start, kind) активные артефакты
        self._disconnect_until = 0.0
        self._next_blink = 0.0
        self._ctr_offset = 0  # пропущенные при «отключении» отсчёты: счётчики синтетических пакетов продолжаются с разрывом
        self._pending_gap: GapRecord | None = None
        self._epoch = 0
        self._pending_artifacts: list[tuple[int, str, float]] = []  # (start_sample, kind, amp)
        self._evoked: list[tuple[int, np.ndarray]] = []  # (первый отсчёт, волна по каналам)
        self.disconnected = False

    # --- управление ---
    async def start(self) -> None:
        self._running = True
        self._t_last = time.perf_counter()
        self._n_done = 0
        self._next_blink = self._t_last + 1.0

    async def stop(self) -> None:
        self._running = False

    @property
    def connected(self) -> bool:
        return self._running and not self.disconnected

    def set_positions(self, positions: list[str]) -> None:
        self.positions = list(positions)
        self._retarget()

    def set_param(self, key: str, value: float) -> None:
        if key in self.params:
            self.params[key] = float(value)
            self._retarget()

    def set_task(self, label: str | None) -> None:
        self._task = label
        self._retarget()

    def disconnect_for(self, seconds: float) -> None:
        self.disconnected = True
        self._disconnect_until = time.perf_counter() + seconds

    def trigger_artifact(self, kind: str, amp: float = 1.0) -> None:
        self._pending_artifacts.append((self._n_done, kind, amp))

    def evoke(self, wave: str, amp: float, lag: int = 0) -> None:
        """Вызванная волна: событие было lag отсчётов назад (отрицательное число — будет)."""
        at, width, site = WAVES[wave]
        x0, y0 = POSITIONS_10_20[site]
        w = np.array([np.exp(-((POSITIONS_10_20[p][0] - x0) ** 2 + (POSITIONS_10_20[p][1] - y0) ** 2) / (2 * 0.45 ** 2)) if p in POSITIONS_10_20 else 0.0 for p in self.positions])
        a = int((at - 4 * width) * self.fs)
        t = np.arange(a, int((at + 4 * width) * self.fs)) / self.fs
        self._evoked.append((self._n_done - lag + a, amp * np.exp(-((t - at) ** 2) / (2 * width ** 2))[:, None] * w[None, :]))

    # --- модель ---
    def _pos_idx(self, names: tuple[str, ...]) -> list[int]:
        return [i for i, p in enumerate(self.positions) if p in names]

    def _retarget(self) -> None:
        g = np.ones((len(_BANDS), N_CHANNELS))
        occ = [i for i, p in enumerate(self.positions) if p in ("O1", "O2", "Oz", "Pz", "P3", "P4")]
        for i in occ:
            g[_BANDS.index("alpha"), i] *= 1.6  # у затылка альфа выражена сильнее
        g[_BANDS.index("alpha")] *= self.params["alpha_gain"]
        g[_BANDS.index("beta")] *= self.params["beta_gain"]
        t = (self._task or "").lower()
        mu = _BANDS.index("mu")
        beta = _BANDS.index("beta")
        alpha = _BANDS.index("alpha")
        theta = _BANDS.index("theta")
        left_c, right_c, mid_c = self._pos_idx(("C3", "T7", "P3", "F3")), self._pos_idx(("C4", "T8", "P4", "F4")), self._pos_idx(("Cz", "Fz", "Pz"))
        if t in ("eyes_closed", "closed"):
            for i in occ or range(N_CHANNELS):
                g[alpha, i] *= 3.2
        elif t in ("eyes_open", "open"):
            for i in occ:
                g[alpha, i] *= 0.45
        elif t in ("left", "mi_left", "left_hand"):
            for i in self._pos_idx(("C4", "T8", "P4", "F4")):  # левая рука -> правое полушарие
                g[mu, i] *= 0.25; g[beta, i] *= 0.6
        elif t in ("right", "mi_right", "right_hand", "hand_right"):
            for i in self._pos_idx(("C3", "T7", "P3", "F3")):
                g[mu, i] *= 0.25; g[beta, i] *= 0.6
        elif t in ("both", "mi_both", "both_hands"):
            for i in left_c + right_c:
                g[mu, i] *= 0.3; g[beta, i] *= 0.65
        elif t in ("feet", "mi_feet", "legs"):
            for i in mid_c:
                g[mu, i] *= 0.3
        elif t in ("nf_count", "nf_calm"):  # нейрофидбэк: счёт ослабляет альфу и усиливает тету, спокойствие усиливает альфу; лоб почти не меняется
            for i in {*mid_c, *occ}:
                g[alpha, i] *= 0.55 if t == "nf_count" else 1.7
                g[theta, i] *= 1.4 if t == "nf_count" else 1.0
        elif t in ("nf_look", "nf_up", "nf_down"):
            pass
        elif t in ("concentration", "focus"):
            g[theta] *= 1.0
            g[beta] *= 1.4
        elif t in _NEURO:
            for band, sites, k in _NEURO[t]:
                g[_BANDS.index(band), self._pos_idx(sites)] *= k
        elif t.startswith(("load:", "tired:", "hold:")):  # нагрузка и удержание: тета над лбом растёт, альфа над теменем слабеет; утомление: растут обе
            v = float(t.split(":")[1])
            for i in self._pos_idx(("Fz", "FCz", "F3", "F4")):
                g[theta, i] *= 1.0 + 0.6 * v
            for i in occ:
                g[alpha, i] *= 1.0 - 0.4 * v if not t.startswith("tired") else 1.0 + 0.6 * v
        elif t.startswith("cont:"):
            # непрерывная задача: cont:<x>:<y>, x,y в [-1, 1]. x<0 — «влево» (мю-ритм справа), x>0 — «вправо»; y — срединная линия (ноги/вверх-вниз)
            try:
                _, xs, ys = t.split(":")
                x, y = max(-1.0, min(1.0, float(xs))), max(-1.0, min(1.0, float(ys)))
            except ValueError:
                x = y = 0.0
            for i in self._pos_idx(("C4", "T8", "P4", "F4")):
                g[mu, i] *= 1.0 - 0.75 * max(0.0, -x)
            for i in self._pos_idx(("C3", "T7", "P3", "F3")):
                g[mu, i] *= 1.0 - 0.75 * max(0.0, x)
            for i in mid_c:
                g[mu, i] *= 1.0 - 0.7 * abs(y)
        elif t and t not in ("none", "rest", "baseline", "relax"):
            g = g * _hash_signature(t, N_CHANNELS)
        self._target = g

    def _artifact_kernel(self, kind: str, n: int, amp: float) -> tuple[np.ndarray, np.ndarray]:
        """Форма артефакта (n,) и вес по каналам (ch,)."""
        fs = self.fs
        t = np.arange(n) / fs
        w = np.zeros(N_CHANNELS)
        if kind == "blink":
            dur = 0.35
            k = np.where(t < dur, np.sin(np.pi * t / dur) ** 2, 0.0)
            for i, p in enumerate(self.positions):
                w[i] = _FRONTAL.get(p, 0.12)
            return k * 120.0 * amp, w
        if kind == "eye":  # движение глаз: ступенька
            k = np.clip((t - 0.05) / 0.08, 0, 1) * np.exp(-np.clip(t - 0.4, 0, None) / 0.6)
            for i, p in enumerate(self.positions):
                sign = -1.0 if p in ("Fp1", "F7", "F3") else 1.0
                w[i] = _FRONTAL.get(p, 0.1) * sign
            return k * 70.0 * amp, w
        w[:] = 1.0  # emg
        return np.ones(n), w

    # --- генерация ---
    def pull(self) -> PullResult:
        now = time.perf_counter()
        if not self._running:
            return PullResult(np.zeros((0, N_CHANNELS)))
        if self.disconnected:
            if now >= self._disconnect_until:
                self.disconnected = False
                missed = max(0, int((now - self._t_last) * self.fs))  # детерминированно известно симулятору
                self._ctr_offset += missed
                self._pending_gap = GapRecord(at=0, lost=missed, certain=True, reason="simulated_disconnect")
                self._t_last = now  # не догоняем «пропущенное» время
            else:
                return PullResult(np.zeros((0, N_CHANNELS)))
        dt = now - self._t_last
        n = int(dt * self.fs)
        if n <= 0:
            return PullResult(np.zeros((0, N_CHANNELS)))
        self._t_last += n / self.fs
        n = min(n, int(self.fs * 2))  # защита от гигантских блоков
        return self.generate(n, now)

    def generate(self, n: int, now: float) -> PullResult:
        """Сгенерировать n отсчётов. `now` — время (реальное или виртуальное для офлайн-генерации)."""
        fs = self.fs
        t = (self._n_done + np.arange(n)) / fs

        # плавное приближение усиления к цели
        tau = 0.35
        a = 1 - np.exp(-(n / fs) / tau)
        g_new = self._gain + (self._target - self._gain) * a
        ramp = np.linspace(0, 1, n, endpoint=True)[None, :, None]
        gains = self._gain[:, None, :] + (g_new - self._gain)[:, None, :] * ramp  # (bands, n, ch)
        self._gain = g_new

        x = np.zeros((n, N_CHANNELS))
        for bi, name in enumerate(_BANDS):
            f1, f2 = _OSC[name]
            amp = _BASE_AMP[name]
            osc = (np.sin(2 * np.pi * f1 * t[:, None] + self._phase[bi, 0][None, :])
                   + 0.7 * np.sin(2 * np.pi * f2 * t[:, None] + self._phase[bi, 1][None, :]))
            x += amp * gains[bi] * osc

        noise = np.zeros((n, N_CHANNELS))
        for c in range(N_CHANNELS):
            w = self.rng.standard_normal(n)
            y, self._pink_zi[c] = signal.lfilter(_PINK_B, _PINK_A, w, zi=self._pink_zi[c])
            noise[:, c] = y
        x += noise * 9.0 * self.params["noise"] + self.rng.standard_normal((n, N_CHANNELS)) * 1.2
        # сетевая наводка 50 Гц небольшая
        x += 1.5 * np.sin(2 * np.pi * 50.0 * t)[:, None] * (0.6 + 0.4 * np.arange(N_CHANNELS)[None, :] / N_CHANNELS)

        # случайные моргания
        if self.params["blink_rate"] > 0:
            while self._next_blink <= now:
                self._pending_artifacts.append((self._n_done, "blink", float(self.rng.uniform(0.6, 1.2))))
                self._next_blink += float(self.rng.exponential(1.0 / self.params["blink_rate"]))
        t_task = (self._task or "").lower()
        keep: list[tuple[int, str, float]] = []
        for (s0, kind, amp) in self._pending_artifacts:
            k, w = self._artifact_kernel(kind, int(0.8 * fs), amp)
            i0 = s0 - self._n_done
            lo, hi = max(0, i0), min(n, i0 + len(k))
            if hi > lo:
                x[lo:hi] += k[lo - i0: hi - i0, None] * w[None, :]
            if i0 + len(k) > n:
                keep.append((s0, kind, amp))
        self._pending_artifacts = keep
        for at, wave in self._evoked:
            i0 = at - self._n_done
            lo, hi = max(0, i0), min(n, i0 + len(wave))
            if hi > lo:
                x[lo:hi] += wave[lo - i0:hi - i0]
        self._evoked = [e for e in self._evoked if e[0] + len(e[1]) > self._n_done + n]
        if t_task.startswith("hold:"):  # удержание цифр: лобный ритм 7–8,5 Гц растёт с набором
            x[:, self._pos_idx(("Fz", "FCz", "F3", "F4"))] += 6.0 * float(t_task[5:]) * np.sin(2 * np.pi * 7.7 * t)[:, None]
        emg_level = self.params["emg"]
        if t_task in ("jaw", "face", "emg_face", "muscle"):
            emg_level = max(emg_level, 1.0)
        if emg_level > 0:
            hf = signal.sosfilt(signal.butter(4, [30, min(220, fs / 2 * 0.9)], btype="bandpass", fs=fs, output="sos"),
                                self.rng.standard_normal((n, N_CHANNELS)), axis=0)
            x += hf * 12.0 * emg_level
        if t_task in ("blink",) and self.rng.random() < 0.02 * n / (fs * 0.05):
            self._pending_artifacts.append((self._n_done, "blink", 1.0))
        if t_task in ("eye_move", "eyes_move", "saccade") and self.rng.random() < 0.02 * n / (fs * 0.05):
            self._pending_artifacts.append((self._n_done, "eye", float(self.rng.choice([-1.0, 1.0]))))

        # постоянная составляющая и «потеря пакетов»
        self._n_done += n
        lost = 0
        if self.params["packet_loss"] > 0 and self.rng.random() < self.params["packet_loss"] * n / fs * 4:
            lost = int(self.rng.integers(5, 40))
            lost = min(lost, n - 1)
            x = x[: n - lost]
        # синтетические счётчики пакетов (8 бит) и метаданные: это НЕ данные платы
        counters = ((self._n_done - n + self._ctr_offset + np.arange(len(x))) % 256).astype(np.int64)
        gaps = [self._pending_gap] if self._pending_gap else []
        self._pending_gap = None
        if lost:
            gaps.append(GapRecord(at=len(x), lost=lost, certain=True, reason="packet_loss"))
        return PullResult(x, lost=lost + sum(g.lost or 0 for g in gaps if g.reason == "simulated_disconnect"),
                          raw=x.astype(np.float32), counters=counters, counter_bits=8, host_mono_ns=time.monotonic_ns(),
                          epoch=self._epoch, connection_id="simulator", source_kind="simulator", gaps=gaps)
