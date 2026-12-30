"""Время и привязка событий к отсчётам (программная, без выдуманных констант задержки).

Домены часов (НЕ смешиваются):
  host_mono_ns  — time.monotonic_ns() сервера; единая шкала записи. UTC хранится как метаданные-якорь (utc_anchor).
  browser       — performance.now() вкладки (+ timeOrigin); у каждой загрузки страницы своя эпоха (client_epoch).
  device        — аппаратные часы платы: НЕ известны (BLE-пакеты не несут метки времени) — не подменяются часами хоста.
Задержки АЦП/BLE/монитора неизвестны и не компенсируются. rAF-подтверждение — программный прокси момента показа,
а не физический кадр экрана.
"""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

MAX_OBS_PER_CALL = 64
MAX_EPOCHS = 8
BAD_RTT_MS = 50.0  # лучший RTT выше -> оценка ненадёжна (неопределённость > 25 мс)
STALE_S = 120.0  # без новых наблюдений дольше -> устарело
MAX_DRIFT_PPM = 500.0
RECENT_S = 300.0  # в оценке участвуют наблюдения не старше 5 минут относительно новейшего
TICK_MS = time.get_clock_info("monotonic").resolution * 1000  # шаг часов студии: в Python 3.12 на Windows 15,6 мс
MAX_EVENT_UNC_MS = 25.0  # событие с большей неопределённостью не получает оценку индекса отсчёта


def utc_anchor() -> dict:
    """Якорь: одновременно monotonic_ns и UTC (для метаданных; запись использует monotonic)."""
    return {"monotonic_ns": time.monotonic_ns(), "utc_epoch_s": time.time(),
            "utc_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


class ClockSync:
    """Ограниченная ping-pong синхронизация browser<->server (NTP-стиль), по эпохам загрузки страницы.

    Наблюдение: t0 (клиент отправил), s1 (сервер принял), s2 (сервер ответил), t3 (клиент принял); все в мс своих шкал.
    offset = ((s1 - t0) + (s2 - t3)) / 2 :  server_mono_ms ≈ client_perf_ms + offset.
    rtt = (t3 - t0) - (s2 - s1). При неотрицательных односторонних задержках |ошибка offset| <= rtt/2,
    поэтому неопределённость = rtt лучших наблюдений / 2 (оценка постоянного смещения; дрейф оценивается отдельно).
    """

    def __init__(self) -> None:
        self.epochs: dict[str, dict] = {}
        self.order: deque[str] = deque()

    @staticmethod
    def _num(x, lo=-1e12, hi=1e12) -> float:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not lo < x < hi:
            raise ValueError("некорректное числовое значение синхронизации")
        return float(x)

    def ingest(self, client_epoch: str, time_origin_ms: float | None, observations: list[dict], now_ms: float | None = None) -> dict:
        """Принимает наблюдения. Срок достоверности продлевают ТОЛЬКО корректные наблюдения: пакет из мусора не обновляет
        время последней синхронизации и не создаёт эпоху."""
        if not isinstance(client_epoch, str) or not (4 <= len(client_epoch) <= 64):
            raise ValueError("некорректный client_epoch")
        if not isinstance(observations, list) or not observations or len(observations) > MAX_OBS_PER_CALL:
            raise ValueError("число наблюдений вне диапазона 1..64")
        now_ms = time.monotonic_ns() / 1e6 if now_ms is None else now_ms
        accepted, rejected = [], 0
        for o in observations:
            try:
                t0, t3, s1, s2 = (self._num(o[k]) for k in ("t0", "t3", "s1", "s2"))
            except (KeyError, TypeError, ValueError):
                rejected += 1
                continue
            rtt = (t3 - t0) - (s2 - s1)
            if t3 < t0 or s2 < s1 or rtt < -0.05 or rtt > 10_000:
                rejected += 1  # физически невозможное наблюдение (отрицательная задержка/неверные шкалы)
                continue
            # серверное время наблюдения должно быть не из будущего и не старше суток: иначе шкалы заведомо неверны
            if s2 > now_ms + 1000.0 or s2 < now_ms - 86_400_000.0:
                rejected += 1
                continue
            accepted.append((t0, max(rtt, 0.0), ((s1 - t0) + (s2 - t3)) / 2.0, s2, t3))
        ep = self.epochs.get(client_epoch)
        if not accepted:
            if ep is not None:
                ep["rejected"] += rejected
            est = self.estimate(client_epoch, now_ms)
            est["rejected_in_call"] = rejected
            return est
        if ep is None:
            ep = {"id": client_epoch, "time_origin_ms": time_origin_ms, "obs": [], "created_mono_ns": time.monotonic_ns(),
                  "rejected": 0, "last_ingest_ms": None}
            self.epochs[client_epoch] = ep
            self.order.append(client_epoch)
            while len(self.order) > MAX_EPOCHS:
                self.epochs.pop(self.order.popleft(), None)
        ep["rejected"] += rejected
        ep["obs"] = (ep["obs"] + accepted)[-256:]
        ep["last_ingest_ms"] = now_ms
        return self.estimate(client_epoch, now_ms)

    def estimate(self, client_epoch: str, now_ms: float | None = None) -> dict:
        ep = self.epochs.get(client_epoch)
        if not ep or not ep["obs"]:
            return {"status": "none", "reason": "нет наблюдений синхронизации", "client_epoch": client_epoch}
        now_ms = time.monotonic_ns() / 1e6 if now_ms is None else now_ms
        all_obs = np.array(ep["obs"], dtype=float)  # t0, rtt, offset, server_s2, t3
        newest_srv = float(all_obs[:, 3].max())
        obs = all_obs[all_obs[:, 3] >= newest_srv - RECENT_S * 1000.0]  # старые наблюдения не участвуют (дрейф часов)
        age_ms = max(0.0, now_ms - newest_srv)
        rtt_min = float(obs[:, 1].min())
        good = obs[obs[:, 1] <= rtt_min * 1.25 + 0.5]
        recent = good[np.argsort(good[:, 0])][-5:]  # смещение по самым свежим хорошим наблюдениям: дрейф не усредняется по окну
        offset = float(np.median(recent[:, 2]))
        ref_t0 = float(recent[:, 0].max())
        drift_ppm = None
        if len(good) >= 3 and good[:, 0].max() - good[:, 0].min() >= 20_000:
            slope = float(np.polyfit(good[:, 0], good[:, 2], 1)[0])  # мс/мс
            drift_ppm = slope * 1e6
        # неопределённость: половина RTT + возможный дрейф за возраст наблюдений (верхняя граница MAX_DRIFT_PPM)
        unc = float((rtt_min * 1.25 + 0.5) / 2.0 + MAX_DRIFT_PPM * 1e-6 * age_ms)
        status, reason = "ok", ""
        if rtt_min > BAD_RTT_MS:
            status, reason = "bad", f"минимальный RTT {rtt_min:.1f} мс слишком велик"
        elif drift_ppm is not None and abs(drift_ppm) > MAX_DRIFT_PPM:
            status, reason = "bad", f"дрейф {drift_ppm:.0f} ppm превышает допустимый"
        elif age_ms > STALE_S * 1000.0:
            status, reason = "stale", "синхронизация устарела"
        return {"status": status, "reason": reason, "client_epoch": client_epoch, "offset_ms": offset, "uncertainty_ms": unc,
                "rtt_min_ms": rtt_min, "n_obs": int(len(obs)), "rejected": ep["rejected"], "drift_ppm": drift_ppm,
                "age_s": age_ms / 1000.0, "ref_client_ms": ref_t0, "method": "ntp_min_rtt_median",
                "time_origin_ms": ep["time_origin_ms"]}

    def client_to_server_ns(self, client_epoch: str, client_perf_ms: float, now_ms: float | None = None) -> tuple[int, float] | None:
        """performance.now() клиента -> (monotonic_ns сервера, неопределённость мс) или None, если синхронизации нет, она
        устарела/плоха или событие слишком далеко от опорных наблюдений (дрейф за интервал не ограничен 25 мс)."""
        est = self.estimate(client_epoch, now_ms)
        if est["status"] != "ok":
            return None
        unc = est["uncertainty_ms"] + MAX_DRIFT_PPM * 1e-6 * abs(client_perf_ms - est["ref_client_ms"])
        if unc > MAX_EVENT_UNC_MS:
            return None
        return int((client_perf_ms + est["offset_ms"]) * 1e6), unc + TICK_MS  # порог выше — на качество сверки; шаг часов есть всегда и входит в заявленную погрешность

    def snapshot(self) -> list[dict]:
        return [self.estimate(e) for e in self.order]


class SampleClock:
    """Связь «время приёма хостом <-> индекс отсчёта записи». Линейная подгонка по недавним пакетам.

    Привязывается ВРЕМЯ ПРИЁМА хостом (а не оцифровки). Неопределённость = размах пакета + разброс остатков. Аппаратная
    задержка не известна и в оценку не входит (method это отражает). Сбрасывается при разрыве/эпохе/паузе.
    """

    def __init__(self, window_s: float = 20.0, max_points: int = 600) -> None:
        self.window_ns = int(window_s * 1e9)
        self.pts: deque[tuple[int, int]] = deque(maxlen=max_points)  # (host_ns последнего отсчёта пакета, индекс этого отсчёта)
        self.max_batch = 1
        self.fs = 0.0

    def reset(self) -> None:
        self.pts.clear()
        self.max_batch = 1

    def observe(self, first_index: int, n: int, host_ns: int | None, fs: float) -> None:
        if host_ns is None or n <= 0:
            return
        self.fs = fs
        self.max_batch = max(self.max_batch, n)
        self.pts.append((int(host_ns), int(first_index + n - 1)))
        while self.pts and host_ns - self.pts[0][0] > self.window_ns:
            self.pts.popleft()

    def estimate(self, host_ns: int) -> dict | None:
        """-> {index (float), uncertainty_samples, method} или None, если данных недостаточно / экстраполяция слишком далеко."""
        if len(self.pts) < 5 or self.fs <= 0:
            return None
        t = np.array([p[0] for p in self.pts], dtype=float)
        i = np.array([p[1] for p in self.pts], dtype=float)
        t0 = t[0]
        # индекс — линейная функция времени с наклоном ~fs; фиксируем наклон номиналом и оцениваем сдвиг (устойчивее при коротком окне)
        shift = np.median(i - (t - t0) * 1e-9 * self.fs)
        resid = i - (shift + (t - t0) * 1e-9 * self.fs)
        sd = float(np.std(resid))
        if host_ns < t[0] - 1e9 or host_ns > t[-1] + 1e9:
            return None  # слишком далеко за пределами наблюдаемого окна
        idx = float(shift + (host_ns - t0) * 1e-9 * self.fs)
        return {"index": idx, "uncertainty_samples": float(2 * sd + self.max_batch), "method": "host_receive_linear",
                "note": "время приёма хостом; аппаратная задержка АЦП/BLE неизвестна и не компенсирована"}
