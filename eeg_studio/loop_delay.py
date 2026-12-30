"""Техническая задержка виртуального контура (HW-06a): от приёма пакета компьютером до обновления лампы на странице «Полигон».

Это скорость программы, а не время распознавания мысли: длина окна анализа, реакция человека, Bluetooth и сам экран сюда не входят.
Начало — приём пакета, конец — кадр браузера после отрисовки. Всё на точном счётчике perf_counter: обычные часы Python в Windows шагают по 15,6 мс.
Кадр браузера — программная метка, а не физический показ (HW-04 остаётся NOT_MEASURED).
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid

import numpy as np

from . import hwcheck as H
from .timing import MAX_DRIFT_PPM, MAX_EVENT_UNC_MS

log = logging.getLogger("eeg.loop")
STALL_S = 1.0  # решение принимается каждые 0,25 с: перерыв в четыре шага при идущих данных считается зависанием
MIN_N, KEEP_N = 200, 40  # меньше 200 измерений (около минуты) — отчёт неполный, меньше 40 не сохраняется
TAIL_S = 1.0  # подтверждения последней секунды могли не успеть: они не считаются пропущенными
SCOPE = "От приёма пакета компьютером до кадра браузера с новым состоянием лампы. Bluetooth, экран, окно анализа и реакция человека не входят; это не время распознавания мысли."


def stats(v: list[float]) -> dict | None:
    return {"median": round(float(np.median(v)), 1), "p95": round(float(np.percentile(v, 95)), 1), "max": round(float(max(v)), 1), "n": len(v)} if v else None


class LoopDelay:
    def __init__(self, hub):
        self.hub = hub
        self.run: dict | None = None
        self._first_ns: int | None = None  # приём первого пакета, ещё не вошедшего в решение
        self._last_ns: int | None = None

    # ---------- данные ----------
    def on_data(self, recv: tuple[int, int] | None, n: int, lost: int) -> None:
        if self.run is None:
            return
        self.run["got"] += n
        self.run["lost"] += lost
        if n:
            first, last = recv or (time.perf_counter_ns(),) * 2
            self._first_ns = self._first_ns or first
            self._last_ns = last

    # ---------- решение ----------
    def issue(self, source: str) -> list | None:
        """Лампа обновлена решением: метка [сессия, номер] уходит странице вместе с состоянием. None — новых данных не было.
        Номера в каждой сессии начинаются с нуля, поэтому без метки сессии опоздавший кадр прошлой засчитался бы новой."""
        hub, now = self.hub, time.perf_counter_ns()
        if self.run is None:
            src = hub.source
            self.run = {"id": uuid.uuid4().hex, "source": source, "training": bool(src.info.simulated), "emulated": bool(getattr(src, "emulated", False)), "device": {"name": src.info.name}, "t0": now, "last": None,
                        "sent": {}, "seen": {}, "unclocked": set(), "lost": 0, "got": 0, "stalls": [], "breaks": 0, "idle": False, "off": False}
            self._first_ns = self._last_ns = None
            return None
        r = self.run
        if self._first_ns is None:  # решение на прежних данных: связь прервалась или пакет ещё не пришёл
            if not hub.live and not r["off"]:
                r["off"], r["breaks"] = True, r["breaks"] + 1
            r["idle"] = True  # студия работает, но данных нет: это не зависание
            return None
        if r["last"] is not None and not r["idle"] and now - r["last"] > STALL_S * 1e9:
            r["stalls"].append(round((now - r["last"]) / 1e9, 2))
        r["idle"], r["off"], r["last"] = False, False, now
        k = len(r["sent"])
        r["sent"][k] = (self._first_ns, self._last_ns, now)
        self._first_ns = self._last_ns = None
        return [r["id"], k]

    # ---------- кадр ----------
    @staticmethod
    def _at(perf_ms: float, sync) -> tuple[int, float] | None:
        """Время кадра на счётчике студии и строгая граница ошибки, мс: половина пути сверки туда и обратно плюс наибольший уход часов до кадра."""
        try:
            t0, t3, p1, p2 = (float(sync[k]) for k in ("t0", "t3", "p1", "p2"))
        except (KeyError, TypeError, ValueError):
            return None
        rtt = (t3 - t0) - (p2 - p1)
        if not np.isfinite([t0, t3, p1, p2]).all() or t3 < t0 or p2 < p1 or rtt < -0.05 or p2 * 1e6 > time.perf_counter_ns():
            return None
        unc = max(rtt, 0.0) / 2 + MAX_DRIFT_PPM * 1e-6 * abs(perf_ms - t3)
        return None if unc > MAX_EVENT_UNC_MS else (int((perf_ms + ((p1 - t0) + (p2 - t3)) / 2) * 1e6), unc)

    def ack(self, mark, perf_ms, sync) -> bool:
        r = self.run
        if r is None or not isinstance(mark, list) or len(mark) != 2 or mark[0] != r["id"]:
            return False
        k = mark[1]
        if isinstance(k, bool) or not isinstance(k, int) or k not in r["sent"] or k in r["seen"] or isinstance(perf_ms, bool) or not isinstance(perf_ms, (int, float)) or not np.isfinite(perf_ms):
            return False
        at = self._at(float(perf_ms), sync)
        if at is None or at[0] + at[1] * 1e6 < r["sent"][k][2] or at[0] - at[1] * 1e6 > time.perf_counter_ns():  # сверки часов нет, или кадр раньше решения, или из будущего
            r["unclocked"].add(k)
            return False
        r["unclocked"].discard(k)
        r["seen"][k] = at
        return True

    # ---------- итог ----------
    def report(self, now: int | None = None) -> dict | None:
        r, now = self.run, now or time.perf_counter_ns()
        if r is None or not r["seen"]:
            return None
        ms = lambda f: stats([f(r["sent"][k], at[0]) / 1e6 for k, at in r["seen"].items()])
        n, due = len(r["seen"]), sum(1 for k, s in r["sent"].items() if k in r["seen"] or k in r["unclocked"] or now - s[2] > TAIL_S * 1e9)
        lost, got, page = r["lost"], r["got"], self._page_stalls(r, now)
        return {"gates": ["HW-06a"], "device": r["device"], "scope": SCOPE, "control": r["source"], "duration_s": round((now - r["t0"]) / 1e9, 1), "complete": n >= MIN_N,
                "status_text": "" if n >= MIN_N else f"Мало измерений: {n} из {MIN_N}. Поработайте с лампой не меньше минуты.",
                "loop_ms": {"longest_wait": ms(lambda s, at: at - s[0]), "newest_data": ms(lambda s, at: at - s[1]), "to_decision": ms(lambda s, at: s[2] - s[1]), "to_frame": ms(lambda s, at: at - s[2])},
                "clock_uncertainty_ms": round(max(at[1] for at in r["seen"].values()), 1), "updates": due, "not_shown": due - n - len(r["unclocked"]), "clock_refused": len(r["unclocked"]),
                "lost_samples": lost, "lost_pct": round(100 * lost / max(1, lost + got), 2), "breaks": r["breaks"], "stalls": len(r["stalls"]), "longest_stall_s": max(r["stalls"], default=0.0), "page_stalls": len(page), "longest_page_stall_s": max(page, default=0.0), "stall_rule_s": STALL_S}

    @staticmethod
    def _page_stalls(r: dict, now: int) -> list[float]:
        """Сколько страница не показывала уже принятое решение: скрытая вкладка или зависший браузер. Без связи решений нет, и это сюда не входит."""
        out, wait = [], None
        for k, s in r["sent"].items():
            wait = wait or s[2]
            if k in r["seen"]:
                out.append((r["seen"][k][0] - wait) / 1e9)
            if k in r["seen"] or k in r["unclocked"]:
                wait = None
        if wait is not None:
            out.append((now - wait) / 1e9)
        return [round(v, 2) for v in out if v > STALL_S]

    def stop(self) -> None:
        """Полигон остановлен или сменилась сцена. Отчёт пишется в фоне: управление его не ждёт."""
        rep, r = self.report(), self.run
        self.run = None
        if rep is None or rep["loop_ms"]["longest_wait"]["n"] < KEEP_N:
            return

        def save():
            try:
                H.save_report("loop", rep, training=r["training"], emulated=r["emulated"])
            except Exception:
                log.exception("отчёт о задержке контура не сохранён")
        try:
            asyncio.get_running_loop().run_in_executor(None, save)
        except RuntimeError:  # вне цикла событий (остановка студии)
            save()
