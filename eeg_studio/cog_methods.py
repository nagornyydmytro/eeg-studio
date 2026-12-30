"""Внимание, память, ошибки и слуховые ответы: методики отчётов. Каждая запись FN получает то же, что и методики analysis.py, и возвращает metrics, verdict, notes, epochs
и необязательные stats и figures (docs/dev/INTERNATIONAL_CONTRACTS.md).

Расчёт общий, опыты отличаются только PARAMS: окна, электроды, условия и нужное число испытаний заданы до записи (ERP CORE, Kappenman 2021; Picton 2000; Luck 2017).
Сравнение: перестановки испытаний (или целых блоков, если условия идут блоками), интервал: бутстрэп. Вывод даёт одно главное сравнение; остальные с поправкой Холма."""
from __future__ import annotations

from itertools import combinations

import numpy as np

METHODS: dict[str, int] = {}
PARAMS: dict[str, dict] = {}
FN: dict = {}
METRICS: dict[str, tuple[str, str, bool]] = {}
MAIN: dict[str, str] = {}
REPORTS: dict[str, str] = {}  # что будет в отчёте: строка карточки опыта

_BASE = {"band_hz": [0.1, 30], "order": 2, "epoch_s": [-0.2, 0.8], "base_s": [-0.2, 0.0], "resp_epoch_s": [-0.4, 0.6], "resp_base_s": [-0.4, -0.2], "mad_k": 3.0, "alpha": 0.05,
         "permutations": 1999, "bootstrap": 1000, "seed": 20260101, "rt_min_ms": 150, "min_rt_trials": 10, "min_answered": 0.6, "min_accuracy": 0.6}
_FRONT, _CENTRE, _BACK = ["FCz", "Cz", "Fz"], ["Cz", "FCz", "CPz"], ["Pz", "CPz", "Cz"]


def _w(id: str, label: str, a: list, b: list, win: tuple, sites: list, sign: int, n: int, **kw) -> dict:
    """Волна: средняя амплитуда в окне, условие a минус b (b пусто — сравнение с нулём)."""
    return {"id": id, "kind": "wave", "label": label, "a": a, "b": b, "win_s": list(win), "sites": sites, "sign": sign, "min_trials": n, **kw}


def _b(id: str, label: str, a: list, b: list, win: tuple, hz: tuple, sites: list, sign: int, n: int, **kw) -> dict:
    """Ритм: мощность в полосе, дБ, условие a минус b."""
    return {"id": id, "kind": "band", "label": label, "a": a, "b": b, "win_s": list(win), "hz": list(hz), "sites": sites, "sign": sign, "min_trials": n, **kw}


def _t(id: str, label: str, a: list, b: list, sign: int, n: int = 10, what: str = "rt", **kw) -> dict:
    """Поведение: обычное время верного ответа (медиана, мс) или доля верных (%), условие a минус b."""
    return {"id": id, "kind": what, "label": label, "a": a, "b": b, "sign": sign, "min_trials": n, **kw}


def _m(id: str, main: str, report: str, tests: list, primary: list, **kw) -> None:
    METHODS[id], PARAMS[id], MAIN[id], REPORTS[id] = 1, {**_BASE, "tests": tests, "primary": primary, **kw}, main, report
    FN[id] = lambda d, m=id: run(d, m)


_NB0, _NB2 = ["nb0_hit", "nb0_non"], ["nb2_hit", "nb2_non"]
_TH, _AL = (4, 7), (8, 13)
_m("cog_flanker", "cg_ern", "ERN и Pe после ошибки, N2 на помеху, цена помехи и замедление после ошибки",
   [_w("ern", "ERN: ошибка минус верный ответ", ["fl_con", "fl_inc"], [], (0.0, 0.1), _FRONT, -1, 8, lock="resp", split="error"),
    _w("pe", "Pe: ошибка минус верный ответ", ["fl_con", "fl_inc"], [], (0.2, 0.4), _BACK, 1, 8, lock="resp", split="error"),
    _w("n2", "N2: с помехой минус без помехи", ["fl_inc"], ["fl_con"], (0.2, 0.35), _FRONT, -1, 30),
    _t("rt_diff", "Время ответа: с помехой минус без помехи", ["fl_inc"], ["fl_con"], 1), _t("acc_diff", "Точность: с помехой минус без помехи", ["fl_inc"], ["fl_con"], -1, what="acc")], ["ern", "n2"])
_m("cog_stroop", "cg_rt_diff", "цена несовпадения во времени и точности, волна N450",
   [_t("rt_diff", "Время ответа: не совпадает минус совпадает", ["st_inc"], ["st_con"], 1), _t("acc_diff", "Точность: не совпадает минус совпадает", ["st_inc"], ["st_con"], -1, what="acc"),
    _w("n450", "N450: не совпадает минус совпадает", ["st_inc"], ["st_con"], (0.35, 0.5), ["CPz", "Cz", "Pz"], -1, 30)], ["rt_diff"])
_m("cog_gonogo", "cg_p3a", "ложные нажатия, пропуски, время ответа, волны N2 и P3 при остановке",
   [_w("p3a", "P3: сдержаться минус нажать", ["gn_nogo"], ["gn_go"], (0.3, 0.5), _CENTRE, 1, 15), _w("n2", "N2: сдержаться минус нажать", ["gn_nogo"], ["gn_go"], (0.2, 0.35), _FRONT, -1, 15)], ["p3a"])
_m("cog_sart", "cg_fa", "ложные нажатия, пропуски, разброс времени ответа, скорость перед ошибками, волны N2 и P3",
   [_w("p3a", "P3: цифра 3 минус остальные", ["sa_nogo"], ["sa_go"], (0.3, 0.5), _CENTRE, 1, 12), _w("n2", "N2: цифра 3 минус остальные", ["sa_nogo"], ["sa_go"], (0.2, 0.35), _FRONT, -1, 12)], ["p3a"], pre_error=4)
_m("cog_stop", "cg_ssrt", "время остановки SSRT, доля удачных остановок, волна P3 после стоп-сигнала",
   [_w("p3a", "P3 после стоп-сигнала: удачная остановка минус неудачная", ["sp_stop"], [], (0.25, 0.4), _CENTRE, 0, 12, lock="stop", split="error", swap=True)], ["ssrt"], stop_rate=[0.25, 0.75])
_m("cog_switch", "cg_rt_diff", "цена переключения во времени и точности, волна P3",
   [_t("rt_diff", "Время ответа: новое правило минус прежнее", ["sw_new"], ["sw_rep"], 1), _t("acc_diff", "Точность: новое правило минус прежнее", ["sw_new"], ["sw_rep"], -1, what="acc"),
    _w("p3b", "P3: новое правило минус прежнее", ["sw_new"], ["sw_rep"], (0.3, 0.6), _BACK, 0, 25)], ["rt_diff"])  # правило и цифра появляются вместе: направление разницы заранее неизвестно
_m("cog_rt", "cg_rt_diff", "время реакции в двух условиях, их разница и разброс, волна P3",
   [_t("rt_diff", "Время реакции: выбор минус простая", ["rt_choice"], ["rt_simple"], 1, unit="block"), _w("p3b", "P3: выбор минус простая", ["rt_choice"], ["rt_simple"], (0.3, 0.6), _BACK, 0, 20, unit="block")], ["rt_diff"])
_m("cog_fatigue", "cg_rt_slope", "время ответа, пропуски, тета-ритм над Fz и альфа-ритм над Pz по минутам",
   [], ["trend"], trend={"bin_s": 60, "min_bins": 8, "min_per_bin": 8, "theta_hz": list(_TH), "alpha_hz": list(_AL), "win_s": [0.0, 1.0]})
_m("cog_nback", "cg_p3b", "различимость d′ и время ответа при двух нагрузках, волна P3, тета- и альфа-ритм",
   [_w("p3b", "P3 на совпадение: 2 назад минус 0 назад", ["nb2_hit"], ["nb0_hit"], (0.3, 0.6), _BACK, -1, 16, unit="block"),
    _b("theta", "Тета-ритм: 2 назад минус 0 назад", _NB2, _NB0, (0.0, 1.8), _TH, ["Fz", "FCz"], 1, 30, unit="block"), _b("alpha", "Альфа-ритм: 2 назад минус 0 назад", _NB2, _NB0, (0.0, 1.8), _AL, ["Pz", "Oz"], -1, 30, unit="block"),
    _t("rt_diff", "Время ответа: 2 назад минус 0 назад", _NB2, _NB0, 1, unit="block")], ["p3b"], dprime=[["nb0_hit", "nb0_non", "cg_d_easy"], ["nb2_hit", "nb2_non", "cg_d_hard"]])
_m("cog_sternberg", "cg_slope", "прибавка времени на одну цифру, точность, тета- и альфа-ритм при удержании, волна P3",
   [_t("rt_diff", "Время ответа: 6 цифр минус 2", ["ms_6"], ["ms_2"], 1), _w("p3b", "P3: 6 цифр минус 2", ["ms_6"], ["ms_2"], (0.3, 0.6), _BACK, -1, 15),
    _b("theta", "Тета-ритм 7–8,5 Гц при удержании: 6 цифр минус 2", ["ms_6"], ["ms_2"], (2.2, 4.0), (7, 8.5), ["Fz", "FCz"], 1, 15, role="set"),
    _b("alpha", "Альфа-ритм при удержании: 6 цифр минус 2", ["ms_6"], ["ms_2"], (2.2, 4.0), _AL, ["Pz", "Oz"], 0, 15, role="set")], ["rt_diff"], slope={"ms_2": 2, "ms_4": 4, "ms_6": 6})
_m("cog_arith", "cg_theta", "время и точность на трёх уровнях, изменение тета- и альфа-ритма",
   [_b("theta", "Тета-ритм: трудные минус лёгкие", ["ar_3"], ["ar_1"], (0.2, 2.2), _TH, ["Fz", "FCz"], 1, 12, only="any"), _b("alpha", "Альфа-ритм: трудные минус лёгкие", ["ar_3"], ["ar_1"], (0.2, 2.2), _AL, ["Pz", "Oz"], -1, 12, only="any"),
    _t("rt_diff", "Время ответа: трудные минус лёгкие", ["ar_3"], ["ar_1"], 1), _t("acc_diff", "Точность: трудные минус лёгкие", ["ar_3"], ["ar_1"], -1, what="acc")], ["theta"])
_m("cog_reward", "cg_rewp", "средние волны после выигрыша и проигрыша, их разница RewP",
   [_w("rewp", "RewP: выигрыш минус проигрыш", ["rw_win"], ["rw_loss"], (0.24, 0.34), _FRONT, 1, 20, only="any")], ["rewp"])
_m("erp_oddball", "cg_p3b", "средние волны на два тона, разница P3 и её задержка, время ответа",
   [_w("p3b", "P3: редкий тон минус обычный тон", ["ao_tgt"], ["ao_std"], (0.3, 0.6), _BACK, 1, 15)], ["p3b"], dprime=[["ao_tgt", "ao_std", "cg_d"]])
_m("erp_novelty", "cg_p3a", "волны на три вида звуков, P3a на посторонние, P3b на цель",
   [_w("p3a", "P3a: посторонний звук минус обычный тон", ["nv_new"], ["nv_std"], (0.25, 0.45), _CENTRE[1:2] + _CENTRE[:1], 1, 15), _w("p3b", "P3b: целевой тон минус обычный тон", ["nv_tgt"], ["nv_std"], (0.3, 0.6), _BACK, 1, 15)], ["p3a"], dprime=[["nv_tgt", "nv_std", "cg_d"]])
_m("erp_mmn", "cg_mmn", "волны на обычный и короткий тон, их разность в окне 125–225 мс",
   [_w("mmn", "MMN: короткий тон минус обычный тон", ["mm_dev"], ["mm_std"], (0.125, 0.225), _FRONT, -1, 60, only="any")], ["mmn"], band_hz=[0.1, 20], epoch_s=[-0.1, 0.4], base_s=[-0.1, 0.0])
_m("erp_visual", "cg_p3b", "волны на названную и другие буквы, разница P3 и её задержка, время ответа",
   [_w("p3b", "P3: названная буква минус другие", ["vo_tgt"], ["vo_std"], (0.3, 0.6), _BACK, 1, 15), _t("rt_diff", "Время ответа: названная буква минус другие", ["vo_tgt"], ["vo_std"], 0)], ["p3b"], dprime=[["vo_tgt", "vo_std", "cg_d"]])
_m("erp_trains", "cg_n1", "N1 и P2 на первый тон серии и на повторы, во сколько раз ответ слабеет",
   [_w("n1", "N1: первый тон минус повторы", ["tr_1"], ["tr_2", "tr_3", "tr_4", "tr_5"], (0.08, 0.13), _CENTRE, -1, 20, only="any"),
    _w("p2", "P2: первый тон минус повторы", ["tr_1"], ["tr_2", "tr_3", "tr_4", "tr_5"], (0.15, 0.22), _CENTRE, 1, 20, only="any")], ["n1"], epoch_s=[-0.1, 0.5], base_s=[-0.1, 0.0])
_m("erp_pitch", "cg_acc_diff", "точность, различимость и время ответа на трёх уровнях, волна P3",
   [_t("acc_diff", "Точность: разница 1 % минус 8 %", ["di_3"], ["di_1"], -1, what="acc"), _w("p3b", "P3: разница 1 % минус 8 %", ["di_3"], ["di_1"], (0.3, 0.6), _BACK, -1, 15, only="any"),
    _t("rt_diff", "Время ответа: разница 1 % минус 8 %", ["di_3"], ["di_1"], 1)], ["acc_diff"], signal="high", min_accuracy=0.55)

METRICS.update({
    "cg_acc": ("Верных ответов", "%", True), "cg_rt": ("Обычное время ответа", "мс", True), "cg_rt_cv": ("Разброс времени ответа", "% от среднего", True), "cg_miss": ("Пропущено", "%", True),
    "cg_fa": ("Ложные нажатия", "%", True), "cg_rt_diff": ("Разница времени ответа", "мс", True), "cg_acc_diff": ("Разница точности", "п. п.", True), "cg_pes": ("Замедление после ошибки", "мс", True),
    "cg_pre_error": ("Ускорение перед ошибкой", "мс", True), "cg_d": ("Различимость d′", "", True), "cg_d_easy": ("Различимость d′: 0 назад", "", True), "cg_d_hard": ("Различимость d′: 2 назад", "", True),
    "cg_slope": ("Прибавка времени на одну цифру", "мс", True), "cg_ssrt": ("Время остановки SSRT", "мс", True), "cg_stop_rate": ("Удачных остановок", "%", True), "cg_rt_slope": ("Изменение времени ответа", "мс в минуту", True),
    "cg_theta_slope": ("Изменение тета-ритма", "дБ в минуту", True), "cg_alpha_slope": ("Изменение альфа-ритма", "дБ в минуту", True), "cg_theta": ("Разница тета-ритма", "дБ", True), "cg_alpha": ("Разница альфа-ритма", "дБ", True),
    **{f"cg_{k}": (f"Разница {v}", "АЦП", False) for k, v in {"ern": "ERN", "pe": "Pe", "n2": "N2", "n450": "N450", "p3a": "P3", "p3b": "P3", "rewp": "RewP", "mmn": "MMN", "n1": "N1", "p2": "P2"}.items()},
    "cg_latency": ("Задержка разности по программным меткам", "мс", True)})


# ---------------------------------------------------------------- статистика
def contrast(a: np.ndarray, b: np.ndarray | None, q: dict, rng: np.random.Generator, stat=np.mean, blocks: tuple | None = None) -> dict:
    """Разница a − b: перестановочное p, бутстрэп-интервал, эффект g Хеджеса. blocks — номера блоков a и b: переставляются целые блоки (всеми способами)."""
    mean = lambda v: stat(v, axis=-1)
    diff = float(mean(a) - (mean(b) if b is not None else 0))
    n, m, B = len(a), 0 if b is None else len(b), q["bootstrap"]
    boot = mean(a[rng.integers(0, n, (B, n))]) - (mean(b[rng.integers(0, m, (B, m))]) if m else 0)
    test = "перестановка испытаний"
    if blocks:
        per = lambda v, k: np.array([stat(v[k == i]) for i in np.unique(k)])
        u, v = per(a, blocks[0]), per(b, blocks[1])
        x = np.r_[u, v]
        null = np.array([x[list(c)].mean() - np.delete(x, list(c)).mean() for c in combinations(range(len(x)), len(u))])
        diff = float(u.mean() - v.mean())
        p = float((np.abs(null) >= abs(diff) - 1e-9).mean())
        boot = u[rng.integers(0, len(u), (B, len(u)))].mean(axis=1) - v[rng.integers(0, len(v), (B, len(v)))].mean(axis=1)
        test = "перестановка блоков"
    else:
        x = np.r_[a, b]
        # среднее делится на свою ошибку (статистика Уэлча): редкое и частое условия различаются числом испытаний и разбросом, простая разность тогда находила бы лишнее
        size = (lambda u, v: np.abs(mean(u) - mean(v)) / np.sqrt(u.var(axis=-1, ddof=1) / n + v.var(axis=-1, ddof=1) / m + 1e-12)) if stat is np.mean else (lambda u, v: np.abs(mean(u) - mean(v)))
        null = np.empty(q["permutations"])
        for i in range(0, len(null), 250):
            k = rng.permuted(np.tile(np.arange(n + m), (min(250, len(null) - i), 1)), axis=1)
            null[i:i + 250] = size(x[k[:, :n]], x[k[:, n:]])
        p = float((1 + (null >= size(a, b) - 1e-9).sum()) / (1 + len(null)))
    sd = np.sqrt(((n - 1) * a.var(ddof=1) + (m - 1) * b.var(ddof=1)) / (n + m - 2))
    g = float((a.mean() - b.mean()) / sd * (1 - 3 / (4 * (n + m) - 9))) if sd > 0 else 0.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": diff, "ci": [float(lo), float(hi)], "p": p, "g": g, "n": [n, m], "test": test}


def dprime(hit: int, n1: int, fa: int, n0: int) -> float:
    """d′ с поправкой Hautus (1995): к каждому числу ответов прибавляется 0,5."""
    from scipy.stats import norm
    return float(norm.ppf((hit + 0.5) / (n1 + 1)) - norm.ppf((fa + 0.5) / (n0 + 1)))


def ssrt(go_rt: np.ndarray, go_n: int, win_ms: float, p_resp: float, ssd: float) -> float:
    """Время остановки, метод интегрирования с заменой пропусков на самое долгое время (Verbruggen 2019)."""
    r = np.sort(np.r_[go_rt, np.full(max(0, go_n - len(go_rt)), win_ms)])
    return float(r[min(len(r) - 1, max(0, int(np.ceil(p_resp * len(r))) - 1))] - ssd)


def post_error(tr: list[dict]) -> np.ndarray:
    """Замедление после ошибки по Dutilh (2012): верный ответ после ошибки минус верный ответ перед ней, в пределах блока."""
    return np.array([c["rt"] - a["rt"] for a, b, c in zip(tr, tr[1:], tr[2:]) if a["block"] == b["block"] == c["block"] and a["ok"] and c["ok"] and not b["ok"] and b["rt"] and a["rt"] and c["rt"]])


# ---------------------------------------------------------------- запись -> испытания
def trials(d: dict, q: dict) -> tuple[list[dict], dict]:
    """Испытания основной части: начало стимула по отметке экрана (нет отметки — по началу этапа), первый ответ, верность."""
    from .experiments import tasks
    ev, ack, resp = {}, {}, {}
    for e in d.get("task_events") or []:
        ref = e.get("ref_event_id")
        if e["kind"] == "segment_start" and e.get("item"):
            ev[e.get("event_id")] = e["item"]
        elif e["kind"] == "render_ack" and ref:
            ack.setdefault(ref, e)
        elif e["kind"] == "response" and ref and (e.get("payload") or {}).get("n") == 1:
            resp.setdefault(ref, e["payload"])
    out, prev, n_ack, late = [], None, 0, []
    for s in d["segs"]:
        i = ev.get(s["id"])
        if s["phase"] != "cue" or i is None or s.get("cut"):
            continue
        a, r = ack.get(s["id"]), resp.get(s["id"])
        est = (a or {}).get("sample_est")
        p = (a or {}).get("payload") or {}
        # часы сервера и браузера не сверены: берётся начало этапа и задержка показа, которую измерил сам браузер
        on = int(round(est["index"])) if est else s["a"] + int(max(0.0, p.get("late_ms") or 0.0) / 1000 * d["fs"])
        t = {"cls": s["cls"], "on": on, "role": i.get("role"), "block": i["block"], "warm": bool(i.get("warm")), "rt": float(r["rt_ms"]) if r else None, "resp": r["resp"] if r else None, "ans": i["ans"], "win": i["win"],
             "ok": tasks.expected(i["ans"], r["resp"] if r else None), "stop": on + int(p["ssd_ms"] / 1000 * d["fs"]) if "ssd_ms" in p else None, "ssd": p.get("ssd_ms"), "early": bool(r and r["rt_ms"] < q["rt_min_ms"])}
        lost = t["role"] == "out" and prev is not None and prev["role"] == "pick" and prev["resp"] is None  # выбор не сделан: результат ни к чему не относится
        prev = t
        if i.get("practice") or lost:
            continue
        n_ack += bool(est)
        late.append(p.get("late_ms"))
        out.append(t)
    if not out:
        raise _error("в записи нет ни одного испытания основной части")
    return out, {"acked": n_ack, "total": len(out)}


def _error(text: str) -> Exception:
    from . import analysis as A
    return A.AnalysisError(text)


def sync_report(d: dict, seen: dict) -> list[dict]:
    """Сверка времени показа по данным браузера. Задержки экрана и звуковой карты сюда не входят: их программно не измерить."""
    x = [e["payload"] for e in d.get("task_events") or [] if e["kind"] == "display_timing"]
    rows = [{"label": "Показы, привязанные к сигналу по часам браузера", "value": 100 * seen["acked"] / seen["total"], "unit": "%"}]
    if x:
        z = x[-1]
        rows += [{"label": t, "value": z[k], "unit": u} for k, t, u in (("frame_ms", "Интервал между кадрами, обычный", "мс"), ("p95_ms", "Интервал между кадрами, 95 % не дольше", "мс"), ("max_ms", "Самый долгий интервал", "мс"),
                                                                        ("late_frames", "Опоздавших кадров", ""), ("late_stimuli", "Стимулов с опозданием больше кадра", ""), ("hidden", "Вкладка была скрыта, раз", ""),
                                                                        ("audio_base_ms", "Буфер звука по данным браузера", "мс"), ("audio_out_ms", "Задержка вывода звука по данным браузера", "мс")) if k in z]
    from . import analysis as A
    return [{**r, "value": A._r(r["value"])} for r in rows]


# ---------------------------------------------------------------- расчёт
def _pick(q: dict, c: dict, tr: list[dict], classes: list, right: bool | None) -> list[dict]:
    only = c.get("only", "ok")
    return [t for t in tr if t["cls"] in classes and t["role"] in (("set",) if c.get("role") == "set" else (None, "probe", "cmp", "out")) and not t["warm"] and not t["early"]
            and (right is None and (only == "any" or t["ok"]) or right is not None and t["ok"] == right and (t["rt"] is not None or c.get("lock") == "stop"))]


def _groups(q: dict, c: dict, tr: list[dict]) -> tuple[list[dict], list[dict]]:
    if c.get("split") == "error":  # ошибка против верного ответа внутри одних и тех же условий
        a, b = _pick(q, c, tr, c["a"], False), _pick(q, c, tr, c["a"], True)
        return (b, a) if c.get("swap") else (a, b)
    return _pick(q, c, tr, c["a"], None), _pick(q, c, tr, c["b"], None)


class _Cutter:
    """Эпохи вокруг стимула, ответа или стоп-сигнала с общими правилами отбраковки (analysis._epochs). Каждая тройка (привязка, начало, конец) считается один раз."""

    def __init__(self, d: dict, q: dict, tr: list[dict]):
        from . import analysis as A
        self.A, self.d, self.q, self.tr, self.fs = A, d, q, tr, d["fs"]
        self.y = A._filt(d["x"], d["fs"], *q["band_hz"], d["breaks"], order=q["order"])
        self.done: dict = {}

    def at(self, t: dict, lock: str) -> int | None:
        return t["on"] if lock == "stim" else t["stop"] if lock == "stop" else None if t["rt"] is None else t["on"] + int(t["rt"] / 1000 * self.fs)

    def why(self, lock: str, win: tuple, role: str | None) -> dict[int, str | None]:
        key = (lock, *win, role)
        if key not in self.done:
            w, segs, ids = int((win[1] - win[0]) * self.fs), [], []
            for t in self.tr:
                o = self.at(t, lock)
                if o is None or (t["role"] == "set") != (role == "set") or t["role"] in ("pick", "ref"):
                    continue
                a = o + int(win[0] * self.fs)
                if a >= 0 and a + w <= len(self.d["x"]):
                    segs.append({"a": a, "b": a + w, "cls": f"{t['cls']} {t['ok']}" if lock == "resp" else t["cls"]})
                    ids.append(id(t))
            ep, _ = self.A._epochs({**self.d, "x": self.d["x"]}, segs, 0, (win[1] - win[0]), self.q["mad_k"], True) if segs else ([], {})
            self.done[key] = ({ids[e["seg"]]: e["why"] for e in ep}, ep)
        return self.done[key][0]

    def clean(self, ts: list[dict], lock: str, win: tuple, role: str | None) -> list[dict]:
        why = self.why(lock, win, role)
        return [t for t in ts if why.get(id(t), "нет окна") is None]

    def waves(self, ts: list[dict], lock: str, win: tuple, base: tuple) -> np.ndarray:
        """(испытания, время, каналы), базовый уровень вычтен."""
        a, w = int(win[0] * self.fs), int((win[1] - win[0]) * self.fs)
        o = np.array([self.at(t, lock) for t in ts])
        x = self.y[(o + a)[:, None] + np.arange(w)[None, :]]
        i, j = (int((b - win[0]) * self.fs) for b in base)
        return x - x[:, i:j].mean(axis=1, keepdims=True)

    def power(self, ts: list[dict], win: tuple, hz: list, ch: int) -> np.ndarray:
        a, w = int(win[0] * self.fs), int((win[1] - win[0]) * self.fs)
        f = np.fft.rfftfreq(w, 1 / self.fs)
        return np.array([10 * np.log10(self.A._band(self.A._psd(self.d["x"][t["on"] + a:t["on"] + a + w, [ch]], self.fs), f, *hz, True) + 1e-12) for t in ts])


def _area_latency(w: np.ndarray, times: np.ndarray, sign: float, win: list) -> float | None:
    """Время, к которому набрана половина площади разности в окне; знак площади ожидаемый."""
    m = (times >= win[0] - 0.05) & (times <= win[1] + 0.05)
    v = np.cumsum(np.clip(sign * w[m], 0, None))
    return float(times[m][np.searchsorted(v, v[-1] / 2)]) if len(v) and v[-1] > 0 else None


def _half_r(w: np.ndarray, rng: np.random.Generator) -> float | None:
    """Совпадение средних волн двух случайных половин испытаний, медиана 100 разбиений."""
    if len(w) < 8:
        return None
    r = []
    for _ in range(100):
        k = rng.permutation(len(w))
        a, b = w[k[::2]].mean(axis=0), w[k[1::2]].mean(axis=0)
        r.append(np.corrcoef(a, b)[0, 1])
    return float(np.median(r))


def _band_ci(w: np.ndarray, rng: np.random.Generator, B: int = 500) -> tuple[np.ndarray, np.ndarray]:
    k = rng.multinomial(len(w), np.full(len(w), 1 / len(w)), B) / len(w)
    return tuple(np.percentile(k @ w, [2.5, 97.5], axis=0))


def _measure(c: dict, q: dict, cut: _Cutter, labels: dict, rng) -> dict:
    """Одно сравнение: {ok, reason | diff, ci, p, g, n, ...} и рисунок."""
    A, names, role = cut.A, cut.d["names"], c.get("role")
    a, b = _groups(q, c, cut.tr)
    out = {"id": c["id"], "label": c["label"], "sign": c["sign"], "kind": c["kind"]}
    by_block = lambda x, y: (np.array([t["block"] for t in x]), np.array([t["block"] for t in y])) if c.get("unit") == "block" else None
    if c["kind"] in ("rt", "acc"):
        if c["kind"] == "rt":
            u, v = (np.array([t["rt"] for t in x if t["rt"] is not None]) for x in (a, b))
            a, b = ([t for t in x if t["rt"] is not None] for x in (a, b))
        else:
            a, b = _pick(q, {**c, "only": "any"}, cut.tr, c["a"], None), _pick(q, {**c, "only": "any"}, cut.tr, c["b"], None)
            u, v = (np.array([100.0 * t["ok"] for t in x]) for x in (a, b))
        if min(len(u), len(v)) < c["min_trials"]:
            return {**out, "reason": f"верных ответов {min(len(u), len(v))}, нужно не меньше {c['min_trials']}"}
        return {**out, **contrast(u, v, q, rng, np.median if c["kind"] == "rt" else np.mean, by_block(a, b)), "unit": "мс" if c["kind"] == "rt" else "п. п."}
    site = next((s for s in c["sites"] if s in names), None)
    if site is None:
        return {**out, "reason": "нет подходящего электрода: " + ", ".join(c["sites"])}
    ch, lock = names.index(site), c.get("lock", "stim")
    if c["kind"] == "band":
        win = tuple(c["win_s"])
    else:
        win = tuple(q["resp_epoch_s"] if lock == "resp" else q["epoch_s"])
    a, b = cut.clean(a, lock, win, role), cut.clean(b, lock, win, role)
    out["site"] = site
    if min(len(a), len(b)) < c["min_trials"]:
        return {**out, "reason": f"пригодных испытаний {len(a)} и {len(b)}, нужно не меньше {c['min_trials']} в каждом условии"}
    if c.get("unit") == "block" and min(len({t["block"] for t in x}) for x in (a, b)) < 3:
        return {**out, "reason": "мало блоков: нужно не меньше трёх каждого вида"}
    if c["kind"] == "band":
        return {**out, **contrast(cut.power(a, win, c["hz"], ch), cut.power(b, win, c["hz"], ch), q, rng, blocks=by_block(a, b)), "unit": "дБ"}
    base = tuple(q["resp_base_s"] if lock == "resp" else q["base_s"])
    wa, wb = cut.waves(a, lock, win, base), cut.waves(b, lock, win, base)
    times = win[0] + np.arange(wa.shape[1]) / cut.fs
    m = (times >= c["win_s"][0]) & (times < c["win_s"][1])
    u, v = wa[:, m, ch].mean(axis=1), wb[:, m, ch].mean(axis=1)
    r = {**out, **contrast(u, v, q, rng, blocks=by_block(a, b)), "unit": A.unit_text({"unit": A.unit_name(cut.d["meta"])}, "АЦП"), "sme": [float(x.std(ddof=1) / np.sqrt(len(x))) for x in (u, v)], "half_r": _half_r(wa[:, :, ch], rng)}
    dif = wa.mean(axis=0) - wb.mean(axis=0)
    if r["p"] < q["alpha"] and (not c["sign"] or np.sign(r["diff"]) == c["sign"]):
        r["latency"] = _area_latency(dif[:, ch], times, np.sign(r["diff"]), c["win_s"])
    step = max(1, int(cut.fs // 125))
    if c.get("split") == "error":
        n1, n2 = ("Ошибка", "Верный ответ") if not c.get("swap") else ("Удачная остановка", "Неудачная остановка")
    else:
        n1, n2 = c["label"].split(": ", 1)[1].split(" минус ") if " минус " in c["label"] else (labels.get(c["a"][0], ""), "")
        n1, n2 = n1[:1].upper() + n1[1:], n2[:1].upper() + n2[1:]
    ser = []
    for name, w in ((n1, wa), (n2, wb)):
        lo, hi = _band_ci(w[:, ::step, ch], rng)
        ser.append({"label": name, "y": [A._r(x) for x in w[:, ::step, ch].mean(axis=0)], "lo": [A._r(x) for x in lo], "hi": [A._r(x) for x in hi], "condition": name, "channel": site})
    r["figure"] = {"kind": "line", "title": f"{c['label'].split(':')[0]}, электрод {site}", "x": [round(1000 * t) for t in times[::step]], "series": ser, "xlabel": {"stim": "Время от стимула по программным меткам, мс", "resp": "Время от нажатия по программным меткам, мс", "stop": "Время от стоп-сигнала по программным меткам, мс"}[lock], "ylabel": f"Амплитуда, {r['unit']}",
                   "marks": [{"x": 0, "label": {"stim": "стимул", "resp": "нажатие", "stop": "стоп-сигнал"}[lock]}, {"x0": round(1000 * c["win_s"][0]), "x1": round(1000 * c["win_s"][1]), "label": "окно измерения"}]}
    if len(names) >= 3:
        r["topo"] = {"kind": "topo", "title": f"{c['label'].split(':')[0]}: разность в окне измерения", "values": {n: A._r(x) for n, x in zip(names, dif[m].mean(axis=0))}}
    return r


def _behaviour(d: dict, q: dict, tr: list[dict], m: dict, notes: list[str], rng) -> None:
    A = __import__("eeg_studio.analysis", fromlist=["x"])
    act = [t for t in tr if t["role"] not in ("set", "ref", "out")]
    want = [t for t in act if t["ans"] is not None]  # где ответ нужен
    hold = [t for t in act if t["ans"] is None]
    if not want or not d["exp"]["task"]["keys"]:
        return
    rt = np.array([t["rt"] for t in want if t["rt"] is not None and t["ok"] and not t["early"]])
    m["cg_miss"] = 100 * float(np.mean([t["rt"] is None for t in want]))
    if len(rt) >= q["min_rt_trials"]:
        m["cg_rt"], m["cg_rt_cv"] = float(np.median(rt)), 100 * float(rt.std(ddof=1) / rt.mean())
    if any(t["ans"] != "any" for t in want):
        m["cg_acc"] = 100 * float(np.mean([t["ok"] for t in want]))
    stop = [t for t in hold if t["ssd"] is not None]
    if hold and not stop:
        m["cg_fa"] = 100 * float(np.mean([t["rt"] is not None for t in hold]))
    if (e := sum(t["early"] for t in act)):
        notes.append(f"Нажатий раньше {q['rt_min_ms']} мс после стимула: {e}. Это угадывание момента, такие испытания исключены.")
    pes = post_error(act)
    if len(pes) >= 8:
        m["cg_pes"] = float(pes.mean())
    if q.get("pre_error"):
        k, z = q["pre_error"], []
        for i, t in enumerate(act):
            w = [x["rt"] for x in act[max(0, i - k):i] if x["rt"] is not None and x["ans"] is not None]
            if t["ans"] is None and t["rt"] is not None and len(w) == k:
                z.append(np.mean(w))
        if len(z) >= 5:
            m["cg_pre_error"] = float(np.median(rt) - np.mean(z))
    for hit, fa, key in q.get("dprime", []):
        a, b = ([t for t in act if t["cls"] == c and not t["warm"]] for c in (hit, fa))
        if a and b:
            yes = lambda x: sum(t["resp"] in ("yes", "go") for t in x)
            m[key] = dprime(yes(a), len(a), yes(b), len(b))
    if q.get("signal"):
        a, b = ([t for t in act if (t["ans"] == q["signal"]) == s and t["resp"]] for s in (True, False))
        m["cg_d"] = dprime(sum(t["resp"] == q["signal"] for t in a), len(a), sum(t["resp"] == q["signal"] for t in b), len(b))
    if q.get("slope"):
        x = np.array([(q["slope"][t["cls"]], t["rt"]) for t in act if t["ok"] and t["rt"] and not t["early"]])
        if len(x) >= 30:
            m["cg_slope"] = float(np.polyfit(x[:, 0], x[:, 1], 1)[0])
    if stop:
        go = [t for t in want if t["rt"] is not None]
        fail = [t["rt"] for t in stop if t["rt"] is not None]
        pr = len(fail) / len(stop)
        m["cg_stop_rate"] = 100 * (1 - pr)
        good = q["stop_rate"][0] <= pr <= q["stop_rate"][1] and len(go) >= 40 and len(stop) >= 25 and fail and np.mean(fail) < np.mean([t["rt"] for t in go])
        if good:
            m["cg_ssrt"] = ssrt(np.array([t["rt"] for t in go]), len(want), 1000 * want[0]["win"], pr, float(np.mean([t["ssd"] for t in stop])))
        else:
            notes.append("SSRT не рассчитан: не выполнены условия руководства. Удачных остановок должно быть от 25 до 75 %, а нажатия вопреки сигналу быстрее обычных.")
    cls = [c for c in dict.fromkeys(t["cls"] for t in want) if sum(t["cls"] == c and t["ok"] and t["rt"] is not None for t in want) >= 5]
    if cls and len(cls) <= 6:
        y, lo, hi = [], [], []
        for c in cls:
            v = np.array([t["rt"] for t in want if t["cls"] == c and t["ok"] and t["rt"] is not None and not t["early"]])
            b = np.median(v[rng.integers(0, len(v), (q["bootstrap"], len(v)))], axis=1)
            y.append(A._r(np.median(v))); lo.append(A._r(np.percentile(b, 2.5))); hi.append(A._r(np.percentile(b, 97.5)))
        d["_rt_figure"] = {"kind": "bars", "title": "Обычное время верного ответа", "x": [d["labels"].get(c, c) for c in cls], "series": [{"label": "Медиана и 95 % интервал", "y": y, "lo": lo, "hi": hi}], "xlabel": "", "ylabel": "мс", "marks": []}


def _trend(d: dict, q: dict, cut: _Cutter, m: dict) -> tuple[list, list, tuple]:
    """Время на задаче: показатели по минутам и наклон Тейла — Сена. p не считается: соседние минуты связаны между собой."""
    from scipy.stats import theilslopes
    A, z, tr = cut.A, q["trend"], cut.tr
    t0, win = tr[0]["on"], tuple(z["win_s"])
    ok = {id(t) for t in cut.clean(tr, "stim", win, None)}
    n = int((tr[-1]["on"] - t0) / cut.fs // z["bin_s"]) + 1
    bins = [[t for t in tr if int((t["on"] - t0) / cut.fs // z["bin_s"]) == i] for i in range(n)]
    med = lambda v: float(np.median(v)) if len(v) >= z["min_per_bin"] else None
    rows = {"cg_rt_slope": ("Время ответа", "мс", [med([t["rt"] for t in b if t["ok"] and t["rt"] and not t["early"]]) for b in bins])}
    for key, label, hz, sites in (("cg_theta_slope", "Тета-ритм", z["theta_hz"], ["Fz", "FCz"]), ("cg_alpha_slope", "Альфа-ритм", z["alpha_hz"], ["Pz", "Oz"])):
        s = next((s for s in sites if s in d["names"]), None)
        if s:
            rows[key] = (f"{label}, {s}", "дБ", [med(cut.power([t for t in b if id(t) in ok], win, hz, d["names"].index(s))) if any(id(t) in ok for t in b) else None for b in bins])
    stats, figs, text = [], [], []
    for key, (label, unit, y) in rows.items():
        x = [i for i, v in enumerate(y) if v is not None]
        if len(x) < z["min_bins"]:
            continue
        s, _, lo, hi = theilslopes([y[i] for i in x], x)
        m[key] = float(s)
        stats.append({"id": key, "label": f"{label}: изменение за минуту", "value": A._r(s), "unit": f"{unit} в минуту", "ci": [A._r(lo), A._r(hi)], "effect": None, "p": None, "n": len(x), "test": "наклон Тейла — Сена"})
        text.append(f"{label}: {A.ru(s, 2)} {unit} в минуту, интервал от {A.ru(lo, 2)} до {A.ru(hi, 2)}.")
        figs.append({"kind": "line", "title": f"{label} по минутам", "x": [i + 1 for i in x], "series": [{"label": label, "y": [A._r(y[i]) for i in x]}], "xlabel": "Минута", "ylabel": unit, "marks": []})
    v = ("described", "Изменения во времени описаны", " ".join(text)) if "cg_rt_slope" in m else ("insufficient", "Данных недостаточно", f"Нужно не меньше {z['min_bins']} минут с ответами.")
    return stats, figs, v


def _first(q: dict, res: dict) -> dict | None:
    """Главное сравнение: первое по порядку из PARAMS, для которого хватило данных."""
    return next((res[k] for k in q["primary"] if k in res and "p" in res[k]), None)


def _verdict(q: dict, res: dict, m: dict, A) -> tuple[str, str, str]:
    r = _first(q, res) or next((res[k] for k in q["primary"] if k in res), None)
    if r is None or "p" not in r:
        return "insufficient", "Данных недостаточно", f"{r['label']}: {r['reason']}." if r else "Главное сравнение рассчитать не удалось."
    num = f"{r['label']}: {A.ru(r['diff'], 1)} {r['unit']}, интервал от {A.ru(r['ci'][0], 1)} до {A.ru(r['ci'][1], 1)}, p {A.pv(r['p'])}."
    if r["p"] >= q["alpha"]:
        return "absent", "Разница не найдена", num + " Это не значит, что её нет: в одной записи небольшая разница может не проявиться."
    if r["sign"] and np.sign(r["diff"]) != r["sign"]:
        return "weak", "Разница обратная ожидаемой", num + " Проверьте контакт и повторите запись."
    return "clear", "Разница найдена", num


def run(d: dict, method: str) -> dict:
    from . import analysis as A
    q = A.params_of(method, d.get("version"))
    rng, notes, m = np.random.default_rng(q["seed"]), [], {}
    tr, seen = trials(d, q)
    out: dict = {"sync": sync_report(d, seen), "stats": [], "figures": []}
    if d["exp"]["task"]["keys"]:
        out["answers"] = [[i + 1, t["block"], d["labels"].get(t["cls"], t["cls"]), t["resp"], A._r(t["rt"]), bool(t["ok"])] for i, t in enumerate(t for t in tr if t["role"] not in ("set", "ref", "out"))]
    if seen["acked"] < seen["total"]:
        notes.append(f"Момент показа привязан к сигналу по часам браузера в {seen['acked']} из {seen['total']} испытаний. В остальных взято начало этапа и задержка показа: волны могут быть смазаны.")
    _behaviour(d, q, tr, m, notes, rng)
    cut = _Cutter(d, q, tr)
    res = {c["id"]: _measure(c, q, cut, d["labels"], rng) for c in q["tests"]}
    lead = _first(q, res)
    side = [r for r in res.values() if "p" in r and r is not lead]
    for r, p in zip(side, A.holm([r["p"] for r in side])):
        r["p_holm"] = p
    for r in res.values():
        if "p" not in r:
            notes.append(f"{r['label']}: вывода нет, {r['reason']}.")
            continue
        m[f"cg_{r['id']}"] = r["diff"]
        out["stats"].append({"id": r["id"], "label": r["label"] + (f", {r['site']}" if "site" in r else ""), "value": A._r(r["diff"]), "unit": r["unit"], "ci": [A._r(v) for v in r["ci"]], "effect": {"name": "g Хеджеса", "value": A._r(r["g"])},
                             "p": A._r(r.get("p_holm", r["p"])), "n": r["n"], "test": r["test"] + (", поправка Холма" if "p_holm" in r else ""),
                             **({"sme": [A._r(v) for v in r["sme"]], "half_r": A._r(r["half_r"])} if "sme" in r else {}), **({"latency_ms": A._r(1000 * r["latency"])} if r.get("latency") else {})})
        out["figures"] += [r[k] for k in ("figure", "topo") if k in r]
    if d.get("_rt_figure"):
        out["figures"].append(d.pop("_rt_figure"))
    if q["primary"] == ["trend"]:
        st, fg, v = _trend(d, q, cut, m)
        out["stats"] += st
        out["figures"] = fg + out["figures"]
    elif q["primary"] == ["ssrt"]:
        v = (("described", "Время остановки рассчитано", f"SSRT {A.ru(m['cg_ssrt'], 0)} мс. Удачных остановок {A.ru(m['cg_stop_rate'], 0)} %, обычное время ответа {A.ru(m['cg_rt'], 0)} мс.") if m.get("cg_ssrt") and m.get("cg_rt")
             else ("insufficient", "Данных недостаточно", "Время остановки рассчитать нельзя: условия руководства не выполнены."))
    else:
        v = _verdict(q, res, m, A)
        if (lead or {}).get("latency"):
            m["cg_latency"] = 1000 * lead["latency"]
    if m.get("cg_miss", 0) > 100 * (1 - q["min_answered"]):
        v = ("insufficient", "Ответов слишком мало", f"Пропущено {A.ru(m['cg_miss'], 0)} % ответов: непонятно, выполнялось ли задание.")
    elif "cg_acc" in m and m["cg_acc"] < 100 * q["min_accuracy"]:
        v = ("insufficient", "Слишком много ошибок", f"Верных ответов {A.ru(m['cg_acc'], 0)} %: похоже, правило было непонятно. Повторите запись после тренировки.")
    main = next((e for (lock, *_, role), (_, e) in cut.done.items() if lock == "stim"), None) or next((e for _, e in cut.done.values()), [])
    epochs = A._reject_summary(main)
    if main:
        m["clean_share"] = 100 * epochs["clean"] / max(1, epochs["total"])
    if any(c.get("unit") == "block" for c in q["tests"]):
        notes.append("Условия шли блоками, поэтому сравниваются средние по блокам, а не отдельные испытания.")
    return {**out, "metrics": m, "notes": notes, "epochs": epochs, "verdict": v}
