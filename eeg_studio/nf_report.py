"""Отчёты нейрофидбэка: подбор ритма и независимая проверка. Правила — в neurofeedback.py, здесь только запись -> числа и слова."""
from __future__ import annotations

import numpy as np

from . import neurofeedback as N
from . import voice

PARAMS = {
    "nf_calib": {"win_s": N.WIN_S, "step_s": N.STEP_S, "react_s": N.REACT_S, "bands_hz": {k: list(v) for k, v in N.BANDS.items()}, "ratios": {k: list(v) for k, v in N.RATIOS.items()}, "pairs": [list(p) for p in N.PAIRS],
                 "guard_mad": N.GUARD, "permutations": N.PERM, "correction": "max-|t| over pair x channel x feature", "folds": N.FOLDS, "min_blocks": N.MIN_BLOCKS, "min_acc": N.MIN_ACC, "alpha": N.ALPHA},
    "nf_check": {"win_s": N.WIN_S, "step_s": N.STEP_S, "react_s": N.REACT_S, "min_trials": N.MIN_TRIALS, "min_hidden": N.MIN_HIDDEN, "used_after": N.USED_AFTER, "alpha": N.ALPHA, "attempts": "alpha/(k(k+1))",
                 "decision": "mean clean z > frozen cut", "test": "Fisher one-sided", "controls": "artifact max-stat permutation; forehead alpha permutation; blinks; rhythm shift per trial; covariate adjusted",
                 "guard": {"p": N.GUARD_P, "blink_p": N.BLINK_P, "min_blinks": N.MIN_BLINKS}},
}
METRICS = {
    "nf_acc": ("Различимость двух состояний на отложенных блоках", "%", True), "nf_gap": ("Размах управления", "личных разбросов", True),
    "nf_correct": ("Верных решений", "%", True), "nf_hit": ("Зажжено по заданию", "%", True), "nf_false": ("Горело в задании «погасить»", "%", True),
    "nf_hidden": ("Верных решений без лампы", "%", True), "nf_clean": ("Чистых окон в заданиях", "%", True),
}
TITLES = {c: t for c, t in N.TASKS.items()}
CALM_ONLY = "«Подтверждено» значит только одно: ритм менялся по заданию, а глаза и измеренные помехи этого не объясняют. Мышцы рук и ног не измерялись: напрягались ли они, запись не знает."
NOT_MIND = "Это управление мощностью ритма, а не чтение мыслей. Источник «Воображение» полигона и действия Windows отсюда не открываются."


def _pct(k: int, n: int) -> float | None:
    return 100 * k / n if n else None


def _clean(ts: list[dict]) -> float | None:
    return _pct(sum(t["clean"] for t in ts), sum(t["total"] for t in ts))


def _epochs(ts: list[dict]) -> dict:
    n: dict[str, int] = {}
    for t in ts:
        for k, v in t["why"].items():
            n[N.WHY[k]] = n.get(N.WHY[k], 0) + v
    total, clean = sum(t["total"] for t in ts), sum(t["clean"] for t in ts)
    return {"total": total, "clean": clean, "rejected": total - clean, "reasons": dict(sorted(n.items(), key=lambda q: -q[1]))}


def calib(d: dict) -> dict:
    from .analysis import AnalysisError, _r, pv, ru
    d["skip_s"] = voice.skip_s(d["exp"], 0.0)
    try:
        c = N.calibrate(d)
    except ValueError as e:
        raise AnalysisError(str(e)) from e
    m, V, b = c["model"], c["V"], c["best"]
    m = {k: v for k, v in m.items()}
    name, i = N.NAMES[m["feat"]], list(N.TASKS)
    z = lambda cls: N.score({**m, "sign": 1.0}, V[:, i.index(cls)])
    metrics = {"nf_acc": 100 * m["acc"], "nf_gap": m["gap"], "nf_clean": _clean(c["trials"])}
    notes = [f"Сравнено вариантов: {int(sum(1 for _ in N.PAIRS) * len(N.controlled(m['names'])) * len(N.FEATS))}. Вероятность случайного результата посчитана с учётом перебора.",
             "Точность получена на отложенных блоках, но всё же на этой же записи. Настоящий ответ даёт только проверка.", NOT_MIND]
    if m["muscle"]:
        notes.append("Вместе с состоянием менялся уровень мышц. Полосы, куда они попадают, из выбора убраны, но следите за лицом и челюстью.")
    if m["eyes"]:
        notes.append("Вместе с состоянием менялась альфа на лбу: возможно, прикрывались веки. С таким рисунком проверка, скорее всего, не засчитается.")
    if not m["forehead"]:
        notes.append("Отдельного электрода на лбу не было: глаза проверить нечем, поэтому возможна только демонстрация.")
    way = f"{name} над {m['channel']} {'растёт' if m['sign'] > 0 else 'падает'}, когда вы стараетесь {N.TASKS[m['on']]}, по сравнению с «{N.TASKS[m['off']]}»"
    if m["controllable"]:
        v = ("clear", "Управляемый ритм найден", f"{way}. Верно {ru(100 * m['acc'], 0)} % на отложенных блоках при угадывании 50 %, p {pv(m['p'])} с поправкой на перебор.")
    else:
        v = ("absent", "Управляемый ритм не найден", f"Ни один ритм не отличал состояния надёжно. Ближе всех: {way}, {ru(100 * m['acc'], 0)} % на отложенных блоках при угадывании 50 %, p {pv(m['p'])}. "
             "За одно занятие так бывает у многих людей.")
    return {"metrics": metrics, "verdict": v, "notes": notes, "model": m, "epochs": _epochs(c["trials"]),
            "nf": {"stage": "calib", "controllable": m["controllable"], "name": name, "channel": m["channel"], "blocks": c["blocks"], "p": _r(m["p"]), "cut": _r(m["cut"] * m["sign"]),
                   "on": m["on"], "off": m["off"], "ranking": [{**q, "name": N.NAMES[q["feat"]], "t": _r(q["t"]), "p": _r(q["p"])} for q in c["ranking"]]},
            "nf_levels": [{"cls": k, "label": TITLES[k], "z": [_r(float(v)) for v in z(k)]} for k in N.TASKS]}


def check(d: dict) -> dict:
    from .analysis import AnalysisError, _r, pv, ru
    d["skip_s"] = voice.skip_s(d["exp"], 0.0)
    e = d["exp"].get("nf") or {}
    m = e.get("model")
    if not m:
        raise AnalysisError("в паспорте записи нет модели: это не проверка")
    cues = [s for s in d["segs"] if s["phase"] == "cue"]
    if not cues:
        raise AnalysisError("запись остановлена до первого задания")
    try:
        starts, w = N.grid(d)
    except ValueError as x:
        raise AnalysisError(str(x)) from x
    ts = {t["trial"]: t for t in N.trials(d, starts, w, m["limits"])}
    live = {q["trial"]: q for q in d["nf"] if q["phase"] == "decision"}
    again = N.replay(d, m, d["nf"])
    lead = next((q for q in d["nf"] if q["phase"] == "level"), None)
    rows, diff = [], int(bool(lead and "level" in again and abs(again["level"] - lead["level"]) > 0.02))
    for s in cues:
        q, t = live.get(s["trial"]), ts[s["trial"]]
        out = None if q is None or q["broken"] else q["out"]
        if out and (again.get(s["trial"]) is None or again[s["trial"]]["on"] != out["on"] or abs(again[s["trial"]]["score"] - out["score"]) > 0.02):
            diff += 1
        rows.append({"trial": s["trial"], "cls": s["cls"], "hidden": s["trial"] >= e["feedback"], "on": out and out["on"], "score": out and out["score"], "clean": t["clean"], "total": t["total"], "art": t.get("art"), "fa": t.get("fa")})
    n_all = 2 * (d["exp"].get("overrides") or {}).get("trials_per_class", 0) or len(cues)
    full = len(cues) >= n_all and not any(s.get("cut") for s in cues[-1:]) and d["meta"].get("status") in ("done", "closed")
    good = [r for r in rows if r["score"] is not None and r["art"] is not None]
    fb, hid = [r for r in good if not r["hidden"]], [r for r in good if r["hidden"]]
    y = lambda q: np.array([r["cls"] == N.UP for r in q], bool)
    on = lambda q: np.array([r["on"] for r in q], bool)
    fp = N.forehead(m["names"])
    nf = {"stage": "check", "complete": full, "passed": False, "reason": None, "attempt": e["attempt"], "alpha": _r(e["alpha"]), "name": N.NAMES[m["feat"]], "channel": m["channel"], "on": m["on"], "off": m["off"],
          "cut": _r(m["cut"]), "model": m["digest"], "calib": m["session"], "n": {"up": int(y(fb).sum()), "down": int((~y(fb)).sum()), "hidden": len(hid)}, "replay_diff": diff}
    metrics = {"nf_clean": _clean(list(ts.values()))}
    see, fa = N.eyes(d) if m["forehead"] else None, lambda q: np.array([r["fa"][fp].mean() for r in q]) if m["forehead"] else None
    art = lambda q: np.array([r["art"] for r in q])
    j = N.judge(on(fb), y(fb), np.array([r["score"] for r in fb]), art(fb), fa(fb), m["ch"], e["alpha"], blink=see) if fb else {"passed": False, "reason": "few"}
    if see:
        nf["blinks"] = see["n"]
    if not full or j["reason"] in ("few", "blind"):  # точность неполной или недействительной проверки не показывается
        for r in rows:
            r.update(on=None, score=None)
        fb = hid = []
    if fb:
        f = N.fisher(on(fb), y(fb))
        metrics.update(nf_correct=_pct(f["correct"], len(fb)), nf_hit=_pct(f["hit"], f["n"][0]), nf_false=_pct(f["false"], f["n"][1]))
    if hid:
        h = N.fisher(on(hid), y(hid))
        metrics["nf_hidden"] = _pct(h["correct"], len(hid))
        nf["transfer"] = {"p": _r(h["p"]), "n": h["n"], "passed": False}
        if min(h["n"]) >= N.MIN_HIDDEN and m["forehead"]:  # те же сторожа и без лампы
            rng = np.random.default_rng(1)
            nf["transfer"]["guard_p"] = _r(min(N.differ(art(hid), y(hid), rng), N.differ(fa(hid)[:, None], y(hid), rng)))
    if fb:
        nf.update({k: _r(j[k]) for k in ("p", "artifact_p", "eyes_p", "shift_p", "adjusted_p") if j.get(k) is not None})
        if see:
            nf["blink_p"] = _r(see["p"])
    nf.update(passed=j["passed"], reason=j["reason"])
    if not full:
        nf.update(passed=False, reason="stopped", used=len(cues) >= e["rule"]["used_after"])
    elif diff:
        nf.update(passed=False, reason="replay")
    if nf["passed"] and hid and min(h["n"]) >= N.MIN_HIDDEN:
        nf["transfer"]["passed"] = h["p"] <= N.ALPHA and nf["transfer"].get("guard_p", 0) > N.GUARD_P
    what, r = f"{nf['name']} над {nf['channel']}", nf["reason"]
    score = "" if not fb else f"Верно {f['correct']} из {len(fb)}, p {pv(f['p'])} при пороге {ru(e['alpha'], 4)}."
    if nf["passed"]:
        v = ("clear", "Управление ритмом подтверждено", f"Показатель «{what}» менялся по заданию. Явных признаков, что это сделали глаза или помехи, не найдено. {score} " + ("Без лампы перед глазами управление тоже сохранилось." if nf["transfer"]["passed"] else "Без лампы управление не подтвердилось."
             if nf.get("transfer") else ""))
    elif r == "stopped":
        v = ("insufficient", "Проверка не закончена", "Показано достаточно заданий, поэтому попытка засчитана." if nf["used"] else "Заданий показано мало, попытка не потрачена.")
    elif r == "few":
        v = ("insufficient", "Данных недостаточно", f"Чистых заданий с лампой: «зажечь» {nf['n']['up']}, «погасить» {nf['n']['down']}. Нужно не меньше {N.MIN_TRIALS} каждого. Попытка засчитана: лампа уже была видна.")
    elif r == "blind":
        v = ("insufficient", "Глаза не проверены", f"{N.sight_text(see)} Закрытых глаз он бы не показал, поэтому точность не считалась. Попытка засчитана: лампа уже была видна.")
    elif r == "forehead":
        v = ("weak", "Только демонстрация", f"{score} Лампа следовала заданию, но без электрода на лбу нельзя исключить глаза. Для подтверждения нужна схема с лобным электродом.")
    elif r == "replay":
        v = ("insufficient", "Проверка недействительна", "Пересчёт по записи не совпал с живыми решениями. Такой результат не засчитывается.")
    else:
        tail = {"chance": f"{score} Это не лучше угадывания.", "artifact": f"{score} Но задания различались и по одним помехам: мышцам, медленным волнам или числу чистых окон (p {pv(nf.get('artifact_p', 1))}).",
                "eyes": f"{score} Но задания различались и по электроду на лбу: альфа p {pv(nf.get('eyes_p', 1))}, моргания p {pv(nf.get('blink_p', 1))}. Так бывает, когда прикрываются глаза.", "pattern": f"{score} Но сам ритм по отдельным заданиям не менялся в нужную сторону.", "rest": f"{score} Когда помехи учтены, различие исчезает."}[r]
        v = ("absent", "Управление не подтверждено", tail)
    notes = [NOT_MIND, CALM_ONLY, "Ритм, пороги и правила помех выбраны до проверки и в ней не менялись. Порядок заданий случайный, назначен до начала.",
             *(["Помехи считаются сомнительными уже при p до 0,1: отсутствие явного различия ещё не доказывает, что его нет."] if fb else []),
             f"Попытка {e['attempt']}. Порог ужесточается с каждой попыткой, удаление записи её не возвращает.",
             "Все живые решения совпали с пересчётом по записи." if not diff else f"Живых решений, не совпавших с пересчётом: {diff}."]
    if fb and len(fb) < sum(not x["hidden"] for x in rows):
        notes.append(f"Заданий без решения из-за помех или обрыва: {sum(not x['hidden'] for x in rows) - len(fb)}.")
    return {"metrics": metrics, "verdict": v, "notes": notes, "epochs": _epochs(list(ts.values())), "nf": nf, "nf_trials": [{k: x[k] for k in ("trial", "cls", "hidden", "on", "score", "clean", "total")} for x in rows]}
