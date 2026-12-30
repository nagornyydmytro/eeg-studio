"""Графики нейрофидбэка для PNG и PDF. Числа только из готового отчёта."""
from __future__ import annotations

import numpy as np
from matplotlib.ticker import MaxNLocator

from . import neurofeedback as N
from .report_stats import wilson

UP_C, DOWN_C, THIRD_C, AX = "#d97706", "#8d939b", "#2563eb", "#8d939b"


def panels(r: dict) -> list[dict]:
    q, out = r["nf"], []
    if lv := r.get("nf_levels"):
        color = lambda c: UP_C if c == q["on"] else THIRD_C if c == q["off"] else DOWN_C

        def dots(ax):
            for i, x in enumerate(lv):
                ax.plot(i + 0.3 * ((np.arange(len(x["z"])) * 0.618) % 1 - 0.5), x["z"], "o", ms=7, color=color(x["cls"]), alpha=0.85)
                ax.plot([i - 0.24, i + 0.24], [np.mean(x["z"])] * 2, color=color(x["cls"]), lw=2.6)
            ax.axhline(q["cut"], color=AX, lw=1.4, ls=(0, (4, 4)))
            ax.set_xticks(range(len(lv)), [x["label"] for x in lv])
            ax.set_xlim(-0.6, len(lv) - 0.4)
        out.append({"title": f"{q['name']} над {q['channel']}", "sub": "личных разбросов от спокойного взгляда; точка — задание, пунктир — порог лампы", "draw": dots})
    if rk := q.get("ranking"):
        from .analysis import pv
        out.append({"title": "Лучшие варианты", "sub": "p с поправкой на перебор", "table": dict(head=["Ритм", "Электрод", "Состояния", "Изменение", "p"], share=[2.6, 1.1, 3.2, 1.2, 1.1],
                    rows=[[x["name"], x["ch"], f"{N.TASKS[x['on']]} / {N.TASKS[x['off']]}", "растёт" if x["up"] else "падает", pv(x["p"]).lstrip("= ")] for x in rk[:6]], dim=[i for i, x in enumerate(rk[:6]) if x["p"] > N.ALPHA])})
    if tr := r.get("nf_trials"):
        for hid, title, sub in ((False, "Задания с лампой", "вверх — выше порога; бледные — ошибки"), (True, "Задания без лампы", "более строгий признак; бледные — ошибки")):
            v = [t for t in tr if t["hidden"] == hid and t["score"] is not None]
            if v:
                def bars(ax, v=v):
                    for t in v:
                        up = t["cls"] == N.UP
                        ax.bar(t["trial"] + 1, t["score"] - q["cut"], 0.8, color=UP_C if up else DOWN_C, alpha=1 if t["on"] == up else 0.35)
                    ax.axhline(0, color=AX, lw=1)
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                out.append({"title": title, "sub": sub, "draw": bars, "legend": [(UP_C, "задание «зажечь»"), (DOWN_C, "задание «погасить»")]})
    if q["stage"] == "check" and q.get("p") is not None:
        from .analysis import pv, ru
        row = lambda t, v, need, ok: [t, "—" if v is None else pv(v).lstrip("= "), need, "не проверялось" if v is None else "да" if ok else "нет"]
        g, a = "больше " + ru(N.GUARD_P, 1), "не больше 0,05"
        rows = [row("Решения лучше угадывания", q["p"], f"не больше {ru(q['alpha'], 4)}", q["p"] <= q["alpha"]), row("Помехи в заданиях не различаются", q.get("artifact_p"), g, (q.get("artifact_p") or 0) > N.GUARD_P),
                row("Альфа на лбу не различается", q.get("eyes_p"), g, (q.get("eyes_p") or 0) > N.GUARD_P), row("Моргания в обоих заданиях", q.get("blink_p"), "больше 0,01", (q.get("blink_p") or 0) > N.BLINK_P),
                row("Ритм менялся по отдельным заданиям", q.get("shift_p"), a, (q.get("shift_p") or 0) <= N.ALPHA), row("Различие остаётся после учёта помех", q.get("adjusted_p"), a, (q.get("adjusted_p") or 0) <= N.ALPHA)]
        if tf := q.get("transfer"):
            rows.append(row("Без лампы тоже получается", tf["p"], f"{a}, без помех", tf["passed"]))
        out.append({"title": "Условия подтверждения", "sub": f"морганий на лбу: {q['blinks']}" if "blinks" in q else "", "table": dict(head=["Условие", "p", "Нужно", "Выполнено"], share=[3.6, 1.1, 1.8, 1.5], rows=rows, dim=[])})
    return out


def effect(r: dict) -> list[str]:
    from .analysis import pv, ru
    q = r["nf"]
    if q["stage"] == "calib":
        return [f"Лучший вариант: p {pv(q['p'])} с поправкой на перебор, верно {ru(r['metrics']['nf_acc'], 0)} % на отложенных блоках при угадывании 50 %."]
    return [f"Независимая проверка: p {pv(q['p'])}, порог {ru(q['alpha'], 4)}."] if q.get("p") is not None else []


def intervals(r: dict) -> dict:
    """Уилсон для долей решений."""
    out = {}
    for key, v in (("nf_correct", [t["on"] == (t["cls"] == N.UP) for t in r.get("nf_trials") or [] if not t["hidden"] and t["score"] is not None]),
                   ("nf_hidden", [t["on"] == (t["cls"] == N.UP) for t in r.get("nf_trials") or [] if t["hidden"] and t["score"] is not None])):
        if v and r["metrics"].get(key) is not None:
            lo, hi = wilson(sum(v), len(v))
            out[key] = (100 * lo, 100 * hi, f"по {len(v)} заданиям")
    return out
