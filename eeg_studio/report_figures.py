"""Поля figures и stats отчёта (docs/dev/INTERNATIONAL_CONTRACTS.md) для страницы PNG и PDF: те же рисунки, что на экране рисует web/js/viz/figure.js.

panels(r) отдаёт блоки для report_image._panels. Рисунок с ошибкой в данных страницу не ломает: вместо него остаётся строка с причиной."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, Ellipse
from scipy.stats import t as t_dist

from . import config, i18n

KINDS = ("line", "bars", "points", "heatmap", "topo", "matrix")
ORDER = (4, 1, 0, 3, 2, 5)  # порядок цветов как на экране: соседние ряды различимы и при дальтонизме
GREY = {"покой", "отдых", "база", "фон", "rest", "baseline"}


class Unfit(ValueError):
    """Рисунок показать нельзя; текст — для человека."""


def _num(a) -> np.ndarray:
    def one(v):
        try:
            return float(v) if v is not None and v != "" else np.nan
        except (TypeError, ValueError):
            return np.nan
    v = np.array([one(q) for q in a or []], float)
    v[~np.isfinite(v)] = np.nan
    return v


def _is_num(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _marks(f: dict) -> list[dict]:
    out = []
    for m in f.get("marks") or []:
        if _is_num(m):
            out.append({"x": float(m), "label": ""})
        elif isinstance(m, (list, tuple)) and m:
            out.append({"x": float(m[0]), "label": str(m[1]) if len(m) > 1 else ""})
        elif isinstance(m, dict):
            out.append({**m, "label": str(m.get("label") or "")})
    return out


def normal(f: dict) -> dict:
    """Рисунок в одном виде. Unfit — показать нечего (текст для человека)."""
    kind = f.get("kind") if isinstance(f, dict) else None
    if kind not in KINDS:
        raise Unfit("такой вид рисунка эта версия студии не показывает")
    o = {"kind": kind, "marks": _marks(f), **{k: str(f.get(k) or "") for k in ("title", "sub", "xlabel", "ylabel", "zlabel")}}
    if kind == "topo":
        o["values"] = {k: float(v) for k, v in (f.get("values") or {}).items() if _is_num(v) and np.isfinite(v) and k in config.POSITIONS_10_20}
        if not o["values"]:
            raise Unfit("нет значений по электродам")
        return o
    if kind in ("heatmap", "matrix"):
        rows = [_num(q) for q in f.get("z") or []]
        if not rows or not len(rows[0]) or len({len(q) for q in rows}) > 1 or not np.isfinite(np.concatenate(rows)).any():
            raise Unfit("таблица рисунка пуста или неровная")
        z = np.array(rows)
        ax = lambda a, n: list(a) if isinstance(a, list) and len(a) == n else list(range(1, n + 1))
        return {**o, "z": z, "x": ax(f.get("x"), z.shape[1]), "y": ax(f.get("y"), z.shape[0])}
    raw = [s for s in f.get("series") or [] if isinstance(s, dict) and s.get("y")]
    if not raw:
        raise Unfit("в рисунке нет ни одного ряда")
    gx = f.get("x") if isinstance(f.get("x"), list) else None
    cells = [isinstance(s["y"][0], (list, tuple)) for s in raw]
    o["cats"] = [str(v) for v in gx] if gx and (all(cells) or not all(_is_num(v) for v in gx)) else None
    o["series"] = []
    for i, s in enumerate(raw):
        n = len(s["y"])
        x = np.arange(n, dtype=float) if o["cats"] else _num(s["x"]) if isinstance(s.get("x"), list) and len(s["x"]) == n else _num(gx) if gx and len(gx) == n else np.arange(1.0, n + 1)
        q = {"label": str(s.get("label") or s.get("condition") or f"Ряд {i + 1}"), "channel": s.get("channel"), "condition": s.get("condition"), "x": x, "pts": None}
        nan = np.full(n, np.nan)
        if cells[i]:
            q["pts"] = [v[np.isfinite(v)] for v in map(_num, s["y"])]
            ci = [_mean(v) for v in q["pts"]]
            q["y"], q["lo"], q["hi"] = (np.array([c[k] for c in ci]) for k in range(3))
        else:
            q["y"], q["lo"], q["hi"] = _num(s["y"]), *(_num(s[k]) if isinstance(s.get(k), list) and len(s[k]) == n else nan for k in ("lo", "hi"))
        o["series"].append(q)
    o["channels"] = list(dict.fromkeys(s["channel"] for s in o["series"] if s["channel"]))
    o["conds"] = list(dict.fromkeys(name(s) for s in o["series"]))
    return o


def name(s: dict) -> str:
    return s["condition"] or s["label"]


def _mean(v: np.ndarray) -> tuple[float, float, float]:
    if not len(v):
        return np.nan, np.nan, np.nan
    if len(v) < 3:
        return float(v.mean()), np.nan, np.nan
    m, h = float(v.mean()), float(t_dist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return m, m - h, m + h


def panels(r: dict) -> list[dict]:
    from . import report_image as R
    out = []
    for f in r.get("figures") or []:
        try:
            o = normal(f)
        except (ValueError, TypeError, IndexError, KeyError, AttributeError) as e:
            out.append({"title": str((f or {}).get("title") or "Рисунок"), "sub": "Не построен: " + (str(e) if isinstance(e, Unfit) else "ошибка в данных") + ".", "draw": lambda ax: ax.set_axis_off(), "h": 20})
            continue
        if o["kind"] in ("topo", "matrix", "heatmap"):
            sub = "; ".join(i18n.tr(s) for s in (o["sub"], o["zlabel"], " и ".join(s for s in (o["xlabel"], o["ylabel"]) if s)) if s)  # перевод по частям: склеенной фразы в словаре нет
            out.append({"title": o["title"], "sub": sub, "draw": {"topo": _topo, "matrix": _matrix, "heatmap": _heat}[o["kind"]](o, R), "h": 300})
            continue
        colors = _colors(o, R)
        legend = [(colors[c], c) for c in o["conds"]] if len(o["conds"]) > 1 else []
        if any(np.isfinite(s["lo"]).any() for s in o["series"]):
            legend.append((R.S3, "полоса — 95 % интервал" if o["kind"] == "line" else "отрезок — 95 % интервал"))
        legend += [(R.S3, m["label"]) for m in o["marks"] if m.get("x0") is not None and m["label"]]
        sub = "; ".join(i18n.tr(s) for s in (o["sub"], ", ".join(i18n.tr(s) for s in (o["ylabel"], o["xlabel"]) if s)) if s)
        split = len(o["channels"]) > 1 and all(s["channel"] for s in o["series"])  # каналы — рядом в одной шкале
        rng = _range(o)
        for ch in o["channels"] if split else [None]:
            ser = [s for s in o["series"] if ch is None or s["channel"] == ch]
            out.append({"title": o["title"] + (f", {ch}" if ch else ""), "sub": sub, "draw": _xy(o, ser, colors, rng, R), "legend": legend})
    return out


def _colors(o, R) -> dict:
    c = [q for q in o["conds"] if q.lower() not in GREY]
    return {q: R.C[ORDER[c.index(q) % 6]] if q in c else R.REST_C for q in o["conds"]}


def _range(o) -> tuple[float, float]:
    v = np.concatenate([np.concatenate([s["y"], s["lo"], s["hi"], *(s["pts"] or [])]) for s in o["series"]] + [[0.0] if o["kind"] == "bars" else [], [m["y"] for m in o["marks"] if m.get("y") is not None]])
    v = v[np.isfinite(v)]
    if not len(v):
        return 0.0, 1.0
    a, b = float(v.min()), float(v.max())
    p = (b - a) * 0.08 or abs(a) * 0.1 or 1
    return (0.0 if o["kind"] == "bars" and a == 0 else a - p), (0.0 if o["kind"] == "bars" and b == 0 else b + p)


def _xy(o, ser, colors, rng, R):
    def draw(ax):
        for m in o["marks"]:
            if m.get("x0") is not None:
                ax.axvspan(m["x0"], m["x1"], color=R.TX, alpha=0.055, lw=0)
            elif m.get("y") is not None:
                ax.axhline(m["y"], color=R.TX2, lw=1, ls=(0, (5, 4)))
            else:
                ax.axvline(m["x"], color=R.TX2, lw=1, ls=(0, (5, 4)))
                if m["label"]:
                    ax.text(m["x"], rng[1], " " + m["label"], fontsize=9, color=R.TX2, va="top", parse_math=False)
        n = len(ser)
        for i, s in enumerate(ser):
            c, x, ok = colors[name(s)], s["x"], np.isfinite(s["lo"])
            slot = 0.74 / n if o["cats"] else 0
            at = x + (i - (n - 1) / 2) * slot
            if o["kind"] == "line":
                ax.fill_between(x, s["lo"], s["hi"], color=c, alpha=0.17, lw=0)
                ax.plot(x, s["y"], color=c, lw=2.1, marker="o" if len(x) <= 24 else None, ms=5, mec=R.S1, mew=1.2)
                continue
            err = dict(yerr=[(s["y"] - s["lo"])[ok], (s["hi"] - s["y"])[ok]], fmt="none", ecolor=R.TX, elinewidth=1.4, capsize=4)
            if o["kind"] == "bars":
                wd = slot * 0.86 if o["cats"] else 0.7 * (np.median(np.diff(x)) if len(x) > 1 else 1) / n
                at = at if o["cats"] else x + (i - (n - 1) / 2) * wd
                ax.bar(at, s["y"], wd, color=c, alpha=0.88)
            elif s["pts"]:
                for k, v in enumerate(s["pts"]):
                    if len(v):
                        j = ((np.arange(len(v)) * 0.618) % 1 - 0.5) * slot * 0.6
                        ax.plot(at[k] + j, v, "o", ms=5.5, color=c, alpha=0.75, mec=R.S1, mew=0.8)
                        ax.plot([at[k] - slot * 0.4, at[k] + slot * 0.4], [s["y"][k]] * 2, color=R.TX, lw=2)
            else:
                ax.plot(at, s["y"], "o", ms=6, color=c, mec=R.S1, mew=0.8)
            if ok.any():
                ax.errorbar(at[ok], s["y"][ok], **err)
        if o["kind"] == "bars" or rng[0] < 0 < rng[1]:
            ax.axhline(0, color=R.TX3, lw=0.9, zorder=0.6)
        ax.set_ylim(*rng)
        if o["cats"]:
            ax.set_xticks(range(len(o["cats"])), [_wrap(c) for c in o["cats"]])
            ax.set_xlim(-0.5, len(o["cats"]) - 0.5)
        elif o["kind"] == "line":
            x = np.concatenate([s["x"] for s in ser])
            if np.nanmax(x) > np.nanmin(x):
                ax.set_xlim(np.nanmin(x), np.nanmax(x))
    return draw


def _wrap(s: str, n: int = 16) -> str:
    import textwrap
    t = textwrap.wrap(s, n) or [s]
    return "\n".join(t[:2]) + ("…" if len(t) > 2 else "")


def maps(R):
    """Две шкалы: со знаком (синий — ноль — красный) и по возрастанию (светлое — тёмное одного тона)."""
    return LinearSegmentedColormap.from_list("dv", [R.ERD_LO, "#f0efec", R.ERD_HI]), LinearSegmentedColormap.from_list("sq", ["#eef4f3", "#7cc4bb", "#0d9488", "#0a3f3b"])


def _norm(z, matrix: bool = False):
    v = z[np.isfinite(z)]
    if v.min() < 0:
        top = (np.abs(v).max() if matrix else np.quantile(np.abs(v), 0.985)) or 1
        return True, TwoSlopeNorm(0, -top, top)
    a, b = (min(0, v.min()), v.max()) if matrix else np.quantile(v, [0.01, 0.99])
    from matplotlib.colors import Normalize
    return False, Normalize(a, b if b > a else a + 1)


def _bar(ax, im, R, unit: str):
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    ca = ax.inset_axes([1.015, 0, 0.022, 1])
    cb = ax.figure.colorbar(im, cax=ca)
    cb.outline.set_visible(False)
    cb.locator = MaxNLocator(4)
    cb.formatter = FuncFormatter(lambda v, _: R.nf(v))
    cb.update_ticks()
    ca.tick_params(length=0, labelsize=8.5, labelcolor=R.TX2, pad=2)


def _heat(o, R):
    def draw(ax):
        div, norm = _norm(o["z"])
        num = [all(_is_num(v) for v in o[k]) for k in "xy"]
        x, y = (np.array(o[k], float) if n else np.arange(len(o[k]), dtype=float) for k, n in zip("xy", num))
        edge = lambda v: (v[0] - (v[1] - v[0]) / 2, v[-1] + (v[-1] - v[-2]) / 2) if len(v) > 1 else (v[0] - 0.5, v[0] + 0.5)
        ax.grid(False)
        im = ax.imshow(o["z"], origin="lower", aspect="auto", extent=(*edge(x), *edge(y)), cmap=maps(R)[0 if div else 1], norm=norm, interpolation="bilinear" if all(num) else "nearest")
        for m in o["marks"]:
            if m.get("x") is not None:
                ax.axvline(m["x"], color=R.TX, lw=1, ls=(0, (5, 4)))
        if not num[0]:
            ax.set_xticks(x, [_wrap(str(v)) for v in o["x"]])
        if not num[1]:
            ax.set_yticks(y, [str(v) for v in o["y"]])
        _bar(ax, im, R, o["zlabel"])
    return draw


def _matrix(o, R):
    def draw(ax):
        div, norm = _norm(o["z"], True)
        cm = maps(R)[0 if div else 1]
        ax.grid(False)
        ax.set_facecolor(R.S2)
        im = ax.imshow(np.ma.masked_invalid(o["z"]), cmap=cm, norm=norm, aspect="equal", interpolation="nearest")
        ny, nx = o["z"].shape
        ax.set_xticks(range(nx), [str(v) for v in o["x"]])
        ax.set_yticks(range(ny), [str(v) for v in o["y"]])
        ax.set_xticks(np.arange(nx + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(ny + 1) - 0.5, minor=True)
        ax.grid(which="minor", color=R.S1, lw=2)
        if max(nx, ny) <= 8:
            for j in range(ny):
                for i in range(nx):
                    if np.isfinite(v := o["z"][j, i]):
                        c = im.cmap(norm(v))
                        ax.text(i, j, R.nf(v, 2 if abs(v) < 10 else 0), ha="center", va="center", fontsize=9, color=R.TX if 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2] > 0.52 else "#ffffff")
        _bar(ax, im, R, o["zlabel"])
    return draw


def _topo(o, R):
    def draw(ax):
        v = np.array(list(o["values"].values()))
        div, top = v.min() < 0, np.abs(v).max() or 1
        cm = maps(R)[0 if div else 1]
        u = lambda q: (q / top + 1) / 2 if div else 0.15 + 0.7 * ((q - v.min()) / ((v.max() - v.min()) or 1))
        for e in (-1, 1):
            ax.add_patch(Ellipse((e * 1.09, 0), 0.12, 0.3, fc=R.S1, ec=R.TX3, lw=1.3))
        ax.plot([-0.16, 0, 0.16], [1.05, 1.21, 1.05], color=R.TX3, lw=1.3)
        ax.add_patch(Circle((0, 0), 1.07, fc=R.S1, ec=R.TX3, lw=1.3))
        for k, q in o["values"].items():
            x, y = config.POSITIONS_10_20[k]
            c = cm(u(q))
            ax.add_patch(Circle((x, y), 0.155, fc=c, ec=R.LINE, lw=1))
            ax.text(x, y, R.nf(q, 1 if abs(q) < 10 else 0), ha="center", va="center", fontsize=8.5, color=R.TX if 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2] > 0.52 else "#ffffff")
            ax.text(x, y - 0.25, k, ha="center", va="center", fontsize=9, color=R.TX2)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.15, 1.27)
        ax.set_aspect("equal")
        ax.set_axis_off()
    return draw


def table(r: dict) -> dict | None:
    """Таблица показателей с интервалами, размером эффекта, p и n."""
    from . import report_image as R
    l = [s for s in r.get("stats") or [] if isinstance(s, dict) and _is_num(s.get("value"))]
    if not l:
        return None
    u = lambda s: f" {s['unit']}" if s.get("unit") else ""
    ci = lambda s: f"{R.nf(s['ci'][0])} … {R.nf(s['ci'][1])}" if s.get("ci") and all(map(_is_num, s["ci"])) else "—"
    ef = lambda s: f"{s['effect'].get('name')} = {R.nf(s['effect']['value'])}" if s.get("effect") and _is_num(s["effect"].get("value")) else "—"
    p = lambda v: "—" if not _is_num(v) else "< 0,001" if v < 0.001 else R.nf(v, 3)
    return dict(title="Показатели и неопределённость", sub="значение, 95 % интервал, размер эффекта, p и число наблюдений", table=dict(
        head=["Показатель", "Значение", "95 % интервал", "Размер эффекта", "p", "n", "Способ"], share=[2.6, 1.2, 1.5, 1.2, 0.8, 0.6, 2], dim=(),
        rows=[[s.get("label") or s.get("id"), R.nf(s["value"]) + u(s), ci(s), ef(s), p(s.get("p")), s.get("n") if s.get("n") is not None else "—", s.get("test") or "—"] for s in l]))
