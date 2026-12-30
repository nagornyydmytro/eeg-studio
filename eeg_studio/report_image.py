"""Рисование отчёта: одна страница PNG или PDF для любого метода каталога.

Запускается отдельной программой: python -m eeg_studio.report_image <профиль> <запись> <png|pdf> <файл>. Код 3 — отчёта быть не может (причина в выводе).
Числа и вывод берутся из готового отчёта; из записи дополнительно читаются только кривые для просмотра. Страница раскладывается сверху вниз:
высота каждого блока считается по измеренному тексту, поэтому подписи не обрезаются и не налезают."""
from __future__ import annotations

import io
import os
import sys
import time
from contextlib import contextmanager
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator

from . import advice, config, i18n, i18n_server, mi_switch, nf_image, profiles, report_figures, storage
from . import analysis as A
from .experiments import guides, library
from .report_files import MARK, stamp
from .report_stats import intervals, states

W, PAD, GAP, DPI = 1400, 48, 24, 100  # раскладка в точках при 100 dpi; PNG крупнее в SCALE раз
INNER = W - 2 * PAD
SCALE = 1.5
# светлая тема студии (web/css/app.css)
BG, S1, S2, S3, LINE, TX, TX2, TX3 = "#f1f1ee", "#ffffff", "#f7f7f5", "#ecece8", "#dcdcd8", "#101215", "#565d66", "#7a8088"
GOOD, FAIR, POOR = "#0f9f6e", "#b87a00", "#d6304a"
C = ["#0d9488", "#d97706", "#7c3aed", "#e11d48", "#2563eb", "#65a30d"]
OPEN_C, CLOSED_C, REST_C = C[1], C[4], "#8d939b"
ERD_LO, ERD_HI = "#2a78d6", "#e34948"  # слабее и сильнее: та же пара, что --dv-neg и --dv-pos в web/css/viz.css
# одно условие — один цвет на всей странице
FIXED = {A.OPEN: OPEN_C, A.CLOSED: CLOSED_C, "grip": C[2], "relax": REST_C, **dict.fromkeys((mi_switch.MOVE, "hand_right"), C[2]), **dict.fromkeys((mi_switch.REST, "hand_rest"), REST_C),
         "mi_left": C[4], "mi_feet": C[0], "calc": C[1], "effort_max": C[2], "effort_half": C[4],
         **dict.fromkeys(("eye_left", "eye_up"), C[4]), **dict.fromkeys(("eye_right", "eye_down"), C[1])}
RC = {"font.family": ["Segoe UI", "DejaVu Sans"], "text.parse_math": False, "axes.unicode_minus": True, "pdf.fonttype": 42, "path.simplify": True}
MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
STAGE = {"train": "Обучение", "test": "Независимая проверка", "control": "Управление лампой"}
BANDS = {"delta": "Дельта", "theta": "Тета", "alpha": "Альфа", "beta": "Бета", "gamma": "Гамма"}


def words(r: dict) -> dict:
    w = states(r)
    return {**w, "on_c": FIXED.get(w["on"], C[2]), "off_c": FIXED.get(w["off"], REST_C)}


def nf(v, d: int | None = None) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    d = (0 if abs(v) >= 100 else 1 if abs(v) >= 10 else 2) if d is None else d
    v = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)  # как в интерфейсе: 95,35 это 95,4
    s = f"{v + 0:,f}".replace(",", "\u00a0")
    return (s.rstrip("0").rstrip(".") if "." in s else s).replace(".", ",").replace("-", "−")


def unit_text(r: dict, text: str) -> str:
    """Подпись с единицей этой записи. Переводится до подстановки: в словаре перевода фразы стоят с «АЦП»."""
    if i18n.language() == i18n.SOURCE:
        return A.unit_text(r, text)
    return i18n.tr(text).replace(i18n.tr("АЦП"), i18n.tr(A.unit_text(r, "АЦП")))


def unit(k: str, v: float, r: dict) -> str:
    """«8,5 раза», но «8 раз»."""
    u = unit_text(r, A.METRICS[k][1])
    return "раза" if u == "раз" and "," in nf(v) else u


def dur(s: float) -> str:
    s = round(s)
    return f"{s // 60} мин {s % 60} с" if s >= 60 else f"{s} с"


def _p(v) -> str:
    return "p " + A.pv(v)


# ---------------------------------------------------------------- страница
class Page:
    """Блоки складываются сверху вниз; рисование откладывается, пока не известна высота страницы."""

    def __init__(self):
        self.ops, self.y = [], PAD
        self.r = FigureCanvasAgg(Figure(dpi=DPI * 6)).get_renderer()  # мелкие буквы округляются до точек по-разному: ширина меряется крупно, с запасом
        self.fonts, self.wide = {}, {}

    def font(self, size: float, bold: bool = False):
        k = (size, bold)
        if k not in self.fonts:
            self.fonts[k] = font_manager.FontProperties(size=size, weight="bold" if bold else "normal")
        return self.fonts[k]

    def width(self, s: str, size: float, bold: bool = False) -> float:
        s = i18n.tr(s)
        k = (s, size, bold)
        if k not in self.wide:
            self.wide[k] = self.r.get_text_width_height_descent(s, self.font(size, bold), False)[0] / 6 * 1.035
        return self.wide[k]

    def wrap(self, s: str, w: float, size: float, bold: bool = False) -> list[str]:
        out = []
        for par in i18n.tr(str(s)).split("\n"):
            line = ""
            for word in par.split(" "):
                if self.width(f"{line} {word}" if line else word, size, bold) <= w:
                    line = f"{line} {word}" if line else word
                    continue
                if line:
                    out.append(line)
                while self.width(word, size, bold) > w and len(word) > 1:  # слово длиннее строки
                    n = next(i for i in range(len(word) - 1, 0, -1) if i == 1 or self.width(word[:i], size, bold) <= w)
                    out.append(word[:n])
                    word = word[n:]
                line = word
            out.append(line)
        return out

    @staticmethod
    def lh(size: float) -> float:
        return size * DPI / 72 * 1.38

    def text(self, x: float, y: float, s: str, size: float = 11.5, color: str = TX, bold: bool = False, w: float = INNER, align: str = "left") -> float:
        """Текст от верхнего края y; возвращает занятую высоту."""
        h = self.lh(size)
        for i, line in enumerate(self.wrap(s, w, size, bold)):
            at = y + i * h + h * 0.78
            self.ops.append(lambda f, H, line=line, at=at: f.text(x / W, 1 - at / H, line, fontproperties=self.font(size, bold), color=color, ha=align, va="baseline", parse_math=False))
        return h * len(self.wrap(s, w, size, bold))

    def box(self, x, y, w, h, color=S1, edge=LINE, r=12, z=-5) -> None:
        def op(f, H):
            # в дюймах: скругление одинаково по обеим осям
            f.add_artist(FancyBboxPatch((x / DPI, (H - y - h) / DPI), w / DPI, h / DPI, boxstyle=f"round,pad=0,rounding_size={r / DPI}", fc=color, ec=edge, lw=0.8, transform=f.dpi_scale_trans, zorder=z))
        self.ops.append(op)

    def rect(self, x, y, w, h, color, z=-2) -> None:
        self.ops.append(lambda f, H: f.add_artist(Rectangle((x / W, 1 - (y + h) / H), w / W, h / H, fc=color, ec="none", transform=f.transFigure, zorder=z)))

    def axes(self, x, y, w, h, draw) -> None:
        def op(f, H):
            ax = f.add_axes((x / W, 1 - (y + h) / H, w / W, h / H))
            ax.set_facecolor("none")
            for s in ax.spines.values():
                s.set_visible(False)
            ax.grid(axis="y", color="#e6e6e2", lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(which="both", length=0, labelsize=10, labelcolor=TX2, pad=5)
            ax.xaxis.set_major_locator(MaxNLocator(8))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            for q in (ax.xaxis, ax.yaxis):
                q.set_major_formatter(FuncFormatter(lambda v, _: nf(v, 3)))
            draw(ax)
        self.ops.append(op)

    def legend(self, x, y, items: list[tuple[str, str]], w: float) -> float:
        cx, cy, h = x, y, self.lh(10.5)
        for color, label in items:
            lines = self.wrap(label, w - 20, 10.5)
            need = 20 + max(self.width(q, 10.5) for q in lines)
            if cx > x and cx + need > x + w:
                cx, cy = x, cy + h
            self.rect(cx, cy + h * 0.28, 11, 11, color)
            cy += self.text(cx + 18, cy, label, 10.5, TX2, w=w - 20) - h
            cx += need + 20
        return cy + h - y

    def section(self, s: str) -> None:
        self.y += 10
        self.y += self.text(PAD, self.y, s, 15, bold=True) + 8

    def table(self, x, y, w, head: list[str], rows: list[list], share: list[float], dim=(), size=10.5, shade=None) -> float:
        """Таблица с переносом внутри ячеек. shade(строка, столбец) — доля заливки 0..1."""
        k, y0 = [w * s / sum(share) for s in share], y
        for i, row in enumerate([head, *rows]):
            bold, cx = i == 0, x
            h = max(len(self.wrap(str(c), q - 12, size, bold)) for c, q in zip(row, k)) * self.lh(size) + 9
            for j, (c, q) in enumerate(zip(row, k)):
                if i and shade and (v := shade(i - 1, j)):
                    self.box(cx - 5, y + 2, q - 4, h - 4, _mix(C[0], 0.32 * min(1, v)), "none", 5, z=-3)
                self.text(cx, y + 4, str(c), size, TX3 if bold or i - 1 in dim else TX, bold, q - 12)
                cx += q
            y += h
            self.rect(x, y - 1, w, 1, LINE)
        return y - y0

    def render(self) -> Figure:
        H = self.y + PAD
        f = Figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
        FigureCanvasAgg(f)
        for op in self.ops:
            op(f, H)
        return f


def _mix(c: str, k: float) -> str:
    a = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(255 + (v - 255) * k):02x}" for v in a)


def tones(labels: dict) -> dict:
    """Цвет каждого задания на всей странице: подпись → цвет. Соседние цвета различимы при дальтонизме (проверено валидатором)."""
    free = [C[4], C[1], C[0], C[3], C[2], C[5]]
    return {"Отдых": REST_C, **{s: FIXED.get(c, free[i % 6]) for i, (c, s) in enumerate(labels.items())}}


# ---------------------------------------------------------------- кривые из записи
def extras(sid: str, r: dict) -> dict:
    """Кривые для просмотра. Ни один показатель отчёта отсюда не берётся."""
    d = A._load(sid)
    fs, x, br, m = d["fs"], d["x"], d["breaks"], r["method"]
    lo, hi = {**dict.fromkeys(("emg", "effort", "fatigue"), (20, 200)), **dict.fromkeys(("ecg", "hrv"), (5, 25)), "eog": (0.3, 10)}.get(m, (1, 45))
    y = A._filt(x, fs, lo, hi, br)
    n = min(700, len(y))
    cut = np.linspace(0, len(y), n + 1).astype(int)
    cues = [s for s in d["segs"] if s["phase"] in ("cue", "imagine", "think")]
    out = {"unit": A.unit_name(d["meta"]), "band": (lo, hi), "names": d["names"], "t": (cut[:-1] + cut[1:]) / 2 / fs, "len": len(y) / fs, "breaks": [b / fs for b in br],
           "lo": np.array([y[a:b].min(axis=0) for a, b in zip(cut[:-1], cut[1:])]), "hi": np.array([y[a:b].max(axis=0) for a, b in zip(cut[:-1], cut[1:])]),
           "segs": [(s["a"] / fs, s["b"] / fs, d["labels"].get(s["cls"]) or str(s["cls"]), s["cls"]) for s in cues], "tasks": len(cues),
           "broken": sum(bool(s.get("cut")) or any(s["a"] < k < s["b"] for k in br) for s in cues)}
    out["sig"], out["tone"] = _sigdiag(d), tones(dict((s[3], s[2]) for s in out["segs"]))

    out.update(_study(sid, x, fs, br, d["names"]))

    def around(v, pre, post, cls=None, base=False):
        a0, b0 = int(pre * fs), int(post * fs)
        q = [v[s["a"] - a0:s["a"] + b0] for s in cues if (cls is None or s["cls"] == cls) and s["a"] >= a0 and s["a"] + b0 <= len(v) and not any(s["a"] - a0 < k < s["a"] + b0 for k in br)]
        return np.array([w - w[:a0].mean() for w in q] if base else q).reshape(len(q), a0 + b0)[:, ::max(1, int(fs // 125))], (np.arange(a0 + b0) - a0)[::max(1, int(fs // 125))] / fs
    if m == "blink":
        v = np.abs(A._filt(x, fs, *A.PARAMS["blink"]["band_hz"], br)).max(axis=1)
        out["blink"] = around(v, 0.4, A.PARAMS["blink"]["after_s"])
    elif m == "eog":
        out["eog"] = [(d["labels"].get(c, c), *around(y[:, 0], A.PARAMS["eog"]["base_s"], A.PARAMS["eog"]["after_s"], c, True)) for c in dict.fromkeys(s["cls"] for s in cues)]
    elif m == "emg":
        w = int(0.2 * fs)
        v = np.sqrt(np.convolve(y[:, 0] ** 2, np.ones(w) / w, "same"))
        post = min((s["b"] - s["a"] for s in cues), default=0) / fs
        out["emg"] = [(d["labels"].get(c, c), *around(v, 0.5, post, c)) for c in ("grip", "relax")] if post > 1 else []
    elif m in ("ecg", "hrv") and cues:
        a = (cues[0]["a"] + cues[0]["b"]) // 2
        b = min(a + int(10 * fs), cues[0]["b"])
        a0 = max(0, a - int(fs))  # удары ищутся с запасом в секунду: у обрезанного края вершина нашлась бы не там
        at = A.beats(y[a0:b + int(fs), 0], fs) + a0 - a if r.get("rr") else np.array([], int)
        out["ecg"] = (y[a:b, 0], at[(at >= 0) & (at < b - a)])
    return out


def _study(sid: str, x: np.ndarray, fs: float, br, names: list[str]) -> dict:
    """Спектрограмма всей записи, спектры заданий с интервалами и карта ослабления ритмов — те же расчёты, что на экране «Исследователь» (viz.py)."""
    from . import viz
    out = {}
    try:
        if viz.rec(sid).kind != "eeg" or len(x) < 20 * fs:
            return out
        w = int(2 * fs)
        step = max(w // 2, len(x) // 900)
        at = np.arange(0, len(x) - w, step)
        win, f = np.hanning(w)[:, None], np.fft.rfftfreq(w, 1 / fs)
        see = (f >= 1) & (f <= 40)
        P = np.full((see.sum(), len(at)), np.nan)
        for i, a in enumerate(at):
            if not any(a < k < a + w for k in br):
                q = x[a:a + w]
                P[:, i] = 10 * np.log10((np.abs(np.fft.rfft((q - q.mean(axis=0)) * win, axis=0))[see] ** 2).mean(axis=1) * 2 / fs / (win ** 2).sum() + 1e-9)
        out["spec"] = ((at + w / 2) / fs, f[see], P)
        out["conds"] = viz.spectra(sid)
        out["erds"] = viz.erds(sid)
    except Exception:  # заданий мало или их нет: отчёт полон и без этих графиков
        pass
    return out


def _conds(ex: dict) -> list[dict]:
    """Графики из _study: два электрода, у симметричной пары — левый и правый."""
    out, S, E = [], ex.get("conds"), ex.get("erds")
    names = list((S or E or {}).get("names") or [])
    if not names:
        return out
    from . import viz
    two = next((list(q) for q in [("C3", "C4"), *viz.PAIRS] if set(q) <= set(names)), names[:2])
    color = {q["key"]: (ex.get("tone") or {}).get(q["label"], C[i % 6]) for i, q in enumerate(S["rows"] if S else E["conds"])}
    if S and len(S["rows"]) > 1 and len(S["rows"]) <= 5:
        f = np.asarray(S["f"])
        see = f <= 40
        lim = [q[names.index(n)][see] for r in S["rows"] for n in two for q in (r["mean"], r["lo"], r["hi"])]
        lim = float(np.nanmin(lim)) - 1, float(np.nanmax(lim)) + 1
        how = "по заданиям" if S["unit"] == "trials" else "по окнам 2 с, настоящий разброс шире"
        for n in two:
            def spectra(ax, c=names.index(n)):
                for r in S["rows"]:
                    k = color[r["key"]]
                    ax.fill_between(f[see], r["lo"][c][see], r["hi"][c][see], color=k, alpha=0.16, lw=0)
                    ax.plot(f[see], r["mean"][c][see], color=k, lw=2, ls=(0, (5, 3)) if r["key"] == "rest" else "-")
                ax.set_xlim(0, 40)
                ax.set_ylim(*lim)
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} Гц"))
            out.append({"title": f"Спектр над {n}", "sub": f"дБ; полоса — 95 % интервал среднего {how}", "draw": spectra, "legend": [(color[r["key"]], f"{r['label']}, {r['n']}") for r in S["rows"]]})
    if E and len(E["conds"]) <= 4:
        top = max(30.0, min(100.0, float(np.ceil(np.quantile(np.abs(E["maps"]), 0.985) / 10) * 10)))
        cm = LinearSegmentedColormap.from_list("erds", [ERD_LO, "#f0efec", ERD_HI])
        te, fe = np.asarray(E["t"]), np.asarray(E["f"])
        for i, q in enumerate(E["conds"]):
            for n in two:
                def erds(ax, i=i, c=names.index(n)):
                    z = cm((E["maps"][i, c] / top + 1) / 2)
                    z[..., 3] = np.where(E["sig"][i, c] > 0, 1, 0.3)
                    ax.imshow(z, origin="lower", aspect="auto", extent=(te[0], te[-1], fe[0], fe[-1]), interpolation="nearest")
                    ax.axvline(0, color=TX, lw=1.4)
                    ax.axvline(E["post"], color=TX2, lw=0.8)
                    ax.grid(False)
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: nf(v, 1) + " с"))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} Гц"))
                out.append({"title": f"{q['label']}: ритмы над {n}", "sub": f"среднее по заданиям ({q['n']} из {q['total']}), % от базового уровня; ноль — начало задания. Бледное надёжно не отличается", "draw": erds,
                            "legend": [(ERD_LO, f"слабее, до −{nf(top)} %"), (ERD_HI, f"сильнее, до +{nf(top)} %")]})
    return out


def _sigdiag(d: dict) -> dict | None:
    """Качество по времени из модуля sigdiag, если он есть: состояния каждого канала подряд и доли. Модуля нет или ответ другой — отчёт полон и без него."""
    try:
        from . import sigdiag
        q = sigdiag.summary(d["x"], d["fs"], d["names"], d["breaks"], adc=d["adc"], sig=(d["setup"] or {}).get("signal") or "eeg",
                            board=d["meta"].get("source_kind") == "device" and not d["meta"].get("simulated"))
        lost, title = set(sigdiag.CONTACT), q["titles"]
        color = lambda s: GOOD if s == "ok" else "#c4c4be" if s == "gap" else POOR if s in lost else "#e0a526"
        rows = [(str(c["name"]), [(float(z["a"]), float(z["b"]), color(z["state"])) for z in c["spans"]]) for c in q["channels"]]
        notes = [f"{c['name']}: " + "; ".join(f"{str(title.get(k, k)).lower()} — {nf(v, 0) if v >= 1 else 'меньше 1'} % времени" for k, v in sorted(c["shares"].items(), key=lambda z: -z[1])[:4]) + "." for c in q["channels"] if c["shares"] and c["shares"].get("ok") != 100]
        if not notes:
            notes.append("По секундам: все каналы в норме всю запись.")
        off = {str(c["name"]) for c in q["channels"] if c["no_contact_pct"] >= 10}
        if q["common"]:
            notes.append("Контакт пропадал сразу на всех каналах: проверьте общие электроды.")
        return {"rows": rows, "notes": notes, "off": off} if any(z for _, z in rows) else None
    except Exception:
        return None


# ---------------------------------------------------------------- графики методов
def _mark(ax, x, y, s, size=10):
    """Подпись у конца столбика с зазором: сам столбик она не перекрывает."""
    up = (y or 0) >= 0
    ax.annotate(s, (x, y or 0), (0, 3 if up else -4), textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=size, color=TX, linespacing=1.25)


def _minutes(ax, a: float, b: float):
    """Ось времени записи: данные в минутах, подписи «мин:с» с круглым шагом."""
    step = next((s for s in (5, 10, 15, 30, 60, 120, 300, 600, 1200) if (b - a) * 60 / s <= 9), 3600)
    ax.set_xlim(a, b)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step / 60))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{round(v * 60) // 60}:{round(v * 60) % 60:02d}"))


def _span(ax, x, pad=0.0):
    ax.set_xlim(min(x) - pad, max(x) + pad)


def _pairs(rows, names, colors):
    """Пары столбиков; подписи значений, пока они помещаются."""
    def draw(ax):
        i = np.arange(len(rows))
        for k, c in enumerate(colors):
            v = [q[k + 1] or 0 for q in rows]
            ax.bar(i + (k - 0.5) * 0.36, v, 0.33, color=c)
            if len(rows) <= 6:
                for a, q in zip(i, rows):
                    _mark(ax, a + (k - 0.5) * 0.36, q[k + 1], nf(q[k + 1]))
        step = 1 + len(rows) // 13
        ax.set_xticks(i[::step], [q[0] for q in rows][::step])
        ax.set_ylim(0, (max([max(q[1] or 0, q[2] or 0) for q in rows]) or 1) * 1.14)
        ax.set_xlim(-0.6, len(rows) - 0.4)
    return {"draw": draw, "legend": list(zip(colors, names))}


def _lines(series, zero=False, xlabel_unit=""):
    """series: (x, y, цвет, толщина, прозрачность)."""
    def draw(ax):
        for x, y, c, lw, al in series:
            ax.plot(x, y, color=c, lw=lw, alpha=al, solid_joinstyle="round")
        _span(ax, series[0][0])
        if zero:
            ax.axvline(0, color=TX3, lw=1, ls=(0, (4, 4)))
        if xlabel_unit:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: nf(v, 2) + xlabel_unit))
    return draw


def _shares(v: dict[str, float], colors):
    def draw(ax):
        k = list(v)
        ax.bar(range(len(k)), [v[q] for q in k], 0.5, color=colors)
        for i, q in enumerate(k):
            _mark(ax, i, v[q], nf(v[q]) + " %", 11)
        ax.set_xticks(range(len(k)), k)
        ax.set_ylim(0, 116)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(-0.7, len(k) - 0.3)
    return draw


def panels(r: dict, ex: dict) -> list[dict]:
    """Графики по содержимому отчёта: новый метод с теми же полями рисуется без правок здесь. {title, sub, draw | table, legend}."""
    out, add = [], lambda title, sub, **k: out.append({"title": title, "sub": unit_text(r, sub), **k})
    m, wd = r["metrics"], words(r)
    if t := report_figures.table(r):
        out.append(t)
    out += report_figures.panels(r)
    if r.get("nf"):
        out += nf_image.panels(r)
    if s := r.get("spectra"):
        f = np.array(s["freqs"])
        band = (f >= 2) & (f <= 40)

        def spectrum(ax, s=s):
            ax.axvspan(8, 13, color=GOOD, alpha=0.09, lw=0)
            for key, c in (("open", OPEN_C), ("closed", CLOSED_C)):
                ax.semilogy(f[band], np.maximum(np.array(s[key], float)[band], 1e-9), color=c, lw=2.2)
            ax.set_xlim(0, 40)
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: nf(v, 4 if v < 0.01 else None)))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} Гц"))
        add("Спектр по условиям", "мощность, АЦП²/Гц, логарифмическая шкала; полоса — альфа 8–13 Гц", draw=spectrum, legend=[(OPEN_C, "глаза открыты"), (CLOSED_C, "глаза закрыты")])
    if cy := r.get("cycles"):
        lab = lambda c: f"{c['cycle']}" + ("" if c["valid"] else "*")
        star = "; звёздочка — цикл не учтён: мало чистых данных" if any(not c["valid"] for c in cy) else ""
        for key, title, sub, k in (("abs", "Мощность альфы 8–13 Гц по циклам", "АЦП²" + star, 1), ("rel", "Доля альфы по циклам", "% от мощности 1–45 Гц" + star, 100)):
            v = [(lab(c), *(None if c[o].get(key) is None else k * c[o][key] for o in ("open", "closed"))) for c in cy]
            add(title, sub, **_pairs(v, ("глаза открыты", "глаза закрыты"), (OPEN_C, CLOSED_C)))
    if tl := r.get("timeline"):
        def strip(ax):
            t = [q["t"] / 60 for q in tl]
            step = min(np.diff(sorted(set(t))), default=1 / 30)
            for q, at in zip(tl, t):
                ax.bar(at, 0.45 if q["why"] else 1, step * 0.92, align="edge", color="#c4c4be" if q["why"] else CLOSED_C if q["cls"] == A.CLOSED else OPEN_C)
            _minutes(ax, min(t), max(t) + step)
            ax.set_ylim(0, 1.05)
            ax.set_yticks([])
        add("Пригодные и исключённые окна", "по времени записи, мин:с", draw=strip, legend=[(OPEN_C, "открыты"), (CLOSED_C, "закрыты"), ("#c4c4be", "исключено")])
    if tb := r.get("table"):
        ok = [t for t in tb if t.get("rel")]
        tone = [(ex.get("tone") or {}).get(t["label"], C[j % 6]) for j, t in enumerate(ok)]
        if 1 <= len(ok) <= 5:
            def bands(ax):
                w = 0.8 / len(ok)
                for j, t in enumerate(ok):
                    ax.bar(np.arange(5) + (j - (len(ok) - 1) / 2) * w, [t["rel"][b] or 0 for b in BANDS], w * 0.9, color=tone[j])
                ax.set_xticks(range(5), list(BANDS.values()))
                ax.set_xlim(-0.6, 4.6)
            add("Доля диапазонов по условиям", "% от мощности 1–45 Гц", draw=bands, legend=[(tone[j], t["label"]) for j, t in enumerate(ok)])
        top = max((t["rel"][b] or 0 for t in ok for b in BANDS), default=1) or 1
        add("Доля диапазонов", "% от мощности 1–45 Гц; темнее — больше", table=dict(head=["Условие", *BANDS.values(), "Окон"], share=[2.4, 1, 1, 1, 1, 1, 1.4],
            rows=[[t["label"], *(nf(t["rel"][b], 1) if t.get("rel") else "—" for b in BANDS), f"{t['kept']} из {t['total']}"] for t in tb], dim=[i for i, t in enumerate(tb) if not t.get("rel")],
            shade=lambda i, j: (tb[i]["rel"][list(BANDS)[j - 1]] or 0) / top if 0 < j < 6 and tb[i].get("rel") else 0))
    if m.get("blink_hit") is not None:
        add("Замечено морганий", "доля отрезков, где сигнал выше порога", draw=_shares({"после команды": m["blink_hit"], "без команды": m["blink_false"] or 0}, [C[0], REST_C]))
    if (q := ex.get("blink")) and len(q[0]):
        thr, (w, t) = (r.get("threshold") or {}).get("amp"), q

        def blinks(ax):
            ax.plot(t, w.T, color=C[0], lw=0.8, alpha=0.18)
            ax.plot(t, np.median(w, axis=0), color=C[0], lw=2.6)
            ax.axvline(0, color=TX3, lw=1, ls=(0, (4, 4)))
            if thr:
                ax.axhline(thr, color=C[1], lw=1.6)
            _span(ax, t)
            ax.set_ylim(0, max(np.percentile(w, 99.7), (thr or 0) * 1.2) * 1.05)
        add("Сигнал после команды «моргните»", "секунды от команды; размер отклонения, АЦП", draw=blinks, legend=[(C[0], "середина по испытаниям, тонкие — каждое"), *([(C[1], "порог моргания")] if thr else [])])
    if tr := r.get("trials"):
        add("Сила сигнала мышцы по парам", "АЦП", **_pairs([(str(t["trial"]), t["relax"], t["grip"]) for t in tr], ("расслаблено", "сжато"), (REST_C, C[2])))
    if e := [q for q in ex.get("emg") or [] if len(q[1])]:
        add("Напряжение мышцы от начала команды", "секунды; среднее по испытаниям, АЦП", draw=_lines([(t, w.mean(axis=0), c, 2.4, 1) for (_, w, t), c in zip(e, (C[2], REST_C))], True), legend=list(zip((C[2], REST_C), [q[0] for q in e])))
    if q := ex.get("ecg"):
        def ecg(ax):
            t = np.arange(len(q[0])) / ex["fs"]
            ax.plot(t, q[0], color=C[3], lw=1.3)
            ax.plot(t[q[1]], q[0][q[1]], "o", ms=5, color=TX) if len(q[1]) else None
            _span(ax, t)
        add("Участок сигнала сердца", "секунды; полоса 5–25 Гц, АЦП", draw=ecg, legend=[(C[3], "сигнал"), *([(TX, "найденные удары")] if len(q[1]) else [])])
    if rr := r.get("rr"):
        bad = [i for i, ok in enumerate(r.get("rr_ok") or []) if not ok]

        def beats(ax):
            ax.plot(np.arange(1, len(rr) + 1), rr, color=C[3], lw=1.8, solid_joinstyle="round")
            ax.plot([i + 1 for i in bad], [rr[i] for i in bad], "o", ms=5, color=TX) if bad else None
            ax.set_xlim(1, max(2, len(rr)))
        add("Интервалы между ударами", "секунды, по порядку ударов", draw=beats, legend=[(C[3], "интервал"), (TX, "исключён из расчёта")] if bad else None)
    if pr := r.get("pairs"):
        done = [q for q in pr if q.get("acc") is not None]
        if done:
            def acc(ax):
                _pairs([(q["title"].replace(" и ", " и\n", 1), q["acc"], q["art_acc"]) for q in done], ("", ""), (C[0], REST_C))["draw"](ax)
                ax.axhline(50, color=TX3, lw=1.2, ls=(0, (4, 4)))
                ax.set_ylim(0, 116)
                ax.set_yticks([0, 25, 50, 75, 100])
            add("Верно по каждой паре", "% на отложенных повторениях; пунктир — угадывание", draw=acc, legend=[(C[0], "по ритмам"), (REST_C, "по одним помехам")])
        add("Сравнение пар", "угадывание 50 %; p с поправкой на число пар", table=dict(head=["Пара", "Верно", "p с поправкой", "По одним помехам", "Ожидаемый рисунок", "Итог"], share=[2.4, 0.9, 1.1, 1.3, 1.4, 1.9], shade=None,
            rows=[[q["title"], "—", "—", "—", "—", q["why"]] if q.get("acc") is None else [q["title"], f"{nf(q['acc'], 0)} %", _p(q["p_holm"])[2:].removeprefix("= "), f"{nf(q['art_acc'], 0)} %", "есть" if q["pattern"] else "нет",
                  "различается" if q["ok"] else "не подтверждено"] for q in pr], dim=[i for i, q in enumerate(pr) if q.get("acc") is None]))
    if sy := r.get("sync"):
        add("Время показа по данным браузера", "физические задержки экрана и звука не измерены", table=dict(head=["Показатель", "Значение"], share=[3, 1], shade=None, dim=[], rows=[[q["label"], f"{nf(q['value'])} {q['unit']}".strip()] for q in sy]))
    if lv := r.get("levels"):
        add("Сила сигнала мышцы по циклам", "АЦП", **_pairs([(str(q["cycle"]), q["effort_half"], q["effort_max"]) for q in lv], ("вполсилы", "полное усилие"), (FIXED["effort_half"], FIXED["effort_max"])))

        def share(ax):
            ax.bar(range(len(lv)), [q["share"] for q in lv], 0.5, color=FIXED["effort_half"])
            for i, q in enumerate(lv):
                _mark(ax, i, q["share"], nf(q["share"], 0) + " %")
            ax.margins(y=0.16)
            ax.set_xticks(range(len(lv)), [str(q["cycle"]) for q in lv])
            ax.set_xlim(-0.7, len(lv) - 0.3)
        add("Половина усилия по циклам", "% от полного усилия того же цикла", draw=share)
    for i, q in enumerate(r.get("holds") or []):
        def hold(ax, q=q):
            t = np.array(q["t"])
            ax.plot(t, q["mdf"], "o-", color=C[0], lw=1, ms=3.5)
            ax.plot(t, q["start"] * (1 + q["slope"] / 6000 * t), color=C[1], lw=2.2)  # наклон и начало — числа отчёта
            _span(ax, t)
        add(f"Медианная частота, удержание {i + 1}", f"Гц, по секундам удержания; за минуту {nf(q['slope'], 0)} %" + ("" if q["held"] else "; усилие не удержано"), draw=hold, legend=[(C[0], "по секундам"), (C[1], "наклон из отчёта")])
    if sp := r.get("spectrum"):
        def one(ax):
            f, v = np.array(sp["freqs"]), np.maximum(np.array(sp["power"], float), 1e-9)
            ax.axvspan(*A.PARAMS["iaf"]["cog_hz"], color=GOOD, alpha=0.09, lw=0)
            ax.semilogy(f, v, color=CLOSED_C, lw=2.2)
            if m.get("iaf_peak") is not None:
                ax.axvline(m["iaf_peak"], color=C[1], lw=1.6, ls=(0, (4, 4)))
            ax.set_xlim(0, 45)
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: nf(v, 4 if v < 0.01 else None)))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} Гц"))
        add("Спектр с закрытыми глазами", "мощность, АЦП²/Гц, логарифмическая шкала; полоса — " + "–".join(nf(v) for v in A.PARAMS["iaf"]["cog_hz"]) + " Гц", draw=one,
            legend=[(CLOSED_C, "глаза закрыты"), *([(C[1], f"личный пик {nf(m['iaf_peak'])} Гц")] if m.get("iaf_peak") is not None else [])])
    labels = {s[3]: s[2] for s in ex.get("segs") or []}
    if e := [q for q in ex.get("eog") or [] if len(q[1])]:
        eyes = [next((FIXED.get(c, C[i]) for c, s in labels.items() if s == q[0]), C[i]) for i, q in enumerate(e)]
        def eog(ax):
            for (_, w, t), c in zip(e, eyes):
                ax.plot(t, w.T, color=c, lw=0.7, alpha=0.16)
                ax.plot(t, np.median(w, axis=0), color=c, lw=2.6)
            ax.axvline(0, color=TX3, lw=1, ls=(0, (4, 4)))
            _span(ax, t)
        add("Отклонение после команды", "секунды от команды; АЦП", draw=eog, legend=[(c, q[0]) for q, c in zip(e, eyes)])
    if te := r.get("table_eog"):
        def med(ax):
            ax.bar(range(len(te)), [t["median"] for t in te], 0.5, color=[next((FIXED.get(c, C[i]) for c, s in labels.items() if s == t["label"]), C[i]) for i, t in enumerate(te)])
            for i, t in enumerate(te):
                _mark(ax, i, t["median"], nf(t["median"]), 11)
            ax.axhline(0, color=TX3, lw=1)
            ax.margins(y=0.16)
            ax.set_xticks(range(len(te)), [t["label"] for t in te])
            ax.set_xlim(-0.7, len(te) - 0.3)
        add("Обычное отклонение по сторонам", "АЦП, середина по испытаниям", draw=med)
    if (c := r.get("course")) and c.get("t"):
        for b, title in wd["rhythm"].items():
            mv, rs = c["curves"].get(b + ":move"), c["curves"].get(b + ":rest")
            if mv and rs:
                add(f"{title} над {c['channel']}", f"% от уровня {wd['of_b'] if c.get('base') == 'rest' else 'до команды'}; в нуле {'начало действия' if c.get('base') == 'rest' else 'команда'}",
                    draw=_lines([(c["t"], rs, wd["off_c"], 2.2, 1), (c["t"], mv, wd["on_c"], 2.6, 1)], True, " с"), legend=[(wd["on_c"], wd["a"]), (wd["off_c"], wd["b"])])
    if er := r.get("erd"):
        def erd(ax):
            v = [e["change"] for e in er]
            ax.bar(range(len(er)), v, 0.5, color=[C[2] if q < 0 else C[1] for q in v])
            for i, e in enumerate(er):
                _mark(ax, i, e["change"], f"{nf(e['change'], 0)} %\n{_p(e['p'])}")
            ax.axhline(0, color=TX3, lw=1)
            ax.margins(y=0.34)
            ax.set_xticks(range(len(er)), [f"{e['channel']} {wd['name'][e['band']].lower()}" for e in er])
            ax.set_xlim(-0.7, len(er) - 0.3)
        add(f"Изменение ритма против {wd['of_b']}", f"{wd['a']}, %; вниз — ослаб, вверх — усилился; p из отчёта", draw=erd)
    if sc := r.get("scores"):
        def score(ax):
            for q in sc:
                mv = q["cls"] == wd["on"]
                ax.bar(q["trial"] + 1, q["score"], 0.8, color=wd["on_c"] if mv else wd["off_c"], alpha=1 if (q["score"] > 0) == mv else 0.38)
            ax.axhline(0, color=TX3, lw=1)
        add("Решения модели по заданиям", f"вверх — {wd['a']}, вниз — {wd['b']}; бледные — ошибки", draw=score, legend=[(wd["on_c"], f"задание «{wd['a']}»"), (wd["off_c"], f"задание «{wd['b']}»")])
    if la := r.get("lamp"):
        def lamp(ax):
            for i, q in enumerate(la):
                mv = q["cls"] == wd["on"]
                ax.bar(i + 1, 1 if q["lit"] else 0.12, 0.78, color=wd["on_c"] if mv else wd["off_c"], alpha=1 if q["lit"] == mv else 0.38)
            ax.set_yticks([0.12, 1], ["не горела", "зажглась"])
            ax.set_ylim(0, 1.1)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        add("Лампа по заданиям", "бледные — лампа вела себя не так, как просила команда", draw=lamp, legend=[(wd["on_c"], wd["a"]), (wd["off_c"], wd["b"])])
    if wv := r.get("waves"):
        s = [(r["times"][:len(q["mean"])], q["mean"], C[i], 2.2, 1) for i, q in enumerate(wv)]
        add("Средний ответ на звук", "секунды от звука; среднее по каналам, АЦП", draw=_lines(s, True), legend=[(C[i], f"{q['label']}, {q['n']}") for i, q in enumerate(wv)])
    return out


# ---------------------------------------------------------------- тексты
def effect(r: dict) -> list[str]:
    """Размер эффекта и неопределённость: числа отчёта и интервалы, для которых в нём есть повторы."""
    m, out, ci, wd = r["metrics"], [], intervals(r), words(r)
    known = {s["id"] for s in r.get("stats") or []}  # эти показатели с интервалами описаны ниже строками самого отчёта
    for k, (lo, hi, how) in ci.items():
        if k in known:
            continue
        out.append(f"{A.METRICS[k][0]}: {nf(m[k])} {unit(k, m[k], r)}, 95 % интервал от {nf(lo)} до {nf(hi)} ({how}).")
    if "mi_correct" in ci:
        out.append(f"Отличие от угадывания (около 50 %), процентных пунктов: {nf(m['mi_correct'] - 50, 1)}.")
    if r.get("nf"):
        out += nf_image.effect(r)
    if r.get("p_value") is not None:
        out.append(f"Точный тест по циклам: {_p(r['p_value'])}.")
    mi = r.get("mi") or {}
    if mi.get("p") is not None:
        out.append(f"Независимая проверка: {_p(mi['p'])}, порог {nf(mi['alpha'], 4)}. Та же проверка по одним помехам: {_p(mi['artifact_p'])}.")
    if (pc := mi.get("pace")) and pc.get("per_min") is not None:
        out.append(f"Ложных включений в минуту {wd['of_b']}: {nf(pc['per_min'])}; верхняя граница 95 % — {nf(pc['per_min_max'], 1)}.")
    for e in r.get("erd") or []:
        out.append(f"{e['channel']}, {wd['rhythm'][e['band']]}: {nf(e['change'], 0)} % против {wd['of_b']}, {_p(e['p'])}. Интервал не считался: в отчёте нет значений по испытаниям.")
    for q in r.get("pairs") or []:
        if q.get("acc") is not None:
            out.append(f"{q['title']}: верно {nf(q['acc'], 0)} % при угадывании 50 %, {_p(q['p_holm'])} с поправкой на число пар; по одним помехам {nf(q['art_acc'], 0)} %, {_p(q['art_p'])}.")
    if any(q.get("acc") is not None for q in r.get("pairs") or []):
        out.append("Интервал для этих процентов не считался: в отчёте нет решений по отдельным испытаниям.")
    for i, q in enumerate([] if known else r.get("holds") or []):
        out.append(f"Удержание {i + 1}: медианная частота за минуту {nf(q['slope'], 1)} %, 95 % интервал наклона от {nf(q['lo'], 1)} до {nf(q['hi'], 1)} (по {len(q['t'])} секундам внутри удержания).")
    if m.get("rmssd") is not None and not known:
        out.append(f"RMSSD {nf(m['rmssd'])} мс, SDNN {nf(m['sdnn'])} мс. Соседние удары связаны между собой, поэтому доверительный интервал не показан.")
    if m.get("rr_sd_ms") is not None and not known:
        out.append(f"Разброс интервалов между ударами: {nf(m['rr_sd_ms'])} мс (стандартное отклонение). Соседние удары связаны между собой, поэтому доверительный интервал не показан.")
    if s := r.get("sensitivity"):
        out.append("Устойчивость к отбору данных: " + "; ".join(f"{q['name']} — {'нет данных' if q['ratio'] is None else nf(q['ratio']) + ' раза'}" for q in s) + ".")
    for s in r.get("stats") or []:
        if s.get("value") is None:
            continue
        ef = s.get("effect")
        out.append(f"{i18n.tr(s['label'])}: {nf(s['value'])} {unit_text(r, s['unit'])}".strip() + (f", 95 % интервал от {nf(s['ci'][0])} до {nf(s['ci'][1])}" if s.get("ci") else "") + (f", {_p(s['p'])}" if s.get("p") is not None else "")
                   + ("" if not ef or ef.get("value") is None else f", g Хеджеса {nf(ef['value'])}" if ef["name"] in ("g", "g Хеджеса") else f", {ef['name']} {nf(ef['value'])}") + (f" ({i18n.tr(s['test'])})." if s.get("test") else "."))
    if not out:
        out.append("Этот метод описывает сигнал и гипотез не проверяет." if m else "Показателей нет, поэтому размер эффекта не оценивался.")
        if m:
            out.append("Интервал для показателей не показан: в отчёте нет независимых повторов, по которым его можно честно посчитать.")
    return out


def source(r: dict) -> tuple[str, str | None]:
    """(подпись источника, крупная плашка или None)."""
    if r["simulated"] or r["source_kind"] == "simulator":
        return "симулятор", "СИНТЕТИЧЕСКИЙ СИГНАЛ. Это работа программы-симулятора, а не измерение человека"
    if r["source_kind"] == "dataset":
        return "импорт", "ИМПОРТИРОВАННЫЕ ДАННЫЕ. Запись сделана не этой студией"
    return "плата", None


ROLE = {"plus": "плюс", "minus": "минус", "cn": "общий минус", "ref": "опорный"}


def wiring(r: dict) -> tuple[list[list[str]], str]:
    s = r.get("setup")
    if not s:
        return [], "Схема подключения в записи не указана. Каналы: " + ", ".join(r["channels"]) + "."
    rows = [[guides.SITES.get(e["site"], {}).get("label", e["site"]), ROLE.get(e["role"], e["role"]), e["pin"]] for e in s.get("electrodes") or []]
    sw = "; ".join(f"канал {k} — {'общий минус (CN)' if v == 'CN' else 'свой минус (A)'}" for k, v in (s.get("switches") or {}).items())
    return rows, (f"Переключатели: {sw}." if sw else "") + (" Схема внесена после записи." if s.get("added_later") else "")


# ---------------------------------------------------------------- сборка
def build(r: dict, ex: dict, who: str) -> Figure:
    p = Page()
    proto = library.BY_ID.get(r["protocol"] or "")
    g = guides.guide(proto) if proto else None
    src, banner = source(r)
    if banner:
        c = FAIR if src == "симулятор" else C[4]
        h = len(p.wrap(banner, INNER - 48, 16, True)) * p.lh(16)
        p.box(PAD, p.y, INNER, h + 28, _mix(c, 0.16), c)
        p.text(PAD + 24, p.y + 14, banner, 16, c, True, INNER - 48)
        p.y += h + 28 + GAP
    # заголовок
    t = time.localtime(r["started"] or 0)
    p.y += p.text(PAD, p.y, r["title"] or "Эксперимент", 22, bold=True)
    stage = STAGE.get((r.get("mi") or {}).get("stage"))
    head = [f"Участник: {who}", f"{t.tm_mday} {MONTHS[t.tm_mon - 1]} {t.tm_year}, {t.tm_hour:02d}:{t.tm_min:02d}", f"длительность {dur(r['quality']['duration_s'])}", f"источник: {src}"]
    p.y += p.text(PAD, p.y + 2, " · ".join([*([f"этап: {stage}"] if stage else []), *head]), 11.5, TX2) + 18
    # вывод
    v = r["verdict"]
    c = {"clear": GOOD, "described": C[4], "weak": FAIR}.get(v["level"], TX3)
    h = p.lh(17) * len(p.wrap(v["title"], INNER - 64, 17, True)) + p.lh(12.5) * len(p.wrap(v["text"], INNER - 64, 12.5)) + 44
    p.box(PAD, p.y, INNER, h)
    p.box(PAD + 14, p.y + 16, 6, h - 32, c, "none", 3, z=-3)
    q = p.text(PAD + 38, p.y + 18, v["title"], 17, bold=True, w=INNER - 64)
    p.text(PAD + 38, p.y + 22 + q, v["text"], 12.5, TX2, w=INNER - 64)
    p.y += h + GAP
    # показатели
    keys = [k for k in dict.fromkeys([r["main"], *r["metrics"]]) if r["metrics"].get(k) is not None][:8]
    ci = intervals(r)
    for i in range(0, len(keys), 4):
        row = keys[i:i + 4]
        w = (INNER - GAP * 3) / 4
        cap = {k: [A.METRICS[k][0], *([f"95 %: от {nf(ci[k][0])} до {nf(ci[k][1])}"] if k in ci else [])] for k in row}
        h = max(sum(len(p.wrap(s, w - 36, 10.5)) for s in cap[k]) for k in row) * p.lh(10.5) + p.lh(21) + 28
        for j, k in enumerate(row):
            x = PAD + j * (w + GAP)
            p.box(x, p.y, w, h)
            s = nf(r["metrics"][k])
            p.text(x + 18, p.y + 12, s, 21, bold=True, w=w - 36)
            p.text(x + 24 + p.width(s, 21, True), p.y + 12 + p.lh(21) * 0.78 - p.lh(12) * 0.78, unit(k, r["metrics"][k], r), 12, TX2)
            y = p.y + 14 + p.lh(21)
            for n, s in enumerate(cap[k]):
                y += p.text(x + 18, y, s, 10.5, TX2 if n else TX3, w=w - 36)
        p.y += h + GAP
    # цель и подключение
    half = (INNER - GAP) / 2
    y0 = p.y + 14
    goal = (g["what"] if g else "") or "Собственный опыт участника: описание не задано."
    a = p.text(PAD + 20, y0, "Цель", 13, bold=True) + 6
    a += p.text(PAD + 20, y0 + a, goal, 11.5, TX2, w=half - 40)
    if g and g["expect"]:
        a += 10 + p.text(PAD + 20, y0 + a + 10, "Чего ждать: " + g["expect"], 11.5, TX2, w=half - 40)
    x = PAD + half + GAP
    b = p.text(x + 20, y0, "Подключение", 13, bold=True) + 6
    rows, note = wiring(r)
    if rows:
        b += p.table(x + 20, y0 + b, half - 40, ["Электрод", "Роль", "Гнездо"], rows, [3, 1.3, 1]) + 6
    if note:
        b += p.text(x + 20, y0 + b, note, 11, TX2, w=half - 40)
    h = max(a, b) + 32
    p.box(PAD, p.y, half, h)
    p.box(x, p.y, half, h)
    p.y += h + GAP
    # графики
    ps = panels(r, ex) + [q for q in _conds(ex) if not (r.get("spectra") and len(ex["names"]) == 1 and q["title"].startswith("Спектр над"))]
    if ps:
        p.section("Графики и сравнение условий")
        i = 0
        while i < len(ps):
            big = "table" in ps[i]
            row = [ps[i]] if big else [q for q in ps[i:i + 2] if "table" not in q]
            _panels(p, row, INNER if big or len(row) == 1 else half)
            i += len(row)
    # сигнал и качество
    p.section("Качество сигнала")
    _overview(p, ex)
    q, off = r["quality"], (ex.get("sig") or {}).get("off", ())
    rows = [[c["name"], "нет сигнала" if c["flat"] else "сигнал есть", "—" if c["flat"] else f"{nf(100 * c['line_share'], 0)} %", f"{nf(c['saturated'])} %", f"{nf(100 * c['score'], 0)} из 100",
             "проверить контакт" if c["flat"] or c["saturated"] >= 1 or c["line_share"] >= 0.5 or c["name"] in off else "замечаний нет"] for c in q["channels"]]
    y0 = p.y
    h = p.table(PAD + 20, p.y + 12, INNER - 40, ["Канал", "Сигнал", "Помеха от сети", "На пределе измерения", "Оценка качества", "Итог"], rows, [1, 1.1, 1.1, 1.4, 1.2, 1.5])
    h += 18 + p.text(PAD + 20, p.y + h + 20, f"Потеряно отсчётов: {nf(q['lost_pct'])} %. Разрывов и пауз: {q['gaps']}. Оценка — середина по коротким отрезкам записи.", 11, TX2, w=INNER - 40)
    for s in (ex.get("sig") or {}).get("notes", []):
        h += p.text(PAD + 20, p.y + h + 6, s, 11, TX2, w=INNER - 40)
    p.box(PAD, y0, INNER, h + 20)
    p.y += h + 20 + GAP
    _usable(p, r, ex)
    # тексты
    limits = list(dict.fromkeys([*r["notes"], *(g["limits"] if g else [])]))
    nxt = advice.next_step(r)
    todo = [nxt["text"], *([f"Следующий опыт: «{nxt['title']}»."] if not nxt["same"] else [])] if nxt else ["Для собственных и закрытых опытов студия следующего шага не предлагает."]
    for title, items in (("Размер эффекта и неопределённость", effect(r)), ("Ограничения", limits or ["Особых ограничений не найдено."]), ("Что делать дальше", todo)):
        p.section(title)
        y0, y = p.y, p.y + 14
        for s in items:
            p.box(PAD + 21, y + p.lh(11.5) * 0.5 - 2.5, 5, 5, TX3, "none", 2.5, z=-3)
            y += p.text(PAD + 38, y, s, 11.5, TX, w=INNER - 60) + 5
        p.box(PAD, y0, INNER, y - y0 + 10)
        p.y = y + 10 + GAP
    p.y += p.text(PAD, p.y, f"EEG Studio. Запись {r['session']}. Метод {r['method']}, версия {r['version']}, отпечаток расчёта {r['digest']}. Отчёт описывает сигнал и не является медицинским заключением.", 10, TX3)
    return p.render()


def _panels(p: Page, row: list[dict], w: float) -> None:
    """Ряд панелей одинаковой высоты: заголовок, пояснение, условные цвета, график."""
    y0, tops = p.y, []
    for i, q in enumerate(row):
        x, y = PAD + i * (w + GAP), y0 + 12
        y += p.text(x + 18, y, q["title"], 12.5, bold=True, w=w - 36)
        y += p.text(x + 18, y, q["sub"], 10.5, TX3, w=w - 36) + 4
        if q.get("legend"):
            y += p.legend(x + 18, y, q["legend"], w - 36) + 4
        tops.append(y)
    y = max(tops) + 6
    if "table" in row[0]:
        k = row[0]["table"]
        h = y - y0 + p.table(PAD + 18, y, w - 36, k["head"], k["rows"], k["share"], k["dim"], shade=k.get("shade")) + 16
    else:
        tall = max(q.get("h", 250) for q in row)
        for i, q in enumerate(row):
            p.axes(PAD + i * (w + GAP) + 78, y, w - 78 - 34 - (24 if q.get("h") == 300 else 0), tall, q["draw"])
        h = y - y0 + tall + 40
    for i in range(len(row)):
        p.box(PAD + i * (w + GAP), y0, w, h)
    p.y += h + GAP


def _overview(p: Page, ex: dict) -> None:
    """Вся запись: огибающая каждого канала и этапы под ней."""
    if "t" not in ex:
        p.y += p.text(PAD, p.y, "График сигнала не построен: " + ex.get("error", "нет данных") + ".", 11, TX2) + GAP
        return
    n, y0 = len(ex["names"]), p.y
    y = y0 + 12 + p.text(PAD + 18, y0 + 12, "Вся запись", 12.5, bold=True)
    y += p.text(PAD + 18, y, f"полоса {nf(ex['band'][0])}–{nf(ex['band'][1])} Гц, {ex['unit']}; масштаб каналов общий, редкие выбросы обрезаны; время — мин:с. Вертикальные линии — разрывы.", 10.5, TX3, w=INNER - 36) + 4
    cls = {s[3]: s[2] for s in ex["segs"]}
    few = len(cls) <= 6
    color = {c: ex["tone"][s] if few else C[0] for c, s in cls.items()}
    if cls:
        y += p.legend(PAD + 18, y, [(color[c], s) for c, s in cls.items()] if few else [(C[0], f"задания, условий: {len(cls)}")], INNER - 36) + 4
    lim = float(np.percentile(np.maximum(np.abs(ex["lo"]), np.abs(ex["hi"])), 99)) or 1.0
    ch = 74 if n > 2 else 120

    def draw(ax):
        for i in range(n):
            ax.fill_between(ex["t"] / 60, np.clip(ex["lo"][:, i], -lim, lim) / lim / 2.15 - i, np.clip(ex["hi"][:, i], -lim, lim) / lim / 2.15 - i, color="#3c444d", lw=0.4)
        for a, b, _, c in ex["segs"]:
            ax.axvspan(a / 60, b / 60, color=color[c], alpha=0.16, lw=0)
        for b in ex["breaks"]:
            ax.axvline(b / 60, color=POOR, lw=1.2)
        _minutes(ax, 0, ex["len"] / 60)
        ax.set_ylim(-n + 0.45, 0.55)
        ax.grid(False)
        ax.set_yticks([-i for i in range(n)], [s if len(s) < 9 else s[:8] + "…" for s in ex["names"]])
    p.axes(PAD + 78, y + 4, INNER - 112, ch * n, draw)
    y += ch * n + 40
    if sp := ex.get("spec"):
        t, f, P = sp
        lo, hi = np.nanquantile(P, [0.05, 0.985])
        y += p.text(PAD + 18, y, f"Спектрограмма, среднее по каналам: светлое — {nf(lo, 0)} дБ, тёмное — {nf(hi, 0)} дБ; пробел — разрыв", 10.5, TX3, w=INNER - 36)

        def gram(ax):
            ax.imshow(P, origin="lower", aspect="auto", extent=(t[0] / 60, t[-1] / 60, f[0], f[-1]), cmap="magma_r", vmin=lo, vmax=hi, interpolation="nearest")
            ax.grid(False)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} Гц"))
            _minutes(ax, 0, ex["len"] / 60)
        p.axes(PAD + 78, y + 6, INNER - 112, 150, gram)
        y += 150 + 42
    if sg := ex.get("sig"):
        k = sg["rows"]
        y += p.text(PAD + 18, y, "Качество по времени", 10.5, TX3, w=INNER - 36)
        y += p.legend(PAD + 18, y, [(GOOD, "хорошо"), ("#e0a526", "помехи"), (POOR, "нет контакта"), ("#c4c4be", "разрыв, не оценивается")], INNER - 36)

        def heat(ax):
            for i, (_, spans) in enumerate(k):
                ax.broken_barh([(a / 60, (b - a) / 60) for a, b, _ in spans], (i - 0.36, 0.72), facecolors=[c for *_, c in spans])
            ax.grid(False)
            ax.set_ylim(len(k) - 0.5, -0.5)
            ax.set_yticks(range(len(k)), [n if len(n) < 9 else n[:8] + "…" for n, _ in k])
            _minutes(ax, 0, ex["len"] / 60)
        p.axes(PAD + 78, y + 4, INNER - 112, 26 * len(k), heat)
        y += 26 * len(k) + 40
    p.box(PAD, y0, INNER, y - y0)
    p.y = y + GAP


def _usable(p: Page, r: dict, ex: dict) -> None:
    p.section("Пригодные и исключённые испытания")
    y0, e = p.y, r.get("epochs")
    y = y0 + 14
    if ex.get("tasks") is not None:
        s = f"Заданий в записи: {ex['tasks']}. " + (f"Прервано паузой или потерей связи: {ex['broken']}." if ex["broken"] else "Прерванных нет.")
        n = (r.get("mi") or {}).get("n")
        y += p.text(PAD + 20, y, s + (f" Пригодны: {words(r)['a']} {n['move']}, {words(r)['b']} {n['rest']}." if n else ""), 11.5, TX, w=INNER - 40) + 6
    if e and e["total"]:
        unit = "стимулов" if r["method"] == "erp" or r.get("sync") else "окон"
        y += p.text(PAD + 20, y, f"Пригодно {unit}: {e['clean']} из {e['total']} ({nf(100 * e['clean'] / e['total'], 0)} %). Исключено: {e['rejected']}.", 11.5, TX, w=INNER - 40) + 6
        why = list((e.get("reasons") or {}).items())
        parts = [(GOOD, "пригодно", e["clean"]), *((c, k, n) for (k, n), c in zip(why, [C[1], C[3], C[2], C[4], C[5], TX3] * 3))]
        tot = sum(q[2] for q in parts) or 1  # у «лампы» одно окно может иметь несколько причин
        x = PAD + 20
        for c, _, n in parts:
            p.rect(x, y, (INNER - 40) * n / tot, 18, c)
            x += (INNER - 40) * n / tot
        y += 26
        y += p.legend(PAD + 20, y, [(c, f"{k} — {n}") for c, k, n in parts], INNER - 40)
        if sum(q[2] for q in parts) > e["total"]:
            y += p.text(PAD + 20, y, "Одно окно может иметь несколько причин, поэтому их сумма больше числа исключённых окон.", 10.5, TX3, w=INNER - 40)
    elif ok := r.get("rr_ok"):
        y += p.text(PAD + 20, y, f"Интервалов между ударами: {len(ok)}. Пригодно: {sum(ok)}. Исключено: {len(ok) - sum(ok)}.", 11.5, TX, w=INNER - 40)
    elif any(q.get("n") for q in r.get("pairs") or []):
        y += p.text(PAD + 20, y, "Чистых испытаний по парам: " + "; ".join(f"{q['title']} — {q['n']['on']} и {q['n']['off']}" for q in r["pairs"] if q.get("n")) + ".", 11.5, TX, w=INNER - 40)
    else:
        y += p.text(PAD + 20, y, "Этот метод не делит запись на окна и не исключает их по помехам: учитываются задания без разрывов связи." if r["metrics"] else "Окна не отбирались: данных для расчёта не хватило.", 11.5, TX2, w=INNER - 40)
    p.box(PAD, y0, INNER, y - y0 + 16)
    p.y = y + 16 + GAP


# ---------------------------------------------------------------- файл
@contextmanager
def _axis_text():
    """Подписи осей и делений переводятся там, где matplotlib их ставит; текст страницы уже переведён при переносе строк."""
    was = Text.set_text
    if i18n.language() != i18n.SOURCE:
        Text.set_text = lambda self, s: was(self, i18n.tr(s) if isinstance(s, str) else s)
    try:
        yield
    finally:
        Text.set_text = was


def draw(sid: str, fmt: str = "png", who: str | None = None) -> bytes:
    """Картинка по отчёту активного профиля; отчёт считается, если его ещё нет."""
    who = who or profiles.shown_name(config.ACTIVE_PROFILE_ID)
    r = A.analyse(sid)
    try:
        ex = {**extras(sid, r), "fs": float(storage.open_session(sid).meta["fs"])}
    except Exception as e:  # отчёт важнее кривых
        ex = {"error": type(e).__name__}
    buf = io.BytesIO()
    i18n_server.protect_own()
    i18n.protect(who)
    with matplotlib.rc_context(RC), _axis_text():
        f = build(r, ex, who)
        if fmt == "pdf":
            f.savefig(buf, format="pdf", facecolor=BG, metadata={"Title": i18n.tr(r["title"]), "Creator": "EEG Studio"})
        else:
            f.savefig(buf, format="png", dpi=DPI * SCALE, facecolor=BG, metadata={MARK.decode(): stamp(r["digest"], who), "Software": "EEG Studio"})
    return buf.getvalue()


def write(data: bytes, out: Path) -> None:
    """Атомарно: рядом лежит либо прежнее изображение, либо новое целиком."""
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        for i in range(20):
            try:
                tmp.replace(out)
                return
            except PermissionError:  # Windows: прежний файл сейчас читают
                if i == 19:
                    raise
                time.sleep(0.1)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv: list[str]) -> int:
    pid, sid, fmt, out = argv
    meta = config.PROFILES_DIR / pid / "sessions" / sid / "meta.json"
    if not meta.is_file():
        print("запись не найдена")
        return 3
    who = profiles.shown_name(pid)
    profiles.apply_paths(pid)  # после shown_name: он возвращает пути участника, выбранного в студии
    try:
        data = draw(sid, fmt, who)
    except A.AnalysisError as e:
        print(str(e))
        return 3
    if not meta.is_file():  # пока рисовали, запись удалили
        print("запись удалена")
        return 3
    write(data, Path(out))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv[1:]))
