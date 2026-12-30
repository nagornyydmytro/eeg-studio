"""P4: регрессия непрерывной цели (громкость/курсор) по EEG. Данные — сеансы слежения (tracking_lab): цель задаётся инструкцией.

Метрики на НЕЗАВИСИМОМ сеансе (последний по времени; при одном сеансе — отдельные блоки, и это явно помечается как не независимая оценка):
MAE/RMSE относительно диапазона, корреляция, R² относительно константы, направление изменения, ошибка в конце блока, лаг, ложные движения
в покое. Базовые уровни: константа, последнее истинное значение (ссылка, использует правду), только время в блоке. R²<=0 или нет
выигрыша над базовыми уровнями — no-go для непрерывного управления; запасной дискретный вариант оценивается отдельно."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field

import numpy as np
from scipy import signal as sps
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config, profiles, storage, studies
from ..dsp import FilterConfig, detect_artifacts, filter_offline_segments
from . import dataset as ds
from .dataset import VOICE_CUE_SKIP_S
from .models import BandPower

RANGE = 2.0  # значения в [-1, 1]
REST_THR = 0.25  # |предсказание| выше порога в покое — «ложное движение»
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
MODEL_VERSION = 1


@dataclass
class RegSet:
    F: np.ndarray  # (n, features)
    Y: np.ndarray  # (n, dims) цель в конце окна
    block: np.ndarray  # (n,) id блока "sid:b"
    sessions: np.ndarray
    t_in_block: np.ndarray
    rest: np.ndarray  # окно покоя (цель 0)
    t_end: np.ndarray  # время конца окна, с от начала записи
    artifact: np.ndarray
    fs: float
    win_s: float
    step_s: float
    dims: int
    source_kind: str
    positions: list
    unit: str
    session_order: list
    exp: dict
    dropped_gap: int = 0
    dropped_artifacts: int = 0
    notes: list = field(default_factory=list)


def _tracking_events(reader):
    tt, xy, segs, starts = [], [], [], {}
    for e in ds.iter_events(reader, ("target_update", "segment_start", "segment_end")):
        k = e.get("kind")
        if k == "target_update":
            p = e.get("payload") or {}
            tt.append(int(e["sample"]))
            xy.append((float(p.get("x", 0.0)), float(p.get("y", 0.0))))
        elif e.get("phase") in ("track", "rest"):
            key = (e.get("trial"), e["phase"])
            if k == "segment_start":
                starts[key] = int(e["sample"])
            elif key in starts:
                segs.append({"phase": e["phase"], "trial": e.get("trial"), "a": starts.pop(key), "b": int(e["sample"])})
    return np.array(tt, dtype=np.int64), np.array(xy, dtype=float).reshape(-1, 2), segs


def build_dataset(session_ids: list[str], win_s: float = 1.0, step_s: float = 0.25, lag_s: float = 0.0, filt: FilterConfig | None = None,
                  reject_artifacts: bool = True) -> RegSet:
    filt = filt or FilterConfig()
    F, Y, B, S, TB, R, TE, A = [], [], [], [], [], [], [], []
    kinds, exps, metas = set(), [], []
    fs0 = unit = None
    positions: list = []
    dims = None
    dgap = 0
    for sid in session_ids:
        if not profiles.profile_owns_session(sid):
            raise ValueError(f"Сессия {sid} не принадлежит активному профилю")
        rd = storage.open_session(sid)
        meta = dict(rd.meta)
        exp = meta.get("experiment") or {}
        if exp.get("task_kind") != "tracking":
            raise ValueError(f"Сессия {sid} не является записью слежения (непрерывная цель)")
        metas.append(meta)
        exps.append(exp)
        kinds.add(meta.get("source_kind", "unknown"))
        if len(kinds) > 1:
            raise ValueError(f"Нельзя смешивать источники данных: {sorted(kinds)}")
        if len({e.get("study_id") for e in exps}) > 1 or len({e.get("spec_digest") for e in exps}) > 1:
            raise ValueError("Нельзя смешивать разные исследования или версии спецификации")
        if len({bool(e.get("closed_loop")) for e in exps}) > 1:
            raise ValueError("Нельзя смешивать записи с обратной связью (замкнутый контур) и без неё")
        d = int(exp["tracking"]["dims"])
        dims = d if dims is None else dims
        if d != dims:
            raise ValueError("Разное число осей в сеансах")
        fs = float(meta["fs"])
        pos = list(meta.get("positions", []))
        if fs0 is None:
            fs0, unit, positions = fs, meta.get("unit", ""), pos
        elif abs(fs - fs0) > 1e-6 or pos != positions or meta.get("unit", "") != unit:
            raise ValueError(f"Сессию {sid} нельзя объединять: различаются частота, электроды или единицы")
        raw = rd.read().astype(np.float64)
        if raw.shape[0] == 0:
            continue
        tt, xy, segs = _tracking_events(rd)
        if len(tt) == 0:
            continue
        gaps, _ = storage.load_gaps(sid)
        gap_at = np.array(sorted(set(storage.segment_bounds(sid)) | {int(g["sample"]) for g in gaps}), dtype=np.int64)
        flt = filter_offline_segments(raw, fs, filt, gap_at)
        art = detect_artifacts(flt, fs, 0.5)
        blk = max(1, int(0.5 * fs))
        w, st = int(win_s * fs), max(1, int(step_s * fs))
        lag = int(lag_s * fs)
        for sg in segs:
            skip = max(0.5, VOICE_CUE_SKIP_S) if (exp.get("overrides") or {}).get("voice_cues") else 0.5  # озвучка подсказки не попадает в окна
            pos0 = sg["a"] + int(skip * fs)  # первые 0.5 с блока (переходный процесс) не используются
            while pos0 + w <= sg["b"]:
                if len(gap_at) and np.searchsorted(gap_at, pos0, side="right") != np.searchsorted(gap_at, pos0 + w, side="left"):
                    dgap += 1
                    pos0 += st
                    continue
                if sg["phase"] == "track":
                    i = np.searchsorted(tt, pos0 + w - lag, side="right") - 1
                    if i < 0:
                        pos0 += st
                        continue
                    y = xy[i]
                else:
                    y = np.zeros(2)
                F.append(flt[pos0:pos0 + w].T.astype(np.float32))
                Y.append(y[:dims])
                B.append(f"{sid}:{sg['trial']}")
                S.append(sid)
                TB.append((pos0 + w - sg["a"]) / fs)
                R.append(sg["phase"] == "rest")
                TE.append((pos0 + w) / fs)
                i0, i1 = pos0 // blk, -(-(pos0 + w) // blk)
                A.append(bool(len(art) and art[i0:i1].any()))
                pos0 += st
    if not F:
        raise ValueError("Нет размеченных окон слежения")
    X = np.stack(F)
    bp = BandPower(fs=fs0)
    feats = bp.transform(X)
    A = np.array(A)
    keep = ~A if reject_artifacts else np.ones(len(A), bool)
    order = sorted(set(session_ids), key=lambda x: [m["started"] for m in metas if m["id"] == x][0])
    return RegSet(F=feats[keep], Y=np.array(Y)[keep], block=np.array(B)[keep], sessions=np.array(S)[keep], t_in_block=np.array(TB)[keep],
                  rest=np.array(R)[keep], t_end=np.array(TE)[keep], artifact=A[keep], fs=fs0, win_s=win_s, step_s=step_s, dims=dims, source_kind=kinds.pop(),
                  positions=positions, unit=unit, session_order=order, exp=exps[0], dropped_gap=dgap, dropped_artifacts=int(A.sum()) if reject_artifacts else 0)


# ---------------------------------------------------------------- модели

def kalman_smooth(pred: np.ndarray, blocks: np.ndarray, q: float = 0.02, r: float = 0.25) -> np.ndarray:
    """Одномерный фильтр Калмана «случайное блуждание» отдельно по блокам и осям (каузальный: только прошлое)."""
    out = np.empty_like(pred)
    for b in np.unique(blocks):
        idx = np.where(blocks == b)[0]
        for d in range(pred.shape[1]):
            x, p = pred[idx[0], d], 1.0
            for j in idx:
                p += q
                k = p / (p + r)
                x = x + k * (pred[j, d] - x)
                p = (1 - k) * p
                out[j, d] = x
    return out


class _Reg:
    """Обёртка: predict всегда (n, dims), даже для одной оси."""

    def __init__(self, m):
        self.m = m

    def predict(self, X):
        return np.asarray(self.m.predict(X)).reshape(len(X), -1)


def _fit(F, Y, groups, alphas=ALPHAS):
    """Ridge с выбором alpha по группированной кросс-валидации ТОЛЬКО на обучающих данных."""
    ug = np.unique(groups)
    best, best_err = alphas[0], float("inf")
    if len(ug) >= 3:
        folds = np.array_split(ug, min(4, len(ug)))
        for a in alphas:
            err = []
            for fo in folds:
                te = np.isin(groups, fo)
                if te.all() or not te.any():
                    continue
                m = _Reg(make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(F[~te], Y[~te]))
                err.append(float(np.mean((m.predict(F[te]) - Y[te]) ** 2)))
            if err and np.mean(err) < best_err:
                best, best_err = a, float(np.mean(err))
    return _Reg(make_pipeline(StandardScaler(), Ridge(alpha=best)).fit(F, Y)), best


def _metrics(Y, P, blocks, rest, t_in_block, step_s):
    track = ~rest
    y, p = Y[track], P[track]
    mae = float(np.mean(np.abs(p - y)) / RANGE)
    rmse = float(np.sqrt(np.mean((p - y) ** 2)) / RANGE)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean(0)) ** 2)) or 1e-12
    r2 = 1.0 - ss_res / ss_tot
    corr = [float(np.corrcoef(y[:, d], p[:, d])[0, 1]) if np.std(p[:, d]) > 0 and np.std(y[:, d]) > 0 else 0.0 for d in range(y.shape[1])]
    # направление изменения за ~1 с
    lagw = max(1, int(round(1.0 / step_s)))
    ok = n = 0
    ends = []
    bl = blocks[track]
    for b in np.unique(bl):
        ix = np.where(bl == b)[0]
        if len(ix) > lagw:
            dy = y[ix][lagw:] - y[ix][:-lagw]
            dp = p[ix][lagw:] - p[ix][:-lagw]
            m = np.abs(dy).max(1) > 0.15
            ok += int((np.sign(dy[m]) == np.sign(dp[m])).all(1).sum()) if m.any() else 0
            n += int(m.sum())
        ends.append(float(np.mean(np.abs(p[ix[-1]] - y[ix[-1]])) / RANGE))
    # лаг по кросс-корреляции (первая ось)
    lag_s = None
    if len(y) > 20 and np.std(y[:, 0]) > 0 and np.std(p[:, 0]) > 0:
        a, b = y[:, 0] - y[:, 0].mean(), p[:, 0] - p[:, 0].mean()
        cc = sps.correlate(b, a, mode="full")
        lags = sps.correlation_lags(len(b), len(a))
        sel = np.abs(lags) <= int(5.0 / step_s)
        lag_s = float(lags[sel][np.argmax(cc[sel])] * step_s)
    fm = None
    if rest.any():
        fp = np.abs(P[rest]).max(1) > REST_THR
        fm = {"false_rate": float(fp.mean()), "per_min": float(fp.sum() / (rest.sum() * step_s / 60.0))}
    return {"mae_rel": mae, "rmse_rel": rmse, "r2": r2, "pearson": corr, "directional_accuracy": (ok / n if n else None), "directional_n": n,
            "endpoint_error_rel": float(np.mean(ends)) if ends else None, "lag_s": lag_s, "false_moves_at_rest": fm, "n_windows": int(track.sum())}


def _boot_r2_gain(Y, P_model, P_base, rest, blocks, n_boot=300, seed=0):
    """Доверительный интервал (по блокам) для выигрыша R² над базовым уровнем: 1 - SSE_model/SSE_base."""
    rng = np.random.default_rng(seed)
    track = ~rest
    y, pm, pb, bl = Y[track], P_model[track], P_base[track], blocks[track]
    ub = np.unique(bl)
    if len(ub) < 3:
        return None
    gains = []
    for _ in range(n_boot):
        pick = rng.choice(ub, size=len(ub), replace=True)
        ix = np.concatenate([np.where(bl == b)[0] for b in pick])
        sm, sb = np.sum((y[ix] - pm[ix]) ** 2), np.sum((y[ix] - pb[ix]) ** 2) or 1e-12
        gains.append(1 - sm / sb)
    return [float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))]


def _split(ws: RegSet):
    order = ws.session_order
    if len(order) >= 2:
        te = ws.sessions == order[-1]
        return ~te, te, f"независимый сеанс {order[-1]}", True
    ub = sorted(set(ws.block.tolist()))
    k = max(1, int(len(ub) * 0.7))
    te = np.isin(ws.block, ub[k:])
    return ~te, te, "отдельные блоки одного сеанса (НЕ независимая оценка по сеансам)", False


def train_eval(session_ids: list[str], win_s: float = 1.0, step_s: float = 0.25, lag_s: float = 0.0, seed: int = 0) -> dict:
    ws = build_dataset(session_ids, win_s, step_s, lag_s)
    tr, te, split_desc, independent = _split(ws)
    if tr.sum() < 20 or te.sum() < 10:
        raise ValueError("Недостаточно окон для обучения и независимой оценки")
    notes = []
    if ws.source_kind == "simulator":
        notes.append("Данные синтетические: качество ничего не говорит о реальном EEG.")
    if not independent:
        notes.append("Один сеанс: оценка не независима по сеансам.")
    model, alpha = _fit(ws.F[tr], ws.Y[tr], ws.block[tr])
    raw_pred = np.clip(model.predict(ws.F[te]), -1, 1)
    sm = kalman_smooth(raw_pred, ws.block[te])
    Yt, Rt, Bt, Tt = ws.Y[te], ws.rest[te], ws.block[te], ws.t_in_block[te]
    const = np.tile(ws.Y[tr][~ws.rest[tr]].mean(0), (te.sum(), 1))
    # только время в блоке (без EEG): ridge на гладких функциях времени
    tf = lambda t: np.c_[t, t ** 2, np.sin(t), np.cos(t)]
    tm = _Reg(make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(tf(ws.t_in_block[tr]), ws.Y[tr]))
    time_only = np.clip(tm.predict(tf(Tt)), -1, 1)
    # последнее истинное значение: ссылка (использует правду, для управления недоступна)
    last = np.vstack([Yt[:1], Yt[:-1]]) if len(Yt) else Yt
    out = {"ridge_bp": _metrics(Yt, raw_pred, Bt, Rt, Tt, step_s), "ridge_bp_kalman": _metrics(Yt, sm, Bt, Rt, Tt, step_s),
           "baseline_constant": _metrics(Yt, const, Bt, Rt, Tt, step_s), "baseline_time_only": _metrics(Yt, time_only, Bt, Rt, Tt, step_s),
           "reference_last_value": _metrics(Yt, last, Bt, Rt, Tt, step_s)}
    # выбор сглаживания — только на обучающей части, тест для выбора не используется
    raw_tr = np.clip(model.predict(ws.F[tr]), -1, 1)
    sm_tr = kalman_smooth(raw_tr, ws.block[tr])
    mae_raw = float(np.mean(np.abs(ws.Y[tr] - raw_tr)))
    mae_k = float(np.mean(np.abs(ws.Y[tr] - sm_tr)))
    best_name = "ridge_bp_kalman" if mae_k <= mae_raw else "ridge_bp"
    P_best = sm if best_name == "ridge_bp_kalman" else raw_pred
    ci_const = _boot_r2_gain(Yt, P_best, const, Rt, Bt, seed=seed)
    ci_time = _boot_r2_gain(Yt, P_best, time_only, Rt, Bt, seed=seed)
    b = out[best_name]
    go = bool(b["r2"] > 0 and b["mae_rel"] < out["baseline_constant"]["mae_rel"] and b["mae_rel"] < out["baseline_time_only"]["mae_rel"]
              and ci_const is not None and ci_const[0] > 0 and ci_time is not None and ci_time[0] > 0)
    verdict = {"go": go, "reason": ("R² > 0, выигрыш над константой и над «только время», нижняя граница 95% ДИ > 0" if go else
                                    "no-go для непрерывного управления: R² ≤ 0 или нет доверенного выигрыша над базовыми уровнями"),
               "r2_gain_vs_constant_ci95": ci_const, "r2_gain_vs_time_only_ci95": ci_time}
    fallback = discrete_fallback(ws, tr, te)
    mid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    config.ensure_dirs()
    d = config.MODELS_DIR / mid
    d.mkdir(parents=True, exist_ok=True)
    final, _ = _fit(ws.F, ws.Y, ws.block, (alpha,))  # финальная модель — на всех данных, alpha выбран без теста
    meta = {"id": mid, "version": MODEL_VERSION, "created": time.time(), "task": "regression", "algorithm": best_name, "algorithm_name": "Ridge по мощности диапазонов" + (" + Калман" if best_name.endswith("kalman") else ""),
            "classes": [], "class_set": [], "win_s": win_s, "step_s": step_s, "fs": ws.fs, "positions": ws.positions, "filter": FilterConfig().as_dict(), "unit": ws.unit,
            "source_kind": ws.source_kind, "sessions": session_ids, "label": "СИНТЕТИКА" if ws.source_kind == "simulator" else ws.source_kind, "profile_id": config.ACTIVE_PROFILE_ID,
            "study_id": ws.exp.get("study_id"), "label_method": ws.exp.get("label_method"), "label_source": ws.exp.get("label_source"), "spec_digest": ws.exp.get("spec_digest"),
            "spec_version": ws.exp.get("spec_version"), "direction": "control", "dims": ws.dims, "alpha": alpha, "paradigm": "tracking", "task_kind": "tracking",
            "validated": False, "practical_ready": False, "validation_notes": ["регрессионные модели не проходят практическую валидацию без реального EEG и замкнутых испытаний"]}
    from . import trust
    trust.save({"model": final, "meta": meta, "kalman": {"q": 0.02, "r": 0.25}}, d / "model.joblib")
    result = {**meta, "split": split_desc, "independent": independent, "metrics": out, "best": best_name, "verdict": verdict, "discrete_fallback": fallback, "warnings": notes,
              "selection": {"criterion": "MAE на обучающей части", "test_used": False, "train_mae_raw": mae_raw, "train_mae_kalman": mae_k},
              "data": {"windows": int(len(ws.Y)), "train": int(tr.sum()), "test": int(te.sum()), "dropped_gap_windows": ws.dropped_gap, "dropped_artifacts": ws.dropped_artifacts}}
    (d / "result.json").write_text(json.dumps(result, ensure_ascii=False, default=lambda o: None if o != o else float(o)), "utf-8")
    return result


def discrete_fallback(ws: RegSet, tr, te) -> dict:
    """Запасной дискретный вариант: знак цели по первой оси (отрицательно / ноль / положительно), balanced accuracy на тех же окнах."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import balanced_accuracy_score
    q = lambda y: np.where(y[:, 0] < -0.33, "neg", np.where(y[:, 0] > 0.33, "pos", "zero"))
    ytr, yte = q(ws.Y[tr]), q(ws.Y[te])
    if len(set(ytr)) < 2 or len(set(yte)) < 2:
        return {"status": "NOT_TESTED", "reason": "недостаточно классов"}
    m = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(ws.F[tr], ytr)
    return {"status": "ok", "balanced_accuracy": float(balanced_accuracy_score(yte, m.predict(ws.F[te]))), "chance": 1.0 / len(set(ytr)),
            "note": "оценивается отдельно от регрессии; это дискретная команда, а не плавное управление"}


class RealtimeRegressor:
    """Онлайн-предсказание цели по последним отфильтрованным отсчётам: на вход ТОЛЬКО сигнал."""

    def __init__(self, model_id: str):
        from . import trust
        b = trust.load(config.MODELS_DIR / model_id / "model.joblib")
        self.model, self.meta, self.model_id = b["model"], b["meta"], model_id
        self.win = int(self.meta["win_s"] * self.meta["fs"])
        self.dims = int(self.meta["dims"])
        self.state = None
        self.classes: list = []

    @property
    def label(self) -> str:
        return self.meta.get("label", "")

    def predict(self, filtered_tail: np.ndarray):
        if filtered_tail.shape[0] < self.win:
            return None
        x = filtered_tail[-self.win:].T[None].astype(np.float32)
        f = BandPower(fs=self.meta["fs"]).transform(x)
        p = np.clip(self.model.predict(f)[0], -1, 1)
        if str(self.meta.get("algorithm", "")).endswith("kalman"):
            q, r = 0.02, 0.25
            if self.state is None:
                self.state = {"x": np.asarray(p, dtype=float), "p": np.ones(len(p))}
            st = self.state
            st["p"] = st["p"] + q
            k = st["p"] / (st["p"] + r)
            st["x"] = st["x"] + k * (np.asarray(p, dtype=float) - st["x"])
            st["p"] = (1 - k) * st["p"]
            return [float(v) for v in st["x"]]
        self.state = np.asarray(p, dtype=float)
        return [float(v) for v in self.state]
