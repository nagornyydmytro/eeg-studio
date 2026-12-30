"""P6: TRF (временная функция отклика) — линейная связь огибающей звука и EEG с запаздываниями, ridge. Метрики на независимой части:
корреляция Пирсона предсказанной и настоящей огибающей. Контроли: перемешанный по времени звук (циклический сдвиг), «только время» (без EEG),
перестановочный p. Синтетика помечается и не является научным результатом."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


def lag_matrix(X: np.ndarray, lags: list[int]) -> np.ndarray:
    """X (T, ch) -> (T, ch*len(lags)); отсчёт t использует X[t-lag]."""
    T, ch = X.shape
    out = np.zeros((T, ch * len(lags)), dtype=np.float64)
    for j, L in enumerate(lags):
        if L >= 0:
            out[L:, j * ch:(j + 1) * ch] = X[:T - L] if L else X
        else:
            out[:T + L, j * ch:(j + 1) * ch] = X[-L:]
    return out


def _blocks(n: int, k: int) -> list[slice]:
    e = np.linspace(0, n, k + 1).astype(int)
    return [slice(e[i], e[i + 1]) for i in range(k)]


def fit_predict_trf(eeg: np.ndarray, env: np.ndarray, fs: float, tmin: float = 0.0, tmax: float = 0.3, alphas=(1e1, 1e2, 1e3, 1e4), n_blocks: int = 5, seed: int = 0) -> dict:
    """Backward-модель: восстанавливаем огибающую по EEG с запаздываниями. Кросс-валидация по непрерывным блокам (без перемешивания во времени)."""
    n = min(len(eeg), len(env))
    # нормировка по первой половине ряда: тестовые блоки не задают среднее и разброс целиком
    cut = max(8, n // 2)
    X = (eeg[:n] - eeg[:cut].mean(0)) / (eeg[:cut].std(0) + 1e-9)
    y = (env[:n] - env[:cut].mean()) / (env[:cut].std() + 1e-9)
    lags = list(range(int(round(tmin * fs)), int(round(tmax * fs)) + 1))
    Z = lag_matrix(X, [-L for L in lags])  # обратная модель: звук в момент t восстанавливается по EEG в t+L (отклик позже звука)
    bl = _blocks(n, n_blocks)
    best_a, best = alphas[0], -9.0
    gap = int(1.0 * fs)  # зазор между обучением и тестом: соседние отсчёты автокоррелированы

    def folds():
        for b in bl:
            te = np.zeros(n, bool); te[b] = True
            tr = ~te
            lo, hi = max(0, b.start - gap), min(n, b.stop + gap)
            tr[lo:hi] = False
            yield tr, te

    # alpha выбирается на внутренних блоках первой половины, итог сообщается по второй
    half = max(8, n // 2)
    for a in alphas:
        rs = []
        for tr, te in folds():
            te_in = te.copy(); te_in[half:] = False
            tr_in = tr.copy(); tr_in[half:] = False
            if te_in.sum() < 4 or tr_in.sum() < 8:
                continue
            m = Ridge(alpha=a).fit(Z[tr_in], y[tr_in])
            p = m.predict(Z[te_in])
            rs.append(np.corrcoef(p, y[te_in])[0, 1] if np.std(p) > 0 else 0.0)
        if rs and np.mean(rs) > best:
            best_a, best = a, float(np.mean(rs))
    pred = np.zeros(n)
    for tr, te in folds():
        te_out = te.copy(); te_out[:half] = False
        tr_out = tr.copy(); tr_out[half:] = False
        if te_out.sum() < 2 or tr_out.sum() < 8:
            continue
        pred[te_out] = Ridge(alpha=best_a).fit(Z[tr_out], y[tr_out]).predict(Z[te_out])
    if not np.any(pred[half:]):
        for tr, te in folds():
            pred[te] = Ridge(alpha=best_a).fit(Z[tr], y[tr]).predict(Z[te])
    scored = slice(half, n) if np.any(pred[half:]) else slice(0, n)
    r = float(np.corrcoef(pred[scored], y[scored])[0, 1]) if np.std(pred[scored]) > 0 else 0.0
    per_block = [float(np.corrcoef(pred[b], y[b])[0, 1]) if np.std(pred[b]) > 0 else 0.0 for b in bl if b.start >= (half if scored.start else 0)]
    # контроль 1: циклический сдвиг звука относительно EEG (разрушает совпадение по времени, сохраняет автокорреляцию)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(40):
        sh = int(rng.integers(int(5 * fs), max(int(5 * fs) + 1, n - int(5 * fs))))
        ys = np.roll(y, sh)
        pr = np.zeros(n)
        for tr, te in folds():
            pr[te] = Ridge(alpha=best_a).fit(Z[tr], ys[tr]).predict(Z[te])
        null.append(float(np.corrcoef(pr[scored], ys[scored])[0, 1]) if np.std(pr[scored]) > 0 else 0.0)
    p = (1 + sum(v >= r for v in null)) / (1 + len(null))
    # контроль 2: «только время» — признаки времени без EEG
    tt = np.arange(n) / fs
    Zt = np.c_[np.sin(2 * np.pi * tt / 7), np.cos(2 * np.pi * tt / 7), tt / tt.max()]
    pt = np.zeros(n)
    for tr, te in folds():
        pt[te] = Ridge(alpha=1.0).fit(Zt[tr], y[tr]).predict(Zt[te])
    r_time = float(np.corrcoef(pt[scored], y[scored])[0, 1]) if np.std(pt[scored]) > 0 else 0.0
    return {"pearson": r, "pearson_per_block": per_block, "alpha": best_a, "lags_s": [tmin, tmax], "controls": {"shifted_audio_mean": float(np.mean(null)), "shifted_audio_p95": float(np.percentile(null, 95)),
            "time_only": r_time}, "permutation_p": float(p), "supported": bool(p < 0.05 and r > r_time and r > float(np.percentile(null, 95)) and min(per_block) > -0.05), "n_samples": n}


def downsample_eeg(eeg: np.ndarray, fs: float, env_hz: float) -> np.ndarray:
    """Антиалиасинг перед прореживанием: иначе 40 Гц при 500→50 становится ложным пиком 10 Гц."""
    from scipy.signal import butter, sosfiltfilt
    x = np.asarray(eeg, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    nyq = env_hz / 2.0
    hi = min(nyq * 0.9, fs / 2.0 - 1.0)
    if hi <= 1.0 or fs <= env_hz:
        step = max(1, int(round(fs / env_hz)))
        return x[::step]
    sos = butter(4, hi, btype="low", fs=fs, output="sos")
    y = sosfiltfilt(sos, x, axis=0)
    step = max(1, int(round(fs / env_hz)))
    return y[::step]


def session_envelope_and_eeg(session_id: str, env_hz: float = 50.0, filt=None):
    """EEG сеанса прослушивания и огибающая звука, восстановленная по спецификациям классов и меткам начала. Только слышимый интервал (cue)."""
    from .. import stimuli as ST, storage
    from ..dsp import FilterConfig, filter_offline
    from . import dataset as ds
    rd = storage.open_session(session_id)
    meta = rd.meta
    exp = meta.get("experiment") or {}
    from .. import studies
    cls = studies.class_glyphs(exp)
    fs = float(meta["fs"])
    raw = rd.read().astype("float64")
    from ..storage import segment_bounds
    bounds = segment_bounds(session_id)
    if bounds:
        from ..dsp import filter_offline_segments
        flt = filter_offline_segments(raw, fs, filt or FilterConfig(), np.asarray(bounds, dtype=np.int64))
    else:
        flt = filter_offline(raw, fs, filt or FilterConfig())
    eeg = downsample_eeg(flt, fs, env_hz)
    step = int(round(fs / env_hz))
    env = np.zeros(len(eeg))
    sr = 22050
    n_ev = 0
    for e in ds.iter_events(rd, ("segment_start",)):
        sp = cls.get(e.get("class_id") or "")
        if e.get("phase") != "cue" or not sp or ":" not in sp:
            continue
        k = ST.parse(sp)
        if k.kind not in ("tone", "rhythm", "melody"):
            continue
        ev = ST.envelope(ST.render_audio(sp, sr), sr, env_hz)
        a = int(e["sample"]) // step
        b = min(len(env), a + len(ev))
        env[a:b] = ev[:b - a]
        n_ev += 1
    if n_ev == 0:
        raise ValueError("в записи нет прослушиваемых звуковых стимулов")
    return eeg, env, env_hz, meta.get("source_kind", "unknown"), n_ev


def trf_sessions(session_ids: list[str], **kw) -> dict:
    parts = [session_envelope_and_eeg(s) for s in session_ids]
    kinds = {p[3] for p in parts}
    if len(kinds) > 1:
        raise ValueError(f"Нельзя смешивать источники данных: {sorted(kinds)}")
    eeg = np.concatenate([p[0] for p in parts]); env = np.concatenate([p[1] for p in parts])
    r = fit_predict_trf(eeg, env, parts[0][2], **kw)
    kind = kinds.pop()
    r.update({"source_kind": kind, "label": "СИНТЕТИКА" if kind == "simulator" else kind, "n_stimuli": sum(p[4] for p in parts), "practical_ready": False,
              "note": "огибающая восстанавливается по меткам старта и спецификациям; реальная задержка звуковой карты не измерена до тестов на оборудовании",
              "warnings": (["Данные синтетические: результат не является научным."] if kind == "simulator" else [])})
    return r
