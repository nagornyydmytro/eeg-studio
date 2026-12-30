"""P5: декодирование зрительных стимулов. (а) поиск по эмбеддингам с невиденными идентичностями (Recall@k, медианный ранг), (б) геометрические
атрибуты (размер, положение, ориентация, яркость), (в) перенос восприятие → воображение, (г) одно испытание против усреднения.
Контроли: перемешанные соответствия, пустой/шумовой EEG, «без EEG» (априорный средний эмбеддинг) и перестановочный тест. Данные симулятора помечаются
СИНТЕТИКА и не являются научным результатом."""
from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from .. import stimuli, visual_lab
from . import dataset as ds
from .embeddings import LocalFeatureEncoder
from .models import BandPower


class VisualDecodeError(ValueError):
    pass


def _class_specs(session_ids: list[str]) -> dict[str, str]:
    """class_id -> спецификация стимула из метаданных первой сессии (все сессии должны иметь одинаковые классы)."""
    from .. import storage
    out = {}
    for sid in session_ids:
        exp = storage.open_session(sid).meta.get("experiment") or {}
        from .. import studies
        cl = studies.class_glyphs(exp)
        for k, v in cl.items():
            if out.setdefault(k, v) != v:
                raise VisualDecodeError("разные стимулы для одного класса в сессиях")
    return out


def trial_features(session_ids: list[str], win_s: float = 1.0, step_s: float = 0.5, task: dict | None = None):
    """Признаки по испытаниям: среднее признаков окон испытания. Возвращает (F, class_ids, trial_ids, sessions, source_kind, WindowSet)."""
    if not session_ids:
        raise VisualDecodeError("выберите записи")
    ws = ds.build_windows(session_ids, win_s=win_s, step_s=step_s, task=task)
    mask = ws.y != "none"
    ws = ws.subset(mask)
    if len(ws.y) == 0:
        raise VisualDecodeError("нет размеченных окон")
    f = BandPower(fs=ws.fs).transform(ws.X)
    tr = sorted(set(ws.groups.tolist()))
    F, C, T, S = [], [], [], []
    for t in tr:
        ix = ws.groups == t
        if ix.sum() == 0:
            continue
        F.append(f[ix].mean(0)); C.append(str(ws.y[ix][0])); T.append(t); S.append(str(ws.sessions[ix][0]))
    return np.array(F), np.array(C), np.array(T), np.array(S), ws.source_kind, ws


def _recall(sim: np.ndarray, true_idx: np.ndarray, k: int) -> float:
    order = np.argsort(-sim, axis=1)
    return float(np.mean([true_idx[i] in order[i, :k] for i in range(len(true_idx))]))


def _ranks(sim: np.ndarray, true_idx: np.ndarray) -> np.ndarray:
    order = np.argsort(-sim, axis=1)
    return np.array([int(np.where(order[i] == true_idx[i])[0][0]) + 1 for i in range(len(true_idx))])


def _boot_ci(vals: np.ndarray, groups: np.ndarray, stat, n=300, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    out = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug))
        ix = np.concatenate([np.where(groups == g)[0] for g in pick])
        out.append(stat(vals[ix]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def retrieval_eval(session_ids: list[str], asset_for_class: dict[str, str] | None = None, mode: str = "unseen_identity", seed: int = 0, n_perm: int = 200,
                   average_k: int = 1, encoder=None, win_s: float = 1.0, encoder_id: str = "local_features") -> dict:
    """EEG → эмбеддинг (Ridge) → поиск среди кандидатов ТЕСТОВЫХ ассетов, которых не было в обучении.
    asset_for_class: class_id -> asset_id (если None — процедурные стимулы из спецификаций протокола)."""
    F, C, T, S, kind, ws = trial_features(session_ids, win_s=win_s)
    specs = _class_specs(session_ids)
    amap = dict(asset_for_class or {})
    for cid in set(C.tolist()):
        if cid not in amap:
            sp = specs.get(cid)
            if not sp or ":" not in sp:
                raise VisualDecodeError(f"у класса {cid} нет стимула для эмбеддинга")
            amap[cid] = sp.split("=", 1)[1] if sp.startswith("asset:") else visual_lab.register_procedural(sp)["id"]
    aid = np.array([amap[c] for c in C])
    if encoder is None and encoder_id != "local_features":
        from .embeddings import get_encoder
        encoder = get_encoder(encoder_id)
    return retrieval_core(F, aid, T, kind, mode, seed, n_perm, average_k, encoder, extra={"win_s": win_s})


def retrieval_core(F, aid, T, kind: str, mode: str = "unseen_identity", seed: int = 0, n_perm: int = 200, average_k: int = 1, encoder=None, extra=None) -> dict:
    """Ядро поиска: F (n, признаки), aid (n,) ассет каждого испытания, T (n,) id испытаний (для бутстрэпа)."""
    assets = [visual_lab.get(a) for a in sorted(set(aid.tolist()))]
    sp = visual_lab.split(assets, mode, 0.34, seed)
    if sp["leaks"]:
        raise VisualDecodeError("утечка в разбиении: " + "; ".join(sp["leaks"]))
    enc = encoder or LocalFeatureEncoder()
    E_ = enc.encode_many(assets) if hasattr(enc, "encode_many") else np.stack([enc.encode(a) for a in assets])
    emb = {a["id"]: E_[i] for i, a in enumerate(assets)}
    te = np.isin(aid, sp["test"])
    tr = ~te
    if tr.sum() < 10 or te.sum() < 4 or len(set(aid[te])) < 2:
        raise VisualDecodeError("слишком мало испытаний или кандидатов в тесте")
    Y = np.stack([emb[a] for a in aid])
    model = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(F[tr], Y[tr])
    cand = sorted(set(aid[te]))
    cm = np.stack([emb[a] for a in cand])
    cm = cm / (np.linalg.norm(cm, axis=1, keepdims=True) + 1e-9)
    true_idx = np.array([cand.index(a) for a in aid[te]])
    Fte, grp = F[te], aid[te]  # испытания одного изображения зависимы: единица бутстрэпа - изображение
    if average_k > 1:  # усреднение признаков k испытаний одного ассета
        newF, newT = [], []
        for a in cand:
            ix = np.where(aid[te] == a)[0]
            for j in range(0, len(ix) - average_k + 1, average_k):
                newF.append(Fte[ix[j:j + average_k]].mean(0)); newT.append(a)
        if not newF:
            raise VisualDecodeError("недостаточно повторов для усреднения")
        Fte = np.array(newF)
        true_idx = np.array([cand.index(a) for a in newT])
        grp = np.array(newT)

    def sims(X):
        p = model.predict(X)
        p = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-9)
        return p @ cm.T

    sim = sims(Fte)
    k5 = min(5, len(cand))
    res = {"recall@1": _recall(sim, true_idx, 1), f"recall@{k5}": _recall(sim, true_idx, k5), "median_rank": float(np.median(_ranks(sim, true_idx))),
           "chance_recall@1": 1.0 / len(cand), "n_candidates": len(cand), "n_test_trials": int(len(true_idx))}
    hit1 = (np.argmax(sim, 1) == true_idx).astype(float)
    res["recall@1_ci95"] = _boot_ci(hit1, grp, np.mean, seed=seed)
    rng = np.random.default_rng(seed)
    controls = {}
    controls["shuffled_mapping"] = float(np.mean([_recall(sim[:, rng.permutation(len(cand))], true_idx, 1) for _ in range(100)]))  # соответствие ассетов перемешано
    controls["blank_eeg"] = _recall(sims(np.zeros_like(Fte) + F[tr].mean(0)), true_idx, 1)  # вход — среднее обучающих признаков (нет информации)
    controls["noise_eeg"] = float(np.mean([_recall(sims(rng.normal(F[tr].mean(0), F[tr].std(0) + 1e-9, size=Fte.shape)), true_idx, 1) for _ in range(5)]))
    prior = np.tile(cm.mean(0), (len(true_idx), 1)) + 1e-6 * rng.normal(size=(len(true_idx), cm.shape[1]))
    controls["no_eeg_prior"] = _recall(prior @ cm.T, true_idx, 1)
    perm = []
    tr_assets, tr_i = np.unique(aid[tr], return_inverse=True)
    Ya = np.stack([emb[a] for a in tr_assets])
    for _ in range(n_perm):  # переставляются изображения целиком, а не отдельные испытания
        pm = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(F[tr], Ya[rng.permutation(len(Ya))][tr_i])
        p = pm.predict(Fte); p = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-9)
        perm.append(_recall(p @ cm.T, true_idx, 1))
    pval = (1 + sum(v >= res["recall@1"] for v in perm)) / (1 + n_perm)
    res.update({"controls_recall@1": controls, "permutation_p": float(pval), "permutation_null_mean": float(np.mean(perm)), "permutation_unit": "изображение"})
    warn = []
    if kind == "simulator":
        warn.append("Данные синтетические: результат не является научным.")
    if len(cand) < 5:
        warn.append("Мало кандидатов: Recall@1 грубая оценка; см. шанс и доверительный интервал.")
    verdict = bool(pval < 0.05 and res["recall@1_ci95"][0] > res["chance_recall@1"] and res["recall@1"] > max(controls.values()))
    return {"task": "retrieval", "mode": mode, "split": {k: sp[k] for k in ("mode", "seed", "n_groups")} | {"train_assets": len(sp["train"]), "test_assets": len(sp["test"])},
            "encoder": getattr(enc, "name", "local_features"), "average_k": average_k, "source_kind": kind, "metrics": res, "above_chance_supported": verdict,
            "label": "СИНТЕТИКА" if kind == "simulator" else kind, "warnings": warn, "practical_ready": False}


def single_vs_average(session_ids: list[str], ks=(1, 3), **kw) -> dict:
    out = {}
    for k in ks:
        try:
            out[str(k)] = retrieval_eval(session_ids, average_k=k, **kw)["metrics"]
        except VisualDecodeError as e:
            out[str(k)] = {"status": "NOT_TESTED", "reason": str(e)}
    return {"task": "single_vs_average", "results": out, "note": "усреднение повышает точность, но недоступно в онлайн-режиме одного испытания"}


# ---------------------------------------------------------------- геометрические атрибуты
ATTRS = {"size": ("size", 0.05, 0.9), "x": ("x", -0.6, 0.6), "y": ("y", -0.6, 0.6), "ori": ("ori", 0, 180), "lum": ("lum", 0, 1), "con": ("con", 0, 1), "hue": ("hue", 0, 360)}


def class_attributes(spec: str) -> dict:
    s = stimuli.validate(spec)
    out = {}
    for k, v in s.params.items():
        if k in ATTRS:
            try:
                out[k] = float(v)
            except ValueError:
                pass
    if s.kind == "shape":
        out.setdefault("size", 0.3); out.setdefault("x", 0.0); out.setdefault("y", 0.0)
    return out


def attribute_eval(session_ids: list[str], seed: int = 0) -> dict:
    """Ridge по атрибутам стимула (размер, положение и т.д.); сравнение с константным базовым уровнем; контроль — перемешанные атрибуты."""
    F, C, T, S, kind, ws = trial_features(session_ids)
    specs = _class_specs(session_ids)
    attrs = {c: class_attributes(specs[c]) for c in set(C) if specs.get(c) and ":" in specs[c]}
    names = sorted(set.intersection(*[set(a) for a in attrs.values()])) if attrs else []
    # атрибуты, которые различаются между классами
    names = [n for n in names if len({a[n] for a in attrs.values()}) > 1]
    if not names:
        raise VisualDecodeError("в этом наборе нет числовых атрибутов, различающихся между классами")
    Y = np.array([[attrs[c][n] for n in names] for c in C])
    sc = np.array([ATTRS[n][2] - ATTRS[n][1] for n in names])
    rng = np.random.default_rng(seed)
    cls = sorted(set(C.tolist()))
    unseen = len(cls) >= 6
    if unseen:  # проверка на классах, которых не было в обучении: иначе атрибуты просто опознают известный класс
        te_cls = set(rng.choice(cls, size=max(2, len(cls) // 3), replace=False).tolist())
        te = np.array([c in te_cls for c in C])
    else:
        ub = sorted(set(T.tolist()))
        te_trials = set(rng.choice(ub, size=max(1, len(ub) // 3), replace=False).tolist())
        te = np.array([t in te_trials for t in T])
    m = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(F[~te], Y[~te])
    P = m.predict(F[te]).reshape(te.sum(), -1)
    base = np.tile(Y[~te].mean(0), (te.sum(), 1))
    sh = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(F[~te], Y[~te][rng.permutation((~te).sum())]).predict(F[te]).reshape(te.sum(), -1)
    mae = lambda p: [float(np.mean(np.abs(p[:, i] - Y[te][:, i])) / sc[i]) for i in range(len(names))]
    return {"task": "geometric_attributes", "attributes": names, "mae_rel": dict(zip(names, mae(P))), "baseline_constant_mae_rel": dict(zip(names, mae(base))),
            "shuffled_mae_rel": dict(zip(names, mae(sh))), "source_kind": kind, "label": "СИНТЕТИКА" if kind == "simulator" else kind,
            "wins_over_baseline": {n: bool(a < b and a < c) for n, a, b, c in zip(names, mae(P), mae(base), mae(sh))}, "prediction": render_geometry(dict(zip(names, np.mean(P, 0).tolist()))),
            "generator": generator_eval(*[[dict(zip(names, map(float, row))) for row in M] for M in (P, base, Y[te])]),
            "n_test_trials": int(te.sum()), "unseen_classes": unseen,
            "warnings": (["Данные синтетические: результат не является научным."] if kind == "simulator" else []) + ([] if unseen else ["Мало классов: проверка на известных классах, а не на невиденных значениях атрибутов."])}


def render_geometry(attrs: dict) -> dict:
    """Предсказанные атрибуты -> простая фигура (SVG) в рамке 100x100: положение, размер, ориентация, яркость/цвет."""
    size = max(0.05, min(0.9, attrs.get("size", 0.3))) * 100
    x = 50 + max(-0.6, min(0.6, attrs.get("x", 0.0))) * 100
    y = 50 + max(-0.6, min(0.6, attrs.get("y", 0.0))) * 100
    ori = max(0, min(180, attrs.get("ori", 0.0)))
    lum = max(0, min(1, attrs.get("lum", 0.5)))
    hue = attrs.get("hue")
    fill = f"hsl({hue:.0f} 70% {35 + lum * 25:.0f}%)" if hue is not None else f"hsl(0 0% {lum * 100:.0f}%)"
    svg = (f'<svg viewBox="0 0 100 100"><rect width="100" height="100" fill="none" stroke="currentColor" opacity=".25"/>'
           f'<rect x="{x - size / 2:.1f}" y="{y - size / 2:.1f}" width="{size:.1f}" height="{size:.1f}" fill="{fill}" transform="rotate({ori:.0f} {x:.1f} {y:.1f})"/></svg>')
    return {"svg": svg, "attrs": {k: round(float(v), 3) for k, v in attrs.items()}}


class ImageGenerator(Protocol):
    """Генератор изображения по признакам, предсказанным из EEG. Истинный стимул, его класс и имя файла не передаются."""
    name: str

    def generate(self, features: dict[str, float], seed: int = 0) -> dict: ...


class GeometryGenerator:
    """Детерминированный генератор: простая фигура по предсказанным атрибутам. Не нейросеть и не восстановление фотографии."""
    name = "geometry"

    def generate(self, features: dict[str, float], seed: int = 0) -> dict:
        return render_geometry(features)


GENERATORS: dict[str, ImageGenerator] = {"geometry": GeometryGenerator()}


def generator_availability() -> list[dict]:
    return [{"id": k, "available": True, "note": "фигура по атрибутам"} for k in GENERATORS] + \
           [{"id": "diffusion", "available": False, "note": "не подключена: нужны локальные веса и личные данные с платы"}]


def generator_eval(predicted: list[dict], baseline: list[dict], truth: list[dict], generator: str = "geometry", seeds=(0, 1, 2)) -> dict:
    """Сравнение изображений «по EEG», «по случайному EEG» (предсказания переставлены между испытаниями) и «без EEG» (константа).
    Мера независима от декодера: доля совпавших пикселей фигуры (IoU). Сообщаются все заранее заданные seed, а не лучший."""
    gen = GENERATORS[generator]
    if not len(predicted) == len(baseline) == len(truth) >= 2:
        raise VisualDecodeError("нужны предсказание, база и эталон для каждого испытания")
    ref = [_mask(gen.generate(t)["attrs"]) for t in truth]
    out = {}
    for s in seeds:
        perm = np.random.default_rng(s).permutation(len(predicted))
        score = lambda feats: float(np.mean([_iou(_mask(gen.generate(f, s)["attrs"]), r) for f, r in zip(feats, ref)]))
        out[int(s)] = {"eeg": score(predicted), "random_eeg": score([predicted[i] for i in perm]), "no_eeg": score(baseline)}
    return {"generator": gen.name, "metric": "IoU", "per_seed": out, "beats_controls": all(v["eeg"] > max(v["random_eeg"], v["no_eeg"]) for v in out.values())}


def _mask(a: dict, n: int = 64) -> np.ndarray:
    size, x, y = max(0.05, min(0.9, a.get("size", 0.3))), max(-0.6, min(0.6, a.get("x", 0.0))), max(-0.6, min(0.6, a.get("y", 0.0)))
    g = (np.arange(n) + 0.5) / n - 0.5
    u, v = np.meshgrid(g - x, g - y)
    t = np.deg2rad(a.get("ori", 0.0))
    return (np.abs(u * np.cos(t) + v * np.sin(t)) <= size / 2) & (np.abs(-u * np.sin(t) + v * np.cos(t)) <= size / 2)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


# ---------------------------------------------------------------- перенос восприятие -> воображение
def transfer_perception_to_imagery(perception_sessions: list[str], imagery_sessions: list[str]) -> dict:
    """Обучение на реальном просмотре, проверка на воображении тех же классов. Явно отдельный анализ: смешение режимов в обучении запрещено."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import balanced_accuracy_score
    from .. import storage
    if set(perception_sessions) & set(imagery_sessions):
        raise VisualDecodeError("одна запись не может быть и обучающей, и проверочной")
    kind = lambda sid: (storage.open_session(sid).meta.get("experiment") or {}).get("task_kind")
    if any(kind(s) == "imagery" or kind(s) == "control" for s in perception_sessions):
        raise VisualDecodeError("обучающие записи должны быть реальным просмотром, а не представлением или контролем")
    if any(kind(s) != "imagery" for s in imagery_sessions):
        raise VisualDecodeError("проверочные записи должны быть мысленным представлением")
    Fp, Cp, _, _, kp, _ = trial_features(perception_sessions)
    Fi, Ci, Ti, _, ki, _ = trial_features(imagery_sessions)
    if kp != ki:
        raise VisualDecodeError(f"нельзя смешивать источники данных: {kp} и {ki}")
    common = sorted(set(Cp) & set(Ci))
    if len(common) < 2:
        raise VisualDecodeError("нет общих классов между восприятием и воображением")
    mp, mi = np.isin(Cp, common), np.isin(Ci, common)
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(Fp[mp], Cp[mp])
    acc = float(balanced_accuracy_score(Ci[mi], clf.predict(Fi[mi])))
    rng = np.random.default_rng(0)
    null = [balanced_accuracy_score(rng.permutation(Ci[mi]), clf.predict(Fi[mi])) for _ in range(300)]
    p = (1 + sum(v >= acc for v in null)) / 301
    return {"task": "transfer_perception_to_imagery", "balanced_accuracy": acc, "chance": 1.0 / len(common), "permutation_p": float(p), "classes": common,
            "source_kinds": [kp, ki], "label": "СИНТЕТИКА" if kp == "simulator" else kp,
            "note": "перенос — отдельный анализ: восприятие и воображение не смешиваются в обучении", "warnings": (["Данные синтетические: результат не является научным."] if "simulator" in (kp, ki) else [])}
