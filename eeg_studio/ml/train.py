"""Обучение и независимая оценка. Разделение — по испытаниям и сеансам, не по соседним окнам."""
from __future__ import annotations

import datetime
import json
import time
import uuid
import warnings
from typing import Callable

import numpy as np
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config, profiles, storage
from ..config import NO_COMMAND
from ..dsp import FilterConfig
from . import imagery as im
from . import trust
from .dataset import WindowSet, build_windows
from .models import ProbeFeatures, candidates

MODEL_VERSION = 2
Progress = Callable[[float, str], None]


def _split_train_test(ws: WindowSet) -> tuple[np.ndarray, np.ndarray, str]:
    """Независимый тест: последняя сессия (если ≥2), иначе последние ~25% испытаний по времени."""
    if len(ws.session_order) >= 2:
        test_sess = ws.session_order[-1]
        te = ws.sessions == test_sess
        return ~te, te, f"независимый сеанс {test_sess}"
    # один сеанс: хвост по времени, целыми испытаниями, с зазором, чтобы окна не пересекались
    trials = []
    seen = set()
    for g, t in zip(ws.groups, ws.t_start):
        if g not in seen:
            seen.add(g)
            trials.append((t, g))
    trials.sort()
    n_test = max(2, int(round(len(trials) * 0.25)))
    test_groups = {g for _, g in trials[-n_test:]}
    te = np.isin(ws.groups, list(test_groups))
    tr = ~te
    # зазор: убрать из train окна, пересекающиеся по времени с началом test
    if te.any():
        t0 = ws.t_start[te].min() - ws.win_s
        tr &= ~((ws.t_start > t0) & (ws.t_start < ws.t_start[te].min()))
    return tr, te, "хвост того же сеанса (целые испытания; независимость ограничена одним сеансом)"


def _cv_scores(est, X, y, groups, sessions, n_splits=5) -> tuple[float, float, list[float]]:
    scores = []
    uniq = np.unique(groups)
    k = min(n_splits, len(uniq))
    if k < 2:
        return float("nan"), float("nan"), []
    for tr, va in GroupKFold(n_splits=k).split(X, y, groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 1:
            continue
        m = clone(est)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[tr], y[tr])
            scores.append(balanced_accuracy_score(y[va], m.predict(X[va])))
    if not scores:
        return float("nan"), float("nan"), []
    return float(np.mean(scores)), float(np.std(scores)), scores


def _cross_session(est, ws: WindowSet, tr_mask) -> float | None:
    sess = [s for s in ws.session_order if (ws.sessions[tr_mask] == s).any()]
    if len(sess) < 3:
        return None
    scores = []
    X, y, s = ws.X[tr_mask], ws.y[tr_mask], ws.sessions[tr_mask]
    for held in sess:
        te = s == held
        if te.sum() == 0 or (~te).sum() == 0 or len(np.unique(y[~te])) < 2:
            continue
        m = clone(est)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[~te], y[~te])
            scores.append(balanced_accuracy_score(y[te], m.predict(X[te])))
    return float(np.mean(scores)) if scores else None


def _decide(est, X, classes_all: list[str], shape_classes: list[str] | None):
    """Предсказание: при shape_classes решение только среди образов (класс покоя в сравнение не входит)."""
    proba = est.predict_proba(X)
    order = list(est.classes_)
    if shape_classes:
        ps = im.shape_proba(proba, order, shape_classes)
        return np.array(shape_classes)[ps.argmax(1)], ps
    return np.array(order)[proba.argmax(1)], proba


def _session_stability(est, ws: WindowSet, shape_classes: list[str] | None) -> dict | None:
    """Каждый сеанс по очереди — тест, остальные — обучение. Показывает, держится ли результат от сеанса к сеансу.
    Не используется для выбора алгоритма."""
    if len(ws.session_order) < 2:
        return None
    folds = []
    for held in ws.session_order:
        te = ws.sessions == held
        tr = ~te
        if tr.sum() == 0 or len(np.unique(ws.y[tr])) < 2:
            continue
        m = clone(est)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(ws.X[tr], ws.y[tr])
            pred, _ = _decide(m, ws.X[te], list(m.classes_), shape_classes)
        yt = ws.y[te]
        if shape_classes:
            sel = yt != NO_COMMAND
            if not sel.any():
                continue
            pred, yt = pred[sel], yt[sel]
        folds.append({"session": held, "balanced_accuracy": float(balanced_accuracy_score(yt, pred))})
    if not folds:
        return None
    v = [f["balanced_accuracy"] for f in folds]
    return {"folds": folds, "mean": float(np.mean(v)), "std": float(np.std(v)), "min": float(np.min(v))}


def _learning_curve(est, ws: WindowSet, tr_mask) -> list[dict]:
    X, y, g = ws.X[tr_mask], ws.y[tr_mask], ws.groups[tr_mask]
    ug = list(dict.fromkeys(g.tolist()))
    k = min(4, len(ug))
    if k < 3:
        return []
    folds = list(GroupKFold(n_splits=k).split(X, y, g))
    tr, va = folds[0]
    train_groups = list(dict.fromkeys(g[tr].tolist()))
    out = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        sel = set(train_groups[: max(2, int(len(train_groups) * frac))])
        m_idx = tr[np.isin(g[tr], list(sel))]
        if len(np.unique(y[m_idx])) < 2:
            continue
        m = clone(est)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[m_idx], y[m_idx])
            out.append({"fraction": frac, "n": int(len(m_idx)),
                        "train": float(balanced_accuracy_score(y[m_idx], m.predict(X[m_idx]))),
                        "val": float(balanced_accuracy_score(y[va], m.predict(X[va])))})
    return out


def train(session_ids: list[str], win_s: float = 2.0, step_s: float = 0.5, on_progress: Progress | None = None,
          only_candidates: list[str] | None = None, reject_artifacts: bool = True, seed: int = 0, task: dict | None = None) -> dict:
    prog = on_progress or (lambda f, m: None)
    t_begin = time.time()
    for sid in session_ids:
        if not profiles.profile_owns_session(sid):
            raise ValueError(f"Сессия {sid} не принадлежит активному профилю — обучение на чужих данных запрещено")
    prog(0.02, "Подготовка окон")
    ws = build_windows(session_ids, win_s=win_s, step_s=step_s, reject_artifacts=reject_artifacts, task=task)
    classes = ws.class_names
    counts = {c: int((ws.y == c).sum()) for c in classes}
    if len(classes) < 2:
        raise ValueError("Нужно минимум два класса (включая «нет команды»)")
    info = ws.exp_info
    imagery = info.get("paradigm") == "imagery"
    shape_classes = [c for c in classes if c != NO_COMMAND]
    shape_mode = imagery and len(shape_classes) >= 2  # метрики по образам; покой считается отдельно (ложные распознавания)
    eval_shapes = shape_classes if shape_mode else None
    tr_mask, te_mask, split_desc = _split_train_test(ws)
    if te_mask.sum() == 0 or tr_mask.sum() == 0:
        raise ValueError("Недостаточно данных для независимого теста")
    Xtr, ytr, gtr, str_ = ws.X[tr_mask], ws.y[tr_mask], ws.groups[tr_mask], ws.sessions[tr_mask]
    Xte, yte = ws.X[te_mask], ws.y[te_mask]
    warns: list[str] = []
    # После отбраковки артефактов все ожидаемые классы протокола (и покой, если он есть в задаче)
    # должны остаться и в обучении, и в тесте — нельзя опираться только на выжившие class_names.
    declared = []
    if task and task.get("class_map"):
        declared = sorted({v for v in task["class_map"].values() if v})
    elif task and task.get("single_class"):
        declared = [task["single_class"]]
    elif not task:
        for sid in session_ids:
            declared += list((storage.open_session(sid).meta.get("experiment") or {}).get("classes") or [])
    expected = list(dict.fromkeys(declared + list(info.get("classes") or []) + list(classes)))
    if imagery and NO_COMMAND not in expected:
        expected.append(NO_COMMAND)
    miss_tr = [c for c in expected if c not in set(ytr.tolist())]
    miss_te = [c for c in expected if c not in set(yte.tolist())]
    if miss_tr or miss_te:
        parts = []
        if miss_tr:
            parts.append("обучение: " + ", ".join(miss_tr))
        if miss_te:
            parts.append("тест: " + ", ".join(miss_te))
        raise ValueError("После отбраковки артефактов нет окон классов — " + "; ".join(parts)
                         + ". Запишите больше данных или отключите отбраковку.")
    if ws.source_kind == "simulator":
        warns.append("Данные синтетические: качество ничего не говорит о реальном EEG.")
    days = sorted({datetime.date.fromtimestamp(t).isoformat() for t in info.get("started", {}).values() if t})
    if len(ws.session_order) >= 2 and len(days) < 2:
        warns.append("Все сеансы записаны в один день: для честной оценки нужны сеансы в разные дни (дрейф сигнала, посадка электродов).")
    if imagery and info.get("task_kind") == "control":
        warns.append("Это контрольные записи (представление не требовалось): ожидаемая точность — на уровне шанса. Не используйте для распознавания.")
    if imagery and info.get("task_kind") == "perception":
        warns.append("Реальный просмотр: модель различает ВИДИМЫЕ фигуры, а не мысленные образы. Это другая задача.")
    if imagery and ws.dropped_by_class:
        tot = {c: counts.get(c, 0) + ws.dropped_by_class.get(c, 0) for c in shape_classes}
        sh = {c: ws.dropped_by_class.get(c, 0) / tot[c] for c in shape_classes if tot[c]}
        if sh and max(sh.values()) - min(sh.values()) > 0.15:
            warns.append("Артефакты распределены между образами неравномерно (" + ", ".join(f"{c} {v * 100:.0f}%" for c, v in sh.items())
                         + "): модель могла научиться на артефактах, а не на образе.")
    if len(ws.session_order) < 2:
        warns.append("Один сеанс: независимая оценка ограничена. Запишите второй сеанс в другой день для честной cross-session оценки.")
    min_cls = min(counts.values())
    if min_cls < 20:
        warns.append(f"Мало окон в классе (минимум {min_cls}). Оценка неустойчива.")

    cands = candidates(ws.fs, len(classes))
    if only_candidates:
        cands = {k: v for k, v in cands.items() if k in only_candidates}
    results = []
    for i, (cid, (name, est)) in enumerate(cands.items()):
        prog(0.1 + 0.55 * i / max(1, len(cands)), f"Обучение: {name}")
        t0 = time.perf_counter()
        try:
            mean, std, folds = _cv_scores(est, Xtr, ytr, gtr, str_)
            ok = True
        except Exception as e:  # кандидат не применим к данным (напр. мало каналов)
            mean, std, folds, ok = float("nan"), float("nan"), [], False
            warns.append(f"{name}: пропущен ({type(e).__name__}: {e})")
        results.append({"id": cid, "name": name, "cv_bacc": mean, "cv_std": std, "folds": folds, "ok": ok and not np.isnan(mean),
                        "fit_s": round(time.perf_counter() - t0, 2)})
    valid = [r for r in results if r["ok"]]
    if not valid:
        raise ValueError("Ни один алгоритм не удалось оценить на этих данных")
    best = max(valid, key=lambda r: r["cv_bacc"])
    prog(0.7, f"Лучший: {best['name']}. Независимая оценка")
    est = clone(cands[best["id"]][1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(Xtr, ytr)
        t0 = time.perf_counter()
        proba = est.predict_proba(Xte)
        infer_ms = (time.perf_counter() - t0) / len(Xte) * 1000
    cls_order = list(est.classes_)
    pred = np.array(cls_order)[proba.argmax(1)]  # полное решение (с классом покоя) — для ложных распознаваний
    conf = proba.max(1)
    gte = ws.groups[te_mask]
    if shape_mode:
        te_s = yte != NO_COMMAND
        ps_all = im.shape_proba(proba, cls_order, shape_classes)
        eval_classes, eval_y, eval_groups = shape_classes, yte[te_s], gte[te_s]
        eval_P = ps_all[te_s]
        eval_pred = np.array(shape_classes)[eval_P.argmax(1)]
    else:
        eval_classes, eval_y, eval_groups, eval_P, eval_pred = cls_order, yte, gte, proba, pred
    chance_eval = 1.0 / len(eval_classes)
    bacc = float(balanced_accuracy_score(eval_y, eval_pred))
    f1m = float(f1_score(eval_y, eval_pred, average="macro", labels=eval_classes, zero_division=0))
    cm = confusion_matrix(eval_y, eval_pred, labels=eval_classes)
    p, r, f, sup = precision_recall_fscore_support(eval_y, eval_pred, labels=eval_classes, zero_division=0)
    per_class = [{"class": str(c), "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(sup[i])} for i, c in enumerate(eval_classes)]
    prog(0.74, "Перестановочный тест")
    eval_sessions = ws.sessions[te_mask][te_s] if shape_mode else ws.sessions[te_mask]
    perm_test = im.permutation_test(eval_y, eval_pred, eval_groups, eval_classes, seed=seed, sessions=eval_sessions)
    trial = im.trial_level(eval_P, eval_y, eval_groups, eval_classes)
    proba_matrix = im.mean_proba_by_true(eval_P, eval_y, eval_classes)

    # ложные распознавания: окна покоя, распознанные как образ/команда с уверенностью >= порога
    thr = im.CONF_THRESHOLD
    none_mask = yte == NO_COMMAND
    false_per_min = None
    rest_info = None
    if none_mask.any():
        fa = (pred[none_mask] != NO_COMMAND) & (conf[none_mask] >= thr)
        minutes = none_mask.sum() * ws.step_s / 60.0
        false_per_min = float(fa.sum() / minutes) if minutes > 0 else None
        rest_info = {"windows": int(none_mask.sum()), "false_per_min": false_per_min, "false_rate": float(fa.mean()),
                     "predicted_as": {str(c): int((pred[none_mask] == c).sum()) for c in cls_order}}
    # устойчивость к артефактам: оценка на тестовых окнах, помеченных детектором (при reject_artifacts=True
    # они исключены из обучения и из теста выше, поэтому берём версию набора с разметкой без отбраковки)
    art_robust = None
    try:
        ws_a = ws if not reject_artifacts else build_windows(session_ids, win_s=win_s, step_s=step_s, reject_artifacts=False, task=task)
        _, te_a, _ = _split_train_test(ws_a)
        art_te = ws_a.artifact & te_a
        if art_te.sum() >= 5:
            pa = est.predict(ws_a.X[art_te])
            art_robust = {"n": int(art_te.sum()), "share": float(art_te.sum() / max(1, te_a.sum())),
                          "balanced_accuracy": float(balanced_accuracy_score(ws_a.y[art_te], pa)) if len(np.unique(ws_a.y[art_te])) > 1 else float((pa == ws_a.y[art_te]).mean())}
    except Exception:
        art_robust = None
    art_share_train = float(ws.artifact[tr_mask].mean()) if len(ws.artifact) else 0.0
    if not reject_artifacts and art_share_train > 0.1:
        warns.append(f"Артефакты не отбракованы: {art_share_train * 100:.0f}% обучающих окон помечены детектором. Качество может отражать артефакты.")

    prog(0.8, "Проверка на утечки и конфаундеры")
    # --- проверки честности ---
    probes: dict[str, float] = {}
    for kind in ("emg", "eog"):
        pe = make_pipeline(ProbeFeatures(ws.fs, kind), StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        probes[kind], _, _ = _cv_scores(pe, Xtr, ytr, gtr, str_)
    rng = np.random.default_rng(seed)
    # Перемешанные метки с сохранением структуры эксперимента: окна покоя остаются покоем;
    # только метки образов переставляются между испытаниями, у которых есть образ.
    # (Раньше чужая метка образа ставилась всем окнам испытания, включая покой — это искажало проверку.)
    ug = np.unique(gtr)
    group_label = {}
    for g in ug:
        cls = [c for c in np.unique(ytr[gtr == g]) if c != NO_COMMAND]
        group_label[g] = cls[0] if cls else NO_COMMAND
    imagery_groups = np.array([g for g in ug if group_label[g] != NO_COMMAND])
    shuf_scores = []
    if len(imagery_groups) >= 2:
        for _ in range(5):
            perm = rng.permutation(len(imagery_groups))
            remap = {imagery_groups[i]: group_label[imagery_groups[perm[i]]] for i in range(len(imagery_groups))}
            shuffled = np.array([
                (remap[g] if (lab != NO_COMMAND and g in remap) else lab)
                for g, lab in zip(gtr, ytr)
            ])
            sc, _, _ = _cv_scores(clone(cands[best["id"]][1]), Xtr, shuffled, gtr, str_)
            if sc == sc:
                shuf_scores.append(sc)
    shuf_score = float(np.mean(shuf_scores)) if shuf_scores else float("nan")
    chance = 1.0 / len(classes)  # шанс для проб (кросс-валидация по всем классам, включая покой)
    # При сохранении покоя нулевой уровень bAcc выше 1/K: покой всегда верен, образы — случайны.
    n_task_cls = len([c for c in classes if c != NO_COMMAND])
    shuf_chance = ((1.0 + n_task_cls * (1.0 / max(1, n_task_cls))) / len(classes)
                   if NO_COMMAND in classes and n_task_cls >= 1 else chance)
    flags: list[str] = []
    if probes["emg"] == probes["emg"] and probes["emg"] > chance + 0.1 and probes["emg"] >= 0.85 * best["cv_bacc"]:
        flags.append("Классы различимы по высокочастотной мощности (EMG-проба) — возможна мышечная примесь.")
    if probes["eog"] == probes["eog"] and probes["eog"] > chance + 0.1 and probes["eog"] >= 0.85 * best["cv_bacc"]:
        flags.append("Классы различимы по низкочастотной мощности (EOG-проба) — возможно влияние движений глаз.")
    if shuf_score == shuf_score and shuf_score > shuf_chance + 0.12:
        flags.append("Проверка перемешанных меток выше ожидаемого нуля (покой сохранён) — возможна утечка или малая выборка.")
    cue_probe = None
    early = ws.early[tr_mask]
    if early.sum() > 20 and len(np.unique(ytr[early])) > 1:
        cue_probe, _, _ = _cv_scores(clone(cands[best["id"]][1]), Xtr[early], ytr[early], gtr[early], str_[early])
    if cue_probe is not None and cue_probe == cue_probe and cue_probe > chance + 0.1 and cue_probe >= 0.9 * best["cv_bacc"]:
        flags.append(f"Классы различимы уже в первых 1.5 с после подсказки (проба {cue_probe * 100:.0f}%): возможна реакция на сам стимул, "
                     "а не на мысленную задачу. Нужны контрольные записи без задачи (та же подсказка, действие не выполнять).")
    if probes["emg"] == probes["emg"] and probes["emg"] >= 0.999 and chance < 1:
        flags.append("EMG-проба даёт идеальную точность: признаки мышечной активности полностью разделяют классы.")

    prog(0.88, "Кривая обучения")
    curve = _learning_curve(cands[best["id"]][1], ws, tr_mask)
    stability = _session_stability(cands[best["id"]][1], ws, eval_shapes)
    cross = stability["mean"] if stability else None

    mid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    config.ensure_dirs()
    mdir = config.MODELS_DIR / mid
    mdir.mkdir(parents=True, exist_ok=True)
    independent = len(ws.session_order) >= 2
    validation_notes = []
    if ws.source_kind != "device":
        validation_notes.append(f"источник данных «{ws.source_kind}», нужен «device» (личные записи с платы)")
    if not independent:
        validation_notes.append("нет независимого сеанса")
    if flags:
        validation_notes.append("есть флаги проверок честности")
    if not (bacc >= chance_eval + 0.15):
        validation_notes.append("точность на независимом тесте не выше шанса с запасом")
    if imagery and info.get("task_kind") != "imagery":
        validation_notes.append("запись не является мысленным представлением (контроль или реальный просмотр)")
    if perm_test["p_value"] is None or perm_test["p_value"] >= 0.05:
        validation_notes.append("перестановочный тест не показал достоверного отличия от случайного угадывания")
    # Для образов (и для практического применения вообще) точности+p недостаточно:
    # нужны разные дни, контроль без представления, учёт артефактов и ложных срабатываний.
    train_days = {datetime.date.fromtimestamp(info["started"][s]).isoformat() for s in set(ws.sessions[tr_mask].tolist()) if info.get("started", {}).get(s)}
    test_days = {datetime.date.fromtimestamp(info["started"][s]).isoformat() for s in set(ws.sessions[te_mask].tolist()) if info.get("started", {}).get(s)}
    held_out_day = bool(test_days) and test_days.isdisjoint(train_days)
    if not held_out_day:
        validation_notes.append("тестовый день не отделён от обучающих: нужны сеансы другого дня")
    if imagery and len(days) < 2:
        validation_notes.append("нет сеансов в разные дни (дрейф посадки/сигнала не проверен)")
    if imagery and (false_per_min is not None and false_per_min > 2.0):
        validation_notes.append(f"слишком много ложных распознаваний в покое ({false_per_min:.1f}/мин)")
    if imagery and ws.source_kind == "device" and ws.dropped_artifacts == 0 and art_share_train == 0.0:
        validation_notes.append("артефакты не обнаружены на записях с платы — проверьте контакт электродов и детектор")
    if ws.source_kind == "device" and not any(str(p).startswith("Fp") for p in ws.positions):
        validation_notes.append("нет электрода на лбу: закрытые глаза и моргания нельзя отличить от распознанного состояния")
    if imagery:
        # Обучение само по себе не закрывает контроль без представления; practical_ready остаётся false.
        validation_notes.append("нет отдельной проверки на контроле без представления (экран «Образы» → Контроль)")
    validated = not validation_notes
    # accuracy + p-value сами по себе не делают модель готовой к практическому применению
    practical_ready = False
    meta = {
        "validated": validated, "validation_notes": validation_notes, "practical_ready": practical_ready,
        "id": mid, "version": MODEL_VERSION, "created": time.time(), "algorithm": best["id"], "algorithm_name": best["name"],
        "classes": cls_order, "win_s": win_s, "step_s": step_s, "fs": ws.fs, "positions": ws.positions,
        "filter": FilterConfig().as_dict(), "source_kind": ws.source_kind, "unit": ws.unit, "sessions": ws.session_ids,
        "reject_artifacts": reject_artifacts, "label": "СИНТЕТИКА" if ws.source_kind == "simulator" else ws.source_kind,
        "profile_id": config.ACTIVE_PROFILE_ID, "paradigm": info.get("paradigm", "cued"), "task_kind": info.get("task_kind"),
        "protocol_id": info.get("protocol_id"), "shape_classes": shape_classes if shape_mode else None,
        "label_method": info.get("label_method"), "label_source": info.get("label_source"), "direction": info.get("direction"),
        "spec_digest": info.get("spec_digest"), "study_id": info.get("study_id"), "spec_version": info.get("spec_version"),
        "class_set": sorted(str(c) for c in cls_order if c != NO_COMMAND),
        "confidence_threshold": thr, "task": (task or {}).get("id"), "task_def": task,
    }
    result = {
        **meta,
        "data": {"windows": int(len(ws.y)), "counts": counts, "dropped_artifacts": ws.dropped_artifacts,
                 "train_windows": int(tr_mask.sum()), "test_windows": int(te_mask.sum()), "split": split_desc,
                 "days": days, "dropped_by_class": ws.dropped_by_class, "test_day_held_out": held_out_day},
        "selection": {"criterion": "кросс-валидация по испытаниям на обучающих сеансах", "test_used": False},
        "candidates": results, "best": best["id"],
        "test": {"balanced_accuracy": bacc, "macro_f1": f1m, "confusion": cm.tolist(), "classes": [str(c) for c in eval_classes], "per_class": per_class,
                 "latency_ms": float(win_s * 1000 + infer_ms), "window_ms": float(win_s * 1000), "inference_ms": float(infer_ms),
                 "false_activations_per_min": false_per_min, "confidence_threshold": thr,
                 "cross_session_bacc": cross, "artifact_robustness": art_robust, "chance": chance_eval,
                 "permutation": perm_test, "trial_level": trial, "proba_matrix": proba_matrix, "rest": rest_info,
                 "session_stability": stability, "shape_mode": shape_mode},
        "checks": {"emg_probe": probes["emg"], "eog_probe": probes["eog"], "shuffled_labels": shuf_score,
                   "shuffled_labels_chance": shuf_chance, "early_window_probe": cue_probe, "flags": flags},
        "learning_curve": curve, "warnings": warns, "train_seconds": round(time.time() - t_begin, 1),
    }
    trust.save({"model": est, "meta": meta}, mdir / "model.joblib")
    (mdir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=lambda o: None if o != o else float(o)), "utf-8")
    prog(1.0, "Готово")
    return result


def list_models() -> list[dict]:
    config.ensure_dirs()
    out = []
    for p in sorted(config.MODELS_DIR.iterdir(), reverse=True):
        rp = p / "result.json"
        if rp.exists():
            try:
                r = json.loads(rp.read_text("utf-8"))
                out.append({k: r.get(k) for k in ("id", "created", "algorithm_name", "classes", "label", "source_kind", "sessions", "validated",
                                                   "paradigm", "task_kind", "protocol_id", "shape_classes", "label_method", "label_source", "positions", "fs", "unit", "profile_id", "spec_digest", "study_id", "spec_version")}
                           | {"balanced_accuracy": r["test"]["balanced_accuracy"], "macro_f1": r["test"]["macro_f1"]})
            except Exception:
                continue
    return out


def load_result(model_id: str) -> dict:
    return json.loads((config.MODELS_DIR / model_id / "result.json").read_text("utf-8"))


def load_model(model_id: str) -> dict:
    return trust.load(config.MODELS_DIR / model_id / "model.joblib")


def control_verdict(kind: str | None, p: float | None) -> str:
    """Вывод контроля без представления. Нет p — данных недостаточно; p≥0.05 — отличие от случайного не показано."""
    if kind != "control":
        return "Записи не помечены как контрольные: вывод о реакции на подсказку по ним делать нельзя."
    if p is None:
        return "Недостаточно данных для перестановочного теста: вывод о контроле без представления не делается."
    if p >= 0.05:
        return "Перестановочный тест не показал отличия от случайного угадывания на контроле без представления."
    return "ВНИМАНИЕ: модель различает образы без намеренного представления — возможна реакция на подсказку или артефакты."


def evaluate_on_sessions(model_id: str, session_ids: list[str], seed: int = 0) -> dict:
    """Применить обученную модель к другим записям (прежде всего к КОНТРОЛЮ: те же подсказки без представления).

    Если модель различает образы там, где представления не было, она реагирует на подсказку или артефакты.
    Обучение не выполняется; записи принадлежат активному профилю (проверяется)."""
    profiles.require_model(str(model_id))
    for sid in session_ids:
        if not profiles.profile_owns_session(sid):
            raise ValueError(f"Сессия {sid} не принадлежит активному профилю")
    bundle = load_model(model_id)
    est, meta = bundle["model"], bundle["meta"]
    from .. import studies
    sp = studies.model_vs_sessions_problems(meta, [storage.open_session(s).meta for s in session_ids])
    if sp:
        raise ValueError("Записи несовместимы с моделью: " + "; ".join(sp))
    shapes = meta.get("shape_classes") or [c for c in meta["classes"] if c != NO_COMMAND]
    ws = build_windows(session_ids, win_s=meta["win_s"], step_s=meta["step_s"], reject_artifacts=meta.get("reject_artifacts", True))
    problems = []
    if abs(ws.fs - float(meta["fs"])) > 1e-6:
        problems.append("частота дискретизации")
    if list(ws.positions) != list(meta["positions"]):
        problems.append("электроды")
    if ws.unit != meta.get("unit", ""):
        problems.append("единицы")
    if ws.source_kind != meta.get("source_kind"):
        problems.append("источник данных")
    if problems:
        raise ValueError("Записи несовместимы с моделью: " + ", ".join(problems))
    sel = np.isin(ws.y, shapes)
    if not sel.any():
        raise ValueError("В записях нет образов из набора модели")
    X, y, g = ws.X[sel], ws.y[sel], ws.groups[sel]
    pred, P = _decide(est, X, list(est.classes_), shapes)
    perm = im.permutation_test(y, pred, g, shapes, seed=seed, sessions=ws.sessions[sel])
    kind = ws.exp_info.get("task_kind")
    p = perm["p_value"]
    bacc = float(balanced_accuracy_score(y, pred))
    chance = 1.0 / len(shapes)
    verdict = control_verdict(kind, p)
    res = {"model_id": model_id, "sessions": session_ids, "task_kind": kind, "source_kind": ws.source_kind,
           "label": "СИНТЕТИКА" if ws.source_kind == "simulator" else ws.source_kind,
           "balanced_accuracy": bacc, "chance": chance, "permutation": perm, "trial_level": im.trial_level(P, y, g, shapes),
           "classes": shapes, "verdict": verdict, "created": time.time(), "windows": int(len(y))}
    path = config.MODELS_DIR / model_id / "control_checks.json"
    prev = json.loads(path.read_text("utf-8")) if path.exists() else []
    path.write_text(json.dumps(prev + [res], ensure_ascii=False, indent=1, default=lambda o: None if o != o else float(o)), "utf-8")
    return res


def list_control_checks(model_id: str) -> list[dict]:
    profiles.require_model(str(model_id))
    path = config.MODELS_DIR / model_id / "control_checks.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else []
