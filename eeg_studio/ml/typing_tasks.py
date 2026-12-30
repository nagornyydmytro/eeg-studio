"""P3: отдельные задачи классификации поверх размеченных исследований печати/чтения/внутренней речи + проверки научной честности.

Это НЕ декодирование произвольного текста. Классические модели — базовый уровень; интерфейсы для будущих специализированных
нейросетей описаны в decoders.py без загрузки тяжёлых моделей. Метрики считаются на независимых сеансах (train.train).
Результаты на синтетике — проверка конвейера, а не доказательство распознавания внутренней речи.
"""
from __future__ import annotations

import datetime

import numpy as np

from .. import profiles, storage, studies
from .. import config
from ..config import NO_COMMAND
from . import dataset as ds
from . import train as train_mod

TASKS = {
    "onset_offset": {"title": "Начало и конец внутренней речи", "desc": "Интервал внутренней речи против паузы; слова не различаются.",
                     "modes": ["inner", "delayed", "closed_loop", "imagined_typing", "free", "free_neural"], "rest": True},
    "vocabulary": {"title": "Малый фиксированный словарь", "desc": "Различение слов небольшого словаря (до 12) в окне задачи.", "modes": ["inner", "silent", "overt", "physical", "recall", "delayed", "closed_loop"], "rest": False},
    "chars": {"title": "Отдельные символы", "desc": "Различение символов (мысленная печать) из малого набора.", "modes": ["imagined_typing"], "rest": False},
    "word_groups": {"title": "Ограниченные группы слов", "desc": "Группы слов (например, короткие/длинные); пользователь задаёт соответствие.", "modes": ["inner", "silent", "overt", "physical", "recall", "delayed", "closed_loop"], "rest": False},
}
MAX_VOCAB = 12


class TaskError(ValueError):
    pass


def task_def(task_id: str, params: dict | None = None, vocab: list | None = None) -> dict:
    t = TASKS.get(task_id)
    if t is None:
        raise TaskError("неизвестная задача")
    params = params or {}
    if task_id == "onset_offset":
        return {"id": task_id, "class_map": None, "drop_rest": False, "single_class": "inner_speech"}
    if task_id in ("vocabulary", "chars"):
        if vocab and len(vocab) > MAX_VOCAB:
            raise TaskError(f"словарь не больше {MAX_VOCAB} классов: произвольный текст не декодируется")
        return {"id": task_id, "class_map": None, "drop_rest": True}
    groups = params.get("groups")
    if not isinstance(groups, dict) or not 2 <= len(groups) <= 6:
        raise TaskError("groups: от 2 до 6 групп вида {группа: [слова]}")
    cmap = {}
    for g, words in groups.items():
        if not isinstance(g, str) or not g.isidentifier() or not isinstance(words, list) or not words:
            raise TaskError("группа: идентификатор и непустой список слов")
        for w in words:
            if w in cmap:
                raise TaskError(f"слово {w!r} входит в несколько групп")
            cmap[w] = g
    return {"id": task_id, "class_map": cmap, "drop_rest": True}


def _check_sessions(session_ids: list[str], mode_study: str | None = None) -> dict:
    metas = []
    for sid in session_ids:
        if not profiles.profile_owns_session(sid):
            raise TaskError(f"сессия {sid} не принадлежит активному профилю")
        m = storage.open_session(sid).meta
        metas.append(m)
    ids = {(m.get("experiment") or {}).get("study_id") or (m.get("experiment") or {}).get("id") for m in metas}
    if len(ids) != 1 or not next(iter(ids)) or not str(next(iter(ids))).startswith("txt_"):
        raise TaskError("нужны сеансы ровно одного режима печати/чтения: режимы не смешиваются")
    if mode_study and next(iter(ids)) != mode_study:
        raise TaskError("сеансы другого режима")
    return {"study_id": next(iter(ids)), "metas": metas}


def train_task(task_id: str, session_ids: list[str], params: dict | None = None, on_progress=None) -> dict:
    info = _check_sessions(session_ids)
    st = studies.BY_ID[info["study_id"]]
    mode = st.typing_mode
    if mode not in TASKS[task_id]["modes"]:
        raise TaskError(f"задача «{TASKS[task_id]['title']}» не применима к режиму «{st.title}»")
    vocab = ((info["metas"][0].get("experiment") or {}).get("classes")) or []
    if len({(m.get("experiment") or {}).get("vocab_digest") for m in info["metas"]}) > 1:
        raise TaskError("сеансы с разными словарями не объединяются")
    task = task_def(task_id, params, vocab)
    if task_id == "onset_offset":
        task["class_map"] = {c: "inner_speech" for c in vocab}
    kw = {k: v for k, v in (params or {}).items() if k in ("win_s", "step_s", "only_candidates", "seed")}
    res = train_mod.train(session_ids, on_progress=on_progress, task=task, **kw)
    res["typing_checks"] = scientific_checks(session_ids, task, res, win_s=kw.get("win_s", 2.0), step_s=kw.get("step_s", 0.5))
    if res["typing_checks"].get("cross_day", {}).get("status") != "PASS":
        res["validated"] = False
        res.setdefault("validation_notes", []).append("нет отдельного тестового дня")
    if res["typing_checks"].get("flags"):
        res["validated"] = False
        res.setdefault("validation_notes", []).append("есть флаги проверок исследования печати")
    if not res["validated"]:  # приложение читает допуск из файла модели: он не должен расходиться с итогом
        from . import trust
        mp = config.MODELS_DIR / res["id"] / "model.joblib"
        b = trust.load(mp)
        b["meta"].update(validated=False, validation_notes=res["validation_notes"])
        trust.save(b, mp)
    import json
    (config.MODELS_DIR / res["id"] / "typing_checks.json").write_text(json.dumps(res["typing_checks"], ensure_ascii=False, default=str), "utf-8")
    (config.MODELS_DIR / res["id"] / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), "utf-8")
    return res


# ---------------------------------------------------------------- научные проверки

def _order_memorization(ws: ds.WindowSet) -> dict:
    """Предсказание класса только по предыдущему классу в последовательности (без EEG). Должно быть около шанса при сбалансированном порядке."""
    seq: dict[str, list[tuple[float, str]]] = {}
    seen = set()
    for g, y, t, s in zip(ws.groups, ws.y, ws.t_start, ws.sessions):
        if y == NO_COMMAND or g in seen:
            continue
        seen.add(g)
        seq.setdefault(str(s), []).append((float(t), str(y)))
    order = ws.session_order
    if len(order) < 2:
        return {"status": "NOT_TESTED", "reason": "нужны минимум два сеанса"}
    tr = [x for s in order[:-1] for x in [seq.get(s, [])]]
    te = seq.get(order[-1], [])
    table: dict[str, dict[str, int]] = {}
    for sq in tr:
        ys = [c for _, c in sorted(sq)]
        for a, b in zip(ys, ys[1:]):
            table.setdefault(a, {}).setdefault(b, 0)
            table[a][b] += 1
    ys = [c for _, c in sorted(te)]
    ok = n = 0
    for a, b in zip(ys, ys[1:]):
        if a in table and table[a]:
            n += 1
            ok += max(table[a], key=table[a].get) == b
    classes = sorted({c for sq in seq.values() for _, c in sq})
    chance = 1.0 / max(1, len(classes))
    acc = ok / n if n else None
    return {"status": "PASS" if acc is not None and acc <= chance + 0.15 else ("FAIL" if acc is not None else "NOT_TESTED"), "order_only_accuracy": acc,
            "chance": chance, "n": n, "note": "порядок стимулов не должен предсказывать класс без EEG"}


def _finger_activity(session_ids: list[str], ws: ds.WindowSet, win_s: float) -> dict:
    keys = n_stray = 0
    inside = tot = 0
    fs = ws.fs
    for sid in session_ids:
        r = storage.open_session(sid)
        ks = np.array(sorted(int(e["sample"]) for e in ds.iter_events(r, ("key_down", "stray_key")) if e.get("sample") is not None), dtype=np.int64)
        keys += len(ks)
        n_stray += sum(1 for _ in ds.iter_events(r, ("stray_key",)))
        m = ws.sessions == sid
        if len(ks) and m.any():
            a = (ws.t_start[m] * fs).astype(np.int64)
            i0 = np.searchsorted(ks, a, side="left")
            i1 = np.searchsorted(ks, a + int(win_s * fs), side="left")
            inside += int((i1 > i0).sum())
        tot += int(m.sum())
    return {"key_events": keys, "stray_keys": n_stray, "windows_with_key": inside, "windows": tot, "dropped_invalid_windows": ws.dropped_invalid,
            "share": (inside / tot) if tot else None, "note": "нажатия в мысленных фазах делают испытание недействительным; окна из них исключены"}


def scientific_checks(session_ids: list[str], task: dict, result: dict, win_s: float = 2.0, step_s: float = 0.5) -> dict:
    ws = ds.build_windows(session_ids, win_s=win_s, step_s=step_s, reject_artifacts=False, task=task)
    tr_m, te_m, desc = train_mod._split_train_test(ws)
    leak = {"train_te_sessions_overlap": sorted(set(ws.sessions[tr_m].tolist()) & set(ws.sessions[te_m].tolist())),
            "train_te_group_overlap": int(len(set(ws.groups[tr_m].tolist()) & set(ws.groups[te_m].tolist()))), "split": desc}
    leak["status"] = "PASS" if not leak["train_te_group_overlap"] else "FAIL"
    leak["note"] = "группы (испытания) не делятся между обучением и тестом" + ("" if not leak["train_te_sessions_overlap"] else "; сеансы пересекаются (оценка не независима по сеансам)")
    chk = result.get("checks", {})
    n_ctx = {}
    for c in sorted(set(ws.y.tolist()) - {NO_COMMAND}):
        n_ctx[c] = len({g for g, y in zip(ws.groups, ws.y) if y == c})
    days = sorted({datetime.date.fromtimestamp(t).isoformat() for t in result.get("data", {}).get("days", []) if isinstance(t, (int, float))} | set(result.get("data", {}).get("days", [])))
    out = {
        "leakage": leak, "order_memorization": _order_memorization(ws), "finger_activity": _finger_activity(session_ids, ws, win_s),
        "muscle_artifact_probe": {"emg": chk.get("emg_probe"), "flagged": any("EMG" in f or "мышеч" in f for f in chk.get("flags", []))},
        "eye_artifact_probe": {"eog": chk.get("eog_probe"), "flagged": any("EOG" in f for f in chk.get("flags", []))},
        "stimulus_reaction": {"early_window_probe": chk.get("early_window_probe"), "flagged": any("реакция на сам стимул" in f for f in chk.get("flags", [])),
                              "note": "окна берутся только после исчезновения текста (фазы show/delay исключены)"},
        "same_word_contexts": {"trials_per_class": n_ctx, "min": min(n_ctx.values()) if n_ctx else 0,
                               "note": "каждое испытание — отдельный контекст; испытания не делятся между train/test"},
        "cross_day": {"days": days, "status": "PASS" if result.get("data", {}).get("test_day_held_out") else "NOT_TESTED",
                      "note": "тестовый день должен отсутствовать в обучении"},
        "unknown_words": {"status": "NOT_TESTED", "note": "оценка отказа на неизвестных словах: см. abstain_unknown()"},
        "synthetic_notice": "Положительный результат на синтетике не доказывает распознавание внутренней речи." if ws.source_kind == "simulator" else None,
    }
    out["flags"] = [k for k in ("order_memorization", "leakage") if out[k].get("status") == "FAIL"] + \
                   [k for k in ("muscle_artifact_probe", "eye_artifact_probe", "stimulus_reaction") if out[k].get("flagged")]
    return out


def abstain_unknown(session_ids: list[str], hold_out: list[str], thr: float | None = None, win_s: float = 2.0, step_s: float = 0.5) -> dict:
    """Модель обучается без нескольких слов; на их окнах доля отказов (низкая уверенность) показывает, угадывает ли модель неизвестное."""
    from sklearn.base import clone
    from .models import candidates
    ws = ds.build_windows(session_ids, win_s=win_s, step_s=step_s, task={"id": "vocabulary", "class_map": None, "drop_rest": True})
    known = ~np.isin(ws.y, hold_out)
    if known.sum() == 0 or (~known).sum() == 0 or len(set(ws.y[known].tolist())) < 2:
        raise TaskError("недостаточно данных для проверки неизвестных слов")
    est = clone(candidates(ws.fs, len(set(ws.y[known].tolist())))["bp_lda"][1])
    est.fit(ws.X[known], ws.y[known])
    P = est.predict_proba(ws.X[~known]).max(1)
    K = len(est.classes_)
    thr = thr or max(0.5, 1.5 / K)
    return {"hold_out": list(hold_out), "n_windows": int((~known).sum()), "threshold": thr, "abstain_rate": float((P < thr).mean()),
            "wrongly_confident_rate": float((P >= thr).mean()), "note": "для неизвестных слов желателен высокий отказ"}


def compare_decoders(session_ids: list[str], win_s: float = 2.0, step_s: float = 0.5, alpha: float = 0.5) -> dict:
    """«Только EEG», «только текст» и «вместе» на ОДНИХ И ТЕХ ЖЕ испытаниях последнего сеанса. Приор учится по порядку слов обучающих сеансов;
    контекст - предыдущее подтверждённое слово. Вес alpha задан заранее и по тесту не подбирается. Польза EEG = «вместе» лучше «только текст»."""
    from sklearn.base import clone
    from sklearn.metrics import balanced_accuracy_score
    from . import decoders as D
    from .models import candidates
    _check_sessions(session_ids)
    ws = ds.build_windows(session_ids, win_s=win_s, step_s=step_s, task={"id": "vocabulary", "class_map": None, "drop_rest": True})
    order = ws.session_order
    if len(order) < 2:
        raise TaskError("нужны минимум два сеанса: последний целиком служит проверкой")
    te_m = ws.sessions == order[-1]
    vocab = sorted(set(ws.y[~te_m].tolist()))
    if len(vocab) < 2 or not set(ws.y[te_m].tolist()) <= set(vocab):
        raise TaskError("слова проверочного сеанса должны встречаться в обучающих")

    def trials(sid):
        m = ws.sessions == sid
        first: dict[str, tuple] = {}
        for g, y, t in zip(ws.groups[m], ws.y[m], ws.t_start[m]):
            if g not in first or t < first[g][0]:
                first[g] = (float(t), str(y))
        return sorted((t, g, y) for g, (t, y) in first.items())

    prior = D.BigramPrior([[y for _, _, y in trials(s)] for s in order[:-1]])
    est = clone(candidates(ws.fs, len(vocab))["bp_lda"][1]).fit(ws.X[~te_m], ws.y[~te_m])
    P, g_te, cls = est.predict_proba(ws.X[te_m]), ws.groups[te_m], [str(c) for c in est.classes_]
    true, pred, ctx = [], {"eeg_only": [], "text_only": [], "combined": []}, []
    for _, g, y in trials(order[-1]):
        pe = dict(zip(cls, map(float, P[g_te == g].mean(0))))
        pt = prior.prior(ctx, vocab)
        for k, d in (("eeg_only", pe), ("text_only", pt), ("combined", D.combine(pe, pt, alpha))):
            pred[k].append(max(d, key=d.get))
        true.append(y)
        ctx.append(y)
    ok = {k: np.array(v) == np.array(true) for k, v in pred.items()}
    better, worse = int((ok["combined"] & ~ok["text_only"]).sum()), int((~ok["combined"] & ok["text_only"]).sum())
    from scipy.stats import binomtest
    p = float(binomtest(better, better + worse, 0.5, alternative="greater").pvalue) if better + worse else 1.0
    sim = ws.source_kind == "simulator"
    return {"task": "decoder_comparison", "n_trials": len(true), "vocab": vocab, "chance": 1.0 / len(vocab), "alpha": alpha, "test_session": order[-1],
            "results": {k: {"balanced_accuracy": float(balanced_accuracy_score(true, v)), **D.error_rates(true, v)} for k, v in pred.items()},
            "eeg_adds_to_text": {"better": better, "worse": worse, "p_value": p, "supported": bool(p < 0.05 and not sim)},
            "source_kind": ws.source_kind, "label": "СИНТЕТИКА" if sim else ws.source_kind, "practical_ready": False,
            "note": "контекст приора - верное предыдущее слово; польза EEG доказывается только превышением «только текст»",
            "warnings": ["Данные синтетические: результат не является научным."] if sim else []}


def compare_modes(by_mode: dict[str, list[str]], task_id: str = "vocabulary", params: dict | None = None) -> dict:
    """Физическая печать против внутренней речи: КАЖДЫЙ режим обучается отдельно на своих сеансах; наборы не смешиваются."""
    out = {}
    for mode, sids in by_mode.items():
        try:
            r = train_task(task_id, sids, params)
            out[mode] = {"balanced_accuracy": r["test"]["balanced_accuracy"], "chance": r["test"]["chance"], "p_value": r["test"]["permutation"]["p_value"],
                         "study_id": r["study_id"], "validated": r["validated"], "flags": r["typing_checks"]["flags"]}
        except Exception as e:
            out[mode] = {"error": f"{type(e).__name__}: {e}"}
    return {"task": task_id, "modes": out, "note": "сравнение результатов раздельных моделей; данные режимов не объединялись"}


def transfer(model_id: str, target_sessions: list[str]) -> dict:
    """Перенос между режимами: модель режима A проверяется на сеансах режима B ТОЛЬКО по общим классам (словам). Это отдельная оценка, не обучение."""
    b = train_mod.load_model(model_id)
    meta, est = b["meta"], b["model"]
    info = _check_sessions(target_sessions)
    if info["study_id"] == meta.get("study_id"):
        raise TaskError("для переноса нужен другой режим; для того же используйте обычную проверку")
    if meta.get("source_kind") != info["metas"][0].get("source_kind"):
        raise TaskError("перенос между разными источниками данных (simulator/device) недопустим")
    common = sorted(set(meta.get("class_set", [])) & set(((info["metas"][0].get("experiment") or {}).get("classes")) or []))
    if len(common) < 2:
        raise TaskError("нет не менее двух общих классов")
    ws = ds.build_windows(target_sessions, win_s=meta["win_s"], step_s=meta["step_s"], task={"id": "vocabulary", "class_map": None, "drop_rest": True},
                          only_classes=common)
    m = np.isin(ws.y, common)
    if not m.any():
        raise TaskError("нет окон общих классов")
    P = est.predict_proba(ws.X[m])
    cls = list(est.classes_)
    idx = [cls.index(c) for c in common if c in cls]
    P2 = P[:, idx]
    pred = np.array([cls[i] for i in idx])[P2.argmax(1)]
    acc = float((pred == ws.y[m]).mean())
    from sklearn.metrics import balanced_accuracy_score
    return {"source_study": meta.get("study_id"), "target_study": info["study_id"], "common_classes": common, "n": int(m.sum()), "accuracy": acc,
            "balanced_accuracy": float(balanced_accuracy_score(ws.y[m], pred)), "chance": 1.0 / len(common),
            "note": "оценка переноса; режимы остаются отдельными датасетами, смешивания нет"}
