"""Оценка распознавания мысленных образов: перестановочный тест по испытаниям, итог по испытанию,
проверка в реальном времени без показа ответа. Чистые функции — без обращения к железу и к диску (кроме check_store)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np

from .. import config

CONF_THRESHOLD = 0.6  # уверенное распознавание: вероятность лучшего класса не ниже порога
N_PERM = 2000


def bacc_int(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Сбалансированная точность для меток 0..k-1 (только классы, присутствующие в y)."""
    recalls = []
    for c in range(k):
        m = y == c
        if m.any():
            recalls.append(float((p[m] == c).mean()))
    return float(np.mean(recalls)) if recalls else float("nan")


def trial_units(groups: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Окна -> индексы испытаний. Единица — группа испытания, а не пара (группа, класс):
    покой того же испытания не считается отдельным испытанием. Метка единицы — класс задачи, если он есть."""
    keys_g = list(dict.fromkeys(groups.tolist()))
    label = {}
    for g, c in zip(groups.tolist(), y.tolist()):
        if g not in label or (label[g] in ("none", "rest") and c not in ("none", "rest")):
            label[g] = c
    keys = [(g, label[g]) for g in keys_g]
    index = {g: i for i, g in enumerate(keys_g)}
    return np.array([index[g] for g in groups.tolist()]), keys


def _session_of_group(group: str) -> str:
    """Из id испытания «session:trial» взять сессию; если формат иной — вся строка как блок."""
    s = str(group)
    return s.rsplit(":", 1)[0] if ":" in s else s


def permutation_test(y: np.ndarray, pred: np.ndarray, groups: np.ndarray, classes: list[str], n_perm: int = N_PERM,
                     seed: int = 0, sessions: np.ndarray | None = None, blocks: np.ndarray | None = None) -> dict:
    """Достоверность точности относительно случайного угадывания.

    Единица перестановки — испытание (окна одного испытания коррелированы). Если доступны сеансы
    (≥2 сеанса с ≥2 испытаниями в каждом), метки переставляются *внутри сеанса*, чтобы сохранить
    структуру сеансов и блочной рандомизации. Иначе — свободная перестановка между всеми испытаниями.
    p = (1 + число перестановок с точностью не ниже наблюдаемой) / (1 + n_perm).

    Покой внутри испытания («none») не переставляется: он известен из расписания, поэтому подмена покоя меткой задачи сделала бы
    значимым даже постоянный ответ «покой». Тест отвечает только на вопрос, различаются ли классы ЗАДАЧИ между собой.
    Если класс задачи один (начало и конец внутренней речи), метки «задача/покой» меняются местами внутри испытания.
    """
    k = len(classes)
    cmap = {c: i for i, c in enumerate(classes)}
    yi = np.array([cmap[c] for c in y])
    pi = np.array([cmap[c] for c in pred])
    unit_idx, keys = trial_units(groups, y)
    unit_lab = np.array([cmap[c] for _, c in keys])
    obs = bacc_int(yi, pi, k)
    n_units = len(keys)
    own = yi == unit_lab[unit_idx]  # окна с меткой испытания; остальные - покой внутри него
    has_rest = bool((~own).any())
    is_task = np.array([c not in ("none", "rest") for _, c in keys]) if has_rest else np.ones(n_units, bool)  # испытание без окон задачи не участвует
    if sessions is not None and len(sessions) == len(y):
        unit_sess = np.array([str(sessions[unit_idx == u][0]) for u in range(n_units)])
    else:
        unit_sess = np.array([_session_of_group(g) for g, _ in keys])
    n_sess = len(set(unit_sess.tolist()))
    blocked = n_sess >= 2 and all(int((unit_sess == s).sum()) >= 2 for s in set(unit_sess.tolist()))
    if blocks is not None and len(blocks) == len(y):
        unit_block = np.array([blocks[unit_idx == u][0] for u in range(n_units)])
    else:
        unit_block = None
    method = ("перестановка меток между испытаниями внутри блока"
              if unit_block is not None else
              "перестановка меток между испытаниями внутри сеанса" if blocked else "перестановка меток между испытаниями")
    out = {"observed": obs, "n_trials": n_units, "n_perm": 0, "p_value": None, "null_mean": None, "null_p95": None,
           "method": method, "n_sessions": int(n_sess), "session_blocked": bool(blocked), "uninformative": False}
    out["n_trials"] = int(is_task.sum())
    swap = has_rest and len(set(unit_lab[is_task].tolist())) == 1
    if swap:
        out["method"] = "обмен меток «задача» и «покой» внутри испытания"
    elif has_rest:
        out["method"] += "; покой не переставляется, проверяется только различие задач"
    if is_task.sum() < 6 or (len(set(unit_lab[is_task].tolist())) < 2 and not swap):
        out["note"] = "слишком мало испытаний для перестановочного теста"
        return out
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)

    if swap:
        both = np.array([own[unit_idx == u].any() and (~own[unit_idx == u]).any() for u in range(n_units)])
        rest_of = np.zeros(n_units, dtype=int)
        rest_of[unit_idx[~own]] = yi[~own]

    def _null_labels() -> np.ndarray:
        if swap:
            flip = (both & (rng.random(n_units) < 0.5))[unit_idx]
            return np.where(flip, np.where(own, rest_of[unit_idx], unit_lab[unit_idx]), yi)
        return np.where(own, _permute_labels()[unit_idx], yi)

    def _permute_labels() -> np.ndarray:
        lab = unit_lab.copy()
        if unit_block is not None:
            for b in set(unit_block.tolist()):
                idx = np.where((unit_block == b) & is_task)[0]
                if len(idx) > 1:
                    lab[idx] = lab[idx][rng.permutation(len(idx))]
            return lab
        if blocked:
            for s in set(unit_sess.tolist()):
                idx = np.where((unit_sess == s) & is_task)[0]
                lab[idx] = lab[idx][rng.permutation(len(idx))]
            return lab
        idx = np.where(is_task)[0]
        lab[idx] = lab[idx][rng.permutation(len(idx))]
        return lab

    for i in range(n_perm):
        null[i] = bacc_int(_null_labels(), pi, k)
    out.update(n_perm=n_perm, p_value=float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm)),
               null_mean=float(null.mean()), null_p95=float(np.quantile(null, 0.95)))
    return out


def trial_level(proba: np.ndarray, y: np.ndarray, groups: np.ndarray, classes: list[str]) -> dict:
    """Решение по испытанию: средние вероятности окон интервала задачи -> лучший класс. Окна покоя того же испытания не усредняются."""
    unit_idx, keys = trial_units(groups, y)
    true, pred = [], []
    for u, (_, c) in enumerate(keys):
        m = (unit_idx == u) & (y == c)
        true.append(c)
        pred.append(classes[int(proba[m].mean(0).argmax())])
    true, pred = np.array(true), np.array(pred)
    cmap = {c: i for i, c in enumerate(classes)}
    ti = np.array([cmap[c] for c in true])
    pi = np.array([cmap[c] for c in pred])
    return {"n_trials": int(len(true)), "balanced_accuracy": bacc_int(ti, pi, len(classes)),
            "accuracy": float((true == pred).mean()) if len(true) else None}


def shape_proba(proba: np.ndarray, cls_order: list[str], shape_classes: list[str]) -> np.ndarray:
    """Вероятности только по образам (класс «нет команды» убран, остальное перенормировано)."""
    idx = [cls_order.index(c) for c in shape_classes]
    sub = proba[:, idx]
    return sub / np.clip(sub.sum(1, keepdims=True), 1e-12, None)


def mean_proba_by_true(proba: np.ndarray, y: np.ndarray, classes: list[str]) -> list[list[float]]:
    """Строка — истинный образ, столбец — средняя вероятность, присвоенная моделью каждому образу."""
    return [[float(proba[y == t][:, j].mean()) if (y == t).any() else float("nan") for j in range(len(classes))] for t in classes]


# ---------------------------------------------------------------------------------------------------------------
@dataclass
class ImageryCheck:
    """Проверка в реальном времени. Во время испытания накапливаются только вероятности (участнику не показываются);
    итог и правильный ответ раскрываются, когда интервал представления закончился."""
    classes: list[str]
    model_id: str
    synthetic: bool
    protocol_id: str
    threshold: float = CONF_THRESHOLD
    trials: list[dict] = field(default_factory=list)
    _probas: list[np.ndarray] = field(default_factory=list)
    _t: list[float] = field(default_factory=list)

    def begin_trial(self) -> None:
        self._probas, self._t = [], []

    def add(self, proba: dict[str, float], t_since_start: float) -> None:
        self._probas.append(np.array([proba.get(c, 0.0) for c in self.classes], dtype=float))
        self._t.append(float(t_since_start))

    def finish_trial(self, trial: int, target: str) -> dict:
        """Итог испытания. Принудительная классификация (argmax) и уверенное решение считаются отдельно:
        отказ — есть окна, но max(proba) < порога; correct относится только к принудительному argmax."""
        if not self._probas:
            res = {"trial": trial, "target": target, "predicted": None, "confident": False, "abstained": True,
                   "correct": False, "correct_confident": None, "n_windows": 0,
                   "proba": {c: 0.0 for c in self.classes}, "first_confident_s": None}
        else:
            P = np.stack(self._probas)
            mean = P.mean(0)
            shapes = [c for c in self.classes if c not in ("none", "rest")]
            shape_idx = [self.classes.index(c) for c in shapes] or list(range(len(self.classes)))
            top_all = int(mean.argmax())
            top = shape_idx[int(np.argmax(mean[shape_idx]))]
            predicted = self.classes[top]
            rest_wins = self.classes[top_all] in ("none", "rest")
            confident = bool((not rest_wins) and mean[top] >= self.threshold)
            first = next((self._t[i] for i, p in enumerate(P)
                          if p[top] >= self.threshold and int(p.argmax()) == top), None)
            res = {"trial": trial, "target": target, "predicted": None if rest_wins else predicted,
                   "forced_shape": predicted, "confident": confident,
                   "abstained": rest_wins or not confident, "correct": predicted == target,  # принудительный выбор среди образов; победа покоя — отказ, но не ошибка принуждения
                   "correct_confident": (predicted == target) if confident else None,
                   "n_windows": int(len(P)),
                   "proba": {c: float(v) for c, v in zip(self.classes, mean)}, "first_confident_s": first}
        self.trials.append(res)
        self._probas, self._t = [], []
        return res

    def summary(self) -> dict:
        """Метрики не смешиваются: принудительная классификация, уверенные решения, отказы — отдельно."""
        shape = [c for c in self.classes if c != config.NO_COMMAND]
        done = [t for t in self.trials if t["target"] in shape]
        n = len(done)
        forced = [t for t in done if t.get("forced_shape") or t["predicted"] is not None]
        confident = [t for t in done if t.get("confident")]
        abstained = [t for t in done if t.get("abstained")]
        correct_forced = sum(1 for t in forced if t["correct"])
        correct_conf = sum(1 for t in confident if t.get("correct_confident"))
        chance = 1.0 / max(1, len(shape))
        recalls = []
        conf_mat = {a: {b: 0 for b in shape} for a in shape}
        for t in forced:
            pred = t.get("forced_shape") or t["predicted"]
            if pred in conf_mat[t["target"]]:
                conf_mat[t["target"]][pred] += 1
        for c in shape:
            row = [t for t in forced if t["target"] == c]
            if row:
                recalls.append(sum(1 for t in row if t["correct"]) / len(row))
        times = [t["first_confident_s"] for t in done if t["first_confident_s"] is not None]
        forced_acc = (correct_forced / len(forced)) if forced else None
        conf_acc = (correct_conf / len(confident)) if confident else None
        return {
            "model_id": self.model_id, "protocol_id": self.protocol_id, "synthetic": self.synthetic,
            "n_trials": n,
            "forced_decisions": len(forced), "confident_decisions": len(confident), "abstentions": len(abstained),
            "correct_forced": correct_forced, "correct_confident": correct_conf,
            "forced_accuracy": forced_acc, "confident_accuracy": conf_acc,
            # совместимость: accuracy/correct = принудительная классификация (не смешивать с уверенной)
            "correct": correct_forced, "accuracy": forced_acc,
            "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
            "chance": chance, "confident_trials": len(confident),
            "median_first_confident_s": float(np.median(times)) if times else None,
            "confusion": {"classes": shape, "matrix": [[conf_mat[a][b] for b in shape] for a in shape]},
            "threshold": self.threshold,
        }


def checks_dir():
    d = config.PROFILE_DIR / "imagery_checks"  # внутри каталога активного профиля: результаты не смешиваются
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_check(chk: ImageryCheck) -> str:
    cid = time.strftime("%Y%m%d-%H%M%S")
    data = {"id": cid, "profile_id": config.ACTIVE_PROFILE_ID, "saved": time.time(), "summary": chk.summary(), "trials": chk.trials}
    (checks_dir() / f"{cid}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=lambda o: None if o != o else float(o)), "utf-8")
    return cid


def list_checks() -> list[dict]:
    out = []
    for p in sorted(checks_dir().glob("*.json"), reverse=True):
        try:
            d = json.loads(p.read_text("utf-8"))
            if d.get("profile_id") == config.ACTIVE_PROFILE_ID:
                out.append({"id": d["id"], "saved": d["saved"], **d["summary"]})
        except Exception:
            continue
    return out
