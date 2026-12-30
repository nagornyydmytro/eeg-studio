"""P7: предобученные модели и общий персональный энкодер.
(1) Реестр внешних предобученных EEG-моделей: лицензия, размер, число каналов, годность для 6 каналов. Загрузка НЕ выполняется автоматически;
    модель допускается только при локальных весах и совпадении требований. Реалистично: LaBraM/BIOT и др. обучены на многоканальной ЭЭГ.
(2) Персональный энкодер: самообучение на ваших неразмеченных окнах (маскированное восстановление) в окружении .venv-ml. Затем замороженный энкодер +
    линейный зонд на нескольких размеченных примерах (few-shot), сравнение с обучением с нуля (EEGNet) и классическим bp_lda; непрерывное обучение
    (дообучение на новых сеансах) с проверкой «забывания» на отложенных окнах старых."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from .. import config
from . import dataset as ds
from . import nets_lab as NL
from .models import candidates

REGISTRY = [
    {"id": "labram", "name": "LaBraM", "license": "см. репозиторий весов (уточнить перед использованием)", "channels_required": "10-20, до 128", "min_channels": 19, "size_mb": 22,
     "ref": "Jiang et al. 2024, ICLR"},
    {"id": "biot", "name": "BIOT", "license": "см. репозиторий весов (уточнить перед использованием)", "channels_required": "произвольные (токены каналов)", "min_channels": 1, "size_mb": 12,
     "ref": "Yang et al. 2023, NeurIPS"},
    {"id": "eegpt", "name": "EEGPT", "license": "см. репозиторий весов", "channels_required": "58 каналов", "min_channels": 19, "size_mb": 100, "ref": "Wang et al. 2024"},
    {"id": "personal_ssl", "name": "Персональный энкодер (самообучение)", "license": "ваши данные; веса остаются локальными", "channels_required": "ровно как в обучающих данных",
     "min_channels": 1, "size_mb": 0.2, "ref": "маскированное восстановление; реализовано в проекте"},
]
WEIGHTS_DIR = lambda: config.WEIGHTS_DIR / "pretrained"


SUPPORTED_ARCH = {"project_encoder_v1"}
_MANIFEST_KEYS = ("architecture", "n_channels", "embedding_dim", "weights", "sha256", "norm_mean", "norm_std", "fs", "n_samples", "license", "source")


class AdapterError(ValueError):
    pass


def load_manifest(model_id: str, n_channels: int | None = None) -> dict:
    """Проверка локальных внешних весов: каталог, manifest, поддерживаемая архитектура, лицензия/происхождение, sha256 файла весов, число каналов."""
    if not model_id or any(c in model_id for c in "/\\.:"):
        raise AdapterError("недопустимый идентификатор модели")
    d = WEIGHTS_DIR() / model_id
    mp = d / "manifest.json"
    if not mp.is_file():
        raise AdapterError("нет manifest.json: локальные веса не найдены (автоматическая загрузка запрещена)")
    try:
        man = json.loads(mp.read_text("utf-8"))
    except ValueError as e:
        raise AdapterError(f"manifest.json повреждён: {e}")
    miss = [k for k in _MANIFEST_KEYS if k not in man]
    if miss:
        raise AdapterError("в manifest нет полей: " + ", ".join(miss))
    if man["architecture"] not in SUPPORTED_ARCH:
        raise AdapterError(f"архитектура {man['architecture']!r} не реализована в адаптере")
    if not str(man["license"]).strip() or not str(man["source"]).strip():
        raise AdapterError("укажите лицензию и происхождение весов")
    w = d / str(man["weights"])
    if w.name != man["weights"] or not w.is_file():
        raise AdapterError("файл весов отсутствует")
    import hashlib
    if hashlib.sha256(w.read_bytes()).hexdigest() != man["sha256"]:
        raise AdapterError("sha256 весов не совпадает с manifest (файл изменён или повреждён)")
    if n_channels is not None and int(n_channels) != int(man["n_channels"]):
        raise AdapterError(f"веса рассчитаны на {man['n_channels']} каналов, во входе {n_channels}: недостающие каналы не придумываются")
    if len(man["norm_mean"]) != int(man["n_channels"]) or len(man["norm_std"]) != int(man["n_channels"]):
        raise AdapterError("нормировка в manifest не соответствует числу каналов")
    return {**man, "_dir": str(d), "_weights_path": str(w)}


def export_encoder(job: str | Path, model_id: str, *, fs: float, n_samples: int, license_: str = "own", source: str = "personal_ssl") -> dict:
    """Экспорт обученного персонального энкодера (result самообучения: pretrain()['job']) во внешний формат: safetensors + manifest."""
    job = Path(job)
    out = WEIGHTS_DIR() / model_id
    if any(c in model_id for c in "/\\.:") or not model_id:
        raise AdapterError("недопустимый идентификатор модели")
    cfg = {"mode": "export", "out_dir": str(out)}
    (job / "cfg.json").write_text(json.dumps(cfg), "utf-8")
    (job / "result.json").unlink(missing_ok=True)
    import subprocess
    subprocess.run([str(NL.ML_PY), "-m", "eeg_studio.ml.nets_worker", str(job)], cwd=str(config.ROOT), capture_output=True, text=True, timeout=300)
    if not (job / "result.json").exists():
        raise RuntimeError("экспорт энкодера не выполнен")
    mp = out / "manifest.json"
    man = json.loads(mp.read_text("utf-8"))
    man.update({"fs": float(fs), "n_samples": int(n_samples), "license": license_, "source": source})
    mp.write_text(json.dumps(man), "utf-8")
    return load_manifest(model_id)


def _preprocess(windows, man: dict, fs: float | None) -> np.ndarray:
    x = np.asarray(windows)
    if x.dtype.kind not in "fiu" or x.ndim != 3 or len(x) == 0:
        raise AdapterError("нужны числовые окна (n, каналы, время)")
    x = x.astype(np.float64)
    if not np.isfinite(x).all():
        raise AdapterError("во входных окнах есть NaN/inf")
    if x.shape[1] != int(man["n_channels"]):
        raise AdapterError(f"веса рассчитаны на {man['n_channels']} каналов, во входе {x.shape[1]}: недостающие каналы не придумываются")
    if fs is None or not fs > 0:
        raise AdapterError("укажите частоту дискретизации входа")
    if abs(fs - man["fs"]) > 1e-6:
        from fractions import Fraction
        from scipy.signal import resample_poly
        fr = Fraction(man["fs"] / fs).limit_denominator(1000)
        x = resample_poly(x, fr.numerator, fr.denominator, axis=2)
    if x.shape[2] != int(man["n_samples"]):
        raise AdapterError(f"длина окна {x.shape[2]} отсчётов после приведения к {man['fs']} Гц, веса рассчитаны на {man['n_samples']}")
    mu = np.asarray(man["norm_mean"], dtype=np.float64).reshape(1, -1, 1)
    sd = np.asarray(man["norm_std"], dtype=np.float64).reshape(1, -1, 1)
    return ((x - mu) / sd).astype(np.float32)


def run_adapter(model_id: str, windows: np.ndarray, fs: float | None = None) -> dict:
    """Адаптер. Внешние веса не скачиваются. (а) Модель реестра без реализованной архитектуры (LaBraM/BIOT/EEGPT) отклоняется даже при наличии файлов.
    (б) Локальный каталог весов с manifest (архитектура project_encoder_v1, safetensors): проверка sha256/каналов, приведение частоты, реальный инференс в .venv-ml.
    (в) personal_ssl без экспортированных весов: признаки мощности (external_weights=False), не выдаются за предобученную модель."""
    x0 = np.asarray(windows)
    if model_id in {m["id"] for m in REGISTRY}:
        row = next((m for m in eligibility(x0.shape[1] if x0.ndim == 3 else 0) if m["id"] == model_id))
        if not row["eligible"]:
            raise ValueError("; ".join(row["reasons"]) or "модель недоступна")
        if model_id != "personal_ssl":
            raise ValueError("архитектура внешней модели не реализована в адаптере: допускается только после проверки владельцем")
        x = np.asarray(windows, dtype=np.float32)
        if x.ndim != 3 or len(x) == 0:
            raise ValueError("нужны окна (n, каналы, время)")
        feat = np.log(np.mean(x ** 2, axis=2) + 1e-8)
        return {"model_id": model_id, "n": int(len(x)), "embedding_dim": int(feat.shape[1]), "embedding": feat, "external_weights": False}
    man = load_manifest(model_id)
    X = _preprocess(windows, man, fs)
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory(prefix="eeg-adapter-", dir=str(config.DATA_DIR) if config.DATA_DIR.exists() else None) as td:
        job = Path(td)
        np.save(job / "X.npy", X)
        (job / "cfg.json").write_text(json.dumps({"mode": "embed", "n_channels": int(man["n_channels"]), "weights_path": man["_weights_path"]}), "utf-8")
        subprocess.run([str(NL.ML_PY), "-m", "eeg_studio.ml.nets_worker", str(job)], cwd=str(config.ROOT), capture_output=True, text=True, timeout=300)
        rp = job / "result.json"
        res = json.loads(rp.read_text("utf-8")) if rp.exists() else {"status": "error", "error": "воркер не вернул результат"}
        if res.get("status") != "done":
            raise AdapterError("веса несовместимы с архитектурой: " + str(res.get("error")))
        E = np.load(job / "E.npy")
    return {"model_id": model_id, "n": int(len(E)), "embedding_dim": int(E.shape[1]), "embedding": E, "external_weights": True, "weights_sha256": man["sha256"], "license": man["license"]}


def eligibility(n_channels: int = 6) -> list[dict]:
    out = []
    for m in REGISTRY:
        w = WEIGHTS_DIR() / m["id"]
        has_w = m["id"] == "personal_ssl" or (w.exists() and any(w.iterdir()))
        ok_ch = n_channels >= m["min_channels"]
        reasons = []
        if not ok_ch:
            reasons.append(f"требуется не меньше {m['min_channels']} каналов, доступно {n_channels}: переносимость не проверена")
        if not has_w:
            reasons.append("нет локальных весов (автоматическая загрузка запрещена)")
        out.append({**m, "eligible": ok_ch and has_w, "reasons": reasons})
    reg_ids = {m["id"] for m in REGISTRY}
    root = WEIGHTS_DIR()
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if d.is_dir() and d.name not in reg_ids and (d / "manifest.json").exists():
            try:
                man = load_manifest(d.name, n_channels)
                out.append({"id": d.name, "name": d.name, "license": man["license"], "channels_required": str(man["n_channels"]), "min_channels": int(man["n_channels"]),
                            "size_mb": round(Path(man["_weights_path"]).stat().st_size / 1e6, 3), "ref": man["source"], "eligible": True, "reasons": [], "imported": True})
            except AdapterError as e:
                out.append({"id": d.name, "name": d.name, "eligible": False, "reasons": [str(e)], "imported": True})
    return out


def _windows(session_ids, win_s=2.0, step_s=1.0):
    ws = ds.build_windows(session_ids, win_s=win_s, step_s=step_s)
    return ws


def _few(y, k, rng):
    idx = []
    for c in np.unique(y):
        ix = np.where(y == c)[0]
        idx += list(rng.choice(ix, min(k, len(ix)), replace=False))
    return np.array(idx)


def pretrain(session_ids: list[str], *, epochs: int = 15, seed: int = 0, init_from: Path | None = None, job: Path | None = None, embed: dict | None = None, exclude_windows=None) -> dict:
    """Самообучение без меток. embed: {имя: массив} -> эмбеддинги возвращаются в result и сохраняются."""
    ws = _windows(session_ids)
    job = job or (config.PROFILE_DIR / "encoders" / ("ssl-" + str(abs(hash(tuple(session_ids))) % 10 ** 8)))
    job.mkdir(parents=True, exist_ok=True)
    X = ws.X.astype(np.float32)
    if exclude_windows is not None:
        X = X[~np.asarray(exclude_windows, dtype=bool)]
    np.save(job / "X_all.npy", X)
    for k, v in (embed or {}).items():
        np.save(job / f"{k}.npy", v.astype(np.float32))
    if init_from:
        shutil.copy(init_from, job / "encoder_init.pt")
    else:
        (job / "encoder_init.pt").unlink(missing_ok=True)
    cfg = {"mode": "ssl", "epochs": epochs, "lr": 2e-3, "batch": 64, "seed": seed, "device": "auto", "embed": list((embed or {}).keys())}
    (job / "cfg.json").write_text(json.dumps(cfg), "utf-8")
    import subprocess
    p = subprocess.run([str(NL.ML_PY), "-m", "eeg_studio.ml.nets_worker", str(job)], cwd=str(config.ROOT), capture_output=True, text=True, timeout=1800)
    if not (job / "result.json").exists():
        raise RuntimeError("энкодер не обучен: " + (p.stderr or "")[-300:])
    r = json.loads((job / "result.json").read_text("utf-8"))
    r.update({"job": str(job), "n_windows": int(len(X)), "source_kind": ws.source_kind, "encoder": str(job / "encoder.pt")})
    return r


def few_shot_eval(train_ids: list[str], pretrain_ids: list[str], ks=(3, 8), seed: int = 0, scratch_epochs: int = 20) -> dict:
    """Замороженный энкодер (предобучен на pretrain_ids БЕЗ меток) + линейный зонд на k примерах/класс против bp_lda и EEGNet с нуля на тех же k. Оценка — независимая часть."""
    from .train import _split_train_test
    ws = _windows(train_ids)
    tr, te, split_desc = _split_train_test(ws)
    held = set(ws.sessions[te].tolist())
    pretrain_ids = [s for s in pretrain_ids if s not in held]
    if not pretrain_ids:
        raise ValueError("самообучение не должно видеть отложенный тестовый сеанс")
    classes = ws.class_names
    yi = np.array([classes.index(c) for c in ws.y])
    pre = pretrain(pretrain_ids, seed=seed, embed={"train_all": ws.X[tr], "test_all": ws.X[te]})
    Etr, Ete = np.load(Path(pre["job"]) / "E_train_all.npy"), np.load(Path(pre["job"]) / "E_test_all.npy")
    rng = np.random.default_rng(seed)
    res = {}
    for k in ks:
        ix = _few(yi[tr], k, rng)
        probe = LogisticRegression(max_iter=500, C=1.0).fit((Etr[ix] - Etr[ix].mean(0)) / (Etr[ix].std(0) + 1e-6), yi[tr][ix])
        mu, sd = Etr[ix].mean(0), Etr[ix].std(0) + 1e-6
        b_probe = float(balanced_accuracy_score(yi[te], probe.predict((Ete - mu) / sd)))
        est = candidates(ws.fs, len(classes))["bp_lda"][1].fit(ws.X[tr][ix], ws.y[tr][ix])
        b_cls = float(balanced_accuracy_score(ws.y[te], est.predict(ws.X[te])))
        sjob = config.DATA_DIR / f"scratch_{k}"
        shutil.rmtree(sjob, ignore_errors=True)
        out = NL.run_job(sjob, "eegnet", ws.X[tr][ix].astype(np.float32), yi[tr][ix], np.arange(len(ix)), ws.X[te].astype(np.float32), yi[te], len(classes), ws.fs, epochs=scratch_epochs, patience=99, seed=seed)
        shutil.rmtree(sjob, ignore_errors=True)
        res[str(k)] = {"frozen_encoder_probe": b_probe, "bp_lda_few": b_cls, "eegnet_scratch": out.get("test_bacc"), "n_labeled": int(len(ix))}
    return {"task": "few_shot_transfer", "split": split_desc, "classes": classes, "chance": 1.0 / len(classes), "by_k": res, "pretrain": {k: pre[k] for k in ("n_windows", "loss", "device")},
            "source_kind": ws.source_kind, "label": "СИНТЕТИКА" if ws.source_kind == "simulator" else ws.source_kind, "practical_ready": False,
            "note": "энкодер обучен без меток на указанных сеансах; метки теста и обучающих примеров в самообучении не использовались",
            "warnings": (["Данные синтетические: результат не является научным."] if ws.source_kind == "simulator" else [])}


def continual_eval(old_ids: list[str], new_ids: list[str], seed: int = 0) -> dict:
    """Дообучение энкодера на новых сеансах: ошибка восстановления на отложенных окнах СТАРЫХ сеансов до и после (забывание) и на новых."""
    old = _windows(old_ids)
    new = _windows(new_ids)
    if old.source_kind != new.source_kind or list(old.positions) != list(new.positions):
        raise ValueError("непрерывное обучение: источник или монтаж старых и новых сеансов различаются")
    hold_mask = np.zeros(len(old.X), dtype=bool)
    hold_mask[::3] = True
    hold_old = old.X[hold_mask].astype(np.float32)
    a = pretrain(old_ids, seed=seed, embed={"hold_old": hold_old}, exclude_windows=hold_mask)
    base = Path(a["job"]) / "encoder.pt"
    b = pretrain(new_ids, seed=seed, init_from=base, job=config.PROFILE_DIR / "encoders" / "ssl-continued", embed={"hold_old": hold_old})
    # смещение эмбеддингов старых окон: косинус средних до/после (1 — без смещения)
    Ea, Eb = np.load(Path(a["job"]) / "E_hold_old.npy"), np.load(Path(b["job"]) / "E_hold_old.npy")
    cos = float(np.dot(Ea.mean(0), Eb.mean(0)) / (np.linalg.norm(Ea.mean(0)) * np.linalg.norm(Eb.mean(0)) + 1e-9))
    return {"task": "continual", "loss_old_final": a["loss"][-1], "loss_continued_final": b["loss"][-1], "continued": b["continued"], "embedding_shift_cosine": cos,
            "forgetting_flag": bool(cos < 0.5), "source_kind": old.source_kind, "label": "СИНТЕТИКА" if old.source_kind == "simulator" else old.source_kind,
            "note": "малая потеря реконструкции и высокий косинус говорят о сохранении представления; это не доказательство пользы для декодирования"}
