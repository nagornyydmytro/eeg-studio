"""P7: обучение нейросетей EEGNet и компактного Conformer во ВНЕШНЕМ процессе (.venv-ml с torch). Основное окружение torch не требует.
Честность: сеть — исследовательский кандидат; сравнение с классическим bp_lda на ТОМ ЖЕ независимом разбиении; результат на тесте считается один раз;
выбор по валидации из обучающей части. Реалтайм-применение сетей в основном окружении недоступно (нет torch): статус `realtime: False`."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from .. import config
from . import dataset as ds
from .models import candidates
from .train import _split_train_test

ROOT = config.ROOT
ML_PY = ROOT / ".venv-ml" / "Scripts" / "python.exe"
ARCHS = {"eegnet": "EEGNet-8,2 (Lawhern 2018)", "conformer": "Компактный EEG Conformer (Song 2023, уменьшенный)"}


_STATUS: dict = {}


def status(refresh: bool = False) -> dict:
    if _STATUS and not refresh:
        return _STATUS
    _STATUS.clear()
    _STATUS.update(_status())
    return _STATUS


def _status() -> dict:
    ok = ML_PY.exists()
    info = {"python": str(ML_PY.relative_to(ROOT)) if ok else None, "available": False, "archs": ARCHS}
    if not ok:
        return {**info, "reason": "нет окружения .venv-ml (python -m venv .venv-ml; pip install torch numpy scikit-learn)"}
    try:
        r = subprocess.run([str(ML_PY), "-c", "import torch,json;print(json.dumps({'torch':torch.__version__,'cuda':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))"],
                           capture_output=True, text=True, timeout=240)
        if r.returncode == 0:
            return {**info, "available": True, **json.loads(r.stdout.strip().splitlines()[-1])}
        return {**info, "reason": "torch не импортируется"}
    except Exception as e:
        return {**info, "reason": f"{type(e).__name__}"}


def _job_key(cfg: dict, X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256(json.dumps({k: cfg[k] for k in ("arch", "lr", "batch", "seed", "n_classes", "fs")}, sort_keys=True).encode())
    h.update(str(X.shape).encode()); h.update(np.ascontiguousarray(X[:: max(1, len(X) // 32)]).tobytes()[:65536]); h.update(y.tobytes()[:4096])
    return h.hexdigest()[:16]


def prepare(session_ids: list[str], win_s: float = 2.0, step_s: float = 0.5, seed: int = 0, task: dict | None = None):
    ws = ds.build_windows(session_ids, win_s=win_s, step_s=step_s, task=task)
    tr, te, split_desc = _split_train_test(ws)
    classes = ws.class_names
    declared = []
    if task and task.get("class_map"):
        declared = sorted({v for v in task["class_map"].values() if v})
    elif not task:
        from .. import storage
        for sid in session_ids:
            declared += list((storage.open_session(sid).meta.get("experiment") or {}).get("classes") or [])
    expected = list(dict.fromkeys(declared + classes))
    miss = [c for c in expected if c not in set(ws.y[tr].tolist()) or c not in set(ws.y[te].tolist())]
    if miss:
        raise ValueError("после отбраковки нет окон классов: " + ", ".join(miss))
    yi = np.array([classes.index(c) for c in ws.y])
    return ws, tr, te, split_desc, classes, yi


def run_job(job: Path, arch: str, X, y, g, Xte, yte, n_cls, fs, *, epochs=30, lr=1e-3, batch=64, patience=8, seed=0, device="auto", timeout=1800, start_only=False):
    job.mkdir(parents=True, exist_ok=True)
    cnt = np.bincount(y, minlength=n_cls).astype(float)
    cfg = {"arch": arch, "epochs": epochs, "lr": lr, "batch": batch, "patience": patience, "seed": seed, "n_classes": n_cls, "fs": fs, "device": device,
           "class_weights": (cnt.sum() / (n_cls * np.maximum(cnt, 1))).tolist()}
    cfg["key"] = _job_key(cfg, X, y)
    (job / "cfg.json").write_text(json.dumps(cfg), "utf-8")
    for n, a in (("X_train", X), ("y_train", y), ("g_train", g), ("X_test", Xte), ("y_test", yte)):
        np.save(job / f"{n}.npy", a)
    (job / "result.json").unlink(missing_ok=True)
    (job / "cancel").unlink(missing_ok=True)
    cmd = [str(ML_PY), "-m", "eeg_studio.ml.nets_worker", str(job)]
    if start_only:
        return subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    if not (job / "result.json").exists():
        raise RuntimeError("рабочий процесс завершился без результата: " + (p.stderr or "")[-300:])
    return json.loads((job / "result.json").read_text("utf-8"))


class JobCancelled(RuntimeError):
    pass


def train_net(session_ids: list[str], arch: str, *, win_s: float = 2.0, step_s: float = 0.5, epochs: int = 30, seed: int = 0, device: str = "auto", job_dir: Path | None = None) -> dict:
    if arch not in ARCHS:
        raise ValueError("архитектура: " + ", ".join(ARCHS))
    st = status()
    if not st["available"]:
        raise RuntimeError("нейросети недоступны: " + st.get("reason", ""))
    ws, tr, te, split_desc, classes, yi = prepare(session_ids, win_s, step_s, seed)
    if len(classes) < 2 or tr.sum() < 40 or te.sum() < 10:
        raise ValueError("мало окон для обучения и независимой оценки")
    job = job_dir or (config.PROFILE_DIR / "nets_jobs" / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]))
    if (job / "cancel").exists():
        raise JobCancelled("отменено до начала обучения")
    out = run_job(job, arch, ws.X[tr].astype(np.float32), yi[tr], np.array([int(hashlib.sha256(str(x).encode()).hexdigest()[:8], 16) for x in ws.groups[tr]]), ws.X[te].astype(np.float32), yi[te], len(classes), ws.fs,
                  epochs=epochs, seed=seed, device=device)
    res = {"arch": arch, "arch_name": ARCHS[arch], "classes": classes, "split": split_desc, "source_kind": ws.source_kind, "label": "СИНТЕТИКА" if ws.source_kind == "simulator" else ws.source_kind,
           "run": out, "realtime": False, "practical_ready": False, "n_train": int(tr.sum()), "n_test": int(te.sum()), "chance": 1.0 / len(classes), "job_dir": str(job)}
    if out["status"] == "done":
        # базовый классический алгоритм на ТОМ ЖЕ разбиении
        from sklearn.metrics import balanced_accuracy_score
        est = candidates(ws.fs, len(classes))["bp_lda"][1].fit(ws.X[tr], ws.y[tr])
        base = float(balanced_accuracy_score(ws.y[te], est.predict(ws.X[te])))
        pt = np.load(job / "proba_test.npy")
        from . import imagery as im
        pred = np.array(classes)[pt.argmax(1)]
        perm = im.permutation_test(ws.y[te], pred, ws.groups[te], classes, n_perm=300, seed=seed, sessions=ws.sessions[te])
        pv = perm["p_value"] if perm["p_value"] is not None else 1.0
        res.update({"test_bacc": out["test_bacc"], "baseline_bp_lda_bacc": base, "permutation_p": float(pv), "beats_chance": bool(pv < 0.05),
                    "beats_classical": bool(out["test_bacc"] > base)})
    return res


def _b(y, p, n):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(n) if (y == c).any()]))


def benchmark(arch: str = "eegnet", n_ch: int = 6, fs: float = 500.0, win_s: float = 2.0, n: int = 512, epochs: int = 2, device: str = "auto") -> dict:
    """Измерение скорости и пиковой видеопамяти на случайных данных (форма реальных окон). Проверка, что обучение влезает в GPU."""
    rng = np.random.default_rng(0)
    T = int(win_s * fs)
    X = rng.normal(size=(n, n_ch, T)).astype(np.float32); y = rng.integers(0, 3, n)
    job = config.DATA_DIR / "bench_job"
    import shutil
    shutil.rmtree(job, ignore_errors=True)
    out = run_job(job, arch, X, y, np.arange(n), X[:64], y[:64], 3, fs, epochs=epochs, patience=99, device=device)
    shutil.rmtree(job, ignore_errors=True)
    return {"arch": arch, "windows": n, "shape": [n_ch, T], **{k: out.get(k) for k in ("device", "vram_peak_mb", "seconds", "n_params", "gpu", "torch", "epochs_done")},
            "sec_per_epoch": out["seconds"] / max(1, out["epochs_done"])}
