"""Кодировщики изображений (P5). Встроенный LocalFeatureEncoder детерминирован и лёгок. CLIP/DINOv2 подключаются как адаптеры к ЛОКАЛЬНЫМ
весам (data/encoders/<имя>); автоматическая загрузка больших моделей запрещена. Если веса/библиотеки нет, статус честно «недоступно»."""
from __future__ import annotations

import json

import numpy as np

from .. import config, visual_lab


class EncoderUnavailable(RuntimeError):
    pass


class LocalFeatureEncoder:
    """Признаки без обучения: сетка яркости 8x8, цвет по 3 каналам на сетке 4x4, гистограмма ориентаций градиента (8) и центр масс. Норма L2."""
    name = "local_features"
    license = "собственный код проекта"
    dim = 64 + 48 + 8 + 2

    def encode_pixels(self, a: np.ndarray) -> np.ndarray:
        g = a.mean(2)
        h, w = g.shape
        lum = g.reshape(8, h // 8, 8, w // 8).mean((1, 3)).ravel()
        col = a.reshape(4, h // 4, 4, w // 4, 3).mean((1, 3)).ravel()
        gy, gx = np.gradient(g)
        mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi)
        hist = np.histogram(ang, bins=8, range=(0, np.pi), weights=mag)[0]
        hist = hist / (hist.sum() + 1e-9)
        tot = g.sum() + 1e-9
        yy, xx = np.mgrid[0:h, 0:w]
        com = np.array([(g * xx).sum() / tot / w, (g * yy).sum() / tot / h])
        v = np.concatenate([lum - lum.mean(), col - col.mean(), hist, com - 0.5])
        return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)

    def encode(self, asset: dict) -> np.ndarray:
        return self.encode_pixels(visual_lab.pixels(asset, 64))


ENCODER_DIR = lambda: config.WEIGHTS_DIR / "encoders"


def _ml_python():
    from . import nets_lab
    return nets_lab.ML_PY


def _weights(eid: str):
    d = ENCODER_DIR() / eid
    return d if d.exists() and (d / "config.json").exists() and (any(d.glob("*.safetensors")) or any(d.glob("pytorch_model.bin"))) else None


def availability() -> list[dict]:
    """Состояние кодировщиков: локальный всегда доступен; CLIP/DINOv2 — при локальных весах и окружении .venv-ml с transformers (без загрузки)."""
    out = [{"id": "local_features", "available": True, "license": LocalFeatureEncoder.license, "note": "встроенный, детерминированный"}]
    ml = _ml_python().exists()
    for eid, lic, note in (("clip", "MIT (OpenAI CLIP ViT-B/32)", "CLIP: веса в data/encoders/clip (scripts/fetch_models.py clip)"),
                           ("dinov2", "Apache-2.0 (DINOv2-small)", "DINOv2: веса в data/encoders/dinov2 (scripts/fetch_models.py dinov2)")):
        w = _weights(eid) is not None
        out.append({"id": eid, "available": ml and w, "license": lic, "note": note, "library": ml, "weights": w,
                    "reason": None if ml and w else ("нет окружения .venv-ml" if not ml else "нет локальных весов")})
    return out


class WorkerEncoder:
    """CLIP / DINOv2 через рабочий процесс .venv-ml; веса локальные, сети нет. Эмбеддинги кэшируются по sha256 пикселей."""

    def __init__(self, eid: str):
        self.name = eid
        self.dir = _weights(eid)

    def encode_many(self, assets: list[dict]) -> np.ndarray:
        import subprocess
        import tempfile
        from pathlib import Path
        from PIL import Image
        tmp = Path(tempfile.mkdtemp(prefix="enc-"))
        paths = []
        for i, a in enumerate(assets):
            p = tmp / f"{i}.png"
            Image.fromarray((visual_lab.pixels(a, 224) * 255).astype(np.uint8)).save(p)
            paths.append(str(p))
        job = {"mode": "embed", "model": self.name, "dir": str(self.dir), "images": paths, "out": str(tmp / "emb.npy")}
        (tmp / "job.json").write_text(json.dumps(job), "utf-8")
        r = subprocess.run([str(_ml_python()), "-m", "eeg_studio.ml.models_worker", str(tmp / "job.json")], cwd=str(config.ROOT), capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise EncoderUnavailable(f"{self.name}: код {r.returncode}: {(r.stderr or r.stdout)[-400:]}")
        z = np.load(tmp / "emb.npy")
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        return z

    def encode(self, asset: dict) -> np.ndarray:
        return self.encode_many([asset])[0]


def get_encoder(eid: str = "local_features"):
    if eid == "local_features":
        return LocalFeatureEncoder()
    a = next((x for x in availability() if x["id"] == eid), None)
    if not a:
        raise KeyError(eid)
    if not a["available"]:
        raise EncoderUnavailable(f"{eid}: {a['reason']}")
    return WorkerEncoder(eid)


def embed_assets(assets: list[dict], encoder=None) -> np.ndarray:
    enc = encoder or LocalFeatureEncoder()
    return enc.encode_many(assets) if hasattr(enc, "encode_many") else np.stack([enc.encode(a) for a in assets])
