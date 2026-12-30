"""Доверие к файлам моделей. joblib исполняет код при загрузке, поэтому загружаются только файлы, созданные обучением на этом компьютере:
их sha256 хранится вне профилей (data/model_registry.json) и в резервные копии не попадает. Чужая копия с моделью не запустит код."""
from __future__ import annotations

import hashlib
import io
import json
import os
import threading
from pathlib import Path

import joblib

from .. import config

_lock = threading.Lock()


class UntrustedModel(ValueError):
    pass


def _file() -> Path:
    return config.DATA_DIR / "model_registry.json"


def _write(hashes: set[str]) -> None:
    p = _file()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(hashes), indent=0), "utf-8")
    os.replace(tmp, p)


def ensure() -> set[str]:
    """Реестр; при первом появлении заносит модели, обученные до его введения. Вызывается до любого восстановления копии."""
    p = _file()
    if p.exists():
        return set(json.loads(p.read_text("utf-8")))
    known = {hashlib.sha256(m.read_bytes()).hexdigest() for m in config.PROFILES_DIR.glob("*/models/*/model.joblib")}
    _write(known)
    return known


def save(obj, path: Path) -> None:
    with _lock:
        known = ensure()
        joblib.dump(obj, path)
        _write(known | {hashlib.sha256(Path(path).read_bytes()).hexdigest()})


def load(path: Path):
    data = Path(path).read_bytes()  # хэш и загрузка от одних и тех же байтов
    with _lock:
        known = ensure()
    if hashlib.sha256(data).hexdigest() not in known:
        raise UntrustedModel("модель создана не на этом компьютере или изменена: загрузка запрещена, обучите её заново на своих записях")
    return joblib.load(io.BytesIO(data))
