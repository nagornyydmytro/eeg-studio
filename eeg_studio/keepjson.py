"""Небольшие важные файлы (список участников, настройки, дневник): запись переживает выключение питания.

Рядом лежит вторая копия `<имя>.bak` с тем же содержимым. Если основной файл не читается, он откладывается
под именем `<имя>.broken-<время>` (не удаляется), а данные берутся из второй копии. Метка `<имя>.bak.old` стоит, пока вторая
копия может быть старше основного файла: тогда взятым из неё разрешениям верить нельзя."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

from . import recfmt

log = logging.getLogger("eeg.data")


FAILS = (OSError, recfmt.WriterError)  # нет места, нет доступа, файл занят другой программой


class Broken(ValueError):
    """Не читаются ни файл, ни его вторая копия."""


def _bak(p: Path) -> Path:
    return p.with_name(p.name + ".bak")


def _old(p: Path) -> Path:
    return p.with_name(p.name + ".bak.old")


_LOCK = threading.RLock()  # чтение чинит вторую копию: без замка оно записало бы в неё прежнее содержимое поверх нового
_later: dict[Path, float] = {}  # вторую копию держит другая программа: чтения не ждут её каждый раз
RETRY_S = 5.0


def write(p: Path, obj) -> None:
    with _LOCK:
        if _bak(p).exists():
            with open(_old(p), "wb") as f:  # до основного файла: не поставить метку — значит не менять ничего
                os.fsync(f.fileno())
        recfmt.atomic_write_json(p, obj)
        _second(p, obj)


def _second(p: Path, obj) -> bool:
    """Вторая копия. Основной файл уже сохранён, поэтому её сбой — не ошибка действия; устаревшая копия убирается, а занятая остаётся с меткой до следующего чтения."""
    ok = True
    try:
        recfmt.atomic_write_json(_bak(p), obj)
    except FAILS:
        log.warning("вторая копия файла %s не записана", p.name)
        ok = False
    try:
        if not ok:
            _bak(p).unlink(missing_ok=True)
        _old(p).unlink(missing_ok=True)
    except FAILS:
        ok = False
    return ok


def _mend(p: Path, v) -> None:
    """Вторая копия отстала (была занята или файл менял прежний выпуск программы) — обновить."""
    if time.monotonic() < _later.get(p, 0):
        return
    try:
        same = not _old(p).exists() and json.loads(_bak(p).read_text("utf-8")) == v
    except (OSError, ValueError):
        same = False
    if not same and not _second(p, v):
        _later[p] = time.monotonic() + RETRY_S
    elif p in _later:
        del _later[p]


def _load(p: Path, ok):
    try:
        v = json.loads(p.read_text("utf-8"))
        return v if ok(v) else None
    except ValueError:  # не JSON или не UTF-8; ошибки доступа к диску пробрасываются: файл может быть цел
        return None


def read(p: Path, ok=lambda v: isinstance(v, dict), repair=lambda v, stale: v):
    """Содержимое файла. repair(данные, stale) дополняет данные из второй копии: старая версия программы её не обновляла; stale — копия могла устареть. FileNotFoundError — нет ни файла, ни копии; Broken — оба испорчены."""
    with _LOCK:
        return _read(p, ok, repair)


def _read(p: Path, ok, repair):
    if p.exists() and (v := _load(p, ok)) is not None:
        _mend(p, v)
        return v
    v = _load(_bak(p), ok) if _bak(p).exists() else None
    if p.exists():
        log.error("файл %s испорчен и отложен, %s", p.name, "взята вторая копия" if v is not None else "второй копии нет")
        recfmt.replace_retry(p, p.with_name(f"{p.name}.broken-{int(time.time())}"))
        if v is None:
            raise Broken(p.name)
    elif v is None:
        raise FileNotFoundError(p)
    v = repair(v, _old(p).exists())
    try:
        write(p, v)
    except FAILS:  # нет места: данные всё равно прочитаны, вторая копия цела
        log.warning("файл %s пока не восстановлен", p.name)
    return v
