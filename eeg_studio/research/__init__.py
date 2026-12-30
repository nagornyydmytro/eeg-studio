"""Научные источники: refs_<область>.json. Сети здесь нет; каждый DOI или PMID проверен до попадания в файл (поле verified)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DIR = Path(__file__).resolve().parent
_NEED = ("authors", "year", "title", "journal", "url", "kind", "verified")
_KIND = {"meta-analysis", "review", "guideline", "study", "dataset"}


@lru_cache(maxsize=1)
def refs() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in sorted(DIR.glob("refs_*.json")):
        for k, v in json.loads(f.read_text("utf-8")).items():
            miss = [x for x in _NEED if not v.get(x)]
            if not (v.get("doi") or v.get("pmid")):
                miss.append("doi|pmid")
            if miss or v.get("kind") not in _KIND:
                raise ValueError(f"источник {k}: нет проверенных полей {miss or v.get('kind')}")
            if k in out and out[k] != v:
                raise ValueError(f"источник {k} описан в двух файлах по-разному")
            out[k] = v
    return out


def of(keys: list[str]) -> list[dict]:
    """Источники протокола по ключам; неизвестный ключ — ошибка каталога, а не тихий пропуск."""
    r = refs()
    return [{"id": k, **r[k]} for k in keys]


@lru_cache(maxsize=1)
def topics() -> list[dict]:
    """Темы исследований: что измеряли, что нашли обзоры, что не повторилось, что доступно на шести каналах. Тексты сразу на двух языках."""
    return json.loads((DIR / "topics.json").read_text("utf-8"))


@lru_cache(maxsize=1)
def datasets() -> list[dict]:
    """Открытые наборы ЭЭГ, проверенные на их страницах. null — на странице не указано."""
    return json.loads((DIR / "datasets.json").read_text("utf-8"))


def comparable(metric: str, metrics: dict) -> bool:
    """Сравнивать можно только показатель, который методика объявила сравнимым, и только в одной единице."""
    row = metrics.get(metric)
    return bool(row) and bool(row[2])
