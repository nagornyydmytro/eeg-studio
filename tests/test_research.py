"""Научная база: схема файлов, ссылки на источники, запрет диагностических формулировок, место в открытой выборке и отказы."""
from __future__ import annotations

import copy
import importlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from eeg_studio import analysis as A
from eeg_studio import research
from eeg_studio.research import sample
from tests.test_profiles import _client, _hdr

ROOT = Path(__file__).resolve().parent.parent
IDS = {"faa", "tbr", "iaf", "alpha_reactivity", "aperiodic", "mmn", "p300", "n1p2", "ern", "pe", "n2", "rewp", "mu_erd", "frontal_theta", "lzc", "wpli"}


def _texts(v):
    """Все двуязычные тексты: русский и английский не пустые, русский по-русски, английский без кириллицы."""
    if isinstance(v, dict):
        if "ru" in v or "en" in v:
            assert v["ru"].strip() and v["en"].strip() and not re.search("[А-Яа-я]", v["en"]), v
            yield v
        for x in v.values():
            yield from _texts(x)
    elif isinstance(v, list):
        for x in v:
            yield from _texts(x)


def test_topics_schema_and_sources():
    ts, R = research.topics(), research.refs()
    need = {"depression", "autism", "adhd", "anxiety", "ocd", "emotion_regulation", "cognitive_control", "sensory_sensitivity", "attention", "memory", "fatigue", "drowsiness", "neuroplasticity", "stress"}
    assert need <= {t["id"] for t in ts} and len({t["id"] for t in ts}) == len(ts)
    for t in ts:
        assert t["findings"] and t["replication"] and t["measures"] and t["electrodes"] and t["min_fs"] >= 100, t["id"]
        assert t["feasibility"]["level"] in ("yes", "partly", "no") and set(t["measure_ids"]) <= IDS
        cited = {k for f in t["findings"] + t["replication"] for k in f["refs"]}
        assert all(f["refs"] for f in t["findings"] + t["replication"]) and cited <= set(t["refs"]) <= set(R), t["id"]
        assert len(list(_texts(t))) >= 7


def test_datasets_schema_and_sources():
    R = research.refs()
    for d in research.datasets():
        assert d["ref"] in R and d["url"].startswith("http") and d["comparability"]["level"] in ("yes", "partly", "no") and set(d["measure_ids"]) <= IDS and d["checked"], d["id"]
        assert d["n"] is None or d["n"] > 0
        assert len(list(_texts(d))) >= 4
    assert all(r.get("verified") and (r.get("doi") or r.get("pmid")) for r in R.values())


def test_no_diagnostic_wording():
    """Числа относятся к группам: вероятности болезни, «норма» и обращения к человеку о его состоянии запрещены."""
    bad = re.compile(r"вероятность (?:болезни|расстройства)|у вас |признак болезни|ваш диагноз|в норме|вне нормы|риск заболе|probability of (?:illness|disorder)|you (?:have|may have)|your diagnosis|within normal|abnormal", re.I)
    for v in _texts([research.topics(), research.datasets()]):
        assert not bad.search(v["ru"]) and not bad.search(v["en"]), v


def test_documents_are_up_to_date():
    sys.path.insert(0, str(ROOT / "scripts"))
    g = importlib.import_module("gen_research_docs")
    for lang, f in g.OUT.items():
        assert f.read_text("utf-8") == g.render(lang), "запустите: python scripts/gen_research_docs.py"


def test_english_for_every_string():
    en = json.loads((ROOT / "eeg_studio/locales/en/science.json").read_text("utf-8"))
    assert all(v and not re.search("[А-Яа-я]", v) for v in en.values())
    for f in ("eeg_studio/research/sample.py",):
        for s in re.findall(r'(?:Refused\(|ABSOLUTE = |SHARE = )"([^"]+)"', (ROOT / f).read_text("utf-8")):
            assert s in en, s


def test_open_sample_was_computed_by_current_methods():
    d = sample.data()
    assert d["n"] == len(d["people"]) == 109 and d["license"].startswith("ODC-By")
    for m, h in d["methods"].items():
        assert h["version"] == A.METHODS[m] and h["params"] == json.loads(json.dumps(A.params_of(m))), "пересчитайте scripts/build_open_eegmmidb.py"
    assert not [k for p in d["people"] for s in p["sites"].values() for k in s if k.startswith("abs")]  # абсолютных величин в файле нет


def test_percentile_maths():
    v = np.array([1.0, 2, 2, 3])
    assert [sample.percentile(v, x) for x in (0, 1, 2, 2.5, 3, 9)] == [0, 12.5, 50, 75, 87.5, 100]


def _report(**k) -> dict:
    m = float(np.median(sample.values(["Oz"], "alpha_ratio")))
    return {"method": "alpha", "version": A.METHODS["alpha"], "params": copy.deepcopy(A.params_of("alpha")), "simulated": False, "source_kind": "device", "channels": ["Oz"], "verdict": {"level": "clear"},
            "metrics": {"alpha_ratio": m, "alpha_narrow_ratio": None, "peak_hz": 10.0, "abs_open": 5.0, "rel_open": 20.0}, **k}


def test_place_in_sample():
    s = sample.place(_report())
    rows = {r["id"]: r for r in s["rows"]}
    assert set(rows) == {"alpha_ratio", "peak_hz"} and {x["id"] for x in s["skipped"]} == {"abs_open", "rel_open"}
    a = rows["alpha_ratio"]
    assert a["percentile"] == 50 and sum(a["hist"]) == a["n"] == 109 and a["p5"] < a["p25"] < a["p50"] < a["p75"] < a["p95"] and 0 < a["at"] < 1
    assert sample.place(_report(channels=["O2", "O1", "Oz"]))["rows"]  # порядок электродов не важен


@pytest.mark.parametrize("change, why", [({"method": "erp"}, "тем же измерением"), ({"simulated": True}, "с платы"), ({"source_kind": "dataset"}, "с платы"), ({"version": 1}, "версией"),
                                         ({"params": {}}, "версией"), ({"channels": ["O1", "Oz"]}, "электродов"), ({"channels": ["Ch1"]}, "электродов"),
                                         ({"verdict": {"level": "insufficient"}}, "чистых"), ({"metrics": {"abs_open": 3.0}}, "показателей")])
def test_refusals(change, why):
    with pytest.raises(sample.Refused, match=why):
        sample.place(_report(**change))


def test_api(isolated_data):
    c, _ = _client()
    with c:
        assert c.get("/api/research/topics").status_code == 403
        g = lambda p: c.get("/api/research/" + p, headers=_hdr())
        assert g("topics").json()["topics"] == research.topics() and g("datasets").json()["datasets"] == research.datasets() and g("refs").json()["refs"] == research.refs()
        assert g("sample/20260101-000000-aaaaa").status_code == 404
