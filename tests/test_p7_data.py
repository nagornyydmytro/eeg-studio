"""P7 (39–41, 46): импорт, версии наборов и гейт утечки, отчёты с негативными результатами, резервные копии."""
import json
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import backup as BK, config, datasets as DS, importers as IM, offline, profiles, reports as RP, storage

H = {"X-EEG-Token": "TESTTOKEN"}
DAY = 86400


@pytest.fixture
def client():
    from eeg_studio.app import create_app

    with TestClient(create_app(port=8765, kill_switch=False, token="TESTTOKEN"), base_url="http://127.0.0.1:8765") as c:
        yield c


def _sessions(n=4, pid="mi_lr"):
    return [offline.synthesize_session(pid, seed=s + 1, overrides={"trials_per_class": 4}, started=1.7e9 + DAY * s) for s in range(n)]


def test_edf_roundtrip_units_and_metadata(tmp_path):
    x = np.random.default_rng(0).normal(size=(2000, 3)) * 20
    p = tmp_path / "a.edf"
    IM.write_edf(p, x, 500, ["C3", "Cz", "C4"])
    r = IM.read_edf(p)
    assert r["fs"] == 500 and r["unit"] == "мкВ" and np.abs(r["data"] - x).max() < 0.01
    sid = IM.import_edf(str(p), "Тест", "cc0", "unit-test")
    m = storage.open_session(sid).meta
    assert m["source_kind"] == "dataset" and m["license"] == "cc0" and m["continuity"] == "unknown" and m["positions"] == ["C3", "Cz", "C4"]


def test_import_requires_license_and_rejects_bad_files(tmp_path):
    p = tmp_path / "a.edf"
    IM.write_edf(p, np.zeros((1000, 2)) + 1, 500, ["A", "B"])
    for lic in ("", "proprietary", "all-rights"):
        with pytest.raises(IM.ImportErrorEEG, match="лиценз"):
            IM.import_edf(str(p), "t", lic, "src")
    with pytest.raises(IM.ImportErrorEEG, match="происхожд"):
        IM.import_edf(str(p), "t", "cc0", "")
    (tmp_path / "bad.edf").write_bytes(b"not edf" * 100)
    with pytest.raises(IM.ImportErrorEEG):
        IM.read_edf(tmp_path / "bad.edf")
    data = p.read_bytes()
    (tmp_path / "cut.edf").write_bytes(data[:-500])
    with pytest.raises(IM.ImportErrorEEG, match="обрезан"):
        IM.read_edf(tmp_path / "cut.edf")


def test_counts_fallback_does_not_claim_microvolts(tmp_path):
    a = np.random.default_rng(1).integers(-2000, 2000, (3000, 2))
    np.savetxt(tmp_path / "c.csv", a, delimiter=",")
    sid = IM.import_counts(str(tmp_path / "c.csv"), 250, None, "счёты", "own", "device-export")
    assert storage.open_session(sid).meta["unit"] == "отсчёты АЦП"
    sid2 = IM.import_counts(str(tmp_path / "c.csv"), 250, 0.5, "счёты", "own", "device-export")
    assert storage.open_session(sid2).meta["unit"] == "мкВ"


def test_bids_lite_events_labelled_as_dataset_annotation(tmp_path):
    d = tmp_path / "sub-01"
    d.mkdir()
    IM.write_edf(d / "sub-01_task-mi_eeg.edf", np.random.default_rng(2).normal(size=(2000, 2)), 500, ["C3", "C4"])
    (d / "sub-01_task-mi_events.tsv").write_text("onset\tduration\ttrial_type\n0.5\t1\tleft\n2.0\t1\tright\n", "utf-8")
    ids = IM.import_bids_lite(str(tmp_path), "BIDS", "cc-by", "toy")
    assert len(ids) == 1
    ev = storage.open_session(ids[0]).events()
    assert [e["label"] for e in ev] == ["left", "right"] and all(e["label_source"] == "dataset_annotation" for e in ev)


def test_dataset_versioning_frozen_split_and_gate():
    ids = _sessions(5)
    m1 = DS.create("тест", ids)
    assert m1["version"] == 1 and not m1["selection_uses_test"]
    sp = m1["split"]
    assert set(sp["train"]) | set(sp["val"]) | set(sp["test"]) == set(ids) and not set(sp["train"]) & set(sp["test"])
    chrono = {s["id"]: s["started"] for s in m1["sessions"]}
    assert min(chrono[i] for i in sp["test"]) >= max(chrono[i] for i in sp["train"])
    m2 = DS.create("тест", ids[:4])
    assert m2["version"] == 2 and DS.load(m1["id"])["version"] == 1  # прежняя версия цела
    assert DS.verify(m1["id"]) == []
    with pytest.raises(DS.DatasetError, match="selection|выбора"):
        DS.part(m1["id"], "test", purpose="selection")
    DS.part(m1["id"], "test", purpose="final_evaluation")
    assert len(DS.load(m1["id"])["test_access_log"]) == 1


def test_gate_catches_leaks_and_mixing():
    ids = _sessions(3)
    sess = [DS.describe_session(i) for i in ids]
    assert DS.gate(sess, {"train": ids[:2], "val": [], "test": ids[2:]}) == []
    assert any("одновременно" in p for p in DS.gate(sess, {"train": ids[:2], "val": [], "test": ids[1:]}))
    dup = [dict(s) for s in sess]
    dup[2]["content"] = dup[0]["content"]  # то же содержимое под другим id в тесте
    assert any("содержимое" in p for p in DS.gate(dup, {"train": ids[:2], "val": [], "test": ids[2:]}))
    mixed = [dict(s) for s in sess]
    mixed[0]["source_kind"] = "dataset"
    assert any("источники" in p for p in DS.gate(mixed, {"train": ids[:2], "val": [], "test": ids[2:]}))
    late = [dict(s) for s in sess]
    late[2]["started"] = 1.0
    assert any("хронолог" in p for p in DS.gate(late, {"train": ids[:2], "val": [], "test": ids[2:]}))
    other = offline.synthesize_session("mi_both", seed=1, overrides={"trials_per_class": 4})
    with pytest.raises(DS.DatasetError, match="исследования|спецификации"):
        DS.create("смесь", ids[:2] + [other])
    with pytest.raises(DS.DatasetError):
        DS.create("мало", ids[:2])


def test_dataset_verify_detects_manifest_tamper():
    m = DS.create("t", _sessions(4))
    f = DS._dir() / f"{m['id']}.json"
    d = json.loads(f.read_text("utf-8"))
    d["split"]["test"], d["split"]["train"] = d["split"]["train"], d["split"]["test"]
    f.write_text(json.dumps(d), "utf-8")
    assert any("изменён" in p or "хронолог" in p for p in DS.verify(m["id"]))


def test_reports_keep_negative_and_not_tested():
    neg = RP.save("regression", "no-go", {"verdict": {"go": False, "reason": "R²≤0"}, "source_kind": "simulator"})
    pos = RP.save("retrieval", "ok", {"above_chance_supported": True, "source_kind": "device"})
    nt = RP.save("misc", "empty", {})
    assert (neg["verdict"], pos["verdict"], nt["verdict"]) == ("negative", "positive", "not_tested")
    s = RP.summary()
    assert s["total"] == 3 and s["by_verdict"]["negative"] == 1 and s["synthetic"] == 1
    cls = RP.save("train", "weak", {"test": {"balanced_accuracy": 0.51}, "classes": ["a", "b"], "permutation": {"p_value": 0.4}})
    assert cls["verdict"] == "negative"


def test_backup_roundtrip_checksums_and_no_overwrite():
    ids = _sessions(1)
    b = BK.create("t")
    assert BK.verify(b["name"])["ok"]
    before = {p["id"] for p in profiles.list_profiles()}
    r = BK.restore(b["name"])
    assert r["profile_id"] not in before and (config.PROFILES_DIR / r["profile_id"] / "sessions" / ids[0] / "meta.json").exists()
    assert (config.SESSIONS_DIR / ids[0] / "meta.json").exists()  # исходный профиль цел
    p = BK.backups_dir() / b["name"]
    with zipfile.ZipFile(p) as z:
        items = {i.filename: z.read(i) for i in z.infolist()}
    k = next(n for n in items if n.endswith("meta.json") and n != "manifest.json")
    items[k] = items[k] + b" "
    with zipfile.ZipFile(p, "w") as z:
        for n, d in items.items():
            z.writestr(n, d)
    assert not BK.verify(b["name"])["ok"]
    with pytest.raises(BK.BackupError):
        BK.restore(b["name"])
    with pytest.raises(BK.BackupError):
        BK.verify("../x.zip")


def test_p7_api(client):
    ids = _sessions(4)
    r = client.post("/api/datasets", headers=H, json={"name": "api", "sessions": ids})
    assert r.status_code == 200, r.text
    assert client.get(f"/api/datasets/{r.json()['id']}/verify", headers=H).json()["ok"]
    assert client.post("/api/datasets", headers=H, json={"name": "x", "sessions": ids[:1]}).status_code == 409
    assert client.post("/api/reports", headers=H, json={"kind": "t", "title": "x", "result": {"verdict": {"go": False}}}).json()["verdict"] == "negative"
    assert client.get("/api/reports", headers=H).json()["summary"]["total"] == 1
    assert client.post("/api/backups", headers=H, json={}).status_code == 200
    assert client.post("/api/backups/restore", headers=H, json={"name": "../../x.zip"}).status_code == 409
    assert client.get("/api/import/moabb", headers=H).status_code == 200
    assert client.post("/api/import/edf", headers=H, json={"path": "nope.edf", "license": "cc0", "source": "s"}).status_code == 400
