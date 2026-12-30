"""P1 (04/05/09/10): формат записи v2, коммиты, восстановление, сбои, legacy, экспорт. Данные синтетические."""
import hashlib
import json
import os
import shutil
import threading

import numpy as np
import pytest

from eeg_studio import config, recfmt, storage
from eeg_studio.recfmt import RecordingWriter, WriterBackpressure, WriterError


def mk(tmp_path, n_ch=6, dtype="float32", fs=100.0, chunk_s=1.0, **kw):
    return RecordingWriter(tmp_path, "s1", {"title": "t", "fs": fs, "n_channels": n_ch}, fs=fs, n_channels=n_ch, dtype=dtype,
                           chunk_s=chunk_s, **kw)


def data(n, ch=6, dtype=np.float32, seed=0, start=0):
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 4096, size=(n, ch))).astype(dtype)


@pytest.mark.parametrize("ch,dtype", [(3, "uint16"), (6, "uint16"), (6, "float32")])
@pytest.mark.parametrize("threaded", [False, True])
def test_roundtrip_exact_content_and_checksums(tmp_path, ch, dtype, threaded):
    w = mk(tmp_path, ch, dtype, threaded=threaded)
    x = data(1234, ch, np.dtype(dtype), seed=3)
    for a in range(0, 1234, 37):  # блоки произвольной длины
        w.add(x[a:a + 37])
    w.close()
    r = recfmt.RecordingReader(tmp_path / "s1", verify=True)
    assert r.n_samples == 1234 and r.dtype_name == dtype and r.status == "closed"
    assert np.array_equal(r.read(), x)
    assert np.array_equal(r.read(500, 777), x[500:777])  # диапазон через границы кусков
    assert len(r.chunks) >= 12 and all(c["sha256"] for c in r.chunks)
    assert sum(c["n"] for c in r.chunks) == 1234
    # little-endian на диске, без преобразований
    raw = np.fromfile(tmp_path / "s1" / r.chunks[0]["file"], dtype="<u2" if dtype == "uint16" else "<f4")
    assert np.array_equal(raw.reshape(-1, ch), x[:r.chunks[0]["n"]])


def test_property_random_blocks_reconstruct(tmp_path):
    rng = np.random.default_rng(1)
    for trial in range(5):
        d = tmp_path / f"t{trial}"
        d.mkdir()
        w = RecordingWriter(d, "s", {}, fs=50, n_channels=2, dtype="int16", chunk_s=rng.uniform(0.2, 2), threaded=False)
        parts = [rng.integers(-3000, 3000, size=(int(rng.integers(1, 200)), 2)).astype(np.int16) for _ in range(30)]
        for p in parts:
            w.add(p)
        w.close()
        r = recfmt.RecordingReader(d / "s", verify=True)
        assert np.array_equal(r.read(), np.vstack(parts))
        # хвост чтения за пределом / пустые диапазоны
        assert r.read(r.n_samples, r.n_samples + 10).shape == (0, 2)


def test_no_cumulative_rewrite_and_bounded_memory(tmp_path):
    w = mk(tmp_path, chunk_s=1.0, threaded=False)
    sizes = []
    mtimes = {}
    for k in range(20):
        w.add(data(100, seed=k))
        for p in (tmp_path / "s1" / "chunks").glob("*.bin"):
            m = p.stat().st_mtime_ns
            assert mtimes.setdefault(p.name, m) == m  # завершённый кусок больше не переписывается
        sizes.append(w.stats()["bytes_written"])
        assert len(w._pending) <= 1
    w.close()
    st = w.stats()
    assert st["bytes_written"] < 2000 * 6 * 4 * 1.5  # O(n): raw + журнал + метаданные пакетов (spans)


def test_events_gaps_journal_and_watermark(tmp_path):
    w = mk(tmp_path, threaded=False)
    w.add(data(50))
    e = w.mark("cue", "segment_start", trial=1)
    assert e["sample"] == 50
    w.record_gap(7, True, "counter_gap", at=50)
    w.add(data(60, seed=1))
    with pytest.raises(WriterError):
        w.add_event({"kind": "x", "sample": 10_000})  # событие из будущего
    w.close()
    r = recfmt.RecordingReader(tmp_path / "s1")
    assert [x["sample"] for x in r.events() if x["kind"] == "segment_start"] == [50]
    assert r.gaps()[0]["lost"] == 7 and r.gaps()[0]["sample"] == 50
    assert r.stats()["lost_samples"] == 7
    assert w.meta["lost_samples"] == 7  # статистика сессии, а не lifetime


def test_backpressure_is_explicit_not_silent(tmp_path):
    gate = threading.Event()
    w = mk(tmp_path, threaded=True, queue_items=4)
    w._fault = lambda stage: gate.wait(5)  # воркер «застрял» на диске
    w.add(data(150))  # >= chunk -> коммит -> воркер блокируется в fault
    with pytest.raises(WriterBackpressure):
        for _ in range(50):
            w.add(data(10))
    accepted = w.n
    gate.set()
    w.close()
    r = recfmt.RecordingReader(tmp_path / "s1", verify=True)
    assert r.n_samples == accepted  # всё принятое подтверждено, отброшенного молча нет


def test_disk_full_error_stops_writer_and_is_informative(tmp_path):
    w = mk(tmp_path, threaded=True)
    w.add(data(150))
    w.flush()

    def boom(stage):
        raise OSError(28, "No space left on device")

    w._fault = boom
    w.add(data(150, seed=2))
    for _ in range(100):
        if w.error:
            break
        threading.Event().wait(0.05)
    assert w.error and "No space" in w.error
    with pytest.raises(WriterError, match="No space"):
        w.add(data(5))
    meta = w.close()
    assert meta["status"] == "failed"
    r = recfmt.RecordingReader(tmp_path / "s1")
    assert r.n_samples == 150  # подтверждённое сохранено
    assert np.array_equal(r.read(), data(150))


@pytest.mark.parametrize("stage", ["after_chunk", "after_journal", "after_commit_line", "after_manifest"])
def test_crash_at_each_commit_boundary_recovers_last_valid_commit(tmp_path, stage):
    w = mk(tmp_path, threaded=False)
    w.add(data(100, seed=1))  # коммит 0 (chunk_s=1 -> 100 отсчётов)
    w.mark("m1", "marker")
    w.add(data(100, seed=2))  # коммит 1
    committed_before = w.committed
    assert committed_before == 200

    def crash(s):
        if s == stage:
            raise RuntimeError("power loss")

    w._fault = crash
    w.mark("m2", "marker")
    with pytest.raises(WriterError):
        w.add(data(100, seed=3))  # коммит 2 падает на границе stage
    w.simulate_crash()
    rep = recfmt.recover(tmp_path / "s1")
    expect = 300 if stage in ("after_commit_line", "after_manifest") else 200
    assert rep["committed_samples"] == expect and rep["status"] == "recovered_incomplete"
    r = recfmt.RecordingReader(tmp_path / "s1", verify=True)
    ref = np.vstack([data(100, seed=1), data(100, seed=2), data(100, seed=3)])
    assert np.array_equal(r.read(), ref[:expect])
    if stage in ("after_chunk", "after_journal"):
        assert rep["orphans"] or rep["journal_uncommitted_bytes"] > 0  # неподтверждённое перечислено, не удалено
    assert (tmp_path / "s1" / "recovery_report.json").exists()
    assert r.status == "recovered_incomplete"


def test_recovery_detects_truncated_and_corrupt_chunk_without_modifying_raw(tmp_path):
    w = mk(tmp_path, threaded=False)
    for k in range(3):
        w.add(data(100, seed=k))
    w.close()
    d = tmp_path / "s1"
    files = sorted((d / "chunks").glob("*.bin"))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    p = files[2]
    p.write_bytes(p.read_bytes()[:-10])  # усечение
    rep = recfmt.recover(d)
    assert rep["committed_samples"] == 200 and any("усечён" in x for x in rep["problems"])
    assert hashlib.sha256(files[0].read_bytes()).hexdigest() == hashes[files[0].name]  # остальные не тронуты
    assert p.exists()  # ничего не удалено
    # повреждение содержимого
    p2 = files[1]
    b = bytearray(p2.read_bytes())
    b[5] ^= 0xFF
    p2.write_bytes(bytes(b))
    rep = recfmt.recover(d)
    assert rep["committed_samples"] == 100 and any("sha256" in x for x in rep["problems"])
    with pytest.raises(WriterError):
        recfmt.RecordingReader(d, verify=True)


def test_torn_commit_line_is_ignored(tmp_path):
    w = mk(tmp_path, threaded=False)
    w.add(data(100))
    w.add(data(100, seed=1))
    w.simulate_crash()
    cp = tmp_path / "s1" / "commits.jsonl"
    b = cp.read_bytes()
    cp.write_bytes(b[:-15])  # оборванная последняя строка
    commits, _, notes = recfmt.read_commit_log(tmp_path / "s1")
    assert len(commits) == 1 and notes


def test_manifest_loss_is_rebuilt_from_commit_log(tmp_path):
    w = mk(tmp_path, threaded=False)
    w.add(data(250))
    w.close()
    (tmp_path / "s1" / "manifest.json").write_text("{broken", "utf-8")
    r = recfmt.RecordingReader.__new__(recfmt.RecordingReader)
    (tmp_path / "s1" / "manifest.json").unlink()
    r = recfmt.RecordingReader(tmp_path / "s1")
    assert r.n_samples == 250  # лог коммитов — источник истины


def test_writer_exception_does_not_corrupt_checkpoint(tmp_path):
    w = mk(tmp_path, threaded=True)
    w.add(data(100))
    w.flush()
    man_before = (tmp_path / "s1" / "manifest.json").read_bytes()
    w._fault = lambda s: (_ for _ in ()).throw(RuntimeError("worker failure"))
    w.add(data(100, seed=1))
    for _ in range(100):
        if w.error:
            break
        threading.Event().wait(0.05)
    assert "worker failure" in (w.error or "")
    assert json.loads((tmp_path / "s1" / "manifest.json").read_text("utf-8"))["committed_samples"] == 100
    assert json.loads(man_before)["committed_samples"] == 100
    w.close()


def test_mixed_dtype_and_bad_shape_rejected(tmp_path):
    w = mk(tmp_path, dtype="uint16", threaded=False)
    with pytest.raises(WriterError):
        w.add(np.zeros((5, 6), dtype=np.float64) + 0.5)  # float в uint16-сессию: явно запрещено
    with pytest.raises(WriterError):
        w.add(np.zeros((5, 4), dtype=np.uint16))
    w.close()


def test_active_recording_cannot_be_deleted_and_session_path_is_immutable(tmp_path):
    w = mk(tmp_path, threaded=False)
    d = w.dir
    assert str(d.resolve()) in recfmt.ACTIVE_DIRS
    w.add(data(10))
    w.close()
    assert str(d.resolve()) not in recfmt.ACTIVE_DIRS


def test_legacy_reader_read_only_and_hash_unchanged(tmp_path):
    d = tmp_path / "old1"
    d.mkdir()
    raw = data(500, seed=9)
    np.save(d / "raw.npy", raw)
    (d / "events.json").write_text(json.dumps([{"sample": 10, "label": "a", "kind": "segment_start"}]), "utf-8")
    (d / "meta.json").write_text(json.dumps({"id": "old1", "fs": 500.0, "n_channels": 6, "status": "done", "source_kind": "device"}), "utf-8")
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}
    r = recfmt.open_reader(d)
    assert isinstance(r, recfmt.LegacyReader) and r.gaps_known is False
    assert np.array_equal(r.read(100, 200), raw[100:200]) and r.events()[0]["sample"] == 10
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}
    assert before == after and set(before) == set(after)


def test_api_compat_load_session_export_replay(tmp_path):
    rec = storage.Recorder({"title": "r", "fs": 500.0, "n_channels": 6, "unit": "x", "positions": ["C3", "Cz", "C4", "Pz", "O1", "O2"]})
    x = data(1000, seed=5)
    rec.mark("cue", "segment_start", phase="cue", trial=0, class_id="left")
    rec.add(x)
    rec.close()
    meta, raw, events = storage.load_session(rec.id)
    assert np.array_equal(raw, x) and meta["n_samples"] == 1000 and events[0]["class_id"] == "left"
    p = storage.export_csv(rec.id)
    assert open(p, encoding="utf-8").read().count("\n") == 1001
    out = storage.export_native(rec.id)
    nat = np.load(os.path.join(out, "raw.npy"))
    assert nat.dtype == np.float32 and np.array_equal(nat, x)
    assert json.loads(open(os.path.join(out, "meta.json"), encoding="utf-8").read())["bids_contract"]["status"] == "contract_only_not_exported"
    from eeg_studio.sources.replay import ReplaySource
    rs = ReplaySource(rec.id)
    assert rs.n_total == 1000 and rs.reader.read(0, 10).shape == (10, 6)


def test_bids_contract_does_not_call_counts_volts():
    m = storage.bids_contract({"unit": "отсч. АЦП (12 бит)", "fs": 500, "positions": ["C3"], "n_channels": 1}, "uint16")
    assert m["channels_tsv"]["units"] == "n/a"


def test_recorder_uses_active_profile_dir_and_stamps_profile(tmp_path):
    rec = storage.Recorder({"title": "x", "fs": 500.0, "n_channels": 2})
    rec.add(np.zeros((10, 2)))
    rec.close()
    assert rec.dir.parent == config.SESSIONS_DIR and rec.meta["profile_id"] == config.ACTIVE_PROFILE_ID


def test_delete_active_recording_refused():
    w = storage.new_writer({"title": "live"}, fs=500, n_channels=2, threaded=False)
    with pytest.raises(PermissionError):
        storage.delete_session(w.id)
    w.close()
    storage.delete_session(w.id)
    assert not w.dir.exists()


@pytest.mark.parametrize("threaded", [False, True])
def test_transient_permission_error_on_chunk_replace_is_retried_not_fatal(tmp_path, monkeypatch, threaded):
    """Windows: антивирус/индексатор может на миг занять файл. Чанки (.bin/.idx/.ctr) должны переживать PermissionError так же, как манифест."""
    import os
    real, hits = os.replace, {"n": 0}

    def flaky(src, dst, *a, **k):
        if str(src).endswith(".tmp") and "chunks" in str(dst).replace("\\", "/") and hits["n"] < 6:
            hits["n"] += 1
            raise PermissionError(13, "занят другим процессом")
        return real(src, dst, *a, **k)
    monkeypatch.setattr(os, "replace", flaky)
    w = mk(tmp_path, 6, "float32", threaded=threaded)
    x = data(400, 6, np.dtype("float32"), seed=5)
    for a in range(0, 400, 37):
        w.add(x[a:a + 37])
    w.close()
    assert hits["n"] > 0
    r = recfmt.RecordingReader(tmp_path / "s1", verify=True)
    assert r.status == "closed" and r.n_samples == 400 and np.array_equal(r.read(), x)


def test_reading_survives_the_moment_of_replacement(tmp_path, monkeypatch):
    """Дефект полного прогона: запись, открытая в миг замены meta.json, отвечала «Отказано в доступе»."""
    from pathlib import Path

    from eeg_studio import recfmt
    p = tmp_path / "meta.json"
    recfmt.atomic_write_json(p, {"a": 1})
    real, busy = Path.read_text, [3]

    def read(self, *a, **k):
        if self == p and busy[0]:
            busy[0] -= 1
            raise PermissionError(13, "занят")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", read)
    assert recfmt.read_json(p) == {"a": 1} and busy == [0]
    busy[0] = 99
    with pytest.raises(PermissionError):
        recfmt.read_json(p, retries=2)


def test_exported_units_never_promise_microvolts(tmp_path):
    from eeg_studio.sources.replay import import_csv_session, import_npz_session
    for unit, sim, tail in (("отсч. АЦП (12 бит)", False, "ADC_counts"), ("мкВ (синтетика)", True, "uV_synthetic"), ("мкВ", False, "uV"), ("", False, "units_unknown")):
        rec = storage.Recorder({"title": "t", "source_kind": "device", "fs": 500.0, "n_channels": 6, "unit": unit, "simulated": sim})
        rec.add(data(20, seed=1))
        rec.close()
        assert open(storage.export_csv(rec.id), encoding="utf-8").readline().split(",")[1] == "Channel1_" + tail
        again = storage.load_session(import_csv_session(storage.export_csv(rec.id), 500.0, "c"))[0]["unit"]
        assert again == {"ADC_counts": "отсч. АЦП", "uV_synthetic": "мкВ (синтетика)", "uV": "мкВ", "units_unknown": "единицы не указаны"}[tail]
    np.savez(tmp_path / "x.npz", data=np.zeros((50, 2), np.float32), fs=250)
    assert storage.load_session(import_npz_session(tmp_path / "x.npz", "n"))[0]["unit"] == "единицы не указаны"


def test_synthetic_reports_are_not_labelled_as_adc():
    from eeg_studio import analysis as A
    assert A.unit_text({"source_kind": "simulator"}, "АЦП²") == "мкВ (синт.)²" and A.unit_text({"source_kind": "device"}, "АЦП²") == "АЦП²"
    assert [A.unit_name(m) for m in ({"unit": "отсч. АЦП (12 бит)", "source_kind": "device"}, {"source_kind": "device"}, {"unit": "мкВ (синтетика)", "simulated": True}, {"unit": "мкВ", "source_kind": "dataset"}, {"source_kind": "dataset"})] \
        == ["отсчёты АЦП", "отсчёты АЦП", "мкВ, синтетика", "мкВ", "единицы не указаны"]


def test_imported_reports_use_the_unit_of_the_file():
    from eeg_studio import analysis as A
    f = {"source_kind": "dataset"}
    assert [A.unit_text({**f, **u}, "АЦП²") for u in ({"unit": "мкВ"}, {"unit": "отсчёты АЦП"}, {"unit": "единицы не указаны"}, {})] == ["мкВ²", "АЦП²", "ед. файла²", "ед. файла²"]
    row = {"session": "s", "started": 0, "title": "t", "source_kind": "dataset", "unit": "мкВ", "montage": "m", "method": "alpha", "version": 2, "verdict": {"title": "v", "level": "clear"}, "metrics": {"abs_open": 1.5}}
    head, one = A.export_csv([row], "x").strip().split("\r\n")
    assert "Мощность альфы, открыты, единица сигнала²" in head and '"мкВ"' in one and head.count(";") == one.count(";")
    assert A.group_key({**row, "protocol": "p"}) != A.group_key({**row, "protocol": "p", "unit": "отсчёты АЦП"})  # разные единицы в одну норму не идут
    dev = {**row, "protocol": "p", "source_kind": "device", "unit": None}
    assert A.group_key(dev) == A.group_key({**dev, "unit": "отсчёты АЦП"}) and A.fingerprint(dev) == A.fingerprint({**dev, "unit": "отсчёты АЦП"})  # прежние отчёты остаются сравнимы
