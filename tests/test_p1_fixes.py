"""Регрессионные тесты на дефекты, найденные независимой приёмкой P1. Данные синтетические."""
import asyncio
import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from eeg_studio import config, dsp, recfmt, storage, timing
from eeg_studio.events import EventGate, EventRejected
from eeg_studio.hub import Hub
from eeg_studio.recfmt import RecordingCorrupt, RecordingReader, RecordingWriter, WriterBackpressure, WriterError
from eeg_studio.sources import npg_lite as npg
from eeg_studio.sources.base import GapRecord, PullResult

NS = 1_000_000_000


async def live(hub):
    """Запись начинается только при живом потоке: дождаться первых отсчётов."""
    for _ in range(100):
        await hub._tick()
        if hub.live:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("поток не ожил")


def mk(tmp_path, n_ch=2, dtype="float32", fs=100.0, chunk_s=1.0, **kw):
    return RecordingWriter(tmp_path, "s1", {"title": "t", "fs": fs, "n_channels": n_ch}, fs=fs, n_channels=n_ch, dtype=dtype,
                           chunk_s=chunk_s, threaded=kw.pop("threaded", False), **kw)


def x(n, ch=2, v=1.0):
    return np.full((n, ch), v, dtype=np.float32)


# ---- 1. восстановление и чтение: единый источник истины ----

def test_reader_never_returns_corrupt_chunk_after_recover(tmp_path):
    w = mk(tmp_path)
    w.add(x(100, v=1.0)); w.add(x(100, v=2.0)); w.add(x(100, v=3.0))
    w.close()
    d = tmp_path / "s1"
    c1 = d / "chunks" / "c000001.bin"
    arr = np.fromfile(c1, dtype="<f4"); arr[:] = 999.0
    arr.tofile(c1)  # тот же размер, другое содержимое
    rep = recfmt.recover(d)
    assert rep["committed_samples"] == 100 and rep["commits_valid"] == 1
    r = RecordingReader(d)
    assert r.n_samples == 100  # reader не выходит за валидную часть
    assert not (r.read() == 999.0).any()
    with pytest.raises(RecordingCorrupt):
        RecordingReader(d, verify=True)


def test_reader_without_recover_detects_corruption_on_read(tmp_path):
    w = mk(tmp_path)
    w.add(x(100)); w.add(x(100)); w.close()
    d = tmp_path / "s1"
    c = d / "chunks" / "c000001.bin"
    arr = np.fromfile(c, dtype="<f4"); arr[3] = 999.0; arr.tofile(c)
    r = RecordingReader(d)  # быстрый режим: размеры совпадают
    with pytest.raises(RecordingCorrupt):
        r.read()  # sha256 проверяется при первом чтении куска: повреждённое значение не выдаётся


def test_truncated_chunk_never_returns_uninitialised_array(tmp_path):
    w = mk(tmp_path)
    w.add(x(100)); w.add(x(100)); w.close()
    d = tmp_path / "s1"
    c = d / "chunks" / "c000001.bin"
    c.write_bytes(c.read_bytes()[:-40])
    r = RecordingReader(d)
    assert r.n_samples == 100 and r.notes  # усечённый коммит исключён сразу (размер не совпал)
    assert np.array_equal(r.read(), x(100))
    # убедиться, что без валидации тоже нет np.empty-мусора
    r2 = RecordingReader(d)
    r2.chunks = [c0 for c0 in recfmt.validate(d)["chunks"]]
    assert r2.read().shape == (100, 2)


def test_replay_export_and_training_use_valid_prefix_only(tmp_path):
    w = storage.new_writer({"title": "t", "fs": 100.0, "n_channels": 2, "positions": ["C3", "C4"]}, fs=100.0, n_channels=2,
                           threaded=False, chunk_s=1.0)
    w.add(x(100, v=1.0)); w.add(x(100, v=2.0)); w.close()
    sid = w.id
    p = w.dir / "chunks" / "c000001.bin"
    arr = np.fromfile(p, dtype="<f4"); arr[:] = 999.0; arr.tofile(p)
    storage.recover_session(sid)
    meta, raw, ev = storage.load_session(sid)
    assert raw.shape[0] == 100 and not (raw == 999.0).any() and meta["integrity_notes"]
    from eeg_studio.sources.replay import ReplaySource
    assert ReplaySource(sid).n_total == 100
    out = Path(storage.export_native(sid))
    assert np.load(out / "raw.npy").shape[0] == 100


# ---- 2. целостность журнала и разметки ----

def _session_with_events(tmp_path):
    w = mk(tmp_path)
    w.add(x(100))
    w.add_event({"kind": "segment_start", "phase": "cue", "trial": 0, "class_id": "L", "label": "L"})
    w.add(x(100))
    w.add_event({"kind": "segment_end", "phase": "cue", "trial": 0, "class_id": "L", "label": "L"})
    w.close()
    return tmp_path / "s1"


def test_journal_label_tamper_detected_by_recover_and_reader(tmp_path):
    d = _session_with_events(tmp_path)
    j = d / "journal.jsonl"
    b = j.read_bytes()
    assert b'"class_id":"L"' in b
    j.write_bytes(b.replace(b'"class_id":"L"', b'"class_id":"R"'))  # L -> R, длина не меняется
    rep = recfmt.recover(d)
    assert any("журнал изменён" in p for p in rep["problems"])
    r = RecordingReader(d)
    assert not any(e.get("class_id") == "R" for e in r.events())  # повреждённая разметка не читается


def test_journal_schema_sequence_and_bounds_checked(tmp_path):
    ok, err = recfmt._check_journal_lines([b'{"rec":"event","seq":1,"schema":2,"sample":5}'], 1, 10)
    assert err is None
    for line, exp in [(b'{"rec":"event","seq":3,"schema":2}', 1), (b'{"rec":"event","seq":1,"schema":2,"sample":99}', 1),
                      (b'{"seq":1,"schema":2}', 1), (b"nonsense", 1), (b'{"rec":"gap","seq":1,"schema":2,"sample":1,"certain":1}', 1)]:
        assert recfmt._check_journal_lines([line], exp, 10)[1] is not None


def test_tampered_labels_do_not_reach_training(tmp_path):
    from eeg_studio.ml import dataset
    w = storage.new_writer({"title": "t", "fs": 100.0, "n_channels": 2, "unit": "u", "positions": ["C3", "C4"], "source_kind": "dataset"},
                           fs=100.0, n_channels=2, threaded=False, chunk_s=1.0)
    rng = np.random.default_rng(0)
    for t in range(4):
        w.add(rng.normal(size=(300, 2)).astype(np.float32))
        w.add_event({"kind": "segment_start", "phase": "cue", "trial": t, "class_id": "L", "label": "L"})
        w.add(rng.normal(size=(300, 2)).astype(np.float32))
        w.add_event({"kind": "segment_end", "phase": "cue", "trial": t, "class_id": "L", "label": "L"})
    w.close()
    j = w.dir / "journal.jsonl"
    j.write_bytes(j.read_bytes().replace(b'"class_id":"L"', b'"class_id":"R"'))
    storage.recover_session(w.id)
    with pytest.raises(ValueError):  # размеченных окон нет: повреждённые метки не используются
        dataset.build_windows([w.id], win_s=1.0, step_s=0.5)


def test_batch_signal_and_gap_are_one_atomic_commit(tmp_path):
    w = mk(tmp_path)
    w._fault = lambda stage: (_ for _ in ()).throw(OSError("диск")) if stage == "after_chunk" else None
    with pytest.raises(WriterError):
        w.add_batch(x(150), host_mono_ns=5, epoch=0, gaps=[GapRecord(at=70, lost=3, certain=True, reason="counter_gap")])
    w.close()
    r = RecordingReader(tmp_path / "s1")
    assert r.n_samples == 0 and r.gaps() == []  # нет сигнала без разрыва и разрыва без сигнала


def test_batch_gap_and_signal_committed_together(tmp_path):
    w = mk(tmp_path)
    w.add_batch(x(150), host_mono_ns=5, epoch=0, gaps=[GapRecord(at=70, lost=3, certain=True, reason="counter_gap")])
    w.close()
    r = RecordingReader(tmp_path / "s1", verify=True)
    assert r.n_samples == 150 and r.gaps()[0]["sample"] == 70 and r.gaps()[0]["lost"] == 3
    assert r.segment_bounds() == [70]


# ---- 3. ошибки записи ----

def test_backpressure_then_close_reports_failed_not_done(tmp_path):
    gate = threading.Event()
    w = mk(tmp_path, threaded=True, queue_items=4)
    w._fault = lambda stage: gate.wait(5)
    w.add(x(150))
    with pytest.raises(WriterBackpressure):
        for _ in range(60):
            w.add(x(10))
    assert w.error and w.state == "failed"
    with pytest.raises(WriterError):
        w.add(x(10))  # после ошибки данные не принимаются
    gate.set()
    meta = w.close()
    assert meta["status"] == "failed" and meta["error"]
    assert json.loads((tmp_path / "s1" / "manifest.json").read_text("utf-8"))["status"] == "failed"


def test_close_rejects_late_producers_and_is_idempotent(tmp_path):
    w = mk(tmp_path, threaded=True)
    w.add(x(50))
    w.close()
    with pytest.raises(WriterError):
        w.add(x(10))
    with pytest.raises(WriterError):
        w.add_event({"kind": "marker", "label": "late"})
    assert w.close()["status"] == "done"


def test_hub_failed_recording_is_not_reported_saved(tmp_path):
    async def go():
        hub = Hub(kill_switch=False)
        await hub.use_simulator()
        await live(hub)
        hub.start_recording("t")
        rec = hub.recorder
        rec._set_error("WriterBackpressure: тест")
        got = []
        q = hub.add_client()
        meta = hub.stop_recording()
        await hub._flush_notices()
        while not q.empty():
            got.append(q.get_nowait())
        await hub.source.stop()
        return meta, got, hub.rec_error

    meta, got, err = asyncio.new_event_loop().run_until_complete(go())
    assert meta["status"] == "failed" and err and any(m.get("type") == "recording_failed" for m in got)
    assert not any(m.get("type") == "recording_saved" for m in got)


def test_pause_write_error_is_not_swallowed():
    async def go():
        hub = Hub(kill_switch=False)
        await hub.use_simulator()
        await live(hub)
        hub.start_recording("t")
        hub.recorder._set_error("диск")
        hub.set_paused(True)
        r = hub.rec_error
        await hub.source.stop()
        return r, hub.recorder

    err, rec = asyncio.new_event_loop().run_until_complete(go())
    assert err and "диск" in err["message"] and rec is None


def test_npg_queue_and_diag_events_are_bounded():
    b = npg.FakeNpgBoard(6)
    src = npg.NpgLiteSource()
    for i in range(npg.MAX_QUEUE_PACKETS + 500):
        src._on_data(None, bytearray(b.next_notification()), host_ns=NS + i * 1000)
    assert len(src._queue) == npg.MAX_QUEUE_PACKETS and src.queue_overflow == 500
    for i in range(npg.MAX_EVENTS * 3):
        src._on_data(None, bytearray(b"\x00"), host_ns=NS)  # битые пакеты
    assert len(src._events) <= npg.MAX_EVENTS
    ev = src.drain_events()
    assert any(e["kind"] == "diag_events_dropped" for e in ev)  # потеря служебных событий сообщается, а не молчит


# ---- 4. непрерывность ----

def test_counters_epoch_connection_and_receive_times_persisted(tmp_path):
    w = mk(tmp_path, dtype="uint16", counter_dtype="uint8")
    a = np.arange(60, dtype=np.uint16).reshape(30, 2)
    w.add_batch(a, host_mono_ns=100, epoch=0, counters=np.arange(30) % 256, connection_id="c1")
    w.add_batch(a, host_mono_ns=900, epoch=1, counters=(np.arange(30) + 7) % 256, connection_id="c2",
                gaps=[GapRecord(at=0, lost=None, certain=False, reason="reconnect", epoch_changed=True)])
    w.close()
    r = RecordingReader(tmp_path / "s1", verify=True)
    assert np.array_equal(r.read_counters(), np.concatenate([np.arange(30) % 256, (np.arange(30) + 7) % 256]))
    sp = r.spans()
    assert [(s["conn"], s["ep"], s["t"], s["start"]) for s in sp] == [("c1", 0, 100, 0), ("c2", 1, 900, 30)]
    assert r.records("epoch")[0]["epoch"] == 1 and r.segment_bounds() == [30]


def test_filter_state_does_not_cross_gaps():
    rng = np.random.default_rng(0)
    seg1 = rng.normal(size=(500, 2)) * 5 + 1000.0
    seg2 = rng.normal(size=(500, 2)) * 5 - 800.0  # другой уровень: перенос состояния дал бы выброс
    whole = np.vstack([seg1, seg2])
    cfg = dsp.FilterConfig()
    seg = dsp.filter_offline_segments(whole, 500.0, cfg, [500])
    assert np.allclose(seg[500:], dsp.filter_offline(seg2, 500.0, cfg))
    assert not np.allclose(seg[500:], dsp.filter_offline(whole, 500.0, cfg)[500:])


def test_training_windows_do_not_cross_gap_and_legacy_marked_unknown():
    from eeg_studio.ml import dataset
    w = storage.new_writer({"title": "t", "fs": 100.0, "n_channels": 2, "unit": "u", "positions": ["C3", "C4"], "source_kind": "dataset"},
                           fs=100.0, n_channels=2, threaded=False, chunk_s=1.0)
    rng = np.random.default_rng(0)
    w.add_event({"kind": "segment_start", "phase": "cue", "trial": 0, "class_id": "L", "label": "L"})
    w.add(rng.normal(size=(400, 2)).astype(np.float32))
    w.record_gap(None, False, "test_gap")
    w.add(rng.normal(size=(400, 2)).astype(np.float32))
    w.add_event({"kind": "segment_end", "phase": "cue", "trial": 0, "class_id": "L", "label": "L"})
    w.close()
    ws = dataset.build_windows([w.id], win_s=1.0, step_s=0.5, skip_cue_s=0.0, reject_artifacts=False)
    assert ws.dropped_gap_windows > 0 and not ws.gaps_unknown_sessions
    assert not any(3.0 < t < 4.0 for t in ws.t_start)  # ни одно окно не накрывает разрыв на t=4 c


def test_replay_preserves_gaps_and_import_marks_continuity_unknown():
    from eeg_studio.sources.replay import ReplaySource, _save_import
    w = storage.new_writer({"title": "t", "fs": 100.0, "n_channels": 2, "positions": ["a", "b"], "unit": "u"}, fs=100.0, n_channels=2,
                           threaded=False, chunk_s=1.0)
    w.add(x(100)); w.record_gap(5, True, "counter_gap"); w.add(x(100)); w.close()
    src = ReplaySource(w.id)
    assert src.gaps_known and src._gap_pts[0][0] == 100
    rid = _save_import(np.zeros((50, 2), np.float32), 100.0, "imp", "", "u", [])
    r = storage.open_session(rid)
    assert r.meta["continuity"] == "unknown" and r.gaps_known is False  # импорт не превращает неизвестное в «непрерывно»


# ---- 5. синхронизация ----

def _obs(n=6, base=1_000_000.0):
    return [{"t0": 100.0 + i * 50, "t3": 102.0 + i * 50, "s1": base + 101.0 + i * 50, "s2": base + 101.1 + i * 50} for i in range(n)]


def test_invalid_observations_do_not_renew_sync_validity():
    cs = timing.ClockSync()
    o = _obs()
    now = o[-1]["s2"]
    assert cs.ingest("epoch-1111", 0.0, o, now_ms=now)["status"] == "ok"
    later = now + 200_000
    assert cs.estimate("epoch-1111", now_ms=later)["status"] == "stale"
    est = cs.ingest("epoch-1111", 0.0, [{}], now_ms=later)  # мусор
    assert est["status"] == "stale"
    assert cs.ingest("epoch-1111", 0.0, [{"t0": 5, "t3": 1, "s1": 0, "s2": 1}], now_ms=later)["status"] == "stale"


def test_sync_uncertainty_grows_with_age_and_event_distance():
    cs = timing.ClockSync()
    o = _obs()
    now = o[-1]["s2"]
    cs.ingest("epoch-2222", 0.0, o, now_ms=now)
    u0 = cs.estimate("epoch-2222", now_ms=now)["uncertainty_ms"]
    u1 = cs.estimate("epoch-2222", now_ms=now + 100_000)["uncertainty_ms"]
    assert u1 > u0
    assert cs.client_to_server_ns("epoch-2222", 400.0, now_ms=now) is not None
    assert cs.client_to_server_ns("epoch-2222", 400.0 + 120_000, now_ms=now) is None  # слишком далеко от опорных точек: дрейф не ограничен


def test_future_server_times_rejected():
    cs = timing.ClockSync()
    o = _obs(base=1e9)
    assert cs.ingest("epoch-3333", 0.0, o, now_ms=1000.0)["status"] == "none"


# ---- 6. события и приватность ----

def _args(**kw):
    d = dict(run_id="run1", profile_id="p", recorder_active=True, stream_epoch=0, server_now_ns=100 * NS, client_to_server_ns=None,
             allow_typing=False, origin="client",
             issued={"r1": {"run_id": "run1", "phase": "cue", "trial": 1, "mono_ns": 99 * NS, "acked": False}})
    d.update(kw)
    return d


def _ack(**kw):
    d = {"kind": "render_ack", "run_id": "run1", "event_id": "e1", "ref_event_id": "r1", "phase": "cue", "trial": 1,
         "client": {"visibility": "visible", "epoch": "ep1", "perf_ms": 1.0}}
    d.update(kw)
    return d


def test_gate_rejects_arbitrary_label_nested_payload_and_unknown_fields():
    g = EventGate()
    for i, bad in enumerate([{"label": "любой текст с пробелами"}, {"label": "x" * 40}, {"payload": {"text": "секрет"}},
                             {"payload": {"a": {"b": 1}}}, {"extra": 1}, {"client": {"visibility": "visible", "note": "n"}},
                             {"label": "ok", "kind": "render_ack"}]):
        with pytest.raises(EventRejected):
            g.check({**_ack(event_id=f"b{i}"), **bad}, **_args())


def test_typing_requires_server_authorisation_and_no_text():
    g = EventGate()
    k = {"kind": "key_down", "run_id": "run1", "event_id": "k1", "label_source": "physical_action", "provenance": "observed",
         "source_role": "studio_text_field", "focused": True, "payload": {"code": "KeyA", "field_id": "f1"}}
    with pytest.raises(EventRejected) as e:
        g.check(k, **_args(allow_typing=False))  # клиент не может сам авторизовать ввод
    assert e.value.code == "typing"
    assert g.check(k, **_args(allow_typing=True))["payload"]["code"] == "KeyA"
    for i, p in enumerate([{"code": "KeyA", "field_id": "f", "text": "сек"}, {"code": "a b", "field_id": "f"}, {"code": "KeyA"}]):
        with pytest.raises(EventRejected):
            g.check({**k, "event_id": f"k{i + 2}", "payload": p}, **_args(allow_typing=True))


def test_gate_client_cannot_post_server_only_kinds():
    g = EventGate()
    for kind, src in [("stimulus_shown", "stimulus_displayed"), ("mental_task_start", "instructed_mental"), ("marker", "system")]:
        with pytest.raises(EventRejected) as e:
            g.check({"kind": kind, "run_id": "run1", "label_source": src, "event_id": "s" + kind}, **_args())
        assert e.value.code == "authority"


def test_render_ack_binding_to_run_phase_visibility_and_once():
    g = EventGate()
    assert g.check(_ack(), **_args())["timing_basis"] == "software_raf"
    with pytest.raises(EventRejected):
        g.check(_ack(event_id="e2"), **_args(issued={"r1": {"run_id": "run1", "phase": "cue", "trial": 1, "mono_ns": 99 * NS, "acked": True}}))
    for i, (bad, kw) in enumerate([({"ref_event_id": "zzz"}, {}), ({"phase": "imagine"}, {}), ({"trial": 7}, {}),
                                   ({"client": {"visibility": "hidden"}}, {}),
                                   ({}, {"issued": {"r1": {"run_id": "OLD", "phase": "cue", "trial": 1, "mono_ns": 99 * NS}}}),
                                   ({}, {"issued": {"r1": {"run_id": "run1", "phase": "cue", "trial": 1, "mono_ns": 10 * NS}}})]):
        g2 = EventGate()
        with pytest.raises(EventRejected):
            g2.check(_ack(event_id=f"x{i}", **bad), **_args(**kw))


def test_old_labels_without_timing_are_unknown_not_precise():
    g = EventGate()
    ev = g.check(_ack(client={"visibility": "visible"}), **_args())
    assert ev["client_time_on_server_ns"] is None and ev["timing_basis"] == "software_raf"


# ---- 7. безопасность скрипта ----

@pytest.mark.skipif(not (Path(__file__).resolve().parent.parent / "scripts" / "p1_scale_test.py").is_file(), reason="служебный скрипт масштаба в публичный комплект не входит")
def test_scale_script_never_deletes_user_directory(tmp_path):
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "keep.txt").write_text("user data")
    script = Path(__file__).resolve().parent.parent / "scripts" / "p1_scale_test.py"
    rep = tmp_path / "rep.json"
    r = subprocess.run([sys.executable, str(script), "0.0005", str(rep), "--base", str(precious)], capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr.decode()[-500:]
    assert (precious / "keep.txt").read_text() == "user data"
    assert json.loads(rep.read_text("utf-8"))["hash_match"] is True
    assert list(precious.iterdir()) == [precious / "keep.txt"]  # временный подкаталог создан и удалён скриптом
    r2 = subprocess.run([sys.executable, str(script), "0.0005", str(rep), str(precious)], capture_output=True, timeout=120)
    assert (precious / "keep.txt").exists()


# ---- P2-fix: целостность бинарного индекса пакетов (.idx) ----

def _two_commit_recording(tmp_path):
    w = mk(tmp_path, dtype="uint16", counter_dtype="uint8")
    a = np.arange(60, dtype=np.uint16).reshape(30, 2)
    w.add_batch(a, host_mono_ns=100, epoch=0, counters=np.arange(30) % 256, connection_id="c1")
    w.add_batch(a, host_mono_ns=900, epoch=0, counters=(np.arange(30) + 30) % 256, connection_id="c1")
    w.close()
    return tmp_path / "s1"


def test_idx_corruption_without_size_change_is_detected_before_use(tmp_path):
    from eeg_studio.recfmt import RecordingCorrupt
    d = _two_commit_recording(tmp_path)
    idx = sorted((d / "chunks").glob("*.idx"))[0]
    raw = bytearray(idx.read_bytes())
    size = len(raw)
    raw[8] ^= 0x01  # переворот одного бита: размер прежний, sha256 другой
    idx.write_bytes(bytes(raw))
    assert idx.stat().st_size == size
    r = RecordingReader(d)  # быстрый режим открытия (по размеру) не видит порчу — защита на этапе использования
    with pytest.raises(RecordingCorrupt, match="sha256"):
        list(r.iter_spans())
    with pytest.raises(RecordingCorrupt, match="sha256"):
        list(r.iter_span_arrays())
    with pytest.raises(RecordingCorrupt):
        r.spans()
    assert recfmt.validate(d, deep=True)["problems"]  # глубокая проверка тоже находит


def test_idx_sum_mismatch_and_intact_roundtrip(tmp_path):
    d = _two_commit_recording(tmp_path)
    r = RecordingReader(d)
    arrs = list(r.iter_span_arrays())
    assert sum(int(a["n"].sum()) for _, a in arrs) == r.n_samples == 60
    assert len(r.spans()) == 2


def test_legacy_inline_spans_remain_readable(tmp_path):
    d = _two_commit_recording(tmp_path)
    r = RecordingReader(d)
    for c in r.chunks:  # эмуляция старой записи: пакеты внутри коммита, индекса нет
        a = r._idx_array(c)
        c["spans"] = [{"o": int(x["o"]), "n": int(x["n"]), "t": int(x["t"]), "ep": 0, "conn": "c1", "c0": int(x["c0"]), "c1": int(x["c1"]),
                       "dup": 0, "ooo": 0, "mal": 0, "gaps": 0} for x in a]
        c.pop("idx")
    sp = r.spans()
    assert [s["start"] for s in sp] == [0, 30] and sum(s["n"] for s in sp) == 60
    assert list(r.iter_span_arrays()) == []  # массивного пути у старых записей нет: используйте spans()
