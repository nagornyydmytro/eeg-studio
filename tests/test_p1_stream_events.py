"""P1 (06/07/08/09/11): счётчики и разрывы, часы и события, интеграция Hub, изоляция профилей. Данные синтетические."""
import asyncio
import inspect
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import config, profiles, recfmt, storage, timing
from eeg_studio.events import EventGate, EventRejected
from eeg_studio.hub import Hub
from eeg_studio.sources import npg_lite as npg
from eeg_studio.sources.simulator import Simulator

NS = 1_000_000_000


def feed(src, board, t_ns, drop=0):
    src._on_data(None, bytearray(board.next_notification(drop=drop)), host_ns=t_ns)


# ---------------- 06: счётчики ----------------

@pytest.mark.parametrize("nch", [3, 6])
def test_npg_raw_uint16_exact_counters_and_wrap(nch):
    src = npg.NpgLiteSource()
    src.info.n_channels = nch
    b = npg.FakeNpgBoard(nch)
    t = 10 * NS
    for _ in range(30):  # 300 отсчётов: счётчик переходит 255 -> 0
        feed(src, b, t)
        t += int(0.02 * NS)
    res = src.pull()
    assert res.raw.dtype == np.uint16 and res.raw.shape == (300, nch) and res.counter_bits == 8
    assert not res.gaps and res.lost == 0 and res.epoch == 0
    assert np.array_equal(res.raw.astype(float), res.samples)
    assert (np.diff(res.counters) % 256 == 1).all()


def test_known_gap_position_is_recorded_exactly():
    src = npg.NpgLiteSource()
    b = npg.FakeNpgBoard(6)
    feed(src, b, 1 * NS)
    feed(src, b, 1 * NS + int(0.02 * NS))
    feed(src, b, 1 * NS + int(0.05 * NS), drop=30)
    res = src.pull()
    assert res.samples.shape[0] == 30 and res.lost == 30
    g = res.gaps[0]
    assert g.at == 20 and g.lost == 30 and g.certain and not g.epoch_changed  # разрыв перед 21-м принятым отсчётом
    assert res.epoch == 0


def test_long_silence_is_ambiguous_new_epoch_no_invented_samples():
    src = npg.NpgLiteSource()
    b = npg.FakeNpgBoard(6)
    feed(src, b, 1 * NS)
    feed(src, b, 1 * NS + int(0.02 * NS))  # d == 1, но прошло 5 с: 8 бит неоднозначны
    feed(src, b, 6 * NS)
    r1 = src.pull()
    assert r1.epoch == 0 and r1.samples.shape[0] == 20 and not r1.gaps
    r2 = src.pull()
    assert r2.epoch == 1 and r2.samples.shape[0] == 10  # только настоящие отсчёты
    assert r2.gaps[0].lost is None and r2.gaps[0].certain is False and r2.gaps[0].epoch_changed
    assert r2.gaps[0].reason == "ambiguous_counter" and r2.lost == 0


def test_duplicate_and_out_of_order_not_added():
    src = npg.NpgLiteSource()
    b = npg.FakeNpgBoard(6)
    n1 = b.next_notification()
    n2 = b.next_notification()
    src._on_data(None, bytearray(n1), host_ns=NS)
    src._on_data(None, bytearray(n2), host_ns=NS + 20_000_000)
    src._on_data(None, bytearray(n2), host_ns=NS + 21_000_000)  # повтор
    src._on_data(None, bytearray(n1), host_ns=NS + 22_000_000)  # устаревший
    res = src.pull()
    assert res.samples.shape[0] == 20 and res.duplicates == 20 and res.out_of_order == 0


def test_malformed_packet_counted_and_reported():
    src = npg.NpgLiteSource()
    src._on_data(None, bytearray(b"\x00" * 71), host_ns=NS)
    assert src.error and src.malformed == 1
    ev = src.drain_events()
    assert ev and ev[0]["kind"] == "malformed_packet" and src.pull().malformed == 1


def test_reconnect_starts_new_epoch_unknown_loss():
    src = npg.NpgLiteSource()
    b = npg.FakeNpgBoard(6)
    feed(src, b, NS)
    src._on_disconnect(None)
    assert src.connected is False
    feed(src, b, 3 * NS)
    src.pull()  # эпоха 0
    r = src.pull()
    assert r.epoch == 1 and r.gaps[0].reason == "reconnect" and r.gaps[0].lost is None


def test_simulator_counters_jitter_gaps_and_not_hardware():
    sim = Simulator(seed=1)
    sim._running = True
    sim.params["packet_loss"] = 1.0
    res = sim.generate(500, 0.0)
    assert res.counter_bits == 8 and res.source_kind == "simulator" and sim.info.hardware_verified is False
    assert res.lost > 0 and res.gaps[-1].reason == "packet_loss" and res.gaps[-1].at == len(res.samples)
    assert res.raw.dtype == np.float32


# ---------------- 07: часы ----------------

def synth_obs(rng, true_offset_ms, n, asym=True, base_ms=2.0, jitter_ms=8.0, t_start=1000.0):
    out = []
    t = t_start
    for _ in range(n):
        up, down = base_ms + rng.exponential(jitter_ms), base_ms + rng.exponential(jitter_ms)
        s1 = t + up + true_offset_ms
        s2 = s1 + 0.05
        out.append({"t0": t, "t3": t + up + down + 0.05, "s1": s1, "s2": s2})
        t += 120.0
    return out


@pytest.mark.parametrize("seed", range(5))
def test_clock_sync_error_within_stated_bound_known_synthetic_clock(seed):
    rng = np.random.default_rng(seed)
    true = 123456.789
    cs = timing.ClockSync()
    obs = synth_obs(rng, true, 40)
    est = cs.ingest("epoch-aaaa", 1e12, obs, now_ms=obs[-1]["s2"])
    assert est["status"] == "ok"
    assert abs(est["offset_ms"] - true) <= est["uncertainty_ms"]  # заявленная неопределённость не занижена
    assert est["uncertainty_ms"] < 15


def test_clock_sync_rejects_impossible_and_bad_rtt_and_epochs_rotate():
    cs = timing.ClockSync()
    est = cs.ingest("epoch-bbbb", 0.0, [{"t0": 10, "t3": 5, "s1": 1, "s2": 2}, {"t0": 1, "t3": 2, "s1": "x", "s2": 3}], now_ms=0.0)
    assert est["status"] == "none"
    slow = [{"t0": i * 100.0, "t3": i * 100.0 + 400.0, "s1": i * 100.0 + 200 + 7.0, "s2": i * 100.0 + 200.1 + 7.0} for i in range(10)]
    est = cs.ingest("epoch-cccc", 0.0, slow, now_ms=slow[-1]["s2"])
    assert est["status"] == "bad" and cs.client_to_server_ns("epoch-cccc", 1.0) is None  # не доверяем плохой синхронизации
    for i in range(12):
        cs.ingest(f"epoch-{i:04d}", 0.0, synth_obs(np.random.default_rng(i), 5.0, 3), now_ms=0.0)
    assert len(cs.epochs) <= timing.MAX_EPOCHS  # ротация эпох при перезагрузках страницы
    with pytest.raises(ValueError):
        cs.ingest("x", 0.0, [{}])
    with pytest.raises(ValueError):
        cs.ingest("epoch-dddd", 0.0, [{"t0": 0, "t3": 1, "s1": 0, "s2": 0}] * 65)


def test_clock_sync_stale_and_drift_flags():
    cs = timing.ClockSync()
    rng = np.random.default_rng(0)
    obs = synth_obs(rng, 50.0, 10)
    n0 = obs[-1]["s2"]
    cs.ingest("epoch-stale", 0.0, obs, now_ms=n0)
    assert cs.estimate("epoch-stale", now_ms=n0 + 200_000)["status"] == "stale"
    # дрейф 2000 ppm на 60 с
    drift = []
    for i in range(30):
        t = 1000.0 + i * 2000.0
        drift.append({"t0": t, "t3": t + 2.0, "s1": t + 1.0 + 100.0 + t * 0.002, "s2": t + 1.0 + 100.0 + t * 0.002})
    est = cs.ingest("epoch-drift", 0.0, drift[:30][:30], now_ms=0.0) if False else None
    cs2 = timing.ClockSync()
    for k in range(0, 30, 10):
        est = cs2.ingest("epoch-drift", 0.0, drift[k:k + 10], now_ms=drift[-1]["s2"])
    assert est["status"] == "bad" and "дрейф" in est["reason"]


def test_sample_clock_estimates_within_bound_and_unknown_when_missing():
    sc = timing.SampleClock()
    fs, t0 = 500.0, 5 * NS
    jit = np.random.default_rng(0)
    first = 0
    for k in range(200):  # пакеты по 15 отсчётов с джиттером времени приёма до ±8 мс
        t = t0 + int((k + 1) * 0.03 * NS + jit.uniform(-8e6, 8e6))
        sc.observe(first, 15, t, fs)
        first += 15
    # событие в «истинный» момент между 50-м и 51-м пакетом: индекс истины = 50*15 + 7
    true_t = t0 + int(((50 * 15 + 7) / fs + 0.03) * NS)
    e = sc.estimate(true_t)
    assert e and abs(e["index"] - (50 * 15 + 7)) <= e["uncertainty_samples"] and "latency" not in e["method"]
    assert sc.estimate(t0 + 3600 * NS) is None  # вне окна наблюдений: неизвестно
    sc.reset()
    assert sc.estimate(true_t) is None


# ---------------- 07: конверт события ----------------

def gate_args(**over):
    d = dict(run_id="run1", profile_id="default", recorder_active=True, stream_epoch=0, server_now_ns=100 * NS,
             client_to_server_ns=None, allow_typing=True, issued={"r1": {"run_id": "run1", "phase": None, "trial": None, "mono_ns": 99 * NS}})
    d.update(over)
    return d


def ev(**over):
    d = {"kind": "render_ack", "run_id": "run1", "label_source": "system", "provenance": "system", "event_id": "e1",
         "ref_event_id": "r1", "client": {"visibility": "visible"}}
    d.update(over)
    return d


def test_event_gate_rules():
    g = EventGate()
    ok = g.check(ev(), **gate_args())
    assert ok["schema_version"] == 2 and ok["profile_id"] == "default" and ok["stream_epoch"] == 0
    with pytest.raises(EventRejected) as e:
        g.check(ev(), **gate_args())
    assert e.value.code == "duplicate"
    for bad, code in [(ev(event_id="e2", run_id="other"), "authority"), (ev(event_id="e3", kind="shutdown"), "kind"),
                      (ev(event_id="e4", profile_id="other"), "foreign_profile"), (ev(event_id="e5", label_source="instructed_mental"), "label_source"),
                      (ev(event_id="e6", client={"perf_ms": "7"}), "type"), (ev(event_id="e7", payload="x"), "type"),
                      (ev(event_id="e8", payload={"k": "x" * 5000}), "size"), ([1, 2], "type")]:
        with pytest.raises(EventRejected) as e:
            g.check(bad, **gate_args())
        assert e.value.code == code, (bad, e.value.code)
    with pytest.raises(EventRejected) as e:
        g.check(ev(event_id="e9"), **gate_args(recorder_active=False))
    assert e.value.code == "authority"


def test_event_replay_from_other_run_and_future_and_rate_limit():
    g = EventGate()
    g.check(ev(event_id="old"), **gate_args(run_id="run1"))
    with pytest.raises(EventRejected) as e:
        g.check(ev(event_id="old", run_id="run2"), **gate_args(run_id="run2"))
    assert e.value.code == "replay"
    fut = lambda ep, perf: (200 * NS, 1.0)  # время клиента на сервере далеко в будущем
    with pytest.raises(EventRejected) as e:
        g.check(ev(event_id="f1", client={"perf_ms": 5.0, "epoch": "ep1"}), **gate_args(client_to_server_ns=fut))
    assert e.value.code == "future"
    g2 = EventGate()
    codes = []
    for i in range(400):
        try:
            g2.check(ev(event_id=f"r{i}"), **gate_args())
        except EventRejected as x:
            codes.append(x.code)
    assert "rate" in codes


def test_event_order_flag_and_idempotent_ids():
    g = EventGate()
    a = g.check(ev(event_id="a", client={"perf_ms": 1.0, "epoch": "ep", "seq": 5, "visibility": "visible"}), **gate_args())
    b = g.check(ev(event_id="b", client={"perf_ms": 2.0, "epoch": "ep", "seq": 3, "visibility": "visible"}), **gate_args())
    assert a["out_of_order"] is False and b["out_of_order"] is True


def test_typing_events_contract_only_focused_studio_field_and_no_text():
    g = EventGate()
    base = dict(kind="key_down", label_source="physical_action", provenance="observed", source_role="studio_text_field", focused=True,
                payload={"code": "KeyA", "field_id": "f1"})
    ok = g.check({**ev(event_id="k1"), **base}, **gate_args())
    assert ok["label_source"] == "physical_action" and ok["payload"]["code"] == "KeyA"
    for i, bad in enumerate([{"focused": False}, {"source_role": "studio_ui"}, {"payload": {"code": "KeyA", "text": "секрет"}}]):
        with pytest.raises(EventRejected):
            g.check({**ev(event_id=f"k{i + 2}"), **base, **bad}, **gate_args())
    with pytest.raises(EventRejected):
        g.check({**ev(event_id="k9"), **base}, **gate_args(allow_typing=False))


def test_label_sources_are_distinct_and_enforced():
    from eeg_studio.events import ALLOWED_KINDS
    g = EventGate()
    with pytest.raises(EventRejected):  # физическое действие нельзя объявить «показанным стимулом»
        g.check(ev(event_id="x", kind="key_down", label_source="stimulus_displayed", source_role="studio_text_field", focused=True), **gate_args())
    assert ALLOWED_KINDS["user_confirm"] == {"user_confirmation"} and ALLOWED_KINDS["mental_task_start"] == {"instructed_mental"}


# ---------------- Hub: интеграция ----------------

def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


async def pump(hub, seconds, step=0.05):
    import time
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        await hub._tick()
        await asyncio.sleep(step)


def test_hub_recording_pause_resume_gaps_and_stats():
    async def go():
        hub = Hub(kill_switch=False)
        await hub.use_simulator()
        hub.source.fs = hub.source.fs
        await pump(hub, 0.3)  # запись начинается только при живом потоке
        rec = hub.start_recording("t")
        await pump(hub, 0.6)
        hub.set_paused(True)
        await pump(hub, 0.4)
        hub.set_paused(False)
        await pump(hub, 0.4)
        hub.source.disconnect_for(0.3)
        await pump(hub, 0.8)
        meta = hub.stop_recording()
        return rec.id, meta, hub

    sid, meta, hub = run(go())
    r = storage.open_session(sid)
    reasons = [g["reason"] for g in r.gaps()]
    assert "pause" in reasons and "simulated_disconnect" in reasons
    pg = next(g for g in r.gaps() if g["reason"] == "pause")
    assert pg["certain"] and pg["lost"] > 100  # ~0.4 с * 500 Гц отброшено на паузе, число известно
    assert meta["status"] == "done" and meta["n_samples"] == r.n_samples and meta["lost_samples"] >= pg["lost"]
    kinds = [e["kind"] for e in r.events()]
    assert kinds[0] == "recording_start" and "pause" in kinds and "resume" in kinds and kinds[-1] == "recording_stop"
    assert meta["profile_id"] == config.ACTIVE_PROFILE_ID and meta["raw_dtype"] == "float32"
    assert meta["hardware_verified"] is False and meta["simulated"] is True


def test_windows_do_not_cross_gaps_and_legacy_unknown_flagged():
    from eeg_studio.ml.dataset import build_windows

    w = storage.new_writer({"title": "g", "source_kind": "simulator", "fs": 100.0, "n_channels": 2, "unit": "u", "positions": ["C3", "C4"],
                            "experiment": {"id": "p", "classes": ["a"], "category": "mental"}}, fs=100.0, n_channels=2, threaded=False)
    rng = np.random.default_rng(0)
    w.add_event({"kind": "segment_start", "phase": "cue", "trial": 0, "class_id": "a", "label": "a"})
    w.add(rng.normal(size=(300, 2)).astype(np.float32))
    w.record_gap(None, False, "ambiguous_counter")  # разрыв на 300-м отсчёте
    w.add(rng.normal(size=(300, 2)).astype(np.float32))
    w.add_event({"kind": "segment_end", "phase": "cue", "trial": 0, "class_id": "a", "label": "a"})
    w.close()
    ws = build_windows([w.id], win_s=1.0, step_s=0.5, skip_cue_s=0.0, reject_artifacts=False)
    assert ws.dropped_gap_windows >= 1 and ws.gaps_unknown_sessions == []
    for t in ws.t_start:
        assert not (t * 100 < 300 < t * 100 + 100)  # ни одно окно не содержит разрыв внутри


# ---------------- API: изоляция, события, восстановление ----------------

@pytest.fixture()
def client():
    from eeg_studio.app import create_app

    app = create_app(port=8765, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        yield c


H = {"X-EEG-Token": "TESTTOKEN"}


def test_api_event_flow_requires_active_run_and_records_ack(client):
    r = client.post("/api/events", headers=H, json=ev(event_id="z1", run_id="nope"))
    assert r.status_code == 409  # нет активной записи/запуска
    rid = client.post("/api/record/start", headers=H, json={}).json()["id"]
    st = client.get("/api/state", headers=H).json()
    run_id = st["recording"]["run_id"]
    assert st["recording"]["pending"] >= 0 and "committed" in st["recording"]
    p = client.get("/api/time/ping", headers=H).json()
    assert p["s2"] >= p["s1"]
    obs = []
    for _ in range(6):
        a = client.get("/api/time/ping", headers=H).json()
        obs.append({"t0": a["s1"] - 5, "t3": a["s2"] + 5, "s1": a["s1"], "s2": a["s2"]})  # синтетические «клиентские» часы = серверные
    est = client.post("/api/time/sync", headers=H, json={"client_epoch": "epoch-api1", "time_origin_ms": 0, "observations": obs}).json()
    assert est["status"] == "ok"
    import time as _t
    _t.sleep(1.0)
    perf = _t.monotonic_ns() / 1e6
    hub = client.app.state.hub
    hub.issued_events["r1"] = {"run_id": run_id, "phase": None, "trial": None, "mono_ns": _t.monotonic_ns() - 5 * 10**8, "acked": False}
    r = client.post("/api/events", headers=H, json=ev(event_id="z2", run_id=run_id, client={"perf_ms": perf, "epoch": "epoch-api1", "seq": 0, "visibility": "visible"}))
    assert r.status_code == 200 and r.json()["timing"] in ("estimated", "unknown")
    assert client.post("/api/events", headers=H, json=ev(event_id="z2", run_id=run_id)).status_code == 409  # идемпотентность
    assert client.post("/api/events", headers=H, json=ev(event_id="z3", run_id=run_id, kind="key_down", label_source="physical_action")).status_code == 400
    client.post("/api/record/stop", headers=H, json={})
    r = storage.open_session(rid)
    kinds = [e["kind"] for e in r.events()]
    assert "render_ack" in kinds and r.records("sync")
    assert client.post("/api/events", headers=H, json=ev(event_id="z4", run_id=run_id)).status_code == 409  # запись закрыта


def test_profile_switch_blocked_during_recording_and_writer_path_fixed(client):
    pid = client.post("/api/profiles", headers=H, json={"name": "Второй"}).json()["profile"]["id"]
    rid = client.post("/api/record/start", headers=H, json={}).json()["id"]
    d0 = client.app.state.hub.recorder.dir
    assert client.post("/api/profiles/switch", headers=H, json={"id": pid}).status_code in (400, 409)
    assert client.delete(f"/api/sessions/{rid}", headers=H).status_code == 409  # активную запись удалить нельзя
    client.post("/api/record/stop", headers=H, json={})
    assert d0.parent == config.PROFILES_DIR / "default" / "sessions"
    client.post("/api/profiles/switch", headers=H, json={"id": pid})
    assert client.get(f"/api/sessions/{rid}", headers=H).status_code == 404  # чужая сессия недоступна
    assert client.post(f"/api/sessions/{rid}/recover", headers=H).status_code == 404
    assert client.get(f"/api/sessions/{rid}/export?format=native", headers=H).status_code == 404


def test_recover_endpoint_and_incomplete_listed(client):
    w = storage.new_writer({"title": "crash", "fs": 500.0, "n_channels": 2, "unit": "u", "positions": ["C3", "C4"]}, fs=500.0, n_channels=2,
                           threaded=False, chunk_s=1.0)
    w.add(np.ones((500, 2), np.float32))
    w.add(np.ones((200, 2), np.float32))
    w.simulate_crash()
    lst = {s["id"]: s for s in client.get("/api/sessions", headers=H).json()["sessions"]}
    assert lst[w.id]["incomplete"] is True
    rep = client.post(f"/api/sessions/{w.id}/recover", headers=H).json()
    assert rep["committed_samples"] == 500 and rep["status"] == "recovered_incomplete"
    assert client.get(f"/api/sessions/{w.id}/signal", headers=H).status_code == 200  # подтверждённая часть читается


def test_experiment_records_envelope_and_evaluator_but_decoder_has_no_truth(client):
    r = client.post("/api/experiments/start", headers=H, json={"id": "im_basic" if False else next(iter(__import__("eeg_studio.experiments.library", fromlist=["BY_ID"]).BY_ID)),
                                                                "overrides": {"trials_per_class": 1}, "record": True, "seed": 7})
    assert r.status_code == 200
    hub = client.app.state.hub
    import time as _t
    _t.sleep(1.5)
    client.post("/api/experiments/stop", headers=H, json={})
    _t.sleep(1.0)
    sid = hub.recorder.id if hub.recorder else storage.list_sessions()[0]["id"]
    rd = storage.open_session(sid)
    seg = [e for e in rd.events() if e["kind"] == "segment_start"]
    assert seg and all(e["event_id"] and e["run_id"] and e["schema_version"] == 2 and e["provenance"] == "instructed" for e in seg)
    assert rd.records("evaluator") and rd.records("evaluator")[0]["seed"] == 7
    from eeg_studio.ml.realtime import RealtimeClassifier
    params = list(inspect.signature(RealtimeClassifier.predict).parameters)
    assert params == ["self", "filtered_tail"]  # распознаватель получает только сигнал: ни класса, ни seed, ни протокола
    import eeg_studio.ml.realtime as rt
    assert "evaluator" not in inspect.getsource(rt)


def test_blind_check_never_arms_real_control(client):
    hub = client.app.state.hub

    class Chk:
        pass

    hub.check = Chk()
    r = client.post("/api/control/mode", headers=H, json={"real_enabled": True, "confirm": "ВКЛЮЧИТЬ"})
    assert r.status_code == 409 and hub.mapper.real_enabled is False
    hub.check = None


def test_synthetic_never_hardware_verified_in_new_recordings(client):
    for _ in range(100):  # запись разрешена только после первых данных
        if client.app.state.hub.live:
            break
        time.sleep(0.05)
    rid = client.post("/api/record/start", headers=H, json={}).json()["id"]
    meta = client.post("/api/record/stop", headers=H, json={}).json()["session"]
    assert meta["simulated"] is True and meta["hardware_verified"] is False and "practical_ready" not in meta


def test_recording_failure_surfaces_and_stops_cleanly():
    async def go():
        hub = Hub(kill_switch=False)
        await hub.use_simulator()
        await pump(hub, 0.3)  # запись начинается только при живом потоке
        rec = hub.start_recording("fail")
        await pump(hub, 0.3)
        rec._fault = lambda s: (_ for _ in ()).throw(OSError(28, "No space left on device"))
        rec.flush_requested = True
        try:
            rec.flush(timeout=3)
        except Exception:
            pass
        await pump(hub, 0.3)
        return hub, rec

    hub, rec = run(go())
    assert hub.recorder is None and hub.rec_error and "No space" in hub.rec_error["message"]
    assert recfmt.RecordingReader(rec.dir).status in ("failed",)
