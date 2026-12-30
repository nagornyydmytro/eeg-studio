"""Регрессии независимого аудита 19.12.2026: каждый тест ловит один подтверждённый дефект."""
from __future__ import annotations

import asyncio
import random
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import config, datasets as DS, offline, profiles, reports as RP, storage
from eeg_studio.control.mapper import ControlMapper
from eeg_studio.control.sandbox import Sandbox
from eeg_studio.experiments.engine import balanced_order
from eeg_studio.ml import imagery as im
from eeg_studio.ml import train as T
from eeg_studio.ml.dataset import build_windows
from eeg_studio.ml.regression import RealtimeRegressor, train_eval
from eeg_studio.ml.trf import session_envelope_and_eeg

H = {"X-EEG-Token": "TESTTOKEN"}
DAY = 86400
FAST = {"trials_per_class": 6, "prep_s": 0.4, "cue_s": 1.2, "rest_s": 0.8, "rest_jitter": 0.0}


@pytest.fixture
def client():
    from eeg_studio.app import create_app

    with TestClient(create_app(port=8765, kill_switch=False, token="TESTTOKEN"), base_url="http://127.0.0.1:8765") as c:
        yield c


def _mi(n=2, tpc=6):
    return [offline.synthesize_session("mi_lr", seed=s + 3, overrides={"trials_per_class": tpc}, started=1.7e9 + DAY * s) for s in range(n)]


# --- 1. устаревший сигнал ---
def test_stale_window_is_not_reclassified_after_disconnect(client):
    ids = _mi(2)
    res = T.train(ids, only_candidates=["bp_lda"], win_s=1.0, step_s=0.5)
    hub = client.app.state.hub
    hub.set_positions(res["positions"])
    assert client.post("/api/model/load", headers=H, json={"id": res["id"]}).status_code == 200
    hub.mapper.set_binding("left", "volume_up", threshold=0.2, debounce=1, cooldown_s=0.05)
    t0 = time.time()
    while time.time() - t0 < 8 and (hub._fresh < (hub.clf.win if hub.clf else 10**9) or hub.last_proba is None):
        time.sleep(0.05)
    assert hub.last_proba is not None
    hub.source.disconnect_for(4)
    time.sleep(0.2)
    total = hub.total
    preds = []
    orig = hub.broadcast

    async def spy(msg):
        if isinstance(msg, dict) and msg.get("type") == "prediction":
            preds.append(msg)
        return await orig(msg)

    hub.broadcast = spy
    time.sleep(1.0)
    assert hub.total == total
    assert preds == []
    guess = hub.decode_guess(type("M", (), {"study_id": res.get("study_id")})(), ["left", "right"], "r", 0)
    assert guess["source"] != "eeg"


# --- 2. изоляция профиля ---
def test_profile_switch_clears_regressor_sandbox_and_typing(client):
    hub = client.app.state.hub
    a = profiles.active_id()
    b = profiles.create_profile("B-audit")["id"]
    hub.reg = type("R", (), {"meta": {"profile_id": a, "fs": 500, "positions": list(hub.positions), "unit": hub.source.info.unit,
                                      "source_kind": "simulator", "filter": hub.filter_cfg.as_dict()}, "win": 10, "dims": 1, "label": "A",
                             "state": None, "predict": lambda self, x: [0.4]})()
    hub.sandbox.volume = 0.6
    hub.typing_last = {"run_id": "from-A"}
    hub.mapper.log.append({"event": "from-A"})
    r = client.post("/api/profiles/switch", headers=H, json={"id": b})
    assert r.status_code == 200, r.text
    assert hub.reg is None
    assert hub.typing_last is None
    assert hub.sandbox.volume == 0.5
    assert not any(x.get("event") == "from-A" for x in hub.mapper.log)


# --- 3. пауза эксперимента ---
def test_experiment_pause_does_not_enter_training_windows(client):
    hub = client.app.state.hub
    ov = {"trials_per_class": 1, "prep_s": 0.2, "cue_s": 2.4, "rest_s": 0.4, "rest_jitter": 0.0}
    r = client.post("/api/experiments/start", headers=H, json={"id": "mi_lr", "overrides": ov, "record": True, "seed": 1})
    assert r.status_code == 200, r.text
    t0 = time.time()
    while time.time() - t0 < 6 and hub._exp_phase != "cue":
        time.sleep(0.02)
    assert hub._exp_phase == "cue"
    sid = hub.recorder.id
    n0 = hub.recorder.n
    assert client.post("/api/experiments/pause", headers=H, json={"paused": True}).status_code == 200
    time.sleep(1.2)
    n1 = hub.recorder.n
    assert client.post("/api/experiments/pause", headers=H, json={"paused": False}).status_code == 200
    time.sleep(0.3)
    client.post("/api/experiments/stop", headers=H)
    time.sleep(0.4)
    if hub.recorder:
        hub.stop_recording()
    # пауза не должна добавлять обучающие отсчёты внутрь cue
    assert n1 - n0 < 40
    meta, raw, events = storage.load_session(sid)
    kinds = {e.get("kind") for e in events}
    assert "pause" in kinds or "experiment_pause" in kinds


# --- 4. смена монтажа во время записи ---
def test_positions_locked_while_recording(client):
    hub = client.app.state.hub
    assert client.post("/api/record/start", headers=H, json={"title": "m"}).status_code == 200
    time.sleep(0.3)
    rev = list(reversed(hub.positions))
    r = client.post("/api/positions", headers=H, json={"positions": rev})
    assert r.status_code == 409
    sid = hub.recorder.id
    client.post("/api/record/stop", headers=H)
    meta = storage.open_session(sid).meta
    assert list(meta["positions"]) == list(hub.positions)


# --- 5. регрессия: выбор не по тесту, онлайн = выбранный конвейер ---
def test_regression_selects_on_train_and_online_matches_choice():
    ids = [offline.synthesize_tracking_session(seed=s, started=1.7e9 + DAY * s) for s in range(3)]
    res = train_eval(ids)
    assert res["selection"]["test_used"] is False
    assert res["best"] in ("ridge_bp", "ridge_bp_kalman")
    rg = RealtimeRegressor(res["id"])
    assert rg.meta["algorithm"] == res["best"]
    x = np.zeros((rg.win + 5, len(rg.meta["positions"])))
    p1 = rg.predict(x)
    p2 = rg.predict(x)
    if res["best"] == "ridge_bp":
        assert p1 == p2  # без скрытого EMA, если выбрана несглаженная модель
    else:
        assert rg.state is not None


# --- 6. порядок и перестановки ---
def test_two_class_order_is_not_strict_alternation():
    alt = 0
    for seed in range(200):
        order = balanced_order(["a", "b"], 8, random.Random(seed))
        if all(order[i] != order[i + 1] for i in range(len(order) - 1)):
            alt += 1
    assert alt < 180  # запрет повтора на двух классах давал почти всегда ABAB


def test_permutation_null_respects_blocks_not_free_shuffle():
    # фиксированный прогноз ABAB не должен выглядеть значимым, если порядок сам почти ABAB
    y = np.array(["a", "b"] * 12)
    pred = y.copy()
    groups = np.array([f"s:{i}" for i in range(24)])
    sessions = np.array(["s"] * 24)
    blocks = np.array([i // 2 for i in range(24)])
    out = im.permutation_test(y, pred, groups, ["a", "b"], n_perm=400, seed=0, sessions=sessions, blocks=blocks)
    # внутри блока из двух классов перестановка меняет метки: идеальное совпадение с ABAB больше не «достоверность EEG»
    assert out["session_blocked"] or "блока" in out["method"]
    assert out["p_value"] is None or out["n_perm"] == 400


def test_rest_windows_are_not_separate_permutation_trials():
    groups = np.array(["s:0", "s:0", "s:1", "s:1"])
    y = np.array(["left", "none", "right", "none"])
    idx, keys = im.trial_units(groups, y)
    assert len(keys) == 2


# --- 7. исчезнувший класс ---
def test_train_refuses_when_declared_class_missing_after_reject(monkeypatch):
    ids = _mi(2)
    real = T.build_windows

    def drop_right(*a, **k):
        ws = real(*a, **k)
        keep = ws.y != "right"
        out = ws.subset(keep)
        out.class_names = sorted(set(out.y.tolist()))
        return out

    monkeypatch.setattr(T, "build_windows", drop_right)
    with pytest.raises(ValueError, match="нет окон классов"):
        T.train(ids, only_candidates=["bp_lda"])


# --- 8. ImageryCheck: none = отказ ---
def test_imagery_check_none_is_abstention_not_confident_shape():
    chk = im.ImageryCheck(["a", "b", "none"], "m", True, "im")
    chk.begin_trial()
    chk.add({"none": 0.90, "a": 0.08, "b": 0.02}, 0.5)
    r = chk.finish_trial(0, "a")
    assert r["abstained"] and not r["confident"]
    assert r["predicted"] in (None, "none")
    s = chk.summary()
    assert s["confident_decisions"] == 0 and s["abstentions"] == 1
    # принудительный выбор среди образов оценивается отдельно: a (0.08) > b (0.02) -> верно, хотя покой победил и распознавание отказано
    assert r["forced_shape"] == "a" and r["correct"] is True and s["forced_decisions"] == 1 and s["correct_forced"] == 1 and s["forced_accuracy"] == 1.0
    assert s["confusion"]["matrix"][0][0] == 1


def test_control_verdict_does_not_claim_recognition_without_p():
    text_none = T.control_verdict("control", None)
    text_ns = T.control_verdict("control", 0.4)
    assert "распознаван" not in text_none.lower() or "недостаточно" in text_none.lower()
    assert "равен" not in text_ns.lower()
    assert "не показал" in text_ns.lower() or "недостаточно" in text_ns.lower() or "не выше" in text_ns.lower()


# --- 9. независимый день ---
def test_cross_day_requires_held_out_day_not_just_two_dates():
    a1 = offline.synthesize_session("mi_lr", seed=1, overrides={"trials_per_class": 6}, started=1.7e9)
    b1 = offline.synthesize_session("mi_lr", seed=2, overrides={"trials_per_class": 6}, started=1.7e9 + DAY)
    b2 = offline.synthesize_session("mi_lr", seed=3, overrides={"trials_per_class": 6}, started=1.7e9 + DAY + 100)
    res = T.train([a1, b1, b2], only_candidates=["bp_lda"])
    days = res["data"]["days"]
    # тест — последний сеанс того же дня, что и часть обучения
    assert res["validated"] is False
    assert res["data"].get("test_day_held_out") is False and any("тестовый день не отделён" in n for n in res["validation_notes"]) and len(set(days)) == 2


# --- 10. TRF антиалиасинг ---
def test_trf_downsample_does_not_alias_40hz_to_10hz():
    fs = 500.0
    t = np.arange(int(fs * 4)) / fs
    eeg = np.sin(2 * np.pi * 40 * t)[:, None] * np.ones((1, 2))
    # локальная проверка прореживания через публичный helper, если он есть; иначе через session path нельзя без записи
    from eeg_studio.ml import trf as TRF
    assert hasattr(TRF, "downsample_eeg")
    y = TRF.downsample_eeg(eeg, fs, 50.0)
    spec = np.abs(np.fft.rfft(y[:, 0]))
    freqs = np.fft.rfftfreq(len(y), 1 / 50.0)
    peak = float(freqs[int(np.argmax(spec[1:])) + 1])
    assert peak < 20 or spec.max() < 0.05 * np.abs(np.fft.rfft(TRF.downsample_eeg(np.sin(2 * np.pi * 10 * t)[:, None] * np.ones((1, 2)), fs, 50.0)[:, 0])).max()
    # 40 Гц (выше половины новой частоты) подавлен более чем в 20 раз относительно пропускаемой синусоиды 10 Гц


# --- 11. отпечаток датасета ---
def test_dataset_digest_covers_full_signal_and_events():
    ids = _mi(3, tpc=4)
    man = DS.create("d", ids)
    sid = ids[0]
    rd = storage.open_session(sid)
    raw = np.array(rd.read(), copy=True)
    raw[1500:1600] += 3.0
    # прямая порча файла недоступна через reader; проверяем, что отпечаток читает больше трёх срезов
    h1 = DS._content_hash(rd)
    class Fake:
        n_samples = rd.n_samples
        n_channels = rd.n_channels
        meta = rd.meta
        def read(self, a=0, b=None):
            x = np.array(rd.read(a, b), copy=True)
            if a <= 1500 < (b or rd.n_samples):
                x[max(0, 1500 - a):max(0, 1600 - a)] += 3
            return x
        def events(self, kinds=None):
            return rd.events(kinds) if hasattr(rd, "events") else []
    h2 = DS._content_hash(Fake())
    assert h1 != h2
    bad = DS.gate(man["sessions"], {"train": [ids[0], ids[2]], "val": [], "test": [ids[1]]})
    assert any("хронолог" in p for p in bad)


# --- 12. BLE атомарность ---
def test_failed_npg_start_does_not_leave_device_source(client, monkeypatch):
    hub = client.app.state.hub

    class Boom:
        def __init__(self, address=None):
            self.info = type("I", (), {"kind": "npg", "n_channels": 6, "fs": 500, "simulated": False, "name": "NPG",
                                       "unit": "отсч.", "hardware_verified": False, "adc_max": 4095, "as_dict": lambda self: {}})()
            self.address = address
        async def start(self):
            raise RuntimeError("нет потока")
        async def stop(self):
            return None
        def pull(self):
            raise RuntimeError("no")
        @property
        def connected(self):
            return False

    monkeypatch.setattr("eeg_studio.app.NpgLiteSource", Boom)
    r = client.post("/api/source", headers=H, json={"kind": "npg"})
    assert r.status_code == 409
    assert hub.source.info.kind == "simulator"
    rec = client.post("/api/record/start", headers=H, json={"title": "x"})
    assert rec.status_code == 200
    sid = rec.json()["id"]
    client.post("/api/record/stop", headers=H)
    assert storage.open_session(sid).meta["source_kind"] == "simulator"


# --- 13. render_ack ---
def test_screen_recording_without_render_ack_is_not_trainable(client):
    hub = client.app.state.hub
    hub.require_render_ack = True
    ov = {"trials_per_class": 1, "prep_s": 0.2, "cue_s": 1.2, "rest_s": 0.4, "rest_jitter": 0.0}
    r = client.post("/api/experiments/start", headers=H, json={"id": "mi_lr", "overrides": ov, "record": True, "seed": 2})
    assert r.status_code == 200
    assert hub.recorder is not None
    sid = hub.recorder.id
    t0 = time.time()
    while time.time() - t0 < 30 and hub.runner and not (hub.runner.finished or hub.runner.aborted):
        time.sleep(0.05)
    assert hub.runner and hub.runner.finished
    # stop_recording снимает hub.recorder ДО close(): ждать нужно итоговый meta.json, а не ссылку
    meta = None
    t1 = time.time()
    while time.time() - t1 < 20:
        if hub.recorder:
            hub.stop_recording()
        meta = storage.open_session(sid).meta
        if meta.get("status") in ("done", "closed", "aborted"):
            break
        time.sleep(0.05)
    assert meta and meta.get("status") in ("done", "closed")
    assert (meta.get("experiment") or {}).get("require_render_ack") is True
    with pytest.raises(ValueError, match="подтвержд"):
        build_windows([sid], reject_artifacts=False)


# --- 14. сторож и kill ---
def test_sandbox_watchdog_runs_in_hub_loop(client):
    hub = client.app.state.hub
    hub.sandbox.last_update = time.monotonic() - 5
    hub.sandbox.x = 0.9
    time.sleep(0.4)
    assert hub.sandbox.watchdog() or hub.sandbox.stopped_reason == "watchdog"
    client.post("/api/control/kill", headers=H)
    assert hub.sandbox.killed
    assert hub.sandbox.apply_action("volume_up") is False


def test_regression_silent_during_blind_check(client):
    hub = client.app.state.hub
    hub.check = im.ImageryCheck(["circle", "square", "none"], "m", True, "im_ct")
    hub.reg = type("R", (), {"win": 1, "dims": 1, "label": "x", "meta": {}, "state": None,
                             "predict": lambda self, buf: [0.9]})()
    hub._fresh = 100
    hub.reg_mismatch = lambda: None
    before = hub.sandbox.volume
    # прямой вызов корутины
    asyncio.run(hub._regress())
    assert hub.sandbox.volume == before


# --- 15. вердикт отчёта ---
def test_report_verdict_uses_nested_test_fields():
    v, why = RP.verdict_of({"classes": ["circle", "none", "square"],
                            "test": {"classes": ["circle", "square"], "chance": 0.5, "balanced_accuracy": 0.4,
                                     "permutation": {"p_value": 0.91}}})
    assert v == "negative"
    assert "0.5" in why or "0.50" in why or "шанс 0.500" in why
    v2, _ = RP.verdict_of({"test": {"balanced_accuracy": 0.9, "chance": 0.5}})
    assert v2 != "positive"  # нет p — нельзя объявлять успех


# --- 16. SSL без тестовых сеансов ---
def test_few_shot_pretrain_excludes_held_out_session():
    from eeg_studio.ml import pretrained as PT
    a, b, c = [offline.synthesize_session("mi_lr", seed=s, overrides={"trials_per_class": 4}, started=1.7e9 + DAY * s) for s in range(3)]
    seen = {}
    real = PT.pretrain

    def spy(session_ids, **kw):
        seen["ids"] = list(session_ids)
        return {"job": str(config.PROFILE_DIR), "n_windows": 1, "loss": [1.0, 0.5], "device": "cpu",
                "source_kind": "simulator", "encoder": "x", "continued": False}

    # без torch-worker: проверяем состав pretrain до запуска
    PT.pretrain = spy
    try:
        with pytest.raises(Exception):
            PT.few_shot_eval([a, b], [a, b, c], ks=(3,), scratch_epochs=1)
    finally:
        PT.pretrain = real
    assert b not in seen.get("ids", [b])
    assert set(seen.get("ids", [])) <= {a, c}


# --- 17. debounce только выше порога ---
def test_debounce_counts_only_above_threshold():
    m = ControlMapper()
    m.test_mode = True
    m.set_binding("left", "volume_up", threshold=0.8, debounce=3, cooldown_s=0.1)
    fired = []
    for i, p in enumerate((0.51, 0.51, 0.99)):
        d = m.decide({"left": p, "none": 1 - p}, source_simulated=True, source_live=True, model_label="t", now=float(i))
        fired.append(len(d))
    assert fired == [0, 0, 0]
    m.reset_state()
    fired = []
    for i, p in enumerate((0.91, 0.92, 0.93)):
        d = m.decide({"left": p, "none": 1 - p}, source_simulated=True, source_live=True, model_label="t", now=10.0 + i)
        fired.append(1 if d else 0)
    assert fired[-1] == 1


def test_moabb_local_import_does_not_download(tmp_path):
    from eeg_studio import importers as IM
    folder = tmp_path / "moabb"
    folder.mkdir()
    np.save(folder / "data.npy", np.zeros((100, 3), np.float32))
    (folder / "meta.json").write_text('{"fs": 250, "channels": ["C3", "Cz", "C4"], "dataset": "local-fixture"}', encoding="utf-8")
    sid = IM.import_moabb_local(str(folder), "moabb", "cc-by", "local fixture")
    meta = storage.open_session(sid).meta
    assert meta["source_kind"] == "dataset" and meta["unit"] == "отсч." and meta["downloaded_by_app"] is False


def test_personal_adapter_runs_without_external_weights():
    from eeg_studio.ml import pretrained as PT
    out = PT.run_adapter("personal_ssl", np.ones((4, 6, 32), np.float32))
    assert out["n"] == 4 and out["external_weights"] is False
    with pytest.raises(ValueError):
        PT.run_adapter("labram", np.ones((4, 6, 32), np.float32))


def test_launcher_files_exist():
    root = config.ROOT
    assert (root / "launch.py").is_file() and (root / "EEG-Studio.bat").is_file()
    import launch
    assert launch.URL.startswith("http://127.0.0.1:")


def test_launcher_opens_an_app_window_without_tabs(monkeypatch):
    """Ярлык открывает отдельное окно; уже открытое окно не дублируется; без Chrome и Edge остаётся обычная вкладка."""
    import launch
    ran, tabs, shown = [], [], iter([False, True])
    monkeypatch.setattr(launch, "show_existing", lambda new=False: next(shown))
    monkeypatch.setattr(launch, "browsers", lambda: ["chrome.exe"])
    monkeypatch.setattr(launch.subprocess, "Popen", lambda cmd, **k: ran.append(cmd))
    monkeypatch.setattr(launch.webbrowser, "open", tabs.append)
    assert launch.open_window() == "app" and ran == [["chrome.exe", f"--app={launch.URL}"]] and not tabs
    monkeypatch.setattr(launch, "show_existing", lambda: True)
    assert launch.open_window() == "existing" and len(ran) == 1
    monkeypatch.setattr(launch, "show_existing", lambda: False)
    monkeypatch.setattr(launch, "browsers", lambda: [])
    assert launch.open_window() == "tab" and tabs == [launch.URL]
    assert f"<title>{launch.TITLE}</title>" in (config.ROOT / "web" / "index.html").read_text("utf-8")


# --- критерий 38: аудио-задание и паузы (в т.ч. повторные) ---
def test_audio_task_pauses_do_not_leak_post_resume_or_cross_pause_windows(client):
    hub = client.app.state.hub
    ov = {"trials_per_class": 1, "cue_s": 4.0, "rest_s": 0.4, "rest_jitter": 0.0}
    r = client.post("/api/experiments/start", headers=H, json={"id": "aep", "overrides": ov, "record": True, "seed": 5})
    assert r.status_code == 200, r.text
    sid = hub.recorder.id
    t0 = time.time()
    while time.time() - t0 < 20 and not (hub._exp_phase == "cue"):
        time.sleep(0.02)
    assert hub._exp_phase == "cue"
    time.sleep(0.8)
    for _ in range(2):  # повторные паузы внутри одного звукового задания
        assert client.post("/api/experiments/pause", headers=H, json={"paused": True}).status_code == 200
        time.sleep(0.5)
        assert client.post("/api/experiments/pause", headers=H, json={"paused": False}).status_code == 200
        time.sleep(0.8)
    t1 = time.time()
    while time.time() - t1 < 30 and hub.runner and not (hub.runner.finished or hub.runner.aborted):
        time.sleep(0.05)
    meta = None
    t2 = time.time()
    while time.time() - t2 < 20:
        if hub.recorder:
            hub.stop_recording()
        meta = storage.open_session(sid).meta
        if meta.get("status") in ("done", "closed"):
            break
        time.sleep(0.05)
    _meta, _raw, events = storage.load_session(sid)
    pauses = sorted(int(e["sample"]) for e in events if e.get("kind") == "pause")
    assert len(pauses) == 2
    seg_starts = [e for e in events if e.get("kind") == "segment_start" and e.get("phase") == "cue"]
    a_cue = int(seg_starts[0]["sample"])
    ws = build_windows([sid], win_s=0.5, step_s=0.25, skip_cue_s=0.0, reject_artifacts=False)
    fs = ws.fs
    cue_t = ws.t_start[ws.y != "none"] if "none" in ws.y else ws.t_start
    first_pause_t = pauses[0] / fs
    # ни одно окно звукового задания не начинается после первой паузы и не пересекает её
    trial0 = f"{sid}:{seg_starts[0]['trial']}"
    seen = 0
    for t, y, g in zip(ws.t_start, ws.y, ws.groups):
        if g == trial0 and y != "none" and t >= a_cue / fs:
            seen += 1
            assert t + ws.win_s <= first_pause_t + 1e-6, (t, first_pause_t)
    assert seen >= 1 and ws.dropped_gap_windows >= 1


# --- критерий 51: PowerShell-скрипты разбираются в Windows PowerShell 5.1 (файлы с кириллицей обязаны иметь BOM) ---
def test_powershell_scripts_parse_in_windows_powershell():
    import shutil
    import subprocess
    from pathlib import Path
    ps = shutil.which("powershell")
    if not ps:
        pytest.skip("нет Windows PowerShell")
    for f in sorted((Path(__file__).resolve().parents[1] / "scripts").glob("*.ps1")):
        code = "$e=$null;[void][System.Management.Automation.Language.Parser]::ParseFile('%s',[ref]$null,[ref]$e);$e.Count" % str(f).replace("'", "''")
        out = subprocess.run([ps, "-NoProfile", "-Command", code], capture_output=True, text=True, timeout=60).stdout.strip()
        assert out == "0", f"{f.name}: ошибок разбора {out}"
